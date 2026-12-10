#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdlib.h>
#include <stdint.h>
#ifndef SDZIG_PROFILE_SHAPE
#define SDZIG_PROFILE_SHAPE(...) ((void)0)
#endif

#ifndef SDZIG_PROFILE_ATTENTION
#define SDZIG_PROFILE_ATTENTION(...) ((void)0)
#endif

// Host weight slices belong to a single sdzig Context and stay immutable.
typedef struct Weight {
    const float *host;
    size_t count;
    cl_mem device;
    struct Weight *next;
} Weight;

// SD 1.5 has sixteen cross-attention modules and up to two guidance branches.
enum { PROMPT_KV_CAPACITY = 16 * 2 };
typedef struct {
    const void *module;
    uint64_t revision, last_use;
    int keys, dim;
    cl_mem key, value;
} PromptKV;

typedef struct {
    cl_kernel weights, input, product, output;
} WinogradKernels;

// Only idle, device-only UNet buffers enter this pool. All commands using
// them share one in-order queue, so a later borrower can enqueue immediately.
// A 512x512 SD 1.5 pass peaks at 43 idle buffers (143.125 MiB) including
// consumed skip and resize inputs. Larger workloads release excess buffers as before.
enum { TEMP_SLOTS = 43, TEMP_BYTE_LIMIT = 144 * 1024 * 1024 };
typedef struct {
    cl_mem mem;
    size_t bytes;
} TempBuffer;

typedef struct {
    TempBuffer concat_scratch;
    TempBuffer idle[TEMP_SLOTS];
    size_t idle_count, idle_bytes;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel clip_projection, clip_attention, clip_gelu, time_projection;
    cl_kernel kernel, tiled_conv, tiled_projection, pointwise64, projection64;
    cl_kernel conv_partial, conv_reduce, conv16_partial, conv16_reduce;
    cl_mem conv_partials, workspace;
    size_t workspace_bytes;
    WinogradKernels winograd32, winograd64, winograd64_640_320;
    cl_kernel attention_product, attention_softmax;
    cl_kernel attention, tiled_attention, attention_32x32_d40, attention_32x32_d80, attention_block_d40;
    cl_kernel norm, add, geglu, tiled_geglu, time_add, unet_norm;
    cl_kernel resnorm_stats, resnorm_apply, spatial_stats, spatial_transpose;
    cl_mem resnorm_groups;
    cl_kernel vae_norm_rows, spatial_norm, layer_norm, output_norm, resize;
    Weight *weights;
    PromptKV prompt_kv[PROMPT_KV_CAPACITY];
    uint64_t prompt_clock;
} Backend;

static void clear_temporaries(Backend *g) {
    if (g->concat_scratch.mem) clReleaseMemObject(g->concat_scratch.mem);
    g->concat_scratch = (TempBuffer){0};
    while (g->idle_count) clReleaseMemObject(g->idle[--g->idle_count].mem);
    g->idle_bytes = 0;
}

static cl_mem take_temporary(Backend *g, size_t bytes, cl_int *status) {
    for (size_t i = g->idle_count; i > 0; --i) {
        TempBuffer entry = g->idle[i - 1];
        if (entry.bytes != bytes) continue;
        g->idle[i - 1] = g->idle[--g->idle_count];
        g->idle_bytes -= bytes;
        *status = CL_SUCCESS;
        return entry.mem;
    }
    return clCreateBuffer(g->context, CL_MEM_READ_WRITE, bytes, NULL, status);
}

static void return_temporary(Backend *g, cl_mem mem, size_t bytes) {
    if (!mem) return;
    if (g->idle_count < TEMP_SLOTS && bytes <= TEMP_BYTE_LIMIT - g->idle_bytes) {
        g->idle[g->idle_count++] = (TempBuffer){mem, bytes};
        g->idle_bytes += bytes;
    } else {
        clReleaseMemObject(mem);
    }
}

static void release_prompt(PromptKV *pair) {
    if (pair->key) clReleaseMemObject(pair->key);
    if (pair->value) clReleaseMemObject(pair->value);
    *pair = (PromptKV){0};
}

static void clear_prompts(Backend *g) {
    for (int i = 0; i < PROMPT_KV_CAPACITY; ++i) release_prompt(&g->prompt_kv[i]);
    g->prompt_clock = 0;
}

#define WINOGRAD_KERNELS(program, prefix) ((WinogradKernels){ \
    .weights = clCreateKernel(program, prefix "_transform_weights", NULL), \
    .input = clCreateKernel(program, prefix "_transform_input", NULL), \
    .product = clCreateKernel(program, prefix "_multiply", NULL), \
    .output = clCreateKernel(program, prefix "_inverse", NULL) })

static void release_winograd(WinogradKernels kernels) {
    if (kernels.weights) clReleaseKernel(kernels.weights);
    if (kernels.input) clReleaseKernel(kernels.input);
    if (kernels.product) clReleaseKernel(kernels.product);
    if (kernels.output) clReleaseKernel(kernels.output);
}

void sdzig_gpu_close(Backend *g) {
    if (!g) return;
    clear_temporaries(g);
    clear_prompts(g);
    while (g->weights) {
        Weight *entry = g->weights;
        g->weights = entry->next;
        clReleaseMemObject(entry->device);
        free(entry);
    }
    if (g->spatial_stats) clReleaseKernel(g->spatial_stats);
    if (g->spatial_transpose) clReleaseKernel(g->spatial_transpose);
    if (g->resnorm_groups) clReleaseMemObject(g->resnorm_groups);
    if (g->resnorm_stats) clReleaseKernel(g->resnorm_stats);
    if (g->resnorm_apply) clReleaseKernel(g->resnorm_apply);
    if (g->output_norm) clReleaseKernel(g->output_norm);
    if (g->resize) clReleaseKernel(g->resize);
    if (g->spatial_norm) clReleaseKernel(g->spatial_norm);
    if (g->layer_norm) clReleaseKernel(g->layer_norm);
    if (g->vae_norm_rows) clReleaseKernel(g->vae_norm_rows);
    if (g->unet_norm) clReleaseKernel(g->unet_norm);
    if (g->time_add) clReleaseKernel(g->time_add);
    if (g->tiled_geglu) clReleaseKernel(g->tiled_geglu);
    if (g->geglu) clReleaseKernel(g->geglu);
    if (g->norm) clReleaseKernel(g->norm);
    if (g->add) clReleaseKernel(g->add);
    if (g->attention_block_d40) clReleaseKernel(g->attention_block_d40);
    if (g->attention_32x32_d40) clReleaseKernel(g->attention_32x32_d40);
    if (g->attention_32x32_d80) clReleaseKernel(g->attention_32x32_d80);
    if (g->tiled_attention) clReleaseKernel(g->tiled_attention);
    if (g->attention_product) clReleaseKernel(g->attention_product);
    if (g->attention_softmax) clReleaseKernel(g->attention_softmax);
    if (g->attention) clReleaseKernel(g->attention);
    if (g->projection64) clReleaseKernel(g->projection64);
    if (g->pointwise64) clReleaseKernel(g->pointwise64);
    if (g->tiled_projection) clReleaseKernel(g->tiled_projection);
    if (g->conv16_partial) clReleaseKernel(g->conv16_partial);
    if (g->conv16_reduce) clReleaseKernel(g->conv16_reduce);
    release_winograd(g->winograd32);
    release_winograd(g->winograd64);
    release_winograd(g->winograd64_640_320);
    if (g->workspace) clReleaseMemObject(g->workspace);
    if (g->conv_partials) clReleaseMemObject(g->conv_partials);
    if (g->conv_partial) clReleaseKernel(g->conv_partial);
    if (g->conv_reduce) clReleaseKernel(g->conv_reduce);
    if (g->tiled_conv) clReleaseKernel(g->tiled_conv);
    if (g->time_projection) clReleaseKernel(g->time_projection);
    if (g->clip_attention) clReleaseKernel(g->clip_attention);
    if (g->clip_gelu) clReleaseKernel(g->clip_gelu);
    if (g->clip_projection) clReleaseKernel(g->clip_projection);
    if (g->kernel) clReleaseKernel(g->kernel);
    if (g->program) clReleaseProgram(g->program);
    if (g->queue) clReleaseCommandQueue(g->queue);
    if (g->context) clReleaseContext(g->context);
    free(g);
}

Backend *sdzig_gpu_open(const char *source) {
    cl_platform_id platforms[32];
    cl_uint count;
    if (clGetPlatformIDs(32, platforms, &count) != CL_SUCCESS) return NULL;
    for (cl_uint i = 0; i < count && i < 32; ++i) {
        cl_device_id device;
        if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, &device, NULL) != CL_SUCCESS) continue;
        Backend *g = calloc(1, sizeof(*g));
        if (!g) return NULL;
        g->context = clCreateContext(NULL, 1, &device, NULL, NULL, NULL);
        if (g->context) g->queue = clCreateCommandQueue(g->context, device, 0, NULL);
        if (g->queue) g->program = clCreateProgramWithSource(g->context, 1, &source, NULL, NULL);
        if (g->program && clBuildProgram(g->program, 1, &device, NULL, NULL, NULL) == CL_SUCCESS)
            g->kernel = clCreateKernel(g->program, "convolution", NULL);
        if (g->kernel) {
            g->clip_projection = clCreateKernel(g->program, "clip_projection", NULL);
            g->pointwise64 = clCreateKernel(g->program, "conv1x1_64x64", NULL);
            g->projection64 = clCreateKernel(g->program, "projection_64x64", NULL);
            g->tiled_projection = clCreateKernel(g->program, "projection_32x32", NULL);
            g->tiled_conv = clCreateKernel(g->program, "convolution_3x3_tile", NULL);
            g->conv_partial = clCreateKernel(g->program, "convolution_8x8_partial", NULL);
            g->conv_reduce = clCreateKernel(g->program, "convolution_8x8_reduce", NULL);
            g->conv16_partial = clCreateKernel(g->program, "convolution_16x16_partial", NULL);
            g->conv16_reduce = clCreateKernel(g->program, "convolution_16x16_reduce", NULL);
            g->winograd32 = WINOGRAD_KERNELS(g->program, "conv32");
            g->winograd64 = WINOGRAD_KERNELS(g->program, "conv64");
            g->winograd64_640_320 = WINOGRAD_KERNELS(g->program, "conv64_640_320");
            g->resize = clCreateKernel(g->program, "upsample_nearest", NULL);
            g->attention_product = clCreateKernel(g->program, "attention_product", NULL);
            g->attention_softmax = clCreateKernel(g->program, "attention_softmax", NULL);
            g->attention = clCreateKernel(g->program, "attention", NULL);
            g->tiled_attention = clCreateKernel(g->program, "attention_tile40", NULL);
            g->attention_block_d40 = clCreateKernel(g->program, "attention_block_d40", NULL);
            g->attention_32x32_d40 = clCreateKernel(g->program, "attention_32x32_d40", NULL);
            g->attention_32x32_d80 = clCreateKernel(g->program, "attention_32x32_d80", NULL);
            g->norm = clCreateKernel(g->program, "decoder_norm", NULL);
            g->add = clCreateKernel(g->program, "decoder_add", NULL);
            g->time_add = clCreateKernel(g->program, "unet_time_add", NULL);
            g->geglu = clCreateKernel(g->program, "geglu", NULL);
            g->tiled_geglu = clCreateKernel(g->program, "geglu_64x64", NULL);
            return g;
        }
        sdzig_gpu_close(g);
    }
    return NULL;
}

// Compile UNet normalization separately for correctly rounded division and
// square root. Devices lacking the option keep the host normalization path.
void sdzig_gpu_init_unet_norm(Backend *g, const char *source) {
    cl_device_id device;
    if (g->unet_norm || clGetCommandQueueInfo(g->queue, CL_QUEUE_DEVICE, sizeof(device),
                                               &device, NULL) != CL_SUCCESS) return;
    cl_program program = clCreateProgramWithSource(g->context, 1, &source, NULL, NULL);
    if (!program) return;
    if (clBuildProgram(program, 1, &device, "-cl-fp32-correctly-rounded-divide-sqrt", NULL, NULL) == CL_SUCCESS) {
        g->time_projection = clCreateKernel(program, "time_projection", NULL);
        g->clip_attention = clCreateKernel(program, "clip_causal_attention", NULL);
        g->clip_gelu = clCreateKernel(program, "clip_quick_gelu", NULL);
        g->output_norm = clCreateKernel(program, "output_norm_silu", NULL);
        g->resnorm_stats = clCreateKernel(program, "resnorm_stats", NULL);
        g->resnorm_apply = clCreateKernel(program, "resnorm_apply_silu", NULL);
        g->spatial_stats = clCreateKernel(program, "spatial_norm_stats", NULL);
        g->spatial_transpose = clCreateKernel(program, "spatial_norm_transpose", NULL);
        // All eligible blocks reuse the same 32 statistic pairs on the in-order queue.
        if (g->resnorm_stats && g->resnorm_apply)
            g->resnorm_groups = clCreateBuffer(g->context, CL_MEM_READ_WRITE, 32*sizeof(cl_float2), NULL, NULL);
        g->unet_norm = clCreateKernel(program, "unet_norm_silu", NULL);
        g->vae_norm_rows = clCreateKernel(program, "vae_norm_rows", NULL);
        g->spatial_norm = clCreateKernel(program, "spatial_norm_rows", NULL);
        g->layer_norm = clCreateKernel(program, "token_layer_norm", NULL);
    }
    clReleaseProgram(program);
}

static cl_mem weight_buffer(Backend *g, const float *host, size_t count, cl_int *status) {
    for (Weight *w = g->weights; w; w = w->next) {
        if (w->host == host && w->count == count) return w->device;
    }
    Weight *entry = malloc(sizeof(*entry));
    if (!entry) { *status = CL_OUT_OF_HOST_MEMORY; return NULL; }
    entry->device = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   count * sizeof(float), (void *)host, status);
    if (!entry->device) { free(entry); return NULL; }
    entry->host = host;
    entry->count = count;
    entry->next = g->weights;
    g->weights = entry;
    return entry->device;
}

static cl_int bind_buffers(cl_kernel kernel, cl_mem *buffers, int count) {
    for (int i = 0; i < count; ++i) {
        cl_int status = clSetKernelArg(kernel, i, sizeof(cl_mem), &buffers[i]);
        if (status != CL_SUCCESS) return status;
    }
    return CL_SUCCESS;
}

static int conv_extent(int size, int kernel, int stride, int pad, int end_pad) {
    return (size + pad + end_pad - kernel) / stride + 1;
}

static int resource_failure(cl_int status) {
    return status == CL_MEM_OBJECT_ALLOCATION_FAILURE || status == CL_OUT_OF_RESOURCES ||
           status == CL_OUT_OF_HOST_MEMORY || status == CL_INVALID_WORK_GROUP_SIZE ||
           status == CL_INVALID_WORK_ITEM_SIZE;
}

static cl_int enqueue_clip_projection(Backend *g, cl_mem x, cl_mem output,
                                      const float *weights, const float *bias, int tokens, int depth, int channels) {
    cl_int status = CL_SUCCESS;
    cl_mem w = weight_buffer(g, weights, (size_t)channels * depth, &status);
    if (!w) return status;
    cl_mem b = weight_buffer(g, bias, channels, &status);
    if (!b) return status;
    cl_mem buffers[] = {x, w, b, output};
    cl_kernel kernel = g->clip_projection;
    status = bind_buffers(kernel, buffers, 4);
    int dims[] = {tokens, depth, channels};
    for (int i = 0; i < 3 && status == CL_SUCCESS; ++i)
        status = clSetKernelArg(kernel, 4+i, sizeof(int), &dims[i]);
    if (status != CL_SUCCESS) return status;
    size_t local[] = {16, 8}, global[] = {(size_t)channels/64*16, ((size_t)tokens+15)/16*8};
    return clEnqueueNDRangeKernel(g->queue, kernel, 2, NULL, global, local, 0, NULL, NULL);
}

// Only the owning Context dispatches its immutable CLIP weights here.
int sdzig_gpu_clip_projection(Backend *g, const float *input, const float *weights, const float *bias,
                              float *out, int tokens, int depth, int channels) {
    if (!g->clip_projection || tokens != 77 || (depth != 768 && depth != 3072) ||
        (channels != 768 && channels != 3072)) return 1;
    size_t out_bytes = (size_t)tokens * channels * sizeof(float);
    cl_int status;
    cl_mem output = NULL;
    cl_mem x = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              (size_t)tokens * depth * sizeof(float), (void *)input, &status);
    if (!x) goto done;
    output = clCreateBuffer(g->context, CL_MEM_WRITE_ONLY, out_bytes, NULL, &status);
    if (!output) goto done;
    status = enqueue_clip_projection(g, x, output, weights, bias, tokens, depth, channels);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, output, CL_TRUE, 0, out_bytes, out, 0, NULL, NULL);
done:
    if (output) clReleaseMemObject(output);
    if (x) clReleaseMemObject(x);
    return resource_failure(status) ? 1 : status;
}

static cl_int enqueue_split_conv(Backend *g, cl_mem *buffers, int side, int in_c, int out_c) {
    const int splits = side == 8 ? 32 : 8;
    cl_kernel partial = side == 8 ? g->conv_partial : g->conv16_partial;
    cl_kernel reduce = side == 8 ? g->conv_reduce : g->conv16_reduce;
    size_t plane = (size_t)side*side*out_c;
    cl_int status;
    // Both launch geometries need 10 MiB. The in-order queue consumes the
    // partial sums before the next convolution can reuse the same buffer.
    if (!g->conv_partials) {
        g->conv_partials = clCreateBuffer(g->context, CL_MEM_READ_WRITE, splits*plane*sizeof(float), NULL, &status);
        if (!g->conv_partials) return status;
    }
    cl_mem partial_args[] = {buffers[0], buffers[1], g->conv_partials};
    cl_mem reduce_args[] = {g->conv_partials, buffers[2], buffers[3]};
    status = bind_buffers(partial, partial_args, 3);
    if (status == CL_SUCCESS) status = clSetKernelArg(partial, 3, sizeof(in_c), &in_c);
    if (status == CL_SUCCESS) status = bind_buffers(reduce, reduce_args, 3);
    if (status == CL_SUCCESS) status = clSetKernelArg(reduce, 3, sizeof(splits), &splits);
    if (status != CL_SUCCESS) return status;
    int out_per_tile = side == 8 ? 32 : 64;
    size_t local[] = {8, 8, 1}, global[] = {(size_t)side*side/64*8, (size_t)out_c/out_per_tile*8, splits};
    status = clEnqueueNDRangeKernel(g->queue, partial, 3, NULL, global, local, 0, NULL, NULL);
    if (status != CL_SUCCESS) return status;
    return clEnqueueNDRangeKernel(g->queue, reduce, 1, NULL, &plane, NULL, 0, NULL, NULL);
}

// Winograd transforms and attention scores never overlap on this in-order
// queue. Keep the previous allocation usable if a larger request fails.
static cl_int reserve_workspace(Backend *g, size_t bytes) {
    cl_int status;
    if (g->workspace_bytes < bytes) {
        cl_mem workspace = clCreateBuffer(g->context, CL_MEM_READ_WRITE, bytes, NULL, &status);
        if (!workspace) return status;
        if (g->workspace) clReleaseMemObject(g->workspace);
        g->workspace = workspace;
        g->workspace_bytes = bytes;
    }
    return CL_SUCCESS;
}

static cl_int enqueue_winograd(Backend *g, WinogradKernels kernels, int in_c, int out_c, cl_mem *buffers) {
    const size_t tile_count = 256, coordinates = out_c == 320 ? 36 : 16;
    size_t filters = (size_t)in_c*out_c, inputs = in_c*tile_count, outputs = out_c*tile_count;
    size_t bytes = coordinates*(filters + inputs + outputs)*sizeof(float);
    cl_int status = reserve_workspace(g, bytes);
    if (status != CL_SUCCESS) return status;
    cl_mem weight_args[] = {buffers[1], g->workspace};
    cl_mem input_args[] = {buffers[0], g->workspace};
    cl_mem output_args[] = {g->workspace, buffers[2], buffers[3]};
    status = bind_buffers(kernels.weights, weight_args, 2);
    if (status == CL_SUCCESS) status = bind_buffers(kernels.input, input_args, 2);
    if (status == CL_SUCCESS) status = bind_buffers(kernels.product, &g->workspace, 1);
    if (status == CL_SUCCESS) status = bind_buffers(kernels.output, output_args, 3);
    if (status != CL_SUCCESS) return status;

    size_t local[] = {16, 8, 1}, global[] = {tile_count/64*16, (size_t)out_c/64*8, coordinates};
    status = clEnqueueNDRangeKernel(g->queue, kernels.weights, 1, NULL, &filters, NULL, 0, NULL, NULL);
    if (status == CL_SUCCESS) status = clEnqueueNDRangeKernel(g->queue, kernels.input, 1, NULL, &inputs, NULL, 0, NULL, NULL);
    if (status == CL_SUCCESS) status = clEnqueueNDRangeKernel(g->queue, kernels.product, 3, NULL, global, local, 0, NULL, NULL);
    if (status == CL_SUCCESS) status = clEnqueueNDRangeKernel(g->queue, kernels.output, 1, NULL, &outputs, NULL, 0, NULL, NULL);
    return status;
}

static cl_int enqueue_convolution(Backend *g, cl_mem *buffers, int h, int w, int in_c,
                                  int channels, int k, int stride, int pad, int end_pad, int use_bias, int layout) {
    SDZIG_PROFILE_SHAPE("conv", h, w, in_c, channels, k, stride, pad, layout);
    if (h == w && k == 3 && stride == 1 && pad == 1 && end_pad == 1 && use_bias && layout == 0 &&
        ((h == 32 && in_c == 640 && channels == 640) || (h == 64 && (in_c == 320 || in_c == 640) && channels == 320))) {
        WinogradKernels kernels = h == 32 ? g->winograd32 : g->winograd64;
        if (h == 64 && in_c == 640) kernels = g->winograd64_640_320;
        if (kernels.weights && kernels.input && kernels.product && kernels.output) {
            cl_int status = enqueue_winograd(g, kernels, in_c, channels, buffers);
            if (!resource_failure(status)) return status;
        }
    }
    int split8 = h == 8 && w == 8 && (in_c == 1280 || in_c == 2560) && g->conv_partial && g->conv_reduce;
    int split16 = h == 16 && w == 16 && (in_c == 1280 || in_c == 2560) && g->conv16_partial && g->conv16_reduce;
    if ((split8 || split16) && channels == 1280 && k == 3 && stride == 1 && pad == 1 && end_pad == 1 && use_bias && layout == 0) {
        cl_int status = enqueue_split_conv(g, buffers, h, in_c, channels);
        if (!resource_failure(status)) return status;
        // Retry the original convolution path without the partial-sum buffer.
    }
    int ow = conv_extent(w, k, stride, pad, end_pad);
    int pixels = ow * conv_extent(h, k, stride, pad, end_pad);
    cl_kernel wide = layout == 0 ? g->pointwise64 : g->projection64;
    if (wide && k == 1 && stride == 1 && pad == 0 && end_pad == 0 &&
        pixels >= 256 && pixels % 64 == 0 && channels % 64 == 0 && in_c % 32 == 0 && layout >= 0 && layout <= 3) {
        int args[] = {pixels, in_c, channels, use_bias, layout};
        cl_int status = bind_buffers(wide, buffers, 4);
        for (int i = 0; i < (layout == 0 ? 4 : 5) && status == CL_SUCCESS; ++i)
            status = clSetKernelArg(wide, 4+i, sizeof(int), &args[i]);
        if (status != CL_SUCCESS) return status;
        size_t global[] = {(size_t)pixels/64*16, (size_t)channels/64*8}, local[] = {16, 8};
        if (layout != 0) {
            global[0] = (size_t)channels/64*16;
            global[1] = (size_t)pixels/64*8;
        }
        status = clEnqueueNDRangeKernel(g->queue, wide, 2, NULL, global, local, 0, NULL, NULL);
        if (!resource_failure(status)) return status;
    }
    cl_kernel tile = NULL;
    size_t tile_global[2];
    int tile_args[] = {h, w, in_c, use_bias, layout};
    int tile_arg_count = 3;
    if (g->tiled_projection && layout >= 1 && layout <= 3 && k == 1 && stride == 1 && pad == 0 &&
        pixels >= 64 && pixels % 32 == 0 && in_c % 32 == 0 && channels % 32 == 0) {
        tile = g->tiled_projection;
        tile_args[0] = pixels;
        tile_args[1] = in_c;
        tile_args[2] = channels;
        tile_arg_count = 5;
        tile_global[0] = (size_t)channels/32*8;
        tile_global[1] = (size_t)pixels/32*8;
    } else if (g->tiled_conv && layout == 0 && k == 3 && stride == 1 && pad == 1 && use_bias &&
               h % 8 == 0 && w % 8 == 0 && pixels >= 256 && in_c >= 32 && in_c % 4 == 0 && channels % 32 == 0) {
        tile = g->tiled_conv;
        tile_global[0] = (size_t)pixels/64*8;
        tile_global[1] = (size_t)channels/32*8;
    }
    if (tile) {
        cl_int status = bind_buffers(tile, buffers, 4);
        for (int i = 0; i < tile_arg_count && status == CL_SUCCESS; ++i)
            status = clSetKernelArg(tile, 4+i, sizeof(int), &tile_args[i]);
        if (status != CL_SUCCESS) return status;
        size_t local[] = {8, 8};
        status = clEnqueueNDRangeKernel(g->queue, tile, 2, NULL, tile_global, local, 0, NULL, NULL);
        if (status != CL_OUT_OF_RESOURCES && status != CL_INVALID_WORK_GROUP_SIZE &&
            status != CL_INVALID_WORK_ITEM_SIZE) return status;
        // Retry with the generic tile when the device rejects this launch.
    }
    int args[] = {h, w, ow, pixels, in_c*k*k, channels, k, stride, pad, use_bias, layout};
    cl_int status = bind_buffers(g->kernel, buffers, 4);
    for (int i = 0; i < 11 && status == CL_SUCCESS; ++i)
        status = clSetKernelArg(g->kernel, i+4, sizeof(int), &args[i]);
    if (status != CL_SUCCESS) return status;
    size_t local[] = {16, 16}, global[] = {((size_t)pixels+15)/16*16, ((size_t)channels+15)/16*16};
    return clEnqueueNDRangeKernel(g->queue, g->kernel, 2, NULL, global, local, 0, NULL, NULL);
}

int sdzig_gpu_conv(Backend *g, const float *input, const float *weights, const float *bias,
                   float *out, int h, int w, int in_c, int channels, int k, int stride, int pad, int dense) {
    int ow = conv_extent(w, k, stride, pad, pad);
    int pixels = ow * conv_extent(h, k, stride, pad, pad);
    int depth = in_c * k * k, use_bias = bias != NULL;
    float zero = 0;
    size_t sizes[] = {(size_t)h*w*in_c, (size_t)depth*channels, bias ? (size_t)channels : 1, (size_t)pixels*channels};
    const float *data[] = {input, weights, bias ? bias : &zero, NULL};
    cl_mem buffers[4] = {0};
    cl_int status = CL_SUCCESS;
    for (int i = 0; i < 4; ++i) {
        cl_mem_flags flags = data[i] ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_WRITE_ONLY;
        buffers[i] = i == 1 ? weight_buffer(g, weights, sizes[1], &status) : clCreateBuffer(g->context, flags, sizes[i]*sizeof(float), (void *)data[i], &status);
        if (status != CL_SUCCESS) goto done;
    }
    status = enqueue_convolution(g, buffers, h, w, in_c, channels, k, stride, pad, pad, use_bias, dense != 0);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, buffers[3], CL_TRUE, 0, sizes[3]*sizeof(float), out, 0, NULL, NULL);
done:
    for (int i = 0; i < 4; ++i) if (i != 1 && buffers[i]) clReleaseMemObject(buffers[i]);
    return status;
}

static cl_int enqueue_attention_tile(Backend *g, cl_kernel kernel, cl_mem *buffers, int tokens,
                                     int heads, float scale, size_t tile_queries, size_t lx, size_t ly) {
    cl_int status = bind_buffers(kernel, buffers, 4);
    if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 4, sizeof(tokens), &tokens);
    if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 5, sizeof(int), &heads);
    if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 6, sizeof(float), &scale);
    if (status != CL_SUCCESS) return status;
    size_t local[] = {lx, ly}, global[] = {(size_t)tokens / tile_queries * lx, (size_t)heads * ly};
    return clEnqueueNDRangeKernel(g->queue, kernel, 2, NULL, global, local, 0, NULL, NULL);
}

static cl_int attention_product(Backend *g, cl_mem a, cl_mem b, cl_mem out, int rows, int first,
                                int keys, int heads, int width, float scale, int values) {
    cl_mem args[] = {a, b, out};
    cl_kernel kernel = g->attention_product;
    cl_int status = bind_buffers(kernel, args, 3);
    int dims[] = {keys, heads, width, first};
    for (int i = 0; i < 4 && status == CL_SUCCESS; ++i)
        status = clSetKernelArg(kernel, 3+i, sizeof(int), &dims[i]);
    if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 7, sizeof(scale), &scale);
    if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 8, sizeof(values), &values);
    if (status != CL_SUCCESS) return status;
    int columns = values ? width : keys;
    size_t local[] = {8, 8, 1}, global[] = {(size_t)(columns+31)/32*8, (size_t)rows/32*8, (size_t)heads};
    return clEnqueueNDRangeKernel(g->queue, kernel, 3, NULL, global, local, 0, NULL, NULL);
}

// Limit the score matrix to 16 MiB. Chunk only queries, so softmax always
// sees every key and both products preserve the row kernel's FMA order.
static cl_int matrix_attention(Backend *g, cl_mem *buffers, int queries, int keys,
                               int heads, int width, float scale) {
    int chunk = (16*1024*1024 / sizeof(float) / keys / heads / 32) * 32;
    if (chunk > queries) chunk = queries;
    cl_int status = reserve_workspace(g, (size_t)chunk*heads*keys*sizeof(float));
    if (status != CL_SUCCESS) return status;
    cl_mem scores = g->workspace;
    cl_kernel softmax = g->attention_softmax;
    status = clSetKernelArg(softmax, 0, sizeof(scores), &scores);
    if (status == CL_SUCCESS) status = clSetKernelArg(softmax, 1, sizeof(keys), &keys);
    if (status == CL_SUCCESS) status = clSetKernelArg(softmax, 2, keys*sizeof(float), NULL);
    if (status != CL_SUCCESS) return status;
    for (int first = 0; first < queries; first += chunk) {
        int rows = queries-first < chunk ? queries-first : chunk;
        status = attention_product(g, buffers[0], buffers[1], scores, rows, first, keys, heads, width, scale, 0);
        if (status != CL_SUCCESS) return status;
        size_t local = 64, global = (size_t)rows*heads*local;
        status = clEnqueueNDRangeKernel(g->queue, softmax, 1, NULL, &global, &local, 0, NULL, NULL);
        if (status != CL_SUCCESS) return status;
        status = attention_product(g, scores, buffers[2], buffers[3], rows, first, keys, heads, width, scale, 1);
        if (status != CL_SUCCESS) return status;
    }
    return CL_SUCCESS;
}

static cl_int enqueue_attention(Backend *g, cl_mem *buffers, int queries, int keys,
                                int heads, int width, float scale) {
    SDZIG_PROFILE_ATTENTION(queries, keys, heads, width);
    int prompt = keys == 77 && (width == 40 || width == 80 || width == 160);
    int spatial = queries == keys && ((width == 160 && keys <= 256) || (width == 512 && keys == 4096));
    if ((prompt || spatial) && queries >= 64 && queries <= 4096 && queries % 32 == 0 &&
        heads >= 1 && heads <= 8 && g->attention_product && g->attention_softmax) {
        cl_int status = matrix_attention(g, buffers, queries, keys, heads, width, scale);
        if (!resource_failure(status)) return status;
        // Inputs are untouched. The row kernel can overwrite partial output.
    }
    if (queries == 4096 && keys == 4096 && width == 40 && g->attention_block_d40) {
        cl_int status = enqueue_attention_tile(g, g->attention_block_d40, buffers, keys, heads, scale, 64, 4, 16);
        if (!resource_failure(status)) return status;
    }
    cl_kernel kernel = NULL;
    if (queries == keys && keys % 32 == 0) {
        if (width == 40 && keys >= 2048) kernel = g->attention_32x32_d40 ? g->attention_32x32_d40 : g->tiled_attention;
        if (width == 80 && keys >= 1024) kernel = g->attention_32x32_d80;
    }
    if (kernel) {
        size_t tile_queries = kernel == g->tiled_attention ? 16 : 32;
        cl_int status = enqueue_attention_tile(g, kernel, buffers, keys, heads, scale, tile_queries, 32, 4);
        if (!resource_failure(status)) return status;
        // The row kernel fits devices with a smaller workgroup resource limit.
    }
    cl_int status = bind_buffers(g->attention, buffers, 4);
    if (status != CL_SUCCESS) return status;
    int args[] = {keys, heads, width};
    for (int i = 0; i < 3; ++i) {
        status = clSetKernelArg(g->attention, i+4, sizeof(int), &args[i]);
        if (status != CL_SUCCESS) return status;
    }
    status = clSetKernelArg(g->attention, 7, sizeof(float), &scale);
    if (status != CL_SUCCESS) return status;
    status = clSetKernelArg(g->attention, 8, keys * sizeof(float), NULL);
    if (status != CL_SUCCESS) return status;
    size_t local[] = {64, 1}, global[] = {(size_t)queries * 64, (size_t)heads};
    return clEnqueueNDRangeKernel(g->queue, g->attention, 2, NULL, global, local, 0, NULL, NULL);
}

int sdzig_gpu_attention(Backend *g, const float *q, const float *k, const float *v,
                        float *out, int queries, int keys, int heads, int width, float scale) {
    if (!g->attention) return CL_INVALID_KERNEL;
    size_t stride = (size_t)heads * width * sizeof(float);
    size_t sizes[] = {queries * stride, keys * stride, keys * stride, queries * stride};
    const float *host[] = {q, k, v, NULL};
    cl_mem buffers[4] = {0};
    cl_int status;
    for (int i = 0; i < 4; ++i) {
        cl_mem_flags flags = host[i] ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_WRITE_ONLY;
        buffers[i] = clCreateBuffer(g->context, flags, sizes[i], (void *)host[i], &status);
        if (status != CL_SUCCESS) goto done;
    }
    status = enqueue_attention(g, buffers, queries, keys, heads, width, scale);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, buffers[3], CL_TRUE, 0, sizes[3], out, 0, NULL, NULL);
done:
    for (int i = 0; i < 4; ++i) if (buffers[i]) clReleaseMemObject(buffers[i]);
    return status;
}

typedef struct {
    const float *norm1_w, *norm1_b, *conv1_w, *conv1_b;
    const float *norm2_w, *norm2_b, *conv2_w, *conv2_b;
    const float *shortcut_w, *shortcut_b;
} ResidualWeights;

// Layout values are shared with the convolution kernel's output epilogue.
enum { ADD_TOKEN_RESIDUAL = 2, ADD_CHW_RESIDUAL = 3 };

static cl_int resident_conv_stride(Backend *g, cl_mem x, cl_mem out, const float *w,
                            const float *b, int in_c, int channels, int k, int h, int width, int layout, int stride, int pad) {
    int depth = in_c*k*k;
    cl_int status = CL_SUCCESS;
    cl_mem buffers[] = {x, NULL, NULL, out};
    buffers[1] = weight_buffer(g, w, (size_t)depth*channels, &status);
    if (status != CL_SUCCESS) return status;
    // The convolution kernel ignores the bias buffer when use_bias is zero.
    buffers[2] = b ? weight_buffer(g, b, channels, &status) : buffers[1];
    if (status != CL_SUCCESS) return status;
    return enqueue_convolution(g, buffers, h, width, in_c, channels, k, stride, pad, k/2, b != NULL, layout);
}

static cl_int resident_conv(Backend *g, cl_mem x, cl_mem out, const float *w,
                            const float *b, int in_c, int channels, int k, int h, int width, int layout) {
    return resident_conv_stride(g, x, out, w, b, in_c, channels, k, h, width, layout, 1, k/2);
}

// After a resource failure, drain any submitted work before retrying through
// the operation-by-operation path with a smaller live set.
static cl_int resident_status(Backend *g, cl_int status) {
    if (resource_failure(status)) {
        clear_temporaries(g);
        clear_prompts(g);
        if (clFinish(g->queue) == CL_SUCCESS) return 1;
    }
    return status;
}

// Normalized rows -> three projections -> attention -> output projection.
// The in-order queue lets attention overwrite the consumed input and the final
// projection overwrite Q. Four row-sized buffers cover the whole subgraph.
int sdzig_gpu_self_attention(Backend *g, const float *input, float *output, int tokens,
                             int heads, int width, float scale, const float *wq,
                             const float *wk, const float *wv, const float *wo, const float *bo) {
    if (!g->attention || tokens > 4096) return 1;
    int dim = heads * width;
    size_t bytes = (size_t)tokens * dim * sizeof(float);
    cl_mem mem[4] = {0};
    cl_int status;
    for (int i = 0; i < 4; ++i) {
        mem[i] = clCreateBuffer(g->context, CL_MEM_READ_WRITE | (i == 0 ? CL_MEM_COPY_HOST_PTR : 0),
                                bytes, i == 0 ? (void *)input : NULL, &status);
        if (status != CL_SUCCESS) goto done;
    }
    const float *weights[] = {wq, wk, wv};
    for (int i = 0; i < 3; ++i) {
        status = resident_conv(g, mem[0], mem[1+i], weights[i], NULL, dim, dim, 1, 1, tokens, 1);
        if (status != CL_SUCCESS) goto done;
    }
    cl_mem attention_args[] = {mem[1], mem[2], mem[3], mem[0]};
    status = enqueue_attention(g, attention_args, tokens, tokens, heads, width, scale);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, mem[0], mem[1], wo, bo, dim, dim, 1, 1, tokens, 1);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, mem[1], CL_TRUE, 0, bytes, output, 0, NULL, NULL);
done:
    for (int i = 0; i < 4; ++i) if (mem[i]) clReleaseMemObject(mem[i]);
    return resident_status(g, status);
}

static cl_int enqueue_geglu(Backend *g, cl_mem rows, cl_mem gated, int tokens, int dim,
                            const float *w1, const float *b1) {
    SDZIG_PROFILE_SHAPE("geglu", 1, tokens, dim, 8*dim, 1, 1, 0, 1);
    int inner = 4*dim;
    cl_int status = CL_SUCCESS;
    cl_mem args[] = {rows, NULL, NULL, gated};
    args[1] = weight_buffer(g, w1, (size_t)2*inner*dim, &status);
    if (status != CL_SUCCESS) return status;
    args[2] = weight_buffer(g, b1, 2*inner, &status);
    if (status != CL_SUCCESS) return status;
    int shape[] = {tokens, dim, inner};
    int tiled = g->tiled_geglu && tokens % 64 == 0 && dim % 32 == 0;
    for (;;) {
        cl_kernel kernel = tiled ? g->tiled_geglu : g->geglu;
        status = bind_buffers(kernel, args, 4);
        for (int i = 0; i < 3 && status == CL_SUCCESS; ++i)
            status = clSetKernelArg(kernel, i+4, sizeof(int), &shape[i]);
        if (status != CL_SUCCESS) return status;
        size_t global[] = {
            tiled ? (size_t)inner/4 : ((size_t)tokens+15)/16*16,
            tiled ? (size_t)tokens/8 : ((size_t)inner+15)/16*16
        };
        size_t local[] = {16, tiled ? 8 : 16};
        status = clEnqueueNDRangeKernel(g->queue, kernel, 2, NULL, global, local, 0, NULL, NULL);
        if (!tiled || !resource_failure(status)) return status;
        tiled = 0;
    }
}

// Keep the expanded activation on the device between the two projections.
int sdzig_gpu_feed_forward(Backend *g, const float *input, float *output, int tokens,
                           int dim, const float *w1, const float *b1, const float *w2,
                           const float *b2) {
    if (!g->geglu) return 1;
    int inner = 4*dim;
    size_t bytes = (size_t)tokens*dim*sizeof(float);
    cl_int status;
    // The input is dead after the gate. Reuse its allocation for the result.
    cl_mem rows = clCreateBuffer(g->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                 bytes, (void *)input, &status);
    cl_mem gated = NULL;
    if (status != CL_SUCCESS) goto done;
    gated = clCreateBuffer(g->context, CL_MEM_READ_WRITE, 4*bytes, NULL, &status);
    if (status != CL_SUCCESS) goto done;
    status = enqueue_geglu(g, rows, gated, tokens, dim, w1, b1);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, gated, rows, w2, b2, inner, dim, 1, 1, tokens, 1);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, rows, CL_TRUE, 0, bytes, output, 0, NULL, NULL);
done:
    if (rows) clReleaseMemObject(rows);
    if (gated) clReleaseMemObject(gated);
    return resident_status(g, status);
}

typedef struct {
    const float *gate_w, *gate_b, *ff_out_w, *ff_out_b, *proj_out_w, *proj_out_b;
} TransformerOutputWeights;

// Both projections accumulate into a preloaded residual. The last projection
// writes channel-major output directly, so no standalone transpose is needed.
int sdzig_gpu_transformer_output(Backend *g, const float *normalized, const float *token_skip,
                                 const float *spatial_skip, float *output, int tokens, int dim,
                                 const TransformerOutputWeights *w) {
    if (!g->geglu) return 1;
    size_t bytes = (size_t)tokens * dim * sizeof(float);
    cl_int status;
    cl_mem rows = NULL, gated = NULL, token = NULL, spatial = NULL;
    rows = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                          bytes, (void *)normalized, &status);
    if (status != CL_SUCCESS) goto done;
    gated = clCreateBuffer(g->context, CL_MEM_READ_WRITE, 4 * bytes, NULL, &status);
    if (status != CL_SUCCESS) goto done;
    token = clCreateBuffer(g->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                           bytes, (void *)token_skip, &status);
    if (status != CL_SUCCESS) goto done;
    spatial = clCreateBuffer(g->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                             bytes, (void *)spatial_skip, &status);
    if (status != CL_SUCCESS) goto done;
    status = enqueue_geglu(g, rows, gated, tokens, dim, w->gate_w, w->gate_b);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, gated, token, w->ff_out_w, w->ff_out_b,
                           4*dim, dim, 1, 1, tokens, ADD_TOKEN_RESIDUAL);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, token, spatial, w->proj_out_w, w->proj_out_b,
                           dim, dim, 1, 1, tokens, ADD_CHW_RESIDUAL);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, spatial, CL_TRUE, 0, bytes, output, 0, NULL, NULL);
done:
    if (spatial) clReleaseMemObject(spatial);
    if (token) clReleaseMemObject(token);
    if (gated) clReleaseMemObject(gated);
    if (rows) clReleaseMemObject(rows);
    return resident_status(g, status);
}

static cl_int enqueue_group_norm(Backend *g, cl_mem *buffers, int spatial, int per_group, int transpose) {
    cl_kernel stats = transpose ? g->spatial_stats : g->resnorm_stats;
    cl_kernel apply = transpose ? g->spatial_transpose : g->resnorm_apply;
    size_t local = 256, global = 32*local;
    cl_mem stats_args[] = {buffers[0], g->resnorm_groups};
    cl_int status = bind_buffers(stats, stats_args, 2);
    if (status == CL_SUCCESS) status = clSetKernelArg(stats, 2, sizeof(int), &per_group);
    if (status == CL_SUCCESS)
        status = clEnqueueNDRangeKernel(g->queue, stats, 1, NULL, &global, &local, 0, NULL, NULL);
    if (status != CL_SUCCESS) return status;
    cl_mem apply_args[] = {buffers[0], buffers[1], buffers[2], buffers[3], g->resnorm_groups};
    status = bind_buffers(apply, apply_args, 5);
    if (status == CL_SUCCESS) status = clSetKernelArg(apply, 5, sizeof(int), &spatial);
    if (status == CL_SUCCESS) status = clSetKernelArg(apply, 6, sizeof(int), &per_group);
    if (status != CL_SUCCESS) return status;
    if (transpose) {
        size_t tile[] = {16, 16}, grid[] = {(size_t)spatial, (size_t)32*(per_group/spatial)};
        return clEnqueueNDRangeKernel(g->queue, apply, 2, NULL, grid, tile, 0, NULL, NULL);
    }
    global = (size_t)32*per_group;
    return clEnqueueNDRangeKernel(g->queue, apply, 1, NULL, &global, &local, 0, NULL, NULL);
}

static cl_int resident_norm_mode(Backend *g, cl_kernel kernel, cl_mem x, cl_mem out, const float *w,
                            const float *b, int channels, int spatial, int groups, int use_split_stats) {
    int per_group = (int)((size_t)channels * spatial / groups);
    cl_int status = CL_SUCCESS;
    cl_mem buffers[] = {x, out, NULL, NULL};
    buffers[2] = weight_buffer(g, w, channels, &status);
    if (status != CL_SUCCESS) return status;
    buffers[3] = weight_buffer(g, b, channels, &status);
    if (status != CL_SUCCESS) return status;
    int transpose = kernel == g->spatial_norm && g->spatial_stats && g->spatial_transpose && spatial % 16 == 0 && channels % 32 == 0;
    if (use_split_stats && (kernel == g->unet_norm || transpose) && g->resnorm_groups && groups == 32 && spatial >= 256 && per_group % 256 == 0) {
        status = enqueue_group_norm(g, buffers, spatial, per_group, transpose);
        if (!resource_failure(status)) return status;
    }
    status = bind_buffers(kernel, buffers, 4);
    if (status != CL_SUCCESS) return status;
    status = clSetKernelArg(kernel, 4, sizeof(int), &spatial);
    if (status != CL_SUCCESS) return status;
    status = clSetKernelArg(kernel, 5, sizeof(int), &per_group);
    if (status != CL_SUCCESS) return status;
    size_t local = 256, global = (size_t)groups * local;
    return clEnqueueNDRangeKernel(g->queue, kernel, 1, NULL, &global, &local, 0, NULL, NULL);
}

static cl_int resident_norm(Backend *g, cl_kernel kernel, cl_mem x, cl_mem out, const float *w,
                            const float *b, int channels, int spatial, int groups) {
    return resident_norm_mode(g, kernel, x, out, w, b, channels, spatial, groups, 1);
}

typedef struct { const float *weight, *bias; } ClipAffine;
typedef struct { ClipAffine ln1, q, k, v, proj, ln2, fc1, fc2; } ClipLayerWeights;

static cl_int clip_residual_add(Backend *g, cl_mem state, cl_mem update, size_t n) {
    cl_mem args[] = {state, update};
    cl_int status = bind_buffers(g->add, args, 2);
    if (status != CL_SUCCESS) return status;
    return clEnqueueNDRangeKernel(g->queue, g->add, 1, NULL, &n, NULL, 0, NULL, NULL);
}

// The caller owns the initial token embeddings until return, including on
// failure. Only the final normalized embedding crosses back to the host.
int sdzig_gpu_clip_encode(Backend *g, const float *input, float *out, const ClipLayerWeights layers[12],
                          const float *final_weight, const float *final_bias) {
    if (!g->clip_projection || !g->layer_norm || !g->clip_attention || !g->clip_gelu || !g->add) return 1;
    const int tokens = 77, dim = 768;
    size_t n = (size_t)tokens*dim, bytes = n*sizeof(float), expanded = 4*n;
    size_t local = 64, global = (size_t)tokens*12*local;
    cl_int status;
    cl_mem state = clCreateBuffer(g->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes, (void *)input, &status);
    if (!state) return resident_status(g, status);
    cl_mem rows = NULL, q = NULL, k = NULL, v = NULL, hidden = NULL;
    cl_mem *work[] = {&rows, &q, &k, &v, &hidden};
    for (size_t i = 0; i < 5; ++i) {
        *work[i] = clCreateBuffer(g->context, CL_MEM_READ_WRITE, i == 4 ? 4*bytes : bytes, NULL, &status);
        if (status != CL_SUCCESS) goto done;
    }
    for (int l = 0; l < 12; ++l) {
        const ClipLayerWeights *w = &layers[l];
        status = resident_norm(g, g->layer_norm, state, rows, w->ln1.weight, w->ln1.bias, dim, tokens, tokens);
        if (status != CL_SUCCESS) goto done;
        cl_mem attention[] = {q, k, v, rows};
        const ClipAffine *qkv[] = {&w->q, &w->k, &w->v};
        for (size_t i = 0; i < 3; ++i) {
            status = enqueue_clip_projection(g, rows, attention[i], qkv[i]->weight, qkv[i]->bias, tokens, dim, dim);
            if (status != CL_SUCCESS) goto done;
        }
        status = bind_buffers(g->clip_attention, attention, 4);
        if (status != CL_SUCCESS) goto done;
        status = clEnqueueNDRangeKernel(g->queue, g->clip_attention, 1, NULL, &global, &local, 0, NULL, NULL);
        if (status != CL_SUCCESS) goto done;
        status = enqueue_clip_projection(g, rows, q, w->proj.weight, w->proj.bias, tokens, dim, dim);
        if (status != CL_SUCCESS) goto done;
        status = clip_residual_add(g, state, q, n);
        if (status != CL_SUCCESS) goto done;
        status = resident_norm(g, g->layer_norm, state, rows, w->ln2.weight, w->ln2.bias, dim, tokens, tokens);
        if (status != CL_SUCCESS) goto done;
        status = enqueue_clip_projection(g, rows, hidden, w->fc1.weight, w->fc1.bias, tokens, dim, 4*dim);
        if (status != CL_SUCCESS) goto done;
        status = clSetKernelArg(g->clip_gelu, 0, sizeof(hidden), &hidden);
        if (status != CL_SUCCESS) goto done;
        status = clEnqueueNDRangeKernel(g->queue, g->clip_gelu, 1, NULL, &expanded, NULL, 0, NULL, NULL);
        if (status != CL_SUCCESS) goto done;
        status = enqueue_clip_projection(g, hidden, q, w->fc2.weight, w->fc2.bias, tokens, 4*dim, dim);
        if (status != CL_SUCCESS) goto done;
        status = clip_residual_add(g, state, q, n);
        if (status != CL_SUCCESS) goto done;
    }
    status = resident_norm(g, g->layer_norm, state, rows, final_weight, final_bias, dim, tokens, tokens);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, rows, CL_TRUE, 0, bytes, out, 0, NULL, NULL);
done:
    for (size_t i = 0; i < 5; ++i) if (*work[i]) clReleaseMemObject(*work[i]);
    clReleaseMemObject(state);
    return resident_status(g, status);
}

typedef struct { const float *weight, *bias; int channels; } TimeAffine;
typedef struct { cl_mem embedding[3], blocks[22]; } TimeBuffers;

// Two embedding layers followed by the eight down, two mid and twelve up
// projections. Each block output belongs to the caller for both CFG branches.
int sdzig_gpu_prepare_times(Backend *g, const float *sinusoidal, const TimeAffine layers[24], TimeBuffers *out) {
    if (!g->time_projection) return 1;
    TimeBuffers t = {0};
    cl_int status;
    t.embedding[0] = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    320*sizeof(float), (void *)sinusoidal, &status);
    if (status != CL_SUCCESS) goto fail;
    for (int i = 0; i < 24; ++i) {
        int depth = i == 0 ? 320 : 1280, activate = i < 2;
        int channels = layers[i].channels;
        if ((activate && channels != 1280) || channels <= 0 || channels % 32) {
            status = CL_INVALID_VALUE;
            goto fail;
        }
        cl_mem *dst = activate ? &t.embedding[i+1] : &t.blocks[i-2];
        *dst = clCreateBuffer(g->context, CL_MEM_READ_WRITE, (size_t)channels*sizeof(float), NULL, &status);
        if (status != CL_SUCCESS) goto fail;
        cl_mem args[] = {t.embedding[activate ? i : 2], NULL, NULL, *dst};
        args[1] = weight_buffer(g, layers[i].weight, (size_t)depth*channels, &status);
        if (!args[1]) goto fail;
        args[2] = weight_buffer(g, layers[i].bias, channels, &status);
        if (!args[2]) goto fail;
        status = bind_buffers(g->time_projection, args, 4);
        if (status != CL_SUCCESS) goto fail;
        status = clSetKernelArg(g->time_projection, 4, sizeof(depth), &depth);
        if (status != CL_SUCCESS) goto fail;
        status = clSetKernelArg(g->time_projection, 5, sizeof(activate), &activate);
        if (status != CL_SUCCESS) goto fail;
        size_t global = channels, local = 32;
        status = clEnqueueNDRangeKernel(g->queue, g->time_projection, 1, NULL, &global, &local, 0, NULL, NULL);
        if (status != CL_SUCCESS) goto fail;
    }
    *out = t;
    return CL_SUCCESS;
fail:
    for (int i = 0; i < 3; ++i) if (t.embedding[i]) clReleaseMemObject(t.embedding[i]);
    for (int i = 0; i < 22; ++i) if (t.blocks[i]) clReleaseMemObject(t.blocks[i]);
    return resident_status(g, status);
}

// The in-order queue lets both convolutions share their destination and both
// normalizations share scratch. A projected shortcut can then overwrite scratch.
static cl_int unet_residual(Backend *g, const float *input, cl_mem device_input, float *output, int h, int w,
                            int in_c, int out_c, const float *time, cl_mem device_time, const ResidualWeights *r, cl_mem *retained) {
    if (!g->unet_norm || !g->time_add || !g->add) return 1;
    if (in_c % 32 || out_c % 32 || (!r->shortcut_w && in_c != out_c)) return CL_INVALID_VALUE;
    int spatial = h * w;
    size_t in_count = (size_t)in_c * spatial, out_count = (size_t)out_c * spatial;
    cl_int status;
    size_t scratch_bytes = (in_count > out_count ? in_count : out_count) * sizeof(float);
    cl_mem x = device_input, scratch = NULL, result = NULL, timestep = device_time;
    if (!x) {
        x = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                           in_count * sizeof(float), (void *)input, &status);
        if (status != CL_SUCCESS) goto done;
    }
    scratch = take_temporary(g, scratch_bytes, &status);
    if (status != CL_SUCCESS) goto done;
    result = take_temporary(g, out_count * sizeof(float), &status);
    if (status != CL_SUCCESS) goto done;
    if (!timestep) {
        timestep = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  out_c * sizeof(float), (void *)time, &status);
        if (status != CL_SUCCESS) goto done;
    }

    status = resident_norm(g, g->unet_norm, x, scratch, r->norm1_w, r->norm1_b, in_c, spatial, 32);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, scratch, result, r->conv1_w, r->conv1_b, in_c, out_c, 3, h, w, 0);
    if (status != CL_SUCCESS) goto done;
    cl_mem time_args[] = {result, timestep};
    status = bind_buffers(g->time_add, time_args, 2);
    if (status != CL_SUCCESS) goto done;
    status = clSetKernelArg(g->time_add, 2, sizeof(int), &spatial);
    if (status != CL_SUCCESS) goto done;
    status = clEnqueueNDRangeKernel(g->queue, g->time_add, 1, NULL, &out_count, NULL, 0, NULL, NULL);
    if (status != CL_SUCCESS) goto done;
    status = resident_norm(g, g->unet_norm, result, scratch, r->norm2_w, r->norm2_b, out_c, spatial, 32);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, scratch, result, r->conv2_w, r->conv2_b, out_c, out_c, 3, h, w, 0);
    if (status != CL_SUCCESS) goto done;
    if (r->shortcut_w) {
        status = resident_conv(g, x, scratch, r->shortcut_w, r->shortcut_b, in_c, out_c, 1, h, w, 0);
        if (status != CL_SUCCESS) goto done;
    }
    cl_mem add_args[] = {result, r->shortcut_w ? scratch : x};
    status = bind_buffers(g->add, add_args, 2);
    if (status != CL_SUCCESS) goto done;
    status = clEnqueueNDRangeKernel(g->queue, g->add, 1, NULL, &out_count, NULL, 0, NULL, NULL);
    if (status == CL_SUCCESS && retained) {
        *retained = result;
        result = NULL;
    } else if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, result, CL_TRUE, 0, out_count * sizeof(float), output, 0, NULL, NULL);
done:
    if (timestep && !device_time) clReleaseMemObject(timestep);
    return_temporary(g, result, out_count * sizeof(float));
    return_temporary(g, scratch, scratch_bytes);
    if (x && !device_input) clReleaseMemObject(x);
    return resident_status(g, status);
}

int sdzig_gpu_unet_residual(Backend *g, const float *input, float *output, int h, int w,
                            int in_c, int out_c, const float *time, const ResidualWeights *r) {
    return unet_residual(g, input, NULL, output, h, w, in_c, out_c, time, NULL, r, NULL);
}

// Sequential VAE ResNet blocks at one spatial resolution. The input is borrowed;
// on success the caller owns the returned buffer. The in-order queue lets
// both convolutions share a destination and the shortcut reuse norm scratch.
static cl_int vae_blocks(Backend *g, cl_mem input, cl_mem *out, int h, int w,
                         int in_c, int out_c, const ResidualWeights *blocks, int block_count, cl_kernel norm_kernel) {
    int spatial = h*w;
    size_t n = (size_t)out_c*spatial, scratch_count = (size_t)in_c*spatial;
    cl_int status;
    cl_mem states[2] = {NULL, NULL};
    cl_mem norm = clCreateBuffer(g->context, CL_MEM_READ_WRITE,
                                 (scratch_count > n ? scratch_count : n)*sizeof(float), NULL, &status);
    if (status != CL_SUCCESS) goto done;
    for (int i = 0; i < 2 && i < block_count; ++i) {
        states[i] = clCreateBuffer(g->context, CL_MEM_READ_WRITE, n*sizeof(float), NULL, &status);
        if (status != CL_SUCCESS) goto done;
    }
    cl_mem x = input;
    for (int i = 0; i < block_count; ++i) {
        cl_mem y = states[i%2];
        const ResidualWeights *r = &blocks[i];
        int channels = i == 0 ? in_c : out_c;
        status = resident_norm_mode(g, norm_kernel, x, norm, r->norm1_w, r->norm1_b, channels, spatial, 32, 0);
        if (status != CL_SUCCESS) goto done;
        status = resident_conv(g, norm, y, r->conv1_w, r->conv1_b, channels, out_c, 3, h, w, 0);
        if (status != CL_SUCCESS) goto done;
        status = resident_norm_mode(g, norm_kernel, y, norm, r->norm2_w, r->norm2_b, out_c, spatial, 32, 0);
        if (status != CL_SUCCESS) goto done;
        status = resident_conv(g, norm, y, r->conv2_w, r->conv2_b, out_c, out_c, 3, h, w, 0);
        if (status != CL_SUCCESS) goto done;
        if (r->shortcut_w) {
            status = resident_conv(g, x, norm, r->shortcut_w, r->shortcut_b, channels, out_c, 1, h, w, 0);
            if (status != CL_SUCCESS) goto done;
        }
        cl_mem add_args[] = {y, r->shortcut_w ? norm : x};
        status = bind_buffers(g->add, add_args, 2);
        if (status != CL_SUCCESS) goto done;
        status = clEnqueueNDRangeKernel(g->queue, g->add, 1, NULL, &n, NULL, 0, NULL, NULL);
        if (status != CL_SUCCESS) goto done;
        x = y;
    }
    *out = x;
    states[(block_count-1)%2] = NULL;
done:
    if (norm) clReleaseMemObject(norm);
    for (int i = 0; i < 2; ++i) if (states[i]) clReleaseMemObject(states[i]);
    return status;
}

typedef struct {
    ResidualWeights resnet[2];
    const float *norm_w, *norm_b;
    const float *qkv_w[3], *qkv_b[3], *out_w, *out_b;
} VaeMidWeights;

typedef struct {
    const float *norm_w, *norm_b, *conv_w, *conv_b, *quant_w, *quant_b;
} EncoderOutputWeights;

static int supports_vae_mid(Backend *g, int h, int w) {
    return g->vae_norm_rows && g->unet_norm && g->attention && g->add &&
           h > 0 && w > 0 && h <= 4096 / w;
}

// After the mid ResNets both 512-channel buffers are available for the
// remaining operations. Only the first eight channels hold the final moments.
static cl_int encoder_output(Backend *g, cl_mem mid, cl_mem rows, int h, int w,
                             const EncoderOutputWeights *weights) {
    // Match the host reduction order and VAE epsilon used by the mid ResNets.
    cl_int status = resident_norm_mode(g, g->unet_norm, mid, rows, weights->norm_w,
                                       weights->norm_b, 512, h*w, 32, 0);
    if (status == CL_SUCCESS)
        status = resident_conv(g, rows, mid, weights->conv_w, weights->conv_b, 512, 8, 3, h, w, 0);
    if (status == CL_SUCCESS)
        status = resident_conv(g, mid, rows, weights->quant_w, weights->quant_b, 8, 8, 1, h, w, 0);
    return status;
}

// Borrows writable x for token rows and the attention result. The output
// projection adds directly into the first ResNet's CHW result.
static cl_int vae_mid_to_host(Backend *g, cl_mem x, float *output, int h, int w, float scale,
                               const VaeMidWeights *weights, const EncoderOutputWeights *tail) {
    int tokens = h*w, dim = 512;
    size_t bytes = (size_t)tokens*dim*sizeof(float);
    cl_int status;
    cl_mem state = NULL, result = NULL, qkv[3] = {0};
    status = vae_blocks(g, x, &state, h, w, dim, dim, weights->resnet, 1, g->unet_norm);
    if (status != CL_SUCCESS) goto done;
    // The first ResNet consumed x. Reuse it for token rows and the attention result.
    cl_mem rows = x;
    status = resident_norm(g, g->vae_norm_rows, state, rows, weights->norm_w, weights->norm_b, dim, tokens, 32);
    if (status != CL_SUCCESS) goto done;
    for (int i = 0; i < 3; ++i) {
        qkv[i] = clCreateBuffer(g->context, CL_MEM_READ_WRITE, bytes, NULL, &status);
        if (status != CL_SUCCESS) goto done;
        status = resident_conv(g, rows, qkv[i], weights->qkv_w[i], weights->qkv_b[i], dim, dim, 1, 1, tokens, 1);
        if (status != CL_SUCCESS) goto done;
    }
    cl_mem attention[] = {qkv[0], qkv[1], qkv[2], rows};
    status = enqueue_attention(g, attention, tokens, tokens, 1, dim, scale);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, rows, state, weights->out_w, weights->out_b, dim, dim, 1, 1, tokens, ADD_CHW_RESIDUAL);
    if (status != CL_SUCCESS) goto done;
    status = vae_blocks(g, state, &result, h, w, dim, dim, weights->resnet+1, 1, g->unet_norm);
    if (status == CL_SUCCESS && tail)
        status = encoder_output(g, result, rows, h, w, tail);
    if (status == CL_SUCCESS) {
        size_t count = (size_t)tokens * (tail ? 8 : dim);
        status = clEnqueueReadBuffer(g->queue, tail ? rows : result, CL_TRUE, 0, count*sizeof(float), output, 0, NULL, NULL);
    }
done:
    if (result) clReleaseMemObject(result);
    for (int i = 0; i < 3; ++i) if (qkv[i]) clReleaseMemObject(qkv[i]);
    if (state) clReleaseMemObject(state);
    return status;
}

int sdzig_gpu_vae_mid(Backend *g, const float *input, float *output, int h, int w,
                      float scale, const VaeMidWeights *weights) {
    if (!supports_vae_mid(g, h, w)) return 1;
    cl_int status;
    cl_mem x = clCreateBuffer(g->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                              (size_t)h*w*512*sizeof(float), (void *)input, &status);
    if (status == CL_SUCCESS) {
        status = vae_mid_to_host(g, x, output, h, w, scale, weights, NULL);
        clReleaseMemObject(x);
    }
    return resident_status(g, status);
}

int sdzig_gpu_decoder_last(Backend *g, const float *input, float *output, int h,
                           int w, const ResidualWeights *blocks) {
    if (!g->norm || !g->add) return CL_INVALID_KERNEL;
    if (!blocks[0].shortcut_w || !blocks[0].shortcut_b) return CL_INVALID_VALUE;
    size_t plane = (size_t)h*w*sizeof(float);
    cl_int status;
    cl_mem x = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              256*plane, (void *)input, &status);
    cl_mem result = NULL;
    if (status == CL_SUCCESS) status = vae_blocks(g, x, &result, h, w, 256, 128, blocks, 3, g->norm);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, result, CL_TRUE, 0, 128*plane, output, 0, NULL, NULL);
    if (result) clReleaseMemObject(result);
    if (x) clReleaseMemObject(x);
    return resident_status(g, status);
}

// Immutable across conditioning branches. Scratch and output buffers are private
// to a dispatch. The owner releases the prefix after its last branch or on error.
typedef struct {
    Backend *backend;
    cl_mem spatial, token, query;
    int tokens, dim;
} TransformerPrefix;

typedef struct {
    const float *norm_w, *norm_b, *proj_w, *proj_b, *ln1_w, *ln1_b;
    const float *q, *k, *v, *out_w, *out_b, *ln2_w, *ln2_b, *cross_q;
} PrefixWeights;

typedef struct {
    const float *cross_w, *cross_b, *ln3_w, *ln3_b;
    TransformerOutputWeights ff;
} BranchWeights;

void sdzig_gpu_prefix_release(TransformerPrefix *p) {
    size_t bytes = (size_t)p->tokens * p->dim * sizeof(float);
    return_temporary(p->backend, p->query, bytes);
    return_temporary(p->backend, p->token, bytes);
    return_temporary(p->backend, p->spatial, bytes);
    free(p);
}

int sdzig_gpu_prefix_read(Backend *g, const TransformerPrefix *p, float *output) {
    return clEnqueueReadBuffer(g->queue, p->spatial, CL_TRUE, 0,
                               (size_t)p->tokens * p->dim * sizeof(float), output, 0, NULL, NULL);
}

static int transformer_prefix(Backend *g, const float *input, cl_mem device_input, int h, int w, int in_c,
                                 int dim, const float *time, cl_mem device_time, const ResidualWeights *r,
                                 const PrefixWeights *aw, float scale, TransformerPrefix **out) {
    int tokens = h*w;
    if (tokens > 4096 || !g->spatial_norm || !g->layer_norm || !g->attention || !g->geglu) return 1;
    TransformerPrefix *p = calloc(1, sizeof(*p));
    if (!p) return 1;
    p->backend = g;
    p->tokens = tokens;
    p->dim = dim;
    size_t bytes = (size_t)tokens*dim*sizeof(float);
    cl_mem rows = NULL, k = NULL, v = NULL;
    cl_int status = unet_residual(g, input, device_input, NULL, h, w, in_c, dim, time, device_time, r, &p->spatial);
    if (status != CL_SUCCESS) goto done;
    cl_mem *buffers[] = {&p->token, &p->query, &rows, &k, &v};
    for (size_t i = 0; i < 5; ++i) {
        *buffers[i] = take_temporary(g, bytes, &status);
        if (status != CL_SUCCESS) goto done;
    }
    status = resident_norm(g, g->spatial_norm, p->spatial, rows, aw->norm_w, aw->norm_b, dim, tokens, 32);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, rows, p->token, aw->proj_w, aw->proj_b, dim, dim, 1, 1, tokens, 1);
    if (status != CL_SUCCESS) goto done;
    status = resident_norm(g, g->layer_norm, p->token, rows, aw->ln1_w, aw->ln1_b, dim, tokens, tokens);
    if (status != CL_SUCCESS) goto done;
    cl_mem attention[] = {p->query, k, v, rows};
    const float *weights[] = {aw->q, aw->k, aw->v};
    for (size_t i = 0; i < 3; ++i) {
        status = resident_conv(g, rows, attention[i], weights[i], NULL, dim, dim, 1, 1, tokens, 1);
        if (status != CL_SUCCESS) goto done;
    }
    status = enqueue_attention(g, attention, tokens, tokens, 8, dim/8, scale);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, rows, p->token, aw->out_w, aw->out_b, dim, dim, 1, 1, tokens, ADD_TOKEN_RESIDUAL);
    if (status != CL_SUCCESS) goto done;
    status = resident_norm(g, g->layer_norm, p->token, rows, aw->ln2_w, aw->ln2_b, dim, tokens, tokens);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, rows, p->query, aw->cross_q, NULL, dim, dim, 1, 1, tokens, 1);
done:
    return_temporary(g, rows, bytes);
    return_temporary(g, k, bytes);
    return_temporary(g, v, bytes);
    if (status == CL_SUCCESS) *out = p;
    else sdzig_gpu_prefix_release(p);
    return resident_status(g, status);
}

int sdzig_gpu_transformer_prefix(Backend *g, const float *input, int h, int w, int in_c,
                                 int dim, const float *time, const ResidualWeights *r,
                                 const PrefixWeights *aw, float scale, TransformerPrefix **out) {
    return transformer_prefix(g, input, NULL, h, w, in_c, dim, time, NULL, r, aw, scale, out);
}

// A recycled host projection address can contain a different prompt. Use the
// module and its host projection revision so a recomputation replaces stale values.
static PromptKV *prompt_slot(Backend *g, const void *module, uint64_t revision, int keys, int dim) {
    PromptKV *oldest = &g->prompt_kv[0];
    for (int i = 0; i < PROMPT_KV_CAPACITY; ++i) {
        PromptKV *pair = &g->prompt_kv[i];
        if (pair->module == module && pair->revision == revision && pair->keys == keys && pair->dim == dim)
            return pair;
        if (pair->last_use < oldest->last_use) oldest = pair;
    }
    release_prompt(oldest);
    return oldest;
}

static int transformer_branch(Backend *g, const TransformerPrefix *p, const float *key,
                                 const float *value, int keys, float scale, const BranchWeights *w,
                                 float *output, cl_mem *retained, const void *module, uint64_t revision) {
    if (keys > 4096) return 1;
    int tokens = p->tokens, dim = p->dim;
    size_t bytes = (size_t)tokens*dim*sizeof(float);
    cl_mem rows = NULL, token = NULL, spatial = NULL, gated = NULL;
    cl_int status;
    PromptKV transient = {0};
    PromptKV *pair = module ? prompt_slot(g, module, revision, keys, dim) : &transient;
    if (!pair->key) {
        size_t kv_bytes = (size_t)keys*dim*sizeof(float);
        pair->key = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, kv_bytes, (void *)key, &status);
        if (status != CL_SUCCESS) goto done;
        pair->value = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, kv_bytes, (void *)value, &status);
        if (status != CL_SUCCESS) {
            release_prompt(pair);
            goto done;
        }
        pair->module = module;
        pair->revision = revision;
        pair->keys = keys;
        pair->dim = dim;
    }
    if (module) pair->last_use = ++g->prompt_clock;
    cl_mem *buffers[] = {&rows, &token, &spatial, &gated};
    for (size_t i = 0; i < 4; ++i) {
        *buffers[i] = take_temporary(g, i == 3 ? 4*bytes : bytes, &status);
        if (status != CL_SUCCESS) goto done;
    }
    status = clEnqueueCopyBuffer(g->queue, p->token, token, 0, 0, bytes, 0, NULL, NULL);
    if (status != CL_SUCCESS) goto done;
    status = clEnqueueCopyBuffer(g->queue, p->spatial, spatial, 0, 0, bytes, 0, NULL, NULL);
    if (status != CL_SUCCESS) goto done;
    cl_mem attention[] = {p->query, pair->key, pair->value, rows};
    status = enqueue_attention(g, attention, tokens, keys, 8, dim/8, scale);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, rows, token, w->cross_w, w->cross_b, dim, dim, 1, 1, tokens, ADD_TOKEN_RESIDUAL);
    if (status != CL_SUCCESS) goto done;
    status = resident_norm(g, g->layer_norm, token, rows, w->ln3_w, w->ln3_b, dim, tokens, tokens);
    if (status != CL_SUCCESS) goto done;
    status = enqueue_geglu(g, rows, gated, tokens, dim, w->ff.gate_w, w->ff.gate_b);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, gated, token, w->ff.ff_out_w, w->ff.ff_out_b, 4*dim, dim, 1, 1, tokens, ADD_TOKEN_RESIDUAL);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv(g, token, spatial, w->ff.proj_out_w, w->ff.proj_out_b, dim, dim, 1, 1, tokens, ADD_CHW_RESIDUAL);
    if (status == CL_SUCCESS && retained) {
        *retained = spatial;
        spatial = NULL;
    } else if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, spatial, CL_TRUE, 0, bytes, output, 0, NULL, NULL);
done:
    release_prompt(&transient);
    return_temporary(g, rows, bytes);
    return_temporary(g, token, bytes);
    return_temporary(g, spatial, bytes);
    return_temporary(g, gated, 4*bytes);
    return resident_status(g, status);
}

int sdzig_gpu_transformer_branch(Backend *g, const TransformerPrefix *p, const float *key,
                                 const float *value, int keys, float scale, const BranchWeights *w,
                                 float *output) {
    return transformer_branch(g, p, key, value, keys, scale, w, output, NULL, NULL, 0);
}

int sdzig_gpu_skip_branch(Backend *g, const TransformerPrefix *p, const float *key,
                          const float *value, int keys, float scale, const BranchWeights *w,
                          cl_mem *out) {
    return transformer_branch(g, p, key, value, keys, scale, w, NULL, out, NULL, 0);
}

int sdzig_gpu_prompt_branch(Backend *g, const TransformerPrefix *p, const void *module, uint64_t revision,
                            const float *key, const float *value, int keys, float scale,
                            const BranchWeights *w, float *output, cl_mem *retained) {
    return transformer_branch(g, p, key, value, keys, scale, w, output, retained, module, revision);
}

// The caller transfers one owned CHW tensor after its last queued read.
// The shared conv_in skip and borrowed concat scratch never enter this pool.
void sdzig_gpu_skip_recycle(Backend *g, cl_mem skip, size_t elements) {
    return_temporary(g, skip, elements*sizeof(float));
}

void sdzig_gpu_skip_release(cl_mem skip) {
    clReleaseMemObject(skip);
}

// The 3x3 kernel always pads the trailing edges by one. The VAE downsamples
// with zero leading padding; out-of-bounds reads supply the trailing zeroes.
static cl_int conv3_to_device(Backend *g, const float *host, cl_mem input, int h, int w, int in_c,
                              int out_c, int stride, int pad, const float *weights, const float *bias, cl_mem *out) {
    cl_int status;
    cl_mem x = input, result = NULL;
    if (!x) {
        x = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                           (size_t)in_c*h*w*sizeof(float), (void *)host, &status);
        if (status != CL_SUCCESS) goto done;
    }
    size_t count = (size_t)out_c * conv_extent(h, 3, stride, pad, 1) * conv_extent(w, 3, stride, pad, 1);
    result = take_temporary(g, count*sizeof(float), &status);
    if (status != CL_SUCCESS) goto done;
    status = resident_conv_stride(g, x, result, weights, bias, in_c, out_c, 3, h, w, 0, stride, pad);
    if (status == CL_SUCCESS) {
        *out = result;
        result = NULL;
    }
done:
    if (result) clReleaseMemObject(result);
    if (!input && x) clReleaseMemObject(x);
    return status;
}

// conv_in borrows the host latent. Downsampling borrows the preceding device skip.
int sdzig_gpu_skip_conv(Backend *g, const float *host, cl_mem input, int h, int w, int in_c,
                        int out_c, int stride, const float *weights, const float *bias, cl_mem *out) {
    return resident_status(g, conv3_to_device(g, host, input, h, w, in_c, out_c, stride, 1, weights, bias, out));
}

typedef struct {
    const float *input_w, *input_b;
    ResidualWeights blocks[4][2];
    const float *down_w[3], *down_b[3];
} EncoderDownWeights;

static cl_int encoder_down_device(Backend *g, const float *rgb, cl_mem *out, int h, int w,
                                  const EncoderDownWeights *weights) {
    if (!g->norm || !g->add) return 1;
    const int channels[] = {128, 256, 512, 512};
    int in_c = 128;
    cl_mem x = NULL;
    cl_int status = conv3_to_device(g, rgb, NULL, h, w, 3, in_c, 1, 1, weights->input_w, weights->input_b, &x);
    if (status != CL_SUCCESS) return status;
    for (int b = 0; b < 4; ++b) {
        cl_mem next = NULL;
        status = vae_blocks(g, x, &next, h, w, in_c, channels[b], weights->blocks[b], 2, g->norm);
        if (status != CL_SUCCESS) break;
        clReleaseMemObject(x);
        x = next;
        in_c = channels[b];
        if (b < 3) {
            status = conv3_to_device(g, NULL, x, h, w, in_c, in_c, 2, 0, weights->down_w[b], weights->down_b[b], &next);
            if (status != CL_SUCCESS) break;
            clReleaseMemObject(x);
            x = next;
            h /= 2;
            w /= 2;
        }
    }
    if (status == CL_SUCCESS) *out = x;
    else clReleaseMemObject(x);
    return status;
}

int sdzig_gpu_encoder_down(Backend *g, const float *rgb, float *out, int h, int w,
                           const EncoderDownWeights *weights) {
    cl_mem x = NULL;
    cl_int status = encoder_down_device(g, rgb, &x, h, w, weights);
    if (status == CL_SUCCESS) {
        size_t count = (size_t)512*(h/8)*(w/8);
        status = clEnqueueReadBuffer(g->queue, x, CL_TRUE, 0, count*sizeof(float), out, 0, NULL, NULL);
        clReleaseMemObject(x);
    }
    return resident_status(g, status);
}

int sdzig_gpu_encoder(Backend *g, const float *rgb, float *out, int h, int w, float scale,
                      const EncoderDownWeights *down, const VaeMidWeights *mid,
                      const EncoderOutputWeights *tail) {
    if (!supports_vae_mid(g, h/8, w/8)) return 1;
    cl_mem x = NULL;
    cl_int status = encoder_down_device(g, rgb, &x, h, w, down);
    if (status == CL_SUCCESS) {
        status = vae_mid_to_host(g, x, out, h/8, w/8, scale, mid, tail);
        clReleaseMemObject(x);
    }
    return resident_status(g, status);
}

static cl_int copy_concat(Backend *g, cl_mem current, cl_mem skip, cl_mem result,
                          size_t head, size_t tail) {
    cl_int status = clEnqueueCopyBuffer(g->queue, current, result, 0, 0, head, 0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = clEnqueueCopyBuffer(g->queue, skip, result, 0, head, tail, 0, NULL, NULL);
    return status;
}

// Borrow both CHW inputs and transfer ownership of the concatenation on success.
int sdzig_gpu_up_concat(Backend *g, cl_mem current, cl_mem skip, int current_c,
                        int skip_c, int spatial, cl_mem *out) {
    size_t plane = (size_t)spatial*sizeof(float), head = plane*current_c, tail = plane*skip_c;
    cl_int status;
    cl_mem concat = clCreateBuffer(g->context, CL_MEM_READ_WRITE, head+tail, NULL, &status);
    if (concat) {
        status = copy_concat(g, current, skip, concat, head, tail);
        if (status == CL_SUCCESS) *out = concat;
        else clReleaseMemObject(concat);
    }
    return resident_status(g, status);
}

// Borrow until the next scratch concatenation or scratch resize. Enqueue all ResNet consumers
// on this in-order queue before the next up block overwrites the scratch buffer.
int sdzig_gpu_up_concat_scratch(Backend *g, cl_mem current, cl_mem skip, int current_c,
                                int skip_c, int spatial, cl_mem *out) {
    size_t plane = (size_t)spatial*sizeof(float), head = plane*current_c, tail = plane*skip_c;
    size_t bytes = head + tail;
    if (bytes > g->concat_scratch.bytes) {
        cl_int status;
        cl_mem next = clCreateBuffer(g->context, CL_MEM_READ_WRITE, bytes, NULL, &status);
        if (status != CL_SUCCESS) return resident_status(g, status);
        if (g->concat_scratch.mem) clReleaseMemObject(g->concat_scratch.mem);
        g->concat_scratch = (TempBuffer){next, bytes};
    }
    cl_int status = copy_concat(g, current, skip, g->concat_scratch.mem, head, tail);
    if (status != CL_SUCCESS) return resident_status(g, status);
    *out = g->concat_scratch.mem;
    return CL_SUCCESS;
}

static int up_resize(Backend *g, cl_mem input, int c, int h, int w, int oh, int ow,
                     const float *weights, const float *bias, cl_mem *out, cl_mem scratch) {
    if (!g->resize) return 1;
    size_t count = (size_t)c*oh*ow;
    cl_int status;
    cl_mem resized = scratch ? scratch : clCreateBuffer(g->context, CL_MEM_READ_WRITE, count*sizeof(float), NULL, &status);
    if (!resized) return resident_status(g, status);
    cl_mem buffers[] = {input, resized};
    status = bind_buffers(g->resize, buffers, 2);
    int dims[] = {h, w, oh, ow};
    for (int i = 0; i < 4 && status == CL_SUCCESS; ++i)
        status = clSetKernelArg(g->resize, 2+i, sizeof(int), &dims[i]);
    if (status == CL_SUCCESS)
        status = clEnqueueNDRangeKernel(g->queue, g->resize, 1, NULL, &count, NULL, 0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = sdzig_gpu_skip_conv(g, NULL, resized, oh, ow, c, c, 1, weights, bias, out);
    if (!scratch) clReleaseMemObject(resized);
    return resident_status(g, status);
}

int sdzig_gpu_up_resize(Backend *g, cl_mem input, int c, int h, int w, int oh, int ow,
                        const float *weights, const float *bias, cl_mem *out) {
    return up_resize(g, input, c, h, w, oh, ow, weights, bias, out, NULL);
}

// The last ResNet read, resize, convolution and next concatenation are ordered
// on one queue. Reuse the idle concatenation buffer without growing it. On a
// cold pass or after resource recovery, fall back to an owned temporary.
int sdzig_gpu_up_resize_scratch(Backend *g, cl_mem input, int c, int h, int w, int oh, int ow,
                                const float *weights, const float *bias, cl_mem *out) {
    size_t bytes = (size_t)c*oh*ow*sizeof(float);
    cl_mem scratch = bytes <= g->concat_scratch.bytes ? g->concat_scratch.mem : NULL;
    if (scratch == input) scratch = NULL;
    return up_resize(g, input, c, h, w, oh, ow, weights, bias, out, scratch);
}

typedef struct {
    ResidualWeights blocks[4][3];
    const float *up_w[3], *up_b[3], *norm_w, *norm_b, *rgb_w, *rgb_b;
} DecoderUpWeights;

// After mid attention, keep all feature maps on the queue through RGB output.
int sdzig_gpu_decoder_up(Backend *g, const float *input, float *output, int h, int w,
                         const DecoderUpWeights *weights) {
    if (!g->norm || !g->add || !g->resize) return 1;
    const int channels[] = {512, 512, 256, 128};
    int in_c = 512;
    cl_int status;
    cl_mem x = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              (size_t)in_c*h*w*sizeof(float), (void *)input, &status);
    if (!x) return resident_status(g, status);
    cl_mem norm = NULL, rgb = NULL;
    for (int b = 0; b < 4; ++b) {
        cl_mem next = NULL;
        status = vae_blocks(g, x, &next, h, w, in_c, channels[b], weights->blocks[b], 3, g->norm);
        if (status != CL_SUCCESS) goto done;
        clReleaseMemObject(x);
        x = next;
        in_c = channels[b];
        if (b < 3) {
            next = NULL;
            status = sdzig_gpu_up_resize(g, x, in_c, h, w, 2*h, 2*w, weights->up_w[b], weights->up_b[b], &next);
            if (status != CL_SUCCESS) goto done;
            clReleaseMemObject(x);
            x = next;
            h *= 2;
            w *= 2;
        }
    }
    size_t plane = (size_t)h*w*sizeof(float);
    norm = clCreateBuffer(g->context, CL_MEM_READ_WRITE, in_c*plane, NULL, &status);
    if (status != CL_SUCCESS) goto done;
    rgb = clCreateBuffer(g->context, CL_MEM_WRITE_ONLY, 3*plane, NULL, &status);
    if (status == CL_SUCCESS) status = resident_norm(g, g->norm, x, norm, weights->norm_w, weights->norm_b, in_c, h*w, 32);
    if (status == CL_SUCCESS) status = resident_conv(g, norm, rgb, weights->rgb_w, weights->rgb_b, in_c, 3, 3, h, w, 0);
    if (status == CL_SUCCESS) status = clEnqueueReadBuffer(g->queue, rgb, CL_TRUE, 0, 3*plane, output, 0, NULL, NULL);
done:
    if (rgb) clReleaseMemObject(rgb);
    if (norm) clReleaseMemObject(norm);
    clReleaseMemObject(x);
    return resident_status(g, status);
}

int sdzig_gpu_up_finish(Backend *g, cl_mem input, int c, int h, int w,
                        const float *nw, const float *nb, const float *cw, const float *cb,
                        float *out) {
    if (!g->output_norm) return 1;
    size_t plane = (size_t)h*w*sizeof(float);
    cl_int status;
    cl_mem norm = clCreateBuffer(g->context, CL_MEM_READ_WRITE, plane*c, NULL, &status);
    if (!norm) return resident_status(g, status);
    cl_mem noise = clCreateBuffer(g->context, CL_MEM_READ_WRITE, plane*4, NULL, &status);
    if (status == CL_SUCCESS) status = resident_norm(g, g->output_norm, input, norm, nw, nb, c, h*w, 32);
    if (status == CL_SUCCESS) status = resident_conv(g, norm, noise, cw, cb, c, 4, 3, h, w, 0);
    if (status == CL_SUCCESS) status = clEnqueueReadBuffer(g->queue, noise, CL_TRUE, 0, plane*4, out, 0, NULL, NULL);
    if (noise) clReleaseMemObject(noise);
    clReleaseMemObject(norm);
    return resident_status(g, status);
}

// On the down path input is already the complete activation. On the up path
// paste the current channels before the saved channels, exactly as in host CHW.
static int skip_resnet(Backend *g, cl_mem input, const float *current, int current_c,
                          int h, int w, int in_c, int dim, const float *time, cl_mem device_time,
                          const ResidualWeights *r, const PrefixWeights *aw, float scale,
                          float *host_out, void **out) {
    cl_int status;
    cl_mem rows = NULL, concat = NULL;
    if (current) {
        size_t plane = (size_t)h*w*sizeof(float), head = plane*current_c;
        rows = clCreateBuffer(g->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                              head, (void *)current, &status);
        if (status != CL_SUCCESS) goto done;
        status = sdzig_gpu_up_concat(g, rows, input, current_c, in_c-current_c, h*w, &concat);
        if (status != CL_SUCCESS) goto done;
        input = concat;
    }
    if (aw) {
        TransformerPrefix *p = NULL;
        status = transformer_prefix(g, NULL, input, h, w, in_c, dim, time, device_time, r, aw, scale, &p);
        if (status == CL_SUCCESS) *out = p;
    } else {
        cl_mem result = NULL;
        status = unet_residual(g, NULL, input, host_out, h, w, in_c, dim, time, device_time, r,
                               host_out ? NULL : &result);
        if (status == CL_SUCCESS) *out = result;
    }
done:
    if (concat) clReleaseMemObject(concat);
    if (rows) clReleaseMemObject(rows);
    return resident_status(g, status);
}

int sdzig_gpu_skip_resnet(Backend *g, cl_mem input, const float *current, int current_c,
                          int h, int w, int in_c, int dim, const float *time,
                          const ResidualWeights *r, const PrefixWeights *aw, float scale,
                          float *host_out, void **out) {
    return skip_resnet(g, input, current, current_c, h, w, in_c, dim, time, NULL, r, aw, scale, host_out, out);
}

int sdzig_gpu_skip_resnet_device_time(Backend *g, cl_mem input, const float *current, int current_c,
                          int h, int w, int in_c, int dim, cl_mem time,
                          const ResidualWeights *r, const PrefixWeights *aw, float scale,
                          float *host_out, void **out) {
    return skip_resnet(g, input, current, current_c, h, w, in_c, dim, NULL, time, r, aw, scale, host_out, out);
}
