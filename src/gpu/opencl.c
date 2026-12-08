#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdlib.h>
// Host weight slices belong to a single sdzig Context and stay immutable.
typedef struct Weight {
    const float *host;
    size_t count;
    cl_mem device;
    struct Weight *next;
} Weight;

typedef struct {
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernel;
    cl_kernel attention;
    Weight *weights;
} Backend;

void sdzig_gpu_close(Backend *g) {
    if (!g) return;
    while (g->weights) {
        Weight *entry = g->weights;
        g->weights = entry->next;
        clReleaseMemObject(entry->device);
        free(entry);
    }
    if (g->attention) clReleaseKernel(g->attention);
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
            g->attention = clCreateKernel(g->program, "attention", NULL);
            return g;
        }
        sdzig_gpu_close(g);
    }
    return NULL;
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

int sdzig_gpu_conv(Backend *g, const float *input, const float *weights, const float *bias,
                   float *out, int h, int w, int in_c, int channels, int k, int stride, int pad, int dense) {
    int ow = (w + 2 * pad - k) / stride + 1;
    int pixels = ow * ((h + 2 * pad - k) / stride + 1);
    int depth = in_c * k * k, use_bias = bias != NULL;
    int args[] = {h, w, ow, pixels, depth, channels, k, stride, pad, use_bias, dense};
    float zero = 0;
    size_t sizes[] = {(size_t)h*w*in_c, (size_t)depth*channels, bias ? (size_t)channels : 1, (size_t)pixels*channels};
    const float *data[] = {input, weights, bias ? bias : &zero, NULL};
    cl_mem buffers[4] = {0};
    cl_int status = CL_SUCCESS;
    for (int i = 0; i < 4; ++i) {
        cl_mem_flags flags = data[i] ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_WRITE_ONLY;
        buffers[i] = i == 1 ? weight_buffer(g, weights, sizes[1], &status) : clCreateBuffer(g->context, flags, sizes[i]*sizeof(float), (void *)data[i], &status);
        if (status != CL_SUCCESS) goto done;
        status = clSetKernelArg(g->kernel, i, sizeof(cl_mem), &buffers[i]);
        if (status != CL_SUCCESS) goto done;
    }
    for (int i = 0; i < 11; ++i) {
        status = clSetKernelArg(g->kernel, i+4, sizeof(int), &args[i]);
        if (status != CL_SUCCESS) goto done;
    }
    size_t local[] = {16, 16}, global[] = {((size_t)pixels+15)/16*16, ((size_t)channels+15)/16*16};
    status = clEnqueueNDRangeKernel(g->queue, g->kernel, 2, NULL, global, local, 0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, buffers[3], CL_TRUE, 0, sizes[3]*sizeof(float), out, 0, NULL, NULL);
done:
    for (int i = 0; i < 4; ++i) if (i != 1 && buffers[i]) clReleaseMemObject(buffers[i]);
    return status;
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
        status = clSetKernelArg(g->attention, i, sizeof(cl_mem), &buffers[i]);
        if (status != CL_SUCCESS) goto done;
    }
    int args[] = {keys, heads, width};
    for (int i = 0; i < 3; ++i) {
        status = clSetKernelArg(g->attention, i+4, sizeof(int), &args[i]);
        if (status != CL_SUCCESS) goto done;
    }
    status = clSetKernelArg(g->attention, 7, sizeof(float), &scale);
    if (status != CL_SUCCESS) goto done;
    status = clSetKernelArg(g->attention, 8, keys * sizeof(float), NULL);
    if (status != CL_SUCCESS) goto done;
    size_t local[] = {64, 1}, global[] = {(size_t)queries * 64, (size_t)heads};
    status = clEnqueueNDRangeKernel(g->queue, g->attention, 2, NULL, global, local, 0, NULL, NULL);
    if (status == CL_SUCCESS)
        status = clEnqueueReadBuffer(g->queue, buffers[3], CL_TRUE, 0, sizes[3], out, 0, NULL, NULL);
done:
    for (int i = 0; i < 4; ++i) if (buffers[i]) clReleaseMemObject(buffers[i]);
    return status;
}
