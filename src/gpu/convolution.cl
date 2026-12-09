// Multiply a tile of OIHW weights by a tile of virtual im2col input.
__kernel void convolution(__global const float *input, __global const float *weights,
                          __global const float *bias, __global float *output,
                          int height, int width, int out_width, int pixels,
                          int depth, int channels, int kernel_size, int stride,
                          int padding, int use_bias, int layout) {
    int px = get_global_id(0), channel = get_global_id(1);
    int x = get_local_id(0), y = get_local_id(1);
    __local float a[16][16], b[16][17];
    float sum = 0;
    for (int base = 0; base < depth; base += 16) {
        int k = base + y;
        int iy = (px / out_width) * stride + (k / kernel_size) % kernel_size - padding;
        int ix = (px % out_width) * stride + k % kernel_size - padding;
        if (layout != 0) {
            int row = get_group_id(0) * 16 + y;
            b[x][y] = (row < pixels && base + x < depth) ? input[(size_t)row * depth + base + x] : 0;
        } else b[y][x] = (px < pixels && k < depth && iy >= 0 && iy < height && ix >= 0 && ix < width)
            ? input[((size_t)(k / (kernel_size * kernel_size)) * height + iy) * width + ix] : 0;
        a[y][x] = (channel < channels && base + x < depth)
            ? weights[(size_t)channel * depth + base + x] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) sum = fma(a[y][j], b[j][x], sum);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (px < pixels && channel < channels) {
        // 0: CHW convolution, 1: row projection. Modes 2 and 3 add the
        // projection to an existing residual in token or CHW order.
        size_t index = (layout == 1 || layout == 2)
            ? (size_t)px * channels + channel : (size_t)channel * pixels + px;
        float projected = sum + (use_bias ? bias[channel] : 0);
        output[index] = layout >= 2 ? projected + output[index] : projected;
    }
}

// Resize to the saved skip's shape, including odd and rectangular extents.
__kernel void upsample_nearest(__global const float *input, __global float *out,
                               int h, int w, int oh, int ow) {
    size_t i = get_global_id(0);
    size_t row = i / ow;
    out[i] = input[((row / oh) * h + (row % oh) * h / oh) * w + (i % ow) * w / ow];
}

// An 8x8 workgroup produces an 8x8 spatial tile in 32 or 64 output channels.
// Four input channels and their one-pixel border fit in a 4x10x10 patch.
// Each lane keeps eight rows of its output channels in registers.
inline void conv3_tile_channels(__global const float *input, __global const float *weights,
                                __global const float *bias, __global float *output,
                                int height, int width, int in_channels, int begin, int end, int out_per_tile,
                                __local float *patch, __local float *filters) {
    int x = get_local_id(0), y = get_local_id(1), lane = 8*y + x;
    int tile_x = (get_group_id(0) % (width/8)) * 8;
    int tile_y = (get_group_id(0) / (width/8)) * 8;
    int first_out = get_group_id(1) * out_per_tile;
    float sum[8][8] = {0};

    for (int first_in = begin; first_in < end; first_in += 4) {
        for (int i = lane; i < 4*10*10; i += 64) {
            int ix = tile_x + i%10 - 1, iy = tile_y + (i/10)%10 - 1;
            patch[i] = (uint)ix < (uint)width && (uint)iy < (uint)height
                ? input[(((size_t)first_in + i/100)*height + iy)*width + ix] : 0.f;
        }
        for (int i = lane; i < out_per_tile*36; i += 64) {
            size_t filter = first_out + i/36;
            filters[i] = weights[(filter*in_channels + first_in)*9 + i%36];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // OIHW order matches the generic kernel's sequence of FP32 FMAs.
        #pragma unroll
        for (int k = 0; k < 36; ++k) {
            int start = (k/9)*100 + ((k/3)%3)*10 + k%3 + x;
            #pragma unroll
            for (int c = 0; c < out_per_tile/8; ++c) {
                float weight = filters[(y + 8*c)*36 + k];
                #pragma unroll
                for (int row = 0; row < 8; ++row)
                    sum[c][row] = fma(weight, patch[start + 10*row], sum[c][row]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int c = 0; c < out_per_tile/8; ++c) {
        size_t channel = first_out + y + 8*c;
        for (int row = 0; row < 8; ++row)
            output[(channel*height + tile_y + row)*width + tile_x + x] = sum[c][row] + (bias ? bias[channel] : 0.f);
    }
}

__kernel void convolution_3x3_tile(__global const float *input, __global const float *weights,
                                   __global const float *bias, __global float *output,
                                   int height, int width, int in_channels) {
    __local float patch[4*10*10], filters[32*36];
    conv3_tile_channels(input, weights, bias, output, height, width, in_channels, 0, in_channels, 32, patch, filters);
}

// An entire 8x8 feature map occupies one spatial tile. Use the third grid
// dimension to distribute its deep channel reduction across more workgroups.
__kernel void convolution_8x8_partial(__global const float *input, __global const float *weights,
                                      __global float *partials, int in_channels) {
    int split = get_group_id(2), chunk = in_channels / get_num_groups(2);
    size_t plane = get_num_groups(1) * 32 * 64;
    __local float patch[4*10*10], filters[32*36];
    conv3_tile_channels(input, weights, 0, partials + split*plane, 8, 8, in_channels,
                        split*chunk, (split+1)*chunk, 32, patch, filters);
}

inline void conv3_reduce_splits(__global const float *partials, __global const float *bias,
                                __global float *output, int splits, int pixels) {
    size_t i = get_global_id(0), plane = get_global_size(0);
    float sum = 0;
    for (int split = 0; split < splits; ++split) sum += partials[split*plane + i];
    output[i] = sum + bias[i/pixels];
}

__kernel void convolution_8x8_reduce(__global const float *partials, __global const float *bias,
                                     __global float *output, int splits) {
    conv3_reduce_splits(partials, bias, output, splits, 64);
}

__kernel void convolution_16x16_partial(__global const float *input, __global const float *weights,
                                        __global float *partials, int in_channels) {
    int split = get_group_id(2), chunk = in_channels / get_num_groups(2);
    size_t plane = get_num_groups(1) * 64 * 256;
    __local float patch[4*10*10], filters[64*36];
    conv3_tile_channels(input, weights, 0, partials + split*plane, 16, 16, in_channels,
                        split*chunk, (split+1)*chunk, 64, patch, filters);
}

__kernel void convolution_16x16_reduce(__global const float *partials, __global const float *bias,
                                       __global float *output, int splits) {
    conv3_reduce_splits(partials, bias, output, splits, 256);
}

// An 8x8 workgroup multiplies 32 token rows by 32 output-channel rows.
// Stage 32 input features at a time. The extra float4 separates successive
// rows in local memory to reduce bank conflicts when lanes read across rows.
__kernel void projection_32x32(__global const float *input, __global const float *weights,
                               __global const float *bias, __global float *output,
                               int tokens, int depth, int channels, int use_bias, int layout) {
    int x = get_local_id(0), y = get_local_id(1), lane = y*8 + x;
    int first_token = get_group_id(1)*32, first_channel = get_group_id(0)*32;
    __local float4 inputs[32][9], filters[32][9];
    float sum[4][4] = {0};
    for (int base = 0; base < depth; base += 32) {
        for (int i = lane; i < 32*8; i += 64) {
            int row = i/8, k = i%8;
            inputs[row][k] = vload4(0, input + (size_t)(first_token + row)*depth + base + k*4);
            filters[row][k] = vload4(0, weights + (size_t)(first_channel + row)*depth + base + k*4);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float4 v = inputs[y + r*8][k];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float4 w = filters[x + c*8][k];
                    float a = sum[r][c];
                    a = fma(w.s0, v.s0, a);
                    a = fma(w.s1, v.s1, a);
                    a = fma(w.s2, v.s2, a);
                    sum[r][c] = fma(w.s3, v.s3, a);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 4; ++r) {
        int token = first_token + y + r*8;
        for (int c = 0; c < 4; ++c) {
            int channel = first_channel + x + c*8;
            size_t index = layout == 3 ? (size_t)channel*tokens + token : (size_t)token*channels + channel;
            float projected = sum[r][c] + (use_bias ? bias[channel] : 0.f);
            output[index] = layout >= 2 ? projected + output[index] : projected;
        }
    }
}

// Multiply 64 positions by 64 output channels. Each lane accumulates four
// adjacent positions in eight channels, preserving the input-channel FMA order.
__kernel void conv1x1_64x64(__global const float *input, __global const float *weights,
                              __global const float *bias, __global float *output,
                              int pixels, int depth, int channels, int use_bias) {
    int x = get_local_id(0), y = get_local_id(1), lane = 16*y + x;
    int pixel_base = get_group_id(0)*64, channel_base = get_group_id(1)*64;
    __local float4 samples[32][16];
    __local float filters[32][65];
    float4 sums[8] = {0};
    for (int base = 0; base < depth; base += 32) {
        for (int i = lane; i < 512; i += 128) {
            int c = i / 8, k = (i % 8)*4;
            float4 w = vload4(0, weights + (size_t)(channel_base + c)*depth + base + k);
            for (int j = 0; j < 4; ++j) filters[k+j][c] = w[j];
            int f = i / 16, p = i % 16;
            samples[f][p] = vload4(0, input + (size_t)(base + f)*pixels + pixel_base + 4*p);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float4 v = samples[k][x];
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                sums[c] = fma((float4)filters[k][y + 8*c], v, sums[c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int pixel = pixel_base + 4*x;
    for (int c = 0; c < 8; ++c) {
        int channel = channel_base + y + 8*c;
        float4 projected = sums[c] + (use_bias ? bias[channel] : 0.f);
        vstore4(projected, 0, output + (size_t)channel*pixels + pixel);
    }
}

// Token-major inputs allow contiguous depth loads for both operands.
__kernel void projection_64x64(__global const float *input, __global const float *weights,
                         __global const float *bias, __global float *output,
                         int tokens, int dim, int channels, int use_bias, int layout) {
    int x = get_local_id(0), y = get_local_id(1), lane = y * 16 + x;
    int first_token = get_group_id(1) * 64, first_channel = get_group_id(0) * 64;
    __local float4 rows[64][9], values[64][9];
    float sum[8][4] = {0};
    for (int base = 0; base < dim; base += 32) {
        for (int i = lane; i < 64 * 8; i += 128) {
            int row = i / 8, k = i % 8;
            rows[row][k] = vload4(0, input + (size_t)(first_token+row)*dim + base + 4*k);
            size_t pos = (size_t)(first_channel+row)*dim + base + 4*k;
            values[row][k] = vload4(0, weights + pos);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float4 a = rows[y + 8*r][k];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float4 w = values[x + 16*c][k];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        sum[r][c] = fma(w[j], a[j], sum[r][c]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 8; ++r) {
        int token = first_token + y + r*8;
        for (int c = 0; c < 4; ++c) {
            int channel = first_channel + x + c*16;
            float projected = sum[r][c] + (use_bias ? bias[channel] : 0.f);
            size_t i = layout == 3 ? (size_t)channel*tokens + token : (size_t)token*channels + channel;
            output[i] = layout >= 2 ? projected + output[i] : projected;
        }
    }
}
