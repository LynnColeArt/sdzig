// Keep the host SiLU rounding and disable contraction in normalization.
#pragma OPENCL FP_CONTRACT OFF

/* expf adapted from Zig compiler_rt (see LICENSES/Zig-MIT.txt)
 * and musl's expf, converted to float by Ian Lance Taylor, Cygnus Support.
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this software is freely
 * granted, provided that this notice is preserved.
 */
inline float zig_expf(float x) {
    uint magnitude = as_uint(x) & 0x7fffffffU;
    if (isnan(x)) return x;
    if (x >= as_float(0x42b17218U)) return x * 0x1p127f;
    if (x <= -as_float(0x42cff1b5U)) return 0.f;
    if (magnitude <= 0x39000000U) return 1.f + x;

    int exponent = 0;
    float hi = x, lo = 0.f;
    if (magnitude > 0x3eb17218U) {
        exponent = magnitude > 0x3f851592U
            ? (int)(1.4426950216f * x + copysign(0.5f, x))
            : (x > 0.f ? 1 : -1);
        hi = x - (float)exponent * 6.9314575195e-1f;
        lo = (float)exponent * 1.4286067653e-6f;
        x = hi - lo;
    }
    float xx = x * x;
    float c = x - xx * (1.6666625440e-1f + xx * -2.7667332906e-3f);
    return ldexp(1.f + ((x * c) / (2.f - c) - lo + hi), exponent);
}

// One workgroup per normalization group. Lanes load a contiguous tile and
// square its deviations in parallel. Lane zero sums in channel-major order.
inline void ordered_norm(__global const float *x, __global float *out,
                         __global const float *weight, __global const float *bias,
                         int spatial, int per_group, int token_rows, int silu, float eps,
                         __local float *tile, __local float *value) {
    int lane = get_local_id(0);
    size_t start = get_group_id(0) * per_group;
    float mean = 0.f, inv_std = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        float sum = 0.f;
        for (int base = 0; base < per_group; base += 256) {
            int count = min(256, per_group - base);
            if (lane < count) {
                float v = x[start + base + lane];
                float delta = v - mean;
                tile[lane] = pass ? delta * delta : v;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lane == 0) {
                for (int i = 0; i < count; ++i) sum += tile[i];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0) *value = sum / (float)per_group;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (pass == 0) mean = *value;
        else inv_std = 1.f / sqrt(*value + eps);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = lane; i < per_group; i += 256) {
        size_t index = start + i, channel = token_rows ? (size_t)i : index / spatial;
        float a = (x[index] - mean) * inv_std * weight[channel] + bias[channel];
        if (silu) out[index] = a / (1.f + zig_expf(-a));
        else if (token_rows) out[index] = a;
        else {
            size_t channels = 32 * (per_group / spatial);
            out[(index % spatial) * channels + channel] = a;
        }
    }
}

__kernel void unet_norm_silu(__global const float *x, __global float *out,
                             __global const float *weight, __global const float *bias,
                             int spatial, int per_group) {
    __local float tile[256], value;
    ordered_norm(x, out, weight, bias, spatial, per_group, 0, 1, 1e-6f, tile, &value);
}

__kernel void output_norm_silu(__global const float *x, __global float *out,
                             __global const float *weight, __global const float *bias,
                             int spatial, int per_group) {
    __local float tile[256], value;
    ordered_norm(x, out, weight, bias, spatial, per_group, 0, 1, 1e-5f, tile, &value);
}

__kernel void vae_norm_rows(__global const float *x, __global float *out,
                            __global const float *weight, __global const float *bias,
                            int spatial, int per_group) {
    __local float tile[256], value;
    ordered_norm(x, out, weight, bias, spatial, per_group, 0, 0, 1e-6f, tile, &value);
}

__kernel void spatial_norm_rows(__global const float *x, __global float *out,
                             __global const float *weight, __global const float *bias,
                             int spatial, int per_group) {
    __local float tile[256], value;
    ordered_norm(x, out, weight, bias, spatial, per_group, 0, 0, 1e-5f, tile, &value);
}

__kernel void token_layer_norm(__global const float *x, __global float *out,
                             __global const float *weight, __global const float *bias,
                             int spatial, int per_group) {
    __local float tile[256], value;
    ordered_norm(x, out, weight, bias, spatial, per_group, 1, 0, 1e-5f, tile, &value);
}

// Residual blocks have 32 independent channel groups. Compute their centered
// variances before spreading the affine transform and SiLU over the entire map.
inline void group_stats(__global const float *x, __global float2 *stats, int per_group, float eps,
                        __local float *partial) {
    int group = get_group_id(0), lane = get_local_id(0);
    __global const float *values = x + (size_t)group * per_group;
    float mean = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
        float sum = 0.f;
        for (int i = lane; i < per_group; i += 256) {
            float v = values[i];
            float delta = v - mean;
            sum += pass ? delta * delta : v;
        }
        partial[lane] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int stride = 128; stride; stride /= 2) {
            if (lane < stride) partial[lane] += partial[lane + stride];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (pass == 0) mean = partial[0] / (float)per_group;
        else if (lane == 0)
            stats[group] = (float2)(mean, 1.f / sqrt(partial[0] / (float)per_group + eps));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void resnorm_stats(__global const float *x, __global float2 *stats, int per_group) {
    __local float partial[256];
    group_stats(x, stats, per_group, 1e-6f, partial);
}

__kernel void spatial_norm_stats(__global const float *x, __global float2 *stats, int per_group) {
    __local float partial[256];
    group_stats(x, stats, per_group, 1e-5f, partial);
}

// Read neighboring CHW pixels, then write neighboring channels in token order.
__kernel void spatial_norm_transpose(__global const float *x, __global float *out,
                                     __global const float *weight, __global const float *bias,
                                     __global const float2 *stats, int spatial, int per_group) {
    int px = get_local_id(0), ch = get_local_id(1);
    int base_p = get_group_id(0)*16, base_c = get_group_id(1)*16;
    int c = base_c + ch, group_width = per_group / spatial;
    float2 s = stats[c / group_width];
    __local float tile[16][17];
    tile[ch][px] = (x[(size_t)c*spatial + base_p + px] - s.x) * s.y * weight[c] + bias[c];
    barrier(CLK_LOCAL_MEM_FENCE);
    out[(size_t)(base_p + ch)*(32*group_width) + base_c + px] = tile[px][ch];
}

__kernel void resnorm_apply_silu(__global const float *x, __global float *out,
                                 __global const float *weight, __global const float *bias,
                                 __global const float2 *stats, int spatial, int per_group) {
    size_t i = get_global_id(0);
    float2 s = stats[i / per_group];
    size_t c = i / spatial;
    float a = (x[i] - s.x) * s.y * weight[c] + bias[c];
    out[i] = a / (1.f + zig_expf(-a));
}
