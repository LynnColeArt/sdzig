// F(4x4, 3x3) on 64x64 features. Each 6x6 patch
// (including its one-pixel halo) produces a 4x4 output tile. The two
// unused lanes of each float8 are zero in the six-point transforms.
#ifndef SDZIG_W64_AXES
#define SDZIG_W64_AXES
inline float8 w64_input(float8 v) {
    return (float8)(4*v.s0 - 5*v.s2 + v.s4, -4*(v.s1 + v.s2) + v.s3 + v.s4,
                    4*(v.s1 - v.s2) - v.s3 + v.s4, 2*(v.s3 - v.s1) - v.s2 + v.s4,
                    2*(v.s1 - v.s3) - v.s2 + v.s4, 4*v.s1 - 5*v.s3 + v.s5, 0, 0);
}

inline float8 w64_filter(float3 v) {
    return (float8)(v.x/4, -(v.x + v.y + v.z)/6, (-v.x + v.y - v.z)/6,
                    (v.x + 2*v.y + 4*v.z)/24, (v.x - 2*v.y + 4*v.z)/24, v.z, 0, 0);
}

inline float4 w64_output(float8 v) {
    float s = v.s1 + v.s2, d = v.s1 - v.s2, s2 = v.s3 + v.s4, d2 = v.s3 - v.s4;
    return (float4)(v.s0 + s + s2, d + 2*d2, s + 4*s2, d + 8*d2 + v.s5);
}

#endif

__kernel void W_KERNEL(transform_weights)(__global const float *weights, __global float *out) {
    int pair = get_global_id(0);
    float8 rows[3];
    for (int y = 0; y < 3; ++y) rows[y] = w64_filter(vload3(0, weights + pair*9 + y*3));
    for (int x = 0; x < 6; ++x) {
        float8 column = w64_filter((float3)(rows[0][x], rows[1][x], rows[2][x]));
        for (int y = 0; y < 6; ++y)
            out[(6*y + x)*W_OUT*W_IN + pair] = column[y];
    }
}

__kernel void W_KERNEL(transform_input)(__global const float *input, __global float *workspace) {
    __global float *out = workspace + W_FILTER_SIZE;
    int i = get_global_id(0), channel = i / W_TILES, tile = i % W_TILES;
    int left = (tile % 16)*4 - 1, top = (tile / 16)*4 - 1;
    float8 rows[6];
    for (int y = 0; y < 6; ++y) {
        float8 row = 0;
        for (int x = 0; x < 6; ++x)
            if ((uint)(top + y) < 64 && (uint)(left + x) < 64)
                row[x] = input[(channel*64 + top + y)*64 + left + x];
        rows[y] = w64_input(row);
    }
    for (int x = 0; x < 6; ++x) {
        float8 column = w64_input((float8)(rows[0][x], rows[1][x], rows[2][x], rows[3][x], rows[4][x], rows[5][x], 0, 0));
        for (int y = 0; y < 6; ++y)
            out[(6*y + x)*W_IN*W_TILES + i] = column[y];
    }
}

__kernel void W_KERNEL(inverse)(__global const float *workspace, __global const float *bias,
                             __global float *output) {
    __global const float *products = workspace + W_FILTER_SIZE + W_TILE_SIZE;
    int i = get_global_id(0), channel = i / W_TILES, tile = i % W_TILES;
    float4 rows[6];
    for (int y = 0; y < 6; ++y) {
        float8 row = 0;
        for (int x = 0; x < 6; ++x) row[x] = products[(6*y + x)*W_OUT*W_TILES + i];
        rows[y] = w64_output(row);
    }
    float4 s = rows[1] + rows[2], d = rows[1] - rows[2], s2 = rows[3] + rows[4], d2 = rows[3] - rows[4];
    __global float *dst = output + (channel*64 + (tile / 16)*4)*64 + (tile % 16)*4;
    vstore4(rows[0] + s + s2 + bias[channel], 0, dst);
    vstore4(d + 2*d2 + bias[channel], 0, dst + 64);
    vstore4(s + 4*s2 + bias[channel], 0, dst + 128);
    vstore4(d + 8*d2 + rows[5] + bias[channel], 0, dst + 192);
}
