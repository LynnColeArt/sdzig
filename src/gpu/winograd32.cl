// F(2x2, 3x3) for the 32x32, 640-channel UNet layers. Each of the
// 16 transform coordinates has its own matrix. The workspace contains the
// transformed filters, transformed input, then their matrix products.
#define W32_CHANNELS 640
#define W32_TILES 256
#define W32_FILTER_SIZE (16 * W32_CHANNELS * W32_CHANNELS)
#define W32_TILE_SIZE (16 * W32_CHANNELS * W32_TILES)

inline float4 winograd_input_axis(float4 v) {
    return (float4)(v.x - v.z, v.y + v.z, v.z - v.y, v.y - v.w);
}

inline float4 winograd_weight_axis(float3 v) {
    return (float4)(v.x, (v.x + v.y + v.z) * 0.5f, (v.x - v.y + v.z) * 0.5f, v.z);
}

__kernel void conv32_transform_weights(__global const float *weights, __global float *out) {
    int pair = get_global_id(0);
    float4 rows[3];
    for (int y = 0; y < 3; ++y)
        rows[y] = winograd_weight_axis(vload3(0, weights + pair*9 + y*3));
    for (int x = 0; x < 4; ++x) {
        float4 column = winograd_weight_axis((float3)(rows[0][x], rows[1][x], rows[2][x]));
        for (int y = 0; y < 4; ++y)
            out[(4*y + x)*W32_CHANNELS*W32_CHANNELS + pair] = column[y];
    }
}

__kernel void conv32_transform_input(__global const float *input, __global float *workspace) {
    __global float *out = workspace + W32_FILTER_SIZE;
    int i = get_global_id(0), channel = i / W32_TILES, tile = i % W32_TILES;
    int left = (tile % 16)*2 - 1, top = (tile / 16)*2 - 1;
    float4 rows[4];
    for (int y = 0; y < 4; ++y) {
        float4 row = 0;
        for (int x = 0; x < 4; ++x)
            if ((uint)(top + y) < 32 && (uint)(left + x) < 32)
                row[x] = input[(channel*32 + top + y)*32 + left + x];
        rows[y] = winograd_input_axis(row);
    }
    for (int x = 0; x < 4; ++x) {
        float4 column = winograd_input_axis((float4)(rows[0][x], rows[1][x], rows[2][x], rows[3][x]));
        for (int y = 0; y < 4; ++y)
            out[(4*y + x)*W32_CHANNELS*W32_TILES + i] = column[y];
    }
}

// A workgroup computes 64 output channels by 64 adjacent tiles in one
// transform coordinate. Each lane accumulates four tiles for eight channels.
__kernel void conv32_multiply(__global float *workspace) {
    __global const float *input = workspace + W32_FILTER_SIZE;
    __global float *output = workspace + W32_FILTER_SIZE + W32_TILE_SIZE;
    int x = get_local_id(0), y = get_local_id(1), lane = 16*y + x;
    int first_tile = get_group_id(0)*64, first_channel = get_group_id(1)*64;
    int plane = get_group_id(2);
    __local float4 rows[32][16];
    __local float filters[32][65];
    float4 sums[8] = {0};
    for (int base = 0; base < W32_CHANNELS; base += 32) {
        for (int i = lane; i < 32*16; i += 128) {
            int k = i / 16, t = i % 16;
            rows[k][t] = vload4(0, input + ((plane*W32_CHANNELS + base + k)*W32_TILES) + first_tile + t*4);
        }
        for (int i = lane; i < 64*8; i += 128) {
            int c = i / 8, k = (i % 8)*4;
            float4 w = vload4(0, workspace + ((plane*W32_CHANNELS + first_channel + c)*W32_CHANNELS) + base + k);
            for (int j = 0; j < 4; ++j) filters[k+j][c] = w[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float4 tiles = rows[k][x];
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                sums[c] = fma((float4)filters[k][y + 8*c], tiles, sums[c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int c = 0; c < 8; ++c)
        vstore4(sums[c], 0, output + ((plane*W32_CHANNELS + first_channel + y + 8*c)*W32_TILES) + first_tile + x*4);
}

__kernel void conv32_inverse(__global const float *workspace, __global const float *bias,
                             __global float *output) {
    __global const float *products = workspace + W32_FILTER_SIZE + W32_TILE_SIZE;
    int i = get_global_id(0), channel = i / W32_TILES, tile = i % W32_TILES;
    float2 rows[4];
    for (int y = 0; y < 4; ++y) {
        float4 row;
        for (int x = 0; x < 4; ++x) row[x] = products[(4*y + x)*W32_CHANNELS*W32_TILES + i];
        rows[y] = (float2)(row.x + row.y + row.z, row.y - row.z - row.w);
    }
    int pos = (channel*32 + (tile / 16)*2)*32 + (tile % 16)*2;
    vstore2(rows[0] + rows[1] + rows[2] + bias[channel], 0, output + pos);
    vstore2(rows[1] - rows[2] - rows[3] + bias[channel], 0, output + pos + 32);
}

#undef W32_CHANNELS
#undef W32_TILES
#undef W32_FILTER_SIZE
#undef W32_TILE_SIZE
