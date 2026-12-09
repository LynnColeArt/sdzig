// A workgroup computes 64 output channels by 64 adjacent tiles in one
// transform coordinate. Each lane accumulates four tiles for eight channels.
__kernel void W_PRODUCT(__global float *workspace) {
    __global const float *input = workspace + W_FILTER_SIZE;
    __global float *output = workspace + W_FILTER_SIZE + W_TILE_SIZE;
    int x = get_local_id(0), y = get_local_id(1), lane = 16*y + x;
    int first_tile = get_group_id(0)*64, first_channel = get_group_id(1)*64;
    int plane = get_group_id(2);
    __local float4 rows[32][16];
    __local float filters[32][65];
    float4 sums[8] = {0};
    for (int base = 0; base < W_CHANNELS; base += 32) {
        for (int i = lane; i < 32*16; i += 128) {
            int k = i / 16, t = i % 16;
            rows[k][t] = vload4(0, input + ((plane*W_CHANNELS + base + k)*W_TILES) + first_tile + t*4);
        }
        for (int i = lane; i < 64*8; i += 128) {
            int c = i / 8, k = (i % 8)*4;
            float4 w = vload4(0, workspace + ((plane*W_CHANNELS + first_channel + c)*W_CHANNELS) + base + k);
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
        vstore4(sums[c], 0, output + ((plane*W_CHANNELS + first_channel + y + 8*c)*W_TILES) + first_tile + x*4);
}
