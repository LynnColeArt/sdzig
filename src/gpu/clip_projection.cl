// [tokens, depth] x [channels, depth]. Each lane accumulates two tokens and
// four channels in the same bias-first FP32 order as the host CLIP encoder.
__kernel void clip_projection(__global const float *input, __global const float *weights,
                              __global const float *bias, __global float *output,
                              int tokens, int depth, int channels) {
    #pragma OPENCL FP_CONTRACT OFF
    int x = get_local_id(0), y = get_local_id(1);
    int token = get_group_id(1)*16, channel = get_group_id(0)*64;
    __local float inputs[16][17], filters[64][17];
    float sums[2][4];
    for (int j = 0; j < 4; ++j)
        sums[0][j] = sums[1][j] = bias[channel + x + 16*j];
    for (int base = 0; base < depth; base += 16) {
        for (int r = y; r < 16; r += 8)
            inputs[r][x] = token + r < tokens ? input[(token+r)*depth + base+x] : 0;
        for (int c = y; c < 64; c += 8)
            filters[c][x] = weights[(channel+c)*depth + base+x];
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float w = filters[x + 16*j][k];
                sums[0][j] += w * inputs[y][k];
                sums[1][j] += w * inputs[y+8][k];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 2; ++r)
        if (token + y + 8*r < tokens)
            for (int j = 0; j < 4; ++j)
                output[(token+y+8*r)*channels + channel+x+16*j] = sums[r][j];
}
