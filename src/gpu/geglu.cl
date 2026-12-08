// Both halves of the SD 1.5 GEGLU projection consume the same token tile.
// Accumulate their dot products together and store only the gated product.
__kernel void geglu(__global const float *input, __global const float *weights,
                    __global const float *bias, __global float *gated,
                    int tokens, int dim, int inner) {
    int x = get_local_id(0), y = get_local_id(1);
    int token = get_global_id(0), channel = get_global_id(1);
    __local float inputs[16][17], values[16][16], gates[16][16];
    float value = 0, gate = 0;
    for (int base = 0; base < dim; base += 16) {
        int row = get_group_id(0) * 16 + y, col = base + x;
        inputs[x][y] = row < tokens && col < dim ? input[(size_t)row * dim + col] : 0;
        size_t i = (size_t)channel * dim + col;
        values[y][x] = channel < inner && col < dim ? weights[i] : 0;
        gates[y][x] = channel < inner && col < dim ? weights[(size_t)inner * dim + i] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) {
            value = fma(values[y][j], inputs[j][x], value);
            gate = fma(gates[y][j], inputs[j][x], gate);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (token < tokens && channel < inner) {
        value += bias[channel];
        gate += bias[channel + inner];
        gated[(size_t)token * inner + channel] = value * (0.5f * gate * (1.f + erf(gate / sqrt(2.f))));
    }
}
