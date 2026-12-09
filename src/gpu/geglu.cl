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

// A 16x8 workgroup computes 64 tokens by 64 gated output channels. Each
// lane reuses its input rows and both weight tiles across 8x4 outputs.
// The extra float4 in each local row offsets successive rows across banks.
__kernel void geglu_64x64(__global const float *input, __global const float *weights,
                         __global const float *bias, __global float *gated,
                         int tokens, int dim, int inner) {
    int x = get_local_id(0), y = get_local_id(1), lane = y * 16 + x;
    int first_token = get_group_id(1) * 64, first_channel = get_group_id(0) * 64;
    __local float4 rows[64][9], values[64][9], gates[64][9];
    float value[8][4] = {0}, gate[8][4] = {0};
    for (int base = 0; base < dim; base += 32) {
        for (int i = lane; i < 64 * 8; i += 128) {
            int row = i / 8, k = i % 8;
            rows[row][k] = vload4(0, input + (size_t)(first_token+row)*dim + base + 4*k);
            size_t pos = (size_t)(first_channel+row)*dim + base + 4*k;
            values[row][k] = vload4(0, weights + pos);
            gates[row][k] = vload4(0, weights + (size_t)inner*dim + pos);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float4 a = rows[y + 8*r][k];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float4 b = values[x + 16*c][k], g = gates[x + 16*c][k];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        value[r][c] = fma(b[j], a[j], value[r][c]);
                        gate[r][c] = fma(g[j], a[j], gate[r][c]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 8; ++r) {
        int token = first_token + y + r*8;
        for (int c = 0; c < 4; ++c) {
            int channel = first_channel + x + c*16;
            float v = value[r][c] + bias[channel], g = gate[r][c] + bias[channel + inner];
            gated[(size_t)token * inner + channel] = v * (0.5f * g * (1.f + erf(g / sqrt(2.f))));
        }
    }
}
