// Full FP32 spatial attention. A workgroup of four 32-lane rows streams
// the shared keys and values in tiles of 32, keeping the softmax state local.
__kernel void KERNEL_NAME(__global const float *q, __global const float *k,
                               __global const float *v, __global float *out,
                               int tokens, int heads, float scale) {
    const int lane = get_local_id(0), row_group = get_local_id(1);
    const int thread = 32 * row_group + lane, head = get_group_id(1);
    const int first_query = (4 * ROWS) * get_group_id(0), stride = HEAD_WIDTH * heads;
    __local float queries[4 * ROWS][HEAD_WIDTH], scores[4 * ROWS][32];
    __local union {
        float keys_t[HEAD_WIDTH][33];
        float values[32][HEAD_WIDTH];
    } tile;
    for (int i = thread; i < 4 * ROWS * HEAD_WIDTH; i += 128)
        queries[i / HEAD_WIDTH][i % HEAD_WIDTH] = q[(size_t)(first_query + i / HEAD_WIDTH) * stride + head * HEAD_WIDTH + i % HEAD_WIDTH];

    // Each lane owns one key for several query rows, then up to three output
    // features for those same rows. Accumulators persist between tiles.
    float maxima[ROWS], sums[ROWS] = {0}, low[ROWS] = {0}, high[ROWS] = {0}, tail[ROWS] = {0};
    for (int r = 0; r < ROWS; ++r) maxima[r] = -INFINITY;
    for (int start = 0; start < tokens; start += 32) {
        for (int i = thread; i < 32 * HEAD_WIDTH; i += 128) {
            size_t index = (size_t)(start + i / HEAD_WIDTH) * stride + head * HEAD_WIDTH + i % HEAD_WIDTH;
            tile.keys_t[i % HEAD_WIDTH][i / HEAD_WIDTH] = k[index];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float dots[ROWS] = {0};
        #pragma unroll
        for (int d = 0; d < HEAD_WIDTH; ++d) {
            float key = tile.keys_t[d][lane];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r)
                dots[r] = fma(queries[ROWS * row_group + r][d], key, dots[r]);
        }
        for (int r = 0; r < ROWS; ++r) scores[ROWS * row_group + r][lane] = dots[r] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);

        // All dot products have consumed K. Reuse its storage for V so even
        // the 80-feature tile fits within 32 KiB of workgroup memory.
        for (int i = thread; i < 32 * HEAD_WIDTH; i += 128) {
            size_t index = (size_t)(start + i / HEAD_WIDTH) * stride + head * HEAD_WIDTH + i % HEAD_WIDTH;
            tile.values[i / HEAD_WIDTH][i % HEAD_WIDTH] = v[index];
        }
        // Rescale the previous numerator and denominator to the new maximum
        // before adding this tile. Every exponent has a nonpositive argument.
        float correction[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            float m = maxima[r];
            for (int j = 0; j < 32; ++j) m = fmax(m, scores[ROWS * row_group + r][j]);
            correction[r] = exp(maxima[r] - m);
            maxima[r] = m;
            dots[r] = exp(dots[r] * scale - m);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < ROWS; ++r) scores[ROWS * row_group + r][lane] = dots[r];
        barrier(CLK_LOCAL_MEM_FENCE);

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            low[r] *= correction[r];
            high[r] *= correction[r];
            tail[r] *= correction[r];
            sums[r] *= correction[r];
        }
        // Load each value feature once and reuse it across this lane's queries.
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float a = tile.values[j][lane];
            float b = lane + 32 < HEAD_WIDTH ? tile.values[j][lane + 32] : 0;
            float c = lane + 64 < HEAD_WIDTH ? tile.values[j][lane + 64] : 0;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float p = scores[ROWS * row_group + r][j];
                sums[r] += p;
                low[r] = fma(p, a, low[r]);
                if (lane + 32 < HEAD_WIDTH) high[r] = fma(p, b, high[r]);
                if (lane + 64 < HEAD_WIDTH) tail[r] = fma(p, c, tail[r]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < ROWS; ++r) {
        size_t index = (size_t)(first_query + ROWS * row_group + r) * stride + head * HEAD_WIDTH + lane;
        out[index] = low[r] / sums[r];
        if (lane + 32 < HEAD_WIDTH) out[index + 32] = high[r] / sums[r];
        if (lane + 64 < HEAD_WIDTH) out[index + 64] = tail[r] / sums[r];
    }
}
