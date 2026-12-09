// Full FP32 self-attention for 4,096 tokens. Each workgroup owns 64 queries
// of one head and streams keys in blocks. Each lane accumulates a rectangle
// of query/key scores, then a rectangle of query/value output features.
__kernel void attention_block_d40(__global const float *q, __global const float *k,
                                  __global const float *v, __global float *out,
                                  int tokens, int heads, float scale) {
    enum { width = 40, lanes = 4, groups = 16, rows = 4, keys = 32,
           queries = groups * rows, columns = keys / lanes, features = width / lanes };
    const int x = get_local_id(0), y = get_local_id(1), thread = y * lanes + x;
    const int head_offset = get_group_id(1) * width, stride = heads * width;
    const int first_query = get_group_id(0) * queries;
    __local float query[queries][width + 1], key_t[width][keys + 1], value[keys][width];
    __local float probability[queries][keys + 1], reduction[queries][lanes];

    for (int i = thread; i < queries * width; i += lanes * groups)
        query[i / width][i % width] = q[(size_t)(first_query + i / width) * stride + head_offset + i % width];

    float maximum[rows], denominator[rows] = {0}, output[rows][features] = {0};
    for (int r = 0; r < rows; ++r) maximum[r] = -INFINITY;
    for (int start = 0; start < tokens; start += keys) {
        for (int i = thread; i < keys * width; i += lanes * groups) {
            size_t index = (size_t)(start + i / width) * stride + head_offset + i % width;
            key_t[i % width][i / width] = k[index];
            value[i / width][i % width] = v[index];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float dot[rows][columns] = {0};
        #pragma unroll
        for (int d = 0; d < width; ++d) {
            float qs[rows], ks[columns];
            for (int r = 0; r < rows; ++r) qs[r] = query[y + r * groups][d];
            for (int j = 0; j < columns; ++j) ks[j] = key_t[d][x + j * lanes];
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < columns; ++j) dot[r][j] = fma(qs[r], ks[j], dot[r][j]);
        }
        for (int r = 0; r < rows; ++r) {
            float m = maximum[r];
            for (int j = 0; j < columns; ++j) {
                m = fmax(m, dot[r][j] * scale);
            }
            reduction[y + r * groups][x] = m;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Rescale each row to the new maximum before accumulating this tile.
        for (int r = 0; r < rows; ++r) {
            int row = y + r * groups;
            float m = reduction[row][0];
            for (int j = 1; j < lanes; ++j) m = fmax(m, reduction[row][j]);
            float correction = exp(maximum[r] - m);
            maximum[r] = m;
            // Round the rescale before adding the first probability, as in
            // the original tile kernel. A fused multiply-add here changes it.
            denominator[r] = fma(denominator[r], correction, 0.f);
            for (int c = 0; c < features; ++c) output[r][c] *= correction;
            for (int j = 0; j < columns; ++j) {
                float p = exp(fma(dot[r][j], scale, -m));
                probability[row][x + j * lanes] = p;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int j = 0; j < keys; ++j) {
            float ps[rows], vs[features];
            for (int c = 0; c < features; ++c) vs[c] = value[j][x + c * lanes];
            // Keep the previous FP32 summation order across keys.
            for (int r = 0; r < rows; ++r) {
                ps[r] = probability[y + r * groups][j];
                denominator[r] += ps[r];
            }
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < features; ++c) output[r][c] = fma(ps[r], vs[c], output[r][c]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < rows; ++r) {
        int row = y + r * groups;
        size_t offset = (size_t)(first_query + row) * stride + head_offset;
        for (int c = 0; c < features; ++c) out[offset + x + c * lanes] = output[r][c] / denominator[r];
    }
}
