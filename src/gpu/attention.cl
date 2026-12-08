// One workgroup per (query, head). Q, K, V and output stay in token-major
// order. Only this query's normalized scores live in workgroup memory.
__kernel void attention(__global const float *q, __global const float *k,
                        __global const float *v, __global float *out,
                        int keys, int heads, int width, float scale,
                        __local float *scores) {
    int query = get_group_id(0), head = get_group_id(1), lane = get_local_id(0);
    int stride = heads * width;
    size_t offset = (size_t)query * stride + head * width;
    __local float partial[64];
    float maximum = -INFINITY;
    for (int key = lane; key < keys; key += 64) {
        size_t base = (size_t)key * stride + head * width;
        float dot = 0;
        for (int d = 0; d < width; ++d)
            dot = fma(q[offset+d], k[base+d], dot);
        scores[key] = dot * scale;
        maximum = fmax(maximum, scores[key]);
    }
    partial[lane] = maximum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n = 32; n; n /= 2) {
        if (lane < n) partial[lane] = fmax(partial[lane], partial[lane+n]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    maximum = partial[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0;
    for (int key = lane; key < keys; key += 64) {
        scores[key] = exp(scores[key] - maximum);
        sum += scores[key];
    }
    partial[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n = 32; n; n /= 2) {
        if (lane < n) partial[lane] += partial[lane+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int key = lane; key < keys; key += 64) scores[key] /= partial[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int d = lane; d < width; d += 64) {
        float value = 0;
        for (int key = 0; key < keys; ++key)
            value = fma(scores[key], v[(size_t)key * stride + head * width + d], value);
        out[offset+d] = value;
    }
}

// SD 1.5 uses 40 features per head at the highest spatial resolution. Each
// workgroup keeps 16 queries on chip and streams their common K/V in 32-key
// tiles. The caller selects whole tiles. No score matrix is allocated.
__kernel void attention_tile40(__global const float *q, __global const float *k,
                               __global const float *v, __global float *out,
                               int tokens, int heads, float scale) {
    const int lane = get_local_id(0), row_group = get_local_id(1);
    const int thread = 32 * row_group + lane, head = get_group_id(1);
    const int first_query = 16 * get_group_id(0), stride = 40 * heads;
    __local float queries[16][40], keys_t[40][33], values[32][40], scores[16][32];
    for (int i = thread; i < 16 * 40; i += 128)
        queries[i / 40][i % 40] = q[(size_t)(first_query + i / 40) * stride + head * 40 + i % 40];

    // Each lane owns one key for four query rows, then one or two output
    // features for those same rows. Accumulators persist between tiles.
    float maxima[4], sums[4] = {0}, low[4] = {0}, high[4] = {0};
    for (int r = 0; r < 4; ++r) maxima[r] = -INFINITY;
    for (int start = 0; start < tokens; start += 32) {
        for (int i = thread; i < 32 * 40; i += 128) {
            size_t index = (size_t)(start + i / 40) * stride + head * 40 + i % 40;
            keys_t[i % 40][i / 40] = k[index];
            values[i / 40][i % 40] = v[index];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float dots[4] = {0};
        #pragma unroll
        for (int d = 0; d < 40; ++d) {
            float key = keys_t[d][lane];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                dots[r] = fma(queries[4 * row_group + r][d], key, dots[r]);
        }
        for (int r = 0; r < 4; ++r) scores[4 * row_group + r][lane] = dots[r] * scale;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Rescale the previous numerator and denominator to the new maximum
        // before adding this tile. Every exponent has a nonpositive argument.
        float correction[4];
        for (int r = 0; r < 4; ++r) {
            float m = maxima[r];
            for (int j = 0; j < 32; ++j) m = fmax(m, scores[4 * row_group + r][j]);
            correction[r] = exp(maxima[r] - m);
            maxima[r] = m;
            dots[r] = exp(dots[r] * scale - m);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int r = 0; r < 4; ++r) scores[4 * row_group + r][lane] = dots[r];
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int r = 0; r < 4; ++r) {
            float a = low[r] * correction[r], b = high[r] * correction[r];
            float sum = sums[r] * correction[r];
            for (int j = 0; j < 32; ++j) {
                float p = scores[4 * row_group + r][j];
                sum += p;
                a = fma(p, values[j][lane], a);
                if (lane < 8) b = fma(p, values[j][32 + lane], b);
            }
            low[r] = a;
            high[r] = b;
            sums[r] = sum;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 4; ++r) {
        size_t index = (size_t)(first_query + 4 * row_group + r) * stride + head * 40 + lane;
        out[index] = low[r] / sums[r];
        if (lane < 8) out[index + 32] = high[r] / sums[r];
    }
}
