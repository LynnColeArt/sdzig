// Both paths use the same lane partition and FP32 reduction tree.
inline void normalize_attention(__local float *scores, __local float *partial,
                                float maximum, int keys, int lane) {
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
}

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
    normalize_attention(scores, partial, maximum, keys, lane);
    for (int d = lane; d < width; d += 64) {
        float value = 0;
        for (int key = 0; key < keys; ++key)
            value = fma(scores[key], v[(size_t)key * stride + head * width + d], value);
        out[offset+d] = value;
    }
}
