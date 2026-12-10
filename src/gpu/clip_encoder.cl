// Built with the ordered normalization kernels and their Zig-compatible expf.
__kernel void clip_quick_gelu(__global float *hidden) {
    size_t i = get_global_id(0);
    float x = hidden[i];
    hidden[i] = x / (1.f + zig_expf(-1.702f * x));
}

// One workgroup per (query token, head). A lane scores a visible key
// in channel order, then accumulates one output channel in key order.
__kernel void clip_causal_attention(__global const float *q, __global const float *k,
                                    __global const float *v, __global float *out) {
    int query = get_group_id(0) / 12, head = get_group_id(0) % 12;
    int lane = get_local_id(0), offset = query*768 + head*64;
    __local float scores[77], maximum, inv_sum;
    for (int key = lane; key <= query; key += 64) {
        float dot = 0.f;
        for (int c = 0; c < 64; ++c) dot += q[offset+c] * k[key*768 + head*64 + c];
        scores[key] = dot * 0.125f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        float m = scores[0];
        for (int j = 1; j <= query; ++j) m = fmax(m, scores[j]);
        maximum = m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int j = lane; j <= query; j += 64) scores[j] = zig_expf(scores[j] - maximum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0) {
        float sum = 0.f;
        for (int j = 0; j <= query; ++j) sum += scores[j];
        inv_sum = 1.f / sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float value = 0.f;
    for (int j = 0; j <= query; ++j)
        value += (scores[j] * inv_sum) * v[j*768 + head*64 + lane];
    out[offset+lane] = value;
}
