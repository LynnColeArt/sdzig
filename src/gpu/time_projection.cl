// One SD 1.5 timestep vector. Load row-major weights in contiguous strips,
// then accumulate each output in the host's bias-first, input-channel order.
__kernel void time_projection(__global const float *x, __global const float *weight,
                              __global const float *bias, __global float *out,
                              int depth, int activate) {
    int lane = get_local_id(0), row = get_group_id(0)*32;
    __local float tile[32][33];
    float acc = bias[row + lane];
    for (int base = 0; base < depth; base += 32) {
        for (int r = 0; r < 32; ++r)
            tile[r][lane] = weight[(size_t)(row+r)*depth + base + lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < 32; ++k) acc += x[base+k] * tile[lane][k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    out[row + lane] = activate ? acc / (1.f + zig_expf(-acc)) : acc;
}
