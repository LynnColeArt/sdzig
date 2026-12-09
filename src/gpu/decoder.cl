// One workgroup per group of channels; all three passes read contiguous CHW data.
__kernel void decoder_norm(__global const float *x, __global float *out,
                           __global const float *weight, __global const float *bias,
                           int spatial, int per_group) {
    int lane = get_local_id(0);
    size_t start = get_group_id(0) * per_group;
    __local float part[256];
    float sum = 0;
    for (int i = lane; i < per_group; i += 256) sum += x[start+i];
    part[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n = 128; n; n /= 2) {
        if (lane < n) part[lane] += part[lane+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mean = part[0] / per_group;
    barrier(CLK_LOCAL_MEM_FENCE);
    sum = 0;
    for (int i = lane; i < per_group; i += 256) {
        float diff = x[start+i] - mean;
        sum += diff * diff;
    }
    part[lane] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n = 128; n; n /= 2) {
        if (lane < n) part[lane] += part[lane+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(part[0] / per_group + 1e-6f);
    for (int i = lane; i < per_group; i += 256) {
        size_t index = start+i, channel = index/spatial;
        float a = (x[index]-mean)*inv*weight[channel] + bias[channel];
        out[index] = a / (1.f + exp(-a));
    }
}
__kernel void decoder_add(__global float *x, __global const float *skip) {
    size_t i = get_global_id(0);
    x[i] += skip[i];
}

__kernel void unet_time_add(__global float *x, __global const float *time, int spatial) {
    size_t i = get_global_id(0);
    x[i] += time[i / spatial];
}
