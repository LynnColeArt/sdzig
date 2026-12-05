// Multiply a tile of OIHW weights by a tile of virtual im2col input.
__kernel void convolution(__global const float *input, __global const float *weights,
                          __global const float *bias, __global float *output,
                          int height, int width, int out_width, int pixels,
                          int depth, int channels, int kernel_size, int stride,
                          int padding, int use_bias, int dense) {
    int px = get_global_id(0), channel = get_global_id(1);
    int x = get_local_id(0), y = get_local_id(1);
    __local float a[16][16], b[16][17];
    float sum = 0;
    for (int base = 0; base < depth; base += 16) {
        int k = base + y;
        int iy = (px / out_width) * stride + (k / kernel_size) % kernel_size - padding;
        int ix = (px % out_width) * stride + k % kernel_size - padding;
        if (dense) {
            int row = get_group_id(0) * 16 + y;
            b[x][y] = (row < pixels && base + x < depth) ? input[(size_t)row * depth + base + x] : 0;
        } else b[y][x] = (px < pixels && k < depth && iy >= 0 && iy < height && ix >= 0 && ix < width)
            ? input[((size_t)(k / (kernel_size * kernel_size)) * height + iy) * width + ix] : 0;
        a[y][x] = (channel < channels && base + x < depth)
            ? weights[(size_t)channel * depth + base + x] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < 16; ++j) sum = fma(a[y][j], b[j][x], sum);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (px < pixels && channel < channels)
        output[dense ? (size_t)px * channels + channel : (size_t)channel * pixels + px] = sum + (use_bias ? bias[channel] : 0);
}
