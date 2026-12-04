//! Conv2d kernels for the UNet/VAE. Runtime-sized buffers, NCHW layout.
//!
//! Design note: v1 uses direct convolution with explicit loops. Shapes vary
//! with resolution so they stay runtime-sized; the inner loops are
//! allocation-free and the compiler auto-vectorizes the accumulation.

const std = @import("std");

pub const ConvParams = struct {
    in_c: usize,
    out_c: usize,
    k: usize, // kernel size (square)
    stride: usize = 1,
    padding: usize = 0,
};

/// Direct 2D convolution, NCHW, batch 1. Runtime-parameterized so channel
/// counts and kernel sizes can vary per call site (UNet blocks differ).
/// in:  [in_c, in_h, in_w]
/// weight: [out_c, in_c, k, k]
/// bias: [out_c] or null
/// out: [out_c, out_h, out_w]
pub fn conv2d(
    p: ConvParams,
    in: []const f32,
    in_h: usize,
    in_w: usize,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
) void {
    const out_h = (in_h + 2 * p.padding - p.k) / p.stride + 1;
    const out_w = (in_w + 2 * p.padding - p.k) / p.stride + 1;
    const kh = p.k;
    const kw = p.k;

    for (0..p.out_c) |oc| {
        const w_base = oc * p.in_c * kh * kw;
        const b = if (bias) |bi| bi[oc] else 0;
        const out_base = oc * out_h * out_w;
        for (0..out_h) |oy| {
            for (0..out_w) |ox| {
                var acc: f32 = b;
                for (0..p.in_c) |ic| {
                    const in_base = ic * in_h * in_w;
                    for (0..kh) |ky| {
                        const iy_i = @as(isize, @intCast(oy * p.stride)) + @as(isize, @intCast(ky)) - @as(isize, @intCast(p.padding));
                        if (iy_i < 0 or iy_i >= @as(isize, @intCast(in_h))) continue;
                        const iy: usize = @intCast(iy_i);
                        for (0..kw) |kx| {
                            const ix_i = @as(isize, @intCast(ox * p.stride)) + @as(isize, @intCast(kx)) - @as(isize, @intCast(p.padding));
                            if (ix_i < 0 or ix_i >= @as(isize, @intCast(in_w))) continue;
                            const ix: usize = @intCast(ix_i);
                            acc += in[in_base + iy * in_w + ix] * weight[w_base + (ic * kh + ky) * kw + kx];
                        }
                    }
                }
                out[out_base + oy * out_w + ox] = acc;
            }
        }
    }
}

/// Output size helper so callers can preallocate.
pub fn outSize(in: usize, p: ConvParams) usize {
    return (in + 2 * p.padding - p.k) / p.stride + 1;
}

// ---------- tests ----------

test "conv2d 1x1 equals pointwise scale" {
    const p = ConvParams{ .in_c = 1, .out_c = 2, .k = 1 };
    const in = [_]f32{ 1, 2, 3, 4 }; // 2x2
    const w = [_]f32{ 2, -1 }; // oc0: 2x, oc1: -1x
    var out = [_]f32{0} ** 8;
    conv2d(p, &in, 2, 2, &w, null, &out);
    // oc0 plane: 2,4,6,8 ; oc1 plane: -1,-2,-3,-4
    try std.testing.expectEqual(@as(f32, 2), out[0]);
    try std.testing.expectEqual(@as(f32, 4), out[1]);
    try std.testing.expectEqual(@as(f32, 6), out[2]);
    try std.testing.expectEqual(@as(f32, 8), out[3]);
    try std.testing.expectEqual(@as(f32, -1), out[4]);
    try std.testing.expectEqual(@as(f32, -4), out[7]);
}

test "conv2d 3x3 identity with padding" {
    const p = ConvParams{ .in_c = 1, .out_c = 1, .k = 3, .padding = 1 };
    const in = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }; // 3x3
    const eye = [_]f32{ 0, 0, 0, 0, 1, 0, 0, 0, 0 };
    var out = [_]f32{0} ** 9;
    conv2d(p, &in, 3, 3, &eye, null, &out);
    for (0..9) |i| try std.testing.expectEqual(in[i], out[i]);
}

test "conv2d stride 2 downscales" {
    const p = ConvParams{ .in_c = 1, .out_c = 1, .k = 2, .stride = 2 };
    const in = [_]f32{ 1, 2, 3, 4 }; // 2x2
    const w = [_]f32{ 1, 0, 0, 0 }; // [1,1,2,2] only top-left tap counts
    var out = [_]f32{0} ** 1;
    conv2d(p, &in, 2, 2, &w, null, &out);
    try std.testing.expectEqual(@as(f32, 1), out[0]);
    try std.testing.expectEqual(@as(usize, 1), outSize(2, p));
}

test "conv2d 3x3 sum kernel on 2x2 with pad 1" {
    const p = ConvParams{ .in_c = 1, .out_c = 1, .k = 3, .padding = 1 };
    const in = [_]f32{ 1, 2, 3, 4 }; // 2x2
    const ones = [_]f32{1} ** 9;
    var out = [_]f32{0} ** 4;
    conv2d(p, &in, 2, 2, &ones, null, &out);
    // each output sums all 4 inputs (padding adds zeros)
    for (0..4) |i| try std.testing.expectEqual(@as(f32, 10), out[i]);
}

test "outSize formula" {
    const o1 = outSize(5, ConvParams{ .in_c = 1, .out_c = 1, .k = 3, .padding = 1 });
    const o2 = outSize(32, ConvParams{ .in_c = 1, .out_c = 1, .k = 3, .padding = 1, .stride = 2 });
    try std.testing.expectEqual(@as(usize, 5), o1);
    try std.testing.expectEqual(@as(usize, 16), o2);
}
test "conv2d 3x3 stride 2 pad 1 (downsample config)" {
    // The exact config used by UNet/VAE downsample convs.
    // 4x4 input, identity-ish kernel picking top-left tap; pad 1.
    const p = ConvParams{ .in_c = 1, .out_c = 1, .k = 3, .stride = 2, .padding = 1 };
    const in = [_]f32{
        1,  2,  3,  4,
        5,  6,  7,  8,
        9,  10, 11, 12,
        13, 14, 15, 16,
    };
    // kernel [1,1,1; 1,1,1; 1,1,1] sums the 3x3 window (with zero padding)
    const ones = [_]f32{1} ** 9;
    var out = [_]f32{0} ** 4; // outSize(4, stride2, pad1, k3) = (4+2-3)/2+1 = 2
    conv2d(p, &in, 4, 4, &ones, null, &out);
    try std.testing.expectEqual(@as(usize, 2), outSize(4, p));
    // out[0] = window at (-1,-1)..(1,1): valid cells (0,0),(0,1),(1,0),(1,1) = 1+2+5+6 = 14
    try std.testing.expectEqual(@as(f32, 14), out[0]);
    // out[1] = window at (-1,1)..(1,3): valid (0,1),(0,2),(0,3),(1,1),(1,2),(1,3) = 2+3+4+6+7+8 = 30
    try std.testing.expectEqual(@as(f32, 30), out[1]);
    // out[2] = window at (1,-1)..(3,1): valid (1,0),(1,1),(2,0),(2,1),(3,0),(3,1) = 5+6+9+10+13+14 = 57
    try std.testing.expectEqual(@as(f32, 57), out[2]);
    // out[3] = window at (1,1)..(3,3): valid (1,1)..(3,3) = 6+7+8+10+11+12+14+15+16 = 99
    try std.testing.expectEqual(@as(f32, 99), out[3]);
}
