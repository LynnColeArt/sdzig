//! Batch-one NCHW convolution for the UNet and VAE. The OIHW weights are
//! already a row-major matrix. Pack input patches a cache tile at a time and
//! multiply across adjacent output pixels, accumulating each dot product in
//! input-channel, kernel-row, kernel-column order.

const std = @import("std");

pub const ConvParams = struct {
    in_c: usize,
    out_c: usize,
    k: usize, // kernel size (square)
    stride: usize = 1,
    padding: usize = 0,
};

/// Number of worker threads for parallel conv. Settable at runtime via
/// setThreadCount (the CLI wires SDZIG_THREADS to this); defaults to the
/// CPU count.
var thread_count_override: ?usize = null;

pub fn setThreadCount(n: usize) void {
    thread_count_override = if (n == 0) null else n;
}

pub fn threadCount() usize {
    if (thread_count_override) |n| return n;
    return std.Thread.getCpuCount() catch 1;
}

const panel_cols = 64;
const panel_depth = 64;
const lanes = 16;
const Vec = @Vector(lanes, f32);
const Panel = [panel_depth * panel_cols]f32;
const max_threads = 64;

const Conv = struct {
    p: ConvParams,
    input: []const f32,
    in_h: usize,
    in_w: usize,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
    out_w: usize,
    spatial: usize,
    depth: usize,

    /// Lower one [depth, spatial] panel. Copy contiguous row interiors in
    /// bulk. Border and strided samples use coordinates in the padded image.
    fn pack(self: *const Conv, dest: *Panel, k0: usize, count: usize, pos: usize, cols: usize) void {
        const p = self.p;
        for (0..count) |i_k| {
            const row = dest[i_k * panel_cols ..][0..panel_cols];
            const k = k0 + i_k;
            const ic = k / (p.k * p.k);
            const ky = k / p.k % p.k;
            const kx = k % p.k;
            var oy = pos / self.out_w;
            var ox = pos % self.out_w;
            var done: usize = 0;
            while (done < cols) {
                const span = @min(cols - done, self.out_w - ox);
                const dst = row[done..][0..span];
                const y = oy * p.stride + ky;
                const x = ox * p.stride + kx;
                if (y < p.padding or y - p.padding >= self.in_h) {
                    @memset(dst, 0);
                } else {
                    const base = (ic * self.in_h + (y - p.padding)) * self.in_w;
                    if (p.stride == 1 and x >= p.padding and x - p.padding + span <= self.in_w) {
                        @memcpy(dst, self.input[base + (x - p.padding) ..][0..span]);
                    } else {
                        for (dst, 0..) |*v, i| {
                            const sx = x + i * p.stride;
                            v.* = if (sx >= p.padding and sx - p.padding < self.in_w)
                                self.input[base + (sx - p.padding)]
                            else
                                0;
                        }
                    }
                }
                done += span;
                ox = 0;
                oy += 1;
            }
            // The final SIMD load may extend past the last output pixel.
            @memset(row[cols..], 0);
        }
    }

    /// Add W[rows, count] * B[count, lanes] to a register tile. Each input
    /// vector is shared across output channels. Only the final spatial tile
    /// needs a partial load/store of the output.
    fn multiply(
        self: *const Conv,
        comptime rows: usize,
        oc: usize,
        pos: usize,
        cols: usize,
        k0: usize,
        count: usize,
        b: []const f32,
        pitch: usize,
    ) void {
        var acc: [rows]Vec = undefined;
        inline for (0..rows) |r| {
            const dst = self.out[(oc + r) * self.spatial + pos ..][0..cols];
            if (cols == lanes) {
                acc[r] = dst[0..lanes].*;
            } else {
                var tmp = [_]f32{0} ** lanes;
                @memcpy(tmp[0..cols], dst);
                acc[r] = tmp;
            }
        }
        for (0..count) |k| {
            const inputs: Vec = b[k * pitch ..][0..lanes].*;
            inline for (0..rows) |r| {
                const w: Vec = @splat(self.weight[(oc + r) * self.depth + k0 + k]);
                acc[r] += w * inputs;
            }
        }
        inline for (0..rows) |r| {
            const dst = self.out[(oc + r) * self.spatial + pos ..][0..cols];
            const values: [lanes]f32 = acc[r];
            @memcpy(dst, values[0..cols]);
        }
    }

    fn tile(self: *const Conv, panel: *Panel, pos: usize, oc_start: usize, oc_end: usize) void {
        const cols = @min(panel_cols, self.spatial - pos);
        for (oc_start..oc_end) |oc| {
            const dst = self.out[oc * self.spatial + pos ..][0..cols];
            @memset(dst, if (self.bias) |bias| bias[oc] else 0);
        }
        const pointwise = self.p.k == 1 and self.p.stride == 1 and self.p.padding == 0;
        var k0: usize = 0;
        while (k0 < self.depth) : (k0 += panel_depth) {
            const count = @min(panel_depth, self.depth - k0);
            // For a dense 1x1 conv the input is already the right-hand matrix.
            const direct = pointwise and cols % lanes == 0;
            const pitch = if (direct) self.spatial else panel_cols;
            const b = if (direct) self.input[k0 * self.spatial + pos ..] else blk: {
                self.pack(panel, k0, count, pos, cols);
                break :blk panel[0..];
            };
            var col: usize = 0;
            while (col < cols) : (col += lanes) {
                const n = @min(lanes, cols - col);
                var oc = oc_start;
                while (oc_end - oc >= 4) : (oc += 4) {
                    self.multiply(4, oc, pos + col, n, k0, count, b[col..], pitch);
                }
                while (oc < oc_end) : (oc += 1) {
                    self.multiply(1, oc, pos + col, n, k0, count, b[col..], pitch);
                }
            }
        }
    }

    fn run(self: *const Conv, first: usize, end: usize, channel_groups: usize) void {
        var panel: Panel = undefined;
        for (first..end) |job| {
            const group = job % channel_groups;
            const oc_start = group * self.p.out_c / channel_groups;
            const oc_end = (group + 1) * self.p.out_c / channel_groups;
            self.tile(&panel, (job / channel_groups) * panel_cols, oc_start, oc_end);
        }
    }
};

/// Batch-one cross-correlation. Input and output are contiguous CHW planes,
/// weights are [out_c, in_c, k, k], and bias is optional per output channel.
pub fn conv2d(
    p: ConvParams,
    in: []const f32,
    in_h: usize,
    in_w: usize,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
) void {
    const out_w = outSize(in_w, p);
    const spatial = outSize(in_h, p) * out_w;
    if (p.out_c == 0 or spatial == 0) return;
    if (@import("gpu.zig").active) |gpu| {
        if (!gpu.failed) {
            const rc = gpu.convolve(gpu.handle, in.ptr, weight.ptr, if (bias) |b| b.ptr else null, out.ptr, @intCast(in_h), @intCast(in_w), @intCast(p.in_c), @intCast(p.out_c), @intCast(p.k), @intCast(p.stride), @intCast(p.padding), 0);
            if (rc == 0) {
                gpu.dispatches += 1;
                return;
            }
            gpu.failed = true;
        }
    }
    const depth = p.in_c * p.k * p.k;
    const conv = Conv{
        .p = p,
        .input = in,
        .in_h = in_h,
        .in_w = in_w,
        .weight = weight,
        .bias = bias,
        .out = out,
        .out_w = out_w,
        .spatial = spatial,
        .depth = depth,
    };

    // Split by pixels so workers can reuse a packed panel across all output
    // channels. Small latent maps can also split across channel groups.
    const tiles = std.math.divCeil(usize, spatial, panel_cols) catch unreachable;
    const macs = spatial *| p.out_c *| depth;
    const wanted = @min(max_threads, @max(1, macs / (128 * 1024)), threadCount());
    const groups_per_tile = std.math.divCeil(usize, wanted, tiles) catch unreachable;
    const groups = @min(groups_per_tile, @max(1, p.out_c / 4));
    const jobs = tiles * groups;
    const workers = @min(wanted, jobs);
    var threads: [max_threads - 1]std.Thread = undefined;
    var spawned: usize = 0;
    var first: usize = 0;
    while (spawned + 1 < workers) : (spawned += 1) {
        const end = (spawned + 1) * jobs / workers;
        threads[spawned] = std.Thread.spawn(.{}, Conv.run, .{ &conv, first, end, groups }) catch break;
        first = end;
    }
    // The caller owns the final range and any ranges left after a spawn failure.
    conv.run(first, jobs, groups);
    for (threads[0..spawned]) |thread| thread.join();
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

/// Compare every output to scalar cross-correlation. Binary fractions keep
/// the reference dot products exact, including the multi-panel reductions.
fn checkAgainstScalar(p: ConvParams, h: usize, w: usize, with_bias: bool, threads: usize) !void {
    const a = std.testing.allocator;
    const input = try a.alloc(f32, p.in_c * h * w);
    defer a.free(input);
    const weights = try a.alloc(f32, p.out_c * p.in_c * p.k * p.k);
    defer a.free(weights);
    const bias = try a.alloc(f32, p.out_c);
    defer a.free(bias);
    var prng = std.Random.DefaultPrng.init(23);
    for ([_][]f32{ input, weights, bias }) |buf| {
        for (buf) |*v| v.* = @as(f32, @floatFromInt(prng.random().intRangeAtMost(i8, -15, 15))) / 16;
    }
    const oh = outSize(h, p);
    const ow = outSize(w, p);
    const result = try a.alloc(f32, p.out_c * oh * ow);
    defer a.free(result);
    @memset(result, std.math.nan(f32));

    const previous = thread_count_override;
    defer thread_count_override = previous;
    setThreadCount(threads);
    conv2d(p, input, h, w, weights, if (with_bias) bias else null, result);

    for (0..p.out_c) |oc| {
        for (0..oh) |oy| {
            for (0..ow) |ox| {
                var expected: f32 = if (with_bias) bias[oc] else 0;
                for (0..p.in_c) |ic| {
                    for (0..p.k) |ky| {
                        const iy: isize = @as(isize, @intCast(oy * p.stride + ky)) - @as(isize, @intCast(p.padding));
                        if (iy < 0 or iy >= h) continue;
                        for (0..p.k) |kx| {
                            const ix: isize = @as(isize, @intCast(ox * p.stride + kx)) - @as(isize, @intCast(p.padding));
                            if (ix < 0 or ix >= w) continue;
                            const src = (ic * h + @as(usize, @intCast(iy))) * w + @as(usize, @intCast(ix));
                            const tap = ((oc * p.in_c + ic) * p.k + ky) * p.k + kx;
                            expected += input[src] * weights[tap];
                        }
                    }
                }
                try std.testing.expectEqual(expected, result[(oc * oh + oy) * ow + ox]);
            }
        }
    }
}

test "GEMM convolution handles spatial, channel and reduction tails" {
    try checkAgainstScalar(.{ .in_c = 9, .out_c = 7, .k = 3, .padding = 1 }, 7, 19, true, 1);
    try checkAgainstScalar(.{ .in_c = 6, .out_c = 5, .k = 4, .padding = 3, .stride = 2 }, 7, 31, false, 1);
    try checkAgainstScalar(.{ .in_c = 5, .out_c = 3, .k = 5 }, 8, 22, true, 1);
    try checkAgainstScalar(.{ .in_c = 2, .out_c = 5, .k = 1, .padding = 3, .stride = 2 }, 2, 1, true, 1);
}

test "pointwise GEMM reads dense planes and packs the short final vector" {
    try checkAgainstScalar(.{ .in_c = 67, .out_c = 9, .k = 1 }, 5, 29, false, 1);
}

test "GEMM convolution covers every output with multiple workers and oversized thread requests" {
    const params: ConvParams = .{ .in_c = 77, .out_c = 131, .k = 3, .padding = 1 };
    try checkAgainstScalar(params, 9, 11, true, 3);
    try checkAgainstScalar(params, 9, 11, true, 128);
}
