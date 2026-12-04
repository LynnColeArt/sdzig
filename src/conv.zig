//! Conv2d kernels for the UNet/VAE. Runtime-sized buffers, NCHW layout.
//!
//! Design note: v1 uses direct convolution with explicit loops. Shapes vary
//! with resolution so they stay runtime-sized. The inner accumulation loop is
//! allocation-free and auto-vectorizes: padding is applied once up-front (zero
//! border) so the hot loop has no per-tap boundary branches.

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

/// Argument bundle for a parallel conv worker. Each worker computes a contiguous
/// range of output channels [oc_start, oc_end).
const WorkerArgs = struct {
    p: ConvParams,
    in: []const f32,
    in_h: usize,
    in_w: usize,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
    out_h: usize,
    out_w: usize,
    padded: ?[]f32, // pre-padded input (when padding > 0)
    ph: usize,
    pw: usize,
    oc_start: usize,
    oc_end: usize,
};

fn workerFn(args: *WorkerArgs) void {
    const p = args.p;
    const padded = args.padded;
    for (args.oc_start..args.oc_end) |oc| {
        const w_base = oc * p.in_c * p.k * p.k;
        const b = if (args.bias) |bi| bi[oc] else 0;
        const out_base = oc * args.out_h * args.out_w;
        for (0..args.out_h) |oy| {
            for (0..args.out_w) |ox| {
                var acc: f32 = b;
                if (padded) |pad| {
                    const iy0 = oy * p.stride;
                    const ix0 = ox * p.stride;
                    for (0..p.in_c) |ic| {
                        const in_base = ic * args.ph * args.pw;
                        for (0..p.k) |ky| {
                            const row: []const f32 = pad[in_base + (iy0 + ky) * args.pw + ix0 ..][0..p.k];
                            const wrow: []const f32 = args.weight[w_base + (ic * p.k + ky) * p.k ..][0..p.k];
                            for (row, wrow) |rv, wv| acc += rv * wv;
                        }
                    }
                } else {
                    for (0..p.in_c) |ic| {
                        const in_base = ic * args.in_h * args.in_w;
                        for (0..p.k) |ky| {
                            const iy_i = @as(isize, @intCast(oy * p.stride)) + @as(isize, @intCast(ky)) - @as(isize, @intCast(p.padding));
                            if (iy_i < 0 or iy_i >= @as(isize, @intCast(args.in_h))) continue;
                            const iy: usize = @intCast(iy_i);
                            for (0..p.k) |kx| {
                                const ix_i = @as(isize, @intCast(ox * p.stride)) + @as(isize, @intCast(kx)) - @as(isize, @intCast(p.padding));
                                if (ix_i < 0 or ix_i >= @as(isize, @intCast(args.in_w))) continue;
                                const ix: usize = @intCast(ix_i);
                                acc += args.in[in_base + iy * args.in_w + ix] * args.weight[w_base + (ic * p.k + ky) * p.k + kx];
                            }
                        }
                    }
                }
                args.out[out_base + oy * args.out_w + ox] = acc;
            }
        }
    }
}

/// Direct 2D convolution, NCHW, batch 1. Runtime-parameterized so channel
/// counts and kernel sizes can vary per call site (UNet blocks differ).
/// in:  [in_c, in_h, in_w]
/// weight: [out_c, in_c, k, k]
/// bias: [out_c] or null
/// out: [out_c, out_h, out_w]
///
/// Parallelizes over output channels when out_c is large enough to benefit and
/// more than one thread is available. Falls back to a single-threaded path for
/// small convs (e.g. 1x1 pointwise, tiny channel counts) where spawn overhead
/// would dominate.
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

    // Decide threading: only worth it when there are many output channels and
    // enough total work. Heuristic: out_c >= 64 and out_h*out_w >= 256.
    const work = p.out_c * out_h * out_w;
    const nthreads_avail = threadCount();
    const use_threads = nthreads_avail > 1 and p.out_c >= 64 and work >= 4096;

    if (!use_threads) {
        conv2dSerial(p, in, in_h, in_w, weight, bias, out);
        return;
    }

    // Parallel over output channels: split [0, out_c) into contiguous ranges.
    const nthreads = @min(nthreads_avail, p.out_c);
    const chunk = (p.out_c + nthreads - 1) / nthreads;
    var threads: [64]std.Thread = undefined;
    var arg_blocks: [64]WorkerArgs = undefined;
    var nspawned: usize = 0;
    var spawned_ok = true;

    var oc: usize = 0;
    while (oc < p.out_c and nspawned < 64) {
        const oc_end = @min(oc + chunk, p.out_c);
        arg_blocks[nspawned] = .{
            .p = p,
            .in = in,
            .in_h = in_h,
            .in_w = in_w,
            .weight = weight,
            .bias = bias,
            .out = out,
            .out_h = out_h,
            .out_w = out_w,
            .padded = null,
            .ph = 0,
            .pw = 0,
            .oc_start = oc,
            .oc_end = oc_end,
        };
        if (std.Thread.spawn(.{}, workerFn, .{&arg_blocks[nspawned]})) |t| {
            threads[nspawned] = t;
            nspawned += 1;
        } else |_| {
            spawned_ok = false;
            break;
        }
        oc = oc_end;
    }

    if (!spawned_ok or nspawned == 0) {
        // Thread spawn failed: run everything on this thread.
        if (nspawned > 0) {
            for (threads[0..nspawned]) |t| t.join();
        }
        conv2dSerial(p, in, in_h, in_w, weight, bias, out);
        return;
    }

    // Join all spawned threads (each computed a distinct output-channel range).
    for (threads[0..nspawned]) |t| t.join();
}

/// Single-threaded conv2d (also the fallback path).
fn conv2dSerial(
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

    if (p.padding == 0 and p.stride == 1) {
        conv2dNoPad(p, in, in_h, in_w, weight, bias, out);
        return;
    }

    // Zero-pad the input once into a contiguous [in_c, in_h+2p, in_w+2p] buffer
    // so the inner loop is branch-free.
    const ph = in_h + 2 * p.padding;
    const pw = in_w + 2 * p.padding;
    const pad_len = p.in_c * ph * pw;
    const padded = std.heap.page_allocator.alloc(f32, pad_len) catch {
        // Fallback: boundary-checked path (only on OOM).
        conv2dChecked(p, in, in_h, in_w, weight, bias, out);
        return;
    };
    defer std.heap.page_allocator.free(padded);
    @memset(padded, 0);
    for (0..p.in_c) |ic| {
        for (0..in_h) |y| {
            const src = in[ic * in_h * in_w + y * in_w ..][0..in_w];
            const dst = padded[ic * ph * pw + (y + p.padding) * pw + p.padding ..][0..in_w];
            @memcpy(dst, src);
        }
    }

    // Output-tile parallelism: split rows of the output across threads. Each
    // worker reads the shared padded input and writes disjoint output rows.
    // Disabled for now: measurements showed row tiling *slower* than the
    // out_c-parallel path (38.5s vs 36.5s UNet step at 256x256) — likely
    // thread-stack/page-fault overhead dominating at these conv sizes. The
    // out_c path above already uses all cores for large convs; small convs
    // stay serial where spawn cost would dominate anyway.

    // SIMD inner loop: accumulate 8 taps per vector. kw is usually 3 (not a
    // multiple of 8), so process full 8-vectors when kw >= 8 and fall back to
    // scalar for the tail. Most SD convs are 3x3, so the scalar path dominates
    // here; the vector path helps the 1x1/5x5 cases and any future larger k.
    if (kw >= 8) {
        const vkw = kw / 8;
        for (0..p.out_c) |oc| {
            const w_base = oc * p.in_c * kh * kw;
            const b = if (bias) |bi| bi[oc] else 0;
            const out_base = oc * out_h * out_w;
            for (0..out_h) |oy| {
                const iy0 = oy * p.stride;
                for (0..out_w) |ox| {
                    const ix0 = ox * p.stride;
                    var accv: @Vector(8, f32) = @splat(0);
                    for (0..p.in_c) |ic| {
                        const in_base = ic * ph * pw;
                        for (0..kh) |ky| {
                            const row = padded[in_base + (iy0 + ky) * pw + ix0 ..];
                            const wrow = weight[w_base + (ic * kh + ky) * kw ..];
                            for (0..vkw) |vi| {
                                accv += @as(@Vector(8, f32), row[vi * 8 ..][0..8].*) * @as(@Vector(8, f32), wrow[vi * 8 ..][0..8].*);
                            }
                            const tail = kw - vkw * 8;
                            if (tail != 0) {
                                var tacc: f32 = 0;
                                for (vkw * 8..kw) |t| tacc += row[t] * wrow[t];
                                accv[0] += tacc;
                            }
                        }
                    }
                    const acc: f32 = b + @reduce(.Add, accv);
                    out[out_base + oy * out_w + ox] = acc;
                }
            }
        }
        return;
    }

    for (0..p.out_c) |oc| {
        const w_base = oc * p.in_c * kh * kw;
        const b = if (bias) |bi| bi[oc] else 0;
        const out_base = oc * out_h * out_w;
        for (0..out_h) |oy| {
            const iy0 = oy * p.stride;
            for (0..out_w) |ox| {
                const ix0 = ox * p.stride;
                var acc: f32 = b;
                for (0..p.in_c) |ic| {
                    const in_base = ic * ph * pw;
                    for (0..kh) |ky| {
                        const row: []const f32 = padded[in_base + (iy0 + ky) * pw + ix0 ..][0..kw];
                        const wrow: []const f32 = weight[w_base + (ic * kh + ky) * kw ..][0..kw];
                        for (row, wrow) |rv, wv| acc += rv * wv;
                    }
                }
                out[out_base + oy * out_w + ox] = acc;
            }
        }
    }
}

/// Args for a row-tiled conv worker (serial padded path).
const RowArgs = struct {
    p: ConvParams,
    padded: []const f32,
    ph: usize,
    pw: usize,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
    out_h: usize,
    out_w: usize,
    oy_start: usize,
    oy_end: usize,
};

fn rowWorkerFn(args: *RowArgs) void {
    const p = args.p;
    const kh = p.k;
    const kw = p.k;
    for (0..p.out_c) |oc| {
        const w_base = oc * p.in_c * kh * kw;
        const b = if (args.bias) |bi| bi[oc] else 0;
        const out_base = oc * args.out_h * args.out_w;
        for (args.oy_start..args.oy_end) |oy| {
            const iy0 = oy * p.stride;
            for (0..args.out_w) |ox| {
                const ix0 = ox * p.stride;
                var acc: f32 = b;
                for (0..p.in_c) |ic| {
                    const in_base = ic * args.ph * args.pw;
                    for (0..kh) |ky| {
                        const row: []const f32 = args.padded[in_base + (iy0 + ky) * args.pw + ix0 ..][0..kw];
                        const wrow: []const f32 = args.weight[w_base + (ic * kh + ky) * kw ..][0..kw];
                        for (row, wrow) |rv, wv| acc += rv * wv;
                    }
                }
                args.out[out_base + oy * args.out_w + ox] = acc;
            }
        }
    }
}

/// Fast path: no padding, stride 1. Input rows are already contiguous.
fn conv2dNoPad(
    p: ConvParams,
    in: []const f32,
    in_h: usize,
    in_w: usize,
    weight: []const f32,
    bias: ?[]const f32,
    out: []f32,
) void {
    const out_h = in_h - p.k + 1;
    const out_w = in_w - p.k + 1;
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
                        const row: []const f32 = in[in_base + (oy + ky) * in_w + ox ..][0..kw];
                        const wrow: []const f32 = weight[w_base + (ic * kh + ky) * kw ..][0..kw];
                        for (row, wrow) |rv, wv| acc += rv * wv;
                    }
                }
                out[out_base + oy * out_w + ox] = acc;
            }
        }
    }
}

/// Boundary-checked fallback (used only if padding allocation fails).
fn conv2dChecked(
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
