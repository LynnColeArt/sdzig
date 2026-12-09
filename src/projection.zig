//! CPU projections from [tokens, input] using [output, input] weights.

const std = @import("std");
const conv = @import("conv.zig");

const Reduction = enum { scalar, vector };

/// CLIP starts each accumulation with its bias. UNet reduces eight lanes
/// before adding the bias. Keep each operation's existing rounding order.
pub fn rows(comptime reduction: Reduction, out: []f32, inp: []const f32, seq: usize, in_dim: usize, out_dim: usize, w: []const f32, bias: ?[]const f32) void {
    const run = multiplyRows(reduction).run;
    // Small projections run on the caller to amortize thread startup.
    const max_workers = 64;
    const macs = seq *| in_dim *| out_dim;
    // Give CLIP workers whole eight-token tiles so they can share weight reads.
    const pack_tokens = reduction == .scalar and in_dim <= clip_max_input;
    const rows_per_task: usize = if (pack_tokens) 8 else 1;
    const tasks = std.math.divCeil(usize, seq, rows_per_task) catch unreachable;
    const workers = @max(1, @min(max_workers, conv.threadCount(), tasks, macs / (4 * 1024 * 1024)));
    var threads: [max_workers - 1]std.Thread = undefined;
    var spawned: usize = 0;
    var first: usize = 0;
    while (spawned + 1 < workers) : (spawned += 1) {
        const end = (spawned + 1) * tasks / workers * rows_per_task;
        threads[spawned] = std.Thread.spawn(.{}, run, .{
            out[first * out_dim .. end * out_dim], inp[first * in_dim .. end * in_dim],
            end - first,                           in_dim,
            out_dim,                               w,
            bias,
        }) catch break;
        first = end;
    }
    run(out[first * out_dim ..], inp[first * in_dim ..], seq - first, in_dim, out_dim, w, bias);
    for (threads[0..spawned]) |thread| thread.join();
}

fn multiplyRows(comptime reduction: Reduction) type {
    return struct {
        fn run(out: []f32, inp: []const f32, seq: usize, in_dim: usize, out_dim: usize, w: []const f32, bias: ?[]const f32) void {
            if (reduction == .scalar and in_dim <= clip_max_input) {
                clipRows(out, inp, seq, in_dim, out_dim, w, bias);
                return;
            }
            // SIMD GEMV: for each output row o, dot the contiguous input row against
            // the contiguous weight row in 8-wide vector chunks. Both operands are
            // contiguous over the reduction dim, so the inner loop vectorizes.
            const V = @Vector(8, f32);
            const vdim = in_dim / 8;
            const tail = in_dim - vdim * 8;
            for (0..seq) |s| {
                const irow = inp[s * in_dim ..][0..in_dim];
                for (0..out_dim) |o| {
                    const wrow = w[o * in_dim ..][0..in_dim];
                    if (reduction == .scalar) {
                        var acc = if (bias) |b| b[o] else 0;
                        for (irow, wrow) |x, weight| acc += x * weight;
                        out[s * out_dim + o] = acc;
                        continue;
                    }
                    var accv: V = @splat(0);
                    var d: usize = 0;
                    while (d < vdim) : (d += 1) {
                        const wv: V = @as(V, wrow[d * 8 ..][0..8].*);
                        const iv: V = @as(V, irow[d * 8 ..][0..8].*);
                        accv += wv * iv;
                    }
                    var acc: f32 = @reduce(.Add, accv);
                    if (tail != 0) {
                        var tacc: f32 = 0;
                        for (vdim * 8..in_dim) |td| tacc += wrow[td] * irow[td];
                        acc += tacc;
                    }
                    if (bias) |b| acc += b[o];
                    out[s * out_dim + o] = acc;
                }
            }
        }
    };
}

const clip_max_input = 3072; // CLIP ViT-L/14 MLP expansion.

/// Each SIMD lane follows the scalar dot product for a different token.
/// Transpose eight rows once, then reuse them across all output channels.
fn clipRows(out: []f32, inp: []const f32, seq: usize, in_dim: usize, out_dim: usize, weights: []const f32, bias: ?[]const f32) void {
    const V = @Vector(8, f32);
    var panel: [clip_max_input]V = undefined;
    var first: usize = 0;
    while (first < seq) : (first += 8) {
        const count = @min(8, seq - first);
        for (panel[0..in_dim], 0..) |*column, d| {
            var lanes: [8]f32 = @splat(0);
            for (0..count) |lane| lanes[lane] = inp[(first + lane) * in_dim + d];
            column.* = lanes;
        }
        var o: usize = 0;
        while (o + 4 <= out_dim) : (o += 4) {
            var sums: [4]V = undefined;
            inline for (0..4) |j| sums[j] = @splat(if (bias) |b| b[o + j] else 0);
            for (panel[0..in_dim], 0..) |xs, d| {
                inline for (0..4) |j| sums[j] += xs * @as(V, @splat(weights[(o + j) * in_dim + d]));
            }
            for (0..count) |lane| {
                inline for (0..4) |j| out[(first + lane) * out_dim + o + j] = @as([8]f32, sums[j])[lane];
            }
        }
        while (o < out_dim) : (o += 1) {
            var sum: V = @splat(if (bias) |b| b[o] else 0);
            for (panel[0..in_dim], weights[o * in_dim ..][0..in_dim]) |xs, w| sum += xs * @as(V, @splat(w));
            for (0..count) |lane| out[(first + lane) * out_dim + o] = @as([8]f32, sum)[lane];
        }
    }
}

test "CLIP token tiles preserve bias-first scalar rounding on partial tiles" {
    const tokens = 13;
    const dim = 19;
    const channels = 7;
    var inp: [tokens * dim]f32 = undefined;
    var w: [channels * dim]f32 = undefined;
    var bias: [channels]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(19);
    for ([_][]f32{ &inp, &w, &bias }) |field|
        for (field) |*x| {
            x.* = 2 * rng.random().float(f32) - 1;
        };
    for ([_]?[]const f32{ &bias, null }) |b| {
        var actual: [tokens * channels]f32 = undefined;
        rows(.scalar, &actual, &inp, tokens, dim, channels, &w, b);
        for (0..tokens) |s| {
            for (0..channels) |o| {
                var sum: f32 = if (b) |v| v[o] else 0;
                for (0..dim) |i| sum += inp[s * dim + i] * w[o * dim + i];
                try std.testing.expectEqual(sum, actual[s * channels + o]);
            }
        }
    }
}
