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
    const workers = @max(1, @min(max_workers, conv.threadCount(), seq, macs / (4 * 1024 * 1024)));
    var threads: [max_workers - 1]std.Thread = undefined;
    var spawned: usize = 0;
    var first: usize = 0;
    while (spawned + 1 < workers) : (spawned += 1) {
        const end = (spawned + 1) * seq / workers;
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
