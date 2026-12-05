const std = @import("std");
const attention = @import("sd").attention;
const conv = @import("sd").conv;

pub fn main() !void {
    var gpa = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer gpa.deinit();
    const a = gpa.allocator();

    // Attention benchmark: seq=4096, d_head=40, 8 heads (UNet block 0 shape)
    const seq = 4096;
    const d_head = 40;
    const nh = 8;
    const q = try a.alloc(f32, nh * seq * d_head);
    const k = try a.alloc(f32, nh * seq * d_head);
    const v = try a.alloc(f32, nh * seq * d_head);
    const o = try a.alloc(f32, nh * seq * d_head);
    const scores = try a.alloc(f32, nh * seq);
    var prng = std.Random.DefaultPrng.init(42);
    const r = prng.random();
    for (q) |*x| x.* = r.float(f32);
    for (k) |*x| x.* = r.float(f32);
    for (v) |*x| x.* = r.float(f32);

    const io = std.Io.Threaded.global_single_threaded.io();
    var t0 = std.Io.Timestamp.now(io, .real);
    attention.attentionBatched(nh, seq, seq, d_head, q, k, v, o, scores);
    const ms = t0.durationTo(std.Io.Timestamp.now(io, .real)).toMilliseconds();
    const macs: f64 = @as(f64, @floatFromInt(nh)) * @as(f64, @floatFromInt(seq)) * @as(f64, @floatFromInt(seq)) * @as(f64, @floatFromInt(d_head)) * 2;
    std.debug.print("attention batched: {d}ms  ({d:.1} GFLOP/s)\n", .{ ms, macs / @as(f64, @floatFromInt(ms)) / 1e6 });

    // Conv benchmark: 256->256 3x3 at 64x64 (VAE up block shape)
    const p = conv.ConvParams{ .in_c = 256, .out_c = 256, .k = 3, .padding = 1 };
    const cin = try a.alloc(f32, 256 * 64 * 64);
    const cw = try a.alloc(f32, 256 * 256 * 9);
    const cb = try a.alloc(f32, 256);
    const cout = try a.alloc(f32, 256 * 64 * 64);
    for (cin) |*x| x.* = r.float(f32);
    for (cw) |*x| x.* = r.float(f32) * 0.01;
    for (cb) |*x| x.* = 0.1;
    var t1 = std.Io.Timestamp.now(io, .real);
    conv.conv2d(p, cin, 64, 64, cw, cb, cout);
    const ms2 = t1.durationTo(std.Io.Timestamp.now(io, .real)).toMilliseconds();
    const macs2: f64 = @as(f64, @floatFromInt(p.out_c)) * 64 * 64 * @as(f64, @floatFromInt(p.in_c)) * 9;
    std.debug.print("conv 256ch 64x64: {d}ms  ({d:.1} GFLOP/s)\n", .{ ms2, macs2 / @as(f64, @floatFromInt(ms2)) / 1e6 });
}
