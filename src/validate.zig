//! Validation harness: runs the sdzig UNet on the same deterministic inputs as
//! the torch oracle and compares the final output. Not part of the library.
//!
//! Usage: sdzig-validate <weights_dir> <oracle_dir>

const std = @import("std");
const sd = @import("sd");

const WeightSet = sd.weights.WeightSet;
const unet = sd.unet;

fn readF32File(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
) !struct { data: []f32, shape: [4]usize, rank: usize } {
    const buf = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 * 1024 * 1024 * 1024));
    var parsed = std.mem.tokenizeScalar(u8, buf, '\n');
    const shape_line = parsed.next() orelse return error.BadFormat;
    var shape: [4]usize = .{ 1, 1, 1, 1 };
    var rank: usize = 0;
    var it = std.mem.tokenizeScalar(u8, shape_line, ' ');
    while (it.next()) |tok| {
        if (rank < 4) shape[rank] = try std.fmt.parseInt(usize, tok, 10);
        rank += 1;
    }
    const data_bytes = buf[shape_line.len + 1 ..];
    const n = data_bytes.len / 4;
    const data = try allocator.alignedAlloc(f32, .@"4", n);
    @memcpy(std.mem.sliceAsBytes(data), data_bytes[0 .. n * 4]);
    return .{ .data = data, .shape = shape, .rank = rank };
}

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.page_allocator;
    const argv = init.args.vector;
    if (argv.len < 3) {
        std.debug.print("usage: sdzig-validate <weights_dir> <oracle_dir>\n", .{});
        std.process.exit(1);
    }
    const weights_dir = std.mem.span(argv[1]);
    const oracle_dir = std.mem.span(argv[2]);

    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var ws = try WeightSet.loadDir(alloc, io, weights_dir);
    defer ws.deinit();

    const sample_path = try std.fs.path.join(alloc, &.{ oracle_dir, "sample.bin" });
    const enc_path = try std.fs.path.join(alloc, &.{ oracle_dir, "enc.bin" });
    const ts_path = try std.fs.path.join(alloc, &.{ oracle_dir, "timestep.bin" });
    const out_path = try std.fs.path.join(alloc, &.{ oracle_dir, "output.bin" });

    const sample = try readF32File(io, alloc, sample_path);
    const enc = try readF32File(io, alloc, enc_path);
    const ts_text = try std.Io.Dir.cwd().readFileAlloc(io, ts_path, alloc, .limited(1024));
    const timestep = try std.fmt.parseFloat(f32, std.mem.trim(u8, ts_text, " \n"));

    std.debug.print("inputs: sample {d}x{d}x{d}x{d}, enc {d}x{d}x{d}, timestep={d}\n", .{
        sample.shape[0], sample.shape[1], sample.shape[2], sample.shape[3],
        enc.shape[0],  enc.shape[1],      enc.shape[2],  timestep,
    });

    var scratch = unet.Scratch.init(alloc);
    defer scratch.deinit();

    const uw = try sd.pipeline.loadUnetWeightsPublic(&ws, alloc);

    const input = unet.UnetInput{
        .latent = sample.data,
        .timestep = timestep,
        .text_emb = enc.data,
        .text_seq = enc.shape[1],
    };
    const out = try alloc.alloc(f32, sample.data.len);

    // Capture intermediates for stage-by-stage comparison
    var cap = unet.Capture.init(alloc);
    defer cap.deinit();
    try unet.forwardWithCapturePublic(&scratch, uw, input, out, &cap);
    std.debug.print("sdzig output: {d} elements\n", .{out.len});

    // Compare each captured intermediate against the oracle dump
    var cit = cap.map.iterator();
    while (cit.next()) |entry| {
        const name = entry.key_ptr.*;
        const zd = entry.value_ptr.*;
        const uname = try std.mem.replaceOwned(u8, alloc, name, ".", "_");
        const bin_name = try std.fmt.allocPrint(alloc, "{s}/{s}.bin", .{ oracle_dir, uname });
        const od = readF32File(io, alloc, bin_name) catch {
            std.debug.print("  {s}: (no oracle dump)\n", .{name});
            continue;
        };
        const n2 = @min(zd.len, od.data.len);
        var max_abs: f32 = 0;
        var sum_abs: f32 = 0;
        for (0..n2) |i| {
            const d = @abs(zd[i] - od.data[i]);
            if (d > max_abs) max_abs = d;
            sum_abs += d;
        }
        const mean_abs = sum_abs / @as(f32, @floatFromInt(n2));
        std.debug.print("  {s: <22} n={d: >7} max_abs={d: >12.6} mean_abs={d: >12.6}\n", .{ name, n2, max_abs, mean_abs });
        if (std.mem.indexOf(u8, name, "down.0.resnet.0") != null or std.mem.indexOf(u8, name, "conv_in") != null or std.mem.indexOf(u8, name, "time_emb") != null) {
            std.debug.print("      zig  first5: ", .{});
            for (0..@min(5, zd.len)) |i| std.debug.print("{d:.6} ", .{zd[i]});
            std.debug.print("\n      orac first5: ", .{});
            for (0..@min(5, od.data.len)) |i| std.debug.print("{d:.6} ", .{od.data[i]});
            std.debug.print("\n", .{});
        }
    }

    const oracle_out = try readF32File(io, alloc, out_path);
    const n = @min(out.len, oracle_out.data.len);
    var max_abs: f32 = 0;
    var max_rel: f32 = 0;
    var sum_abs: f32 = 0;
    for (0..n) |i| {
        const d = @abs(out[i] - oracle_out.data[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
        const denom = @max(@abs(oracle_out.data[i]), 1e-6);
        const r = d / denom;
        if (r > max_rel) max_rel = r;
    }
    std.debug.print("OUTPUT COMPARISON (n={d}):\n", .{n});
    std.debug.print("  max abs diff:  {d}\n", .{max_abs});
    std.debug.print("  mean abs diff: {d}\n", .{sum_abs / @as(f32, @floatFromInt(n))});
    std.debug.print("  max rel diff:  {d}\n", .{max_rel});
}