//! Validation harness: runs sdzig components on the same deterministic inputs
//! as the torch oracle and compares outputs stage by stage. Not part of the
//! library.
//!
//! Usage:
//!   sdzig-validate unet <weights_dir> <oracle_dir>
//!     weights_dir: dir with .safetensors (unet + text_encoder + vae)
//!     oracle_dir: dir with sample.bin/enc.bin/timestep.bin/output.bin +
//!                 per-stage dumps (<stage with . -> _>.bin)
//!   sdzig-validate vae <weights_dir> <oracle_vae_dir> <oracle_unet_or_none>
//!     weights_dir: dir with .safetensors
//!     oracle_vae_dir: dir with input.bin, moments.bin, quant_moments.bin,
//!                     latent.bin, decoded.bin + per-stage dumps
//!   (latent.bin is the SD1.5 posterior mode: moments[0:4])

const std = @import("std");
const sd = @import("sd");

const WeightSet = sd.weights.WeightSet;
const unet = sd.unet;
const vae = sd.vae;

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

fn compareSlice(
    name: []const u8,
    zd: []const f32,
    od: []const f32,
) void {
    const n2 = @min(zd.len, od.len);
    var max_abs: f32 = 0;
    var sum_abs: f32 = 0;
    for (0..n2) |i| {
        const d = @abs(zd[i] - od[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    const mean_abs = sum_abs / @as(f32, @floatFromInt(n2));
    std.debug.print("  {s: <28} n={d: >8} max_abs={d: >12.6} mean_abs={d: >12.6}\n", .{ name, n2, max_abs, mean_abs });
    std.debug.print("      zig  first5: ", .{});
    for (0..@min(5, zd.len)) |i| std.debug.print("{d:.6} ", .{zd[i]});
    std.debug.print("\n      orac first5: ", .{});
    for (0..@min(5, od.len)) |i| std.debug.print("{d:.6} ", .{od[i]});
    std.debug.print("\n", .{});
}

fn runUnet(alloc: std.mem.Allocator, io: std.Io, weights_dir: []const u8, oracle_dir: []const u8) !void {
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
        enc.shape[0],    enc.shape[1],    enc.shape[2],    timestep,
    });

    var scratch = unet.Scratch.init(alloc);
    defer scratch.deinit();

    const uw = try sd.pipeline.loadUnetWeightsPublic(&ws, alloc);

    const input = unet.UnetInput{
        .latent = sample.data,
        .shape = .{ .h = sample.shape[2], .w = sample.shape[3] },
        .timestep = timestep,
        .text_emb = enc.data,
        .text_seq = enc.shape[1],
    };
    const out = try alloc.alloc(f32, sample.data.len);

    // Capture intermediates for stage-by-stage comparison
    var cap = unet.Capture.init(alloc);
    defer cap.deinit();
    try unet.forwardWithCapturePublic(&scratch, uw, alloc, input, out, &cap);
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
        compareSlice(name, zd, od.data);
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

fn runVae(alloc: std.mem.Allocator, io: std.Io, weights_dir: []const u8, oracle_vae_dir: []const u8) !void {
    var ws = try WeightSet.loadDir(alloc, io, weights_dir);
    defer ws.deinit();

    const vw = try sd.pipeline.loadVaeWeightsPublic(&ws, alloc);

    var scratch = vae.Scratch.init(alloc);
    defer scratch.deinit();

    // ---- encode: input [3,H,W] -> moments [8,H/8,W/8] ----
    const input = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_vae_dir, "input.bin" }));
    const ih = input.shape[2];
    const iw = input.shape[3];
    std.debug.print("encode input: {d}x{d}x{d}x{d}\n", .{ input.shape[0], input.shape[1], ih, iw });

    const lh = ih / 8;
    const lw = iw / 8;
    const moments = try alloc.alloc(f32, 8 * lh * lw);
    var cap = vae.Capture.init(alloc);
    defer cap.deinit();
    try vae.encodeCap(&scratch, vw, input.data, ih, iw, moments, &cap);

    // Compare encode stages
    var cit = cap.map.iterator();
    while (cit.next()) |entry| {
        const name = entry.key_ptr.*;
        const zd = entry.value_ptr.*;
        const bin_name = try std.fmt.allocPrint(alloc, "{s}/{s}.bin", .{ oracle_vae_dir, name });
        const od = readF32File(io, alloc, bin_name) catch {
            std.debug.print("  {s}: (no oracle dump)\n", .{name});
            continue;
        };
        compareSlice(name, zd, od.data);
    }

    const orac_moments = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_vae_dir, "moments.bin" }));
    compareSlice("moments", moments, orac_moments.data);

    // ---- quant_conv: moments -> quant_moments ----
    const quant = try alloc.alloc(f32, 8 * lh * lw);
    try vae.quantConv(&scratch, vw, moments, lh, lw, quant);
    const orac_quant = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_vae_dir, "quant_moments.bin" }));
    compareSlice("quant_moments", quant, orac_quant.data);

    // ---- latent = quant_conv(moments)[0:4] (posterior mode, as in the
    //      diffusers SD pipeline: encode -> quant_conv -> latent_dist.mode)
    const latent = try alloc.alloc(f32, 4 * lh * lw);
    for (0..4) |c| {
        @memcpy(latent[c * lh * lw .. (c + 1) * lh * lw], quant[c * lh * lw .. (c + 1) * lh * lw]);
    }
    const orac_latent = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_vae_dir, "latent.bin" }));
    compareSlice("latent", latent, orac_latent.data);

    // ---- decode: latent/scale -> RGB [3, 8H, 8W] ----
    const scaled = try alloc.alloc(f32, latent.len);
    for (latent, 0..) |v, i| scaled[i] = v / vae.scaling_factor;
    const rgb = try alloc.alloc(f32, 3 * lh * 8 * lw * 8);
    try vae.decodeCap(&scratch, vw, scaled, lh, lw, rgb, &cap);

    // Compare decode stages
    cit = cap.map.iterator();
    while (cit.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.indexOf(u8, name, "enc_") != null) continue;
        const zd = entry.value_ptr.*;
        const bin_name = try std.fmt.allocPrint(alloc, "{s}/{s}.bin", .{ oracle_vae_dir, name });
        const od = readF32File(io, alloc, bin_name) catch {
            std.debug.print("  {s}: (no oracle dump)\n", .{name});
            continue;
        };
        compareSlice(name, zd, od.data);
    }

    const orac_dec = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_vae_dir, "decoded.bin" }));
    const n = @min(rgb.len, orac_dec.data.len);
    var max_abs: f32 = 0;
    var sum_abs: f32 = 0;
    for (0..n) |i| {
        const d = @abs(rgb[i] - orac_dec.data[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    std.debug.print("DECODE OUTPUT (n={d}):\n", .{n});
    std.debug.print("  max abs diff:  {d}\n", .{max_abs});
    std.debug.print("  mean abs diff: {d}\n", .{sum_abs / @as(f32, @floatFromInt(n))});
}

fn runTe(alloc: std.mem.Allocator, io: std.Io, weights_dir: []const u8, oracle_te_dir: []const u8) !void {
    var ws = try WeightSet.loadDir(alloc, io, weights_dir);
    defer ws.deinit();

    const ids_file = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_te_dir, "input_ids.bin" }));
    // input_ids are integers stored as f32; convert back
    const seq = ids_file.shape[1];
    const ids = try alloc.alloc(u32, seq);
    for (0..seq) |i| ids[i] = @intFromFloat(ids_file.data[i]);
    std.debug.print("te input: seq={d}\n", .{seq});

    var scratch = unet.Scratch.init(alloc);
    defer scratch.deinit();

    var tecap = sd.pipeline.TeCapture.init(alloc);
    defer tecap.deinit();
    const out = try sd.pipeline.textEncoderForwardCapturePublic(&scratch, &ws, ids, &tecap);

    // Per-layer comparison against oracle dumps
    var cit = tecap.map.iterator();
    while (cit.next()) |entry| {
        const name = entry.key_ptr.*;
        const zd = entry.value_ptr.*;
        const bin_name = try std.fmt.allocPrint(alloc, "{s}/{s}.bin", .{ oracle_te_dir, name });
        const od = readF32File(io, alloc, bin_name) catch {
            std.debug.print("  {s}: (no oracle dump)\n", .{name});
            continue;
        };
        compareSlice(name, zd, od.data);
    }

    const orac = try readF32File(io, alloc, try std.fs.path.join(alloc, &.{ oracle_te_dir, "output.bin" }));
    const n = @min(out.len, orac.data.len);
    var max_abs: f32 = 0;
    var sum_abs: f32 = 0;
    for (0..n) |i| {
        const d = @abs(out[i] - orac.data[i]);
        if (d > max_abs) max_abs = d;
        sum_abs += d;
    }
    std.debug.print("TE OUTPUT (n={d}):\n", .{n});
    std.debug.print("  max abs diff:  {d}\n", .{max_abs});
    std.debug.print("  mean abs diff: {d}\n", .{sum_abs / @as(f32, @floatFromInt(n))});
    std.debug.print("  zig  first5: ", .{});
    for (0..@min(5, out.len)) |i| std.debug.print("{d:.6} ", .{out[i]});
    std.debug.print("\n  orac first5: ", .{});
    for (0..@min(5, orac.data.len)) |i| std.debug.print("{d:.6} ", .{orac.data[i]});
    std.debug.print("\n", .{});

    // Per-token diff (dim=768) to localize divergence
    const dim = 768;
    std.debug.print("per-token max abs diff:\n", .{});
    var t: usize = 0;
    while (t < seq and (t + 1) * dim <= n) : (t += 1) {
        var tm: f32 = 0;
        for (t * dim..(t + 1) * dim) |i| {
            const d = @abs(out[i] - orac.data[i]);
            if (d > tm) tm = d;
        }
        if (tm > 0.01) std.debug.print("  token {d: >2}: {d:.6}\n", .{ t, tm });
    }
}

fn runTok(alloc: std.mem.Allocator, io: std.Io, vocab_path: []const u8, oracle_ids_path: []const u8, prompt: []const u8) !void {
    const content = try std.Io.Dir.cwd().readFileAlloc(io, vocab_path, alloc, .limited(64 * 1024 * 1024));
    var tok = try sd.tokenizer.Tokenizer.load(alloc, content);
    defer tok.deinit();

    // Read oracle input_ids (stored as f32, shape [1, 77])
    const ids_file = try readF32File(io, alloc, oracle_ids_path);
    const seq = ids_file.shape[1];
    const oracle_ids = try alloc.alloc(u32, seq);
    for (0..seq) |i| oracle_ids[i] = @intFromFloat(ids_file.data[i]);

    const zig_ids = try tok.encode(prompt);
    defer alloc.free(zig_ids);

    std.debug.print("prompt: {s}\n", .{prompt});
    std.debug.print("oracle ids (n={d}):\n", .{seq});
    for (oracle_ids) |id| std.debug.print("{d} ", .{id});
    std.debug.print("\nzig    ids (n={d}):\n", .{zig_ids.len});
    for (zig_ids) |id| std.debug.print("{d} ", .{id});
    std.debug.print("\n", .{});

    // Compare
    var mismatch: usize = 0;
    const n = @min(seq, zig_ids.len);
    for (0..n) |i| {
        if (oracle_ids[i] != zig_ids[i]) {
            if (mismatch < 10) std.debug.print("  token {d}: oracle={d} zig={d}\n", .{ i, oracle_ids[i], zig_ids[i] });
            mismatch += 1;
        }
    }
    std.debug.print("mismatches: {d}/{d}\n", .{ mismatch, n });
    if (mismatch != 0 or seq != zig_ids.len) return error.TokenMismatch;
}

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.page_allocator;
    const argv = init.args.vector;
    if (argv.len < 3) {
        std.debug.print("usage: sdzig-validate unet <weights_dir> <oracle_dir>\n", .{});
        std.debug.print("       sdzig-validate vae <weights_dir> <oracle_vae_dir>\n", .{});
        std.debug.print("       sdzig-validate te <weights_dir> <oracle_te_dir>\n", .{});
        std.process.exit(1);
    }
    const mode = std.mem.span(argv[1]);

    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    if (std.mem.eql(u8, mode, "unet")) {
        if (argv.len < 4) {
            std.debug.print("usage: sdzig-validate unet <weights_dir> <oracle_dir>\n", .{});
            std.process.exit(1);
        }
        try runUnet(alloc, io, std.mem.span(argv[2]), std.mem.span(argv[3]));
    } else if (std.mem.eql(u8, mode, "vae")) {
        if (argv.len < 4) {
            std.debug.print("usage: sdzig-validate vae <weights_dir> <oracle_vae_dir>\n", .{});
            std.process.exit(1);
        }
        try runVae(alloc, io, std.mem.span(argv[2]), std.mem.span(argv[3]));
    } else if (std.mem.eql(u8, mode, "te")) {
        if (argv.len < 4) {
            std.debug.print("usage: sdzig-validate te <weights_dir> <oracle_te_dir>\n", .{});
            std.process.exit(1);
        }
        try runTe(alloc, io, std.mem.span(argv[2]), std.mem.span(argv[3]));
    } else if (std.mem.eql(u8, mode, "tok")) {
        if (argv.len < 5) {
            std.debug.print("usage: sdzig-validate tok <vocab_path> <oracle_ids_path> <prompt>\n", .{});
            std.process.exit(1);
        }
        try runTok(alloc, io, std.mem.span(argv[2]), std.mem.span(argv[3]), std.mem.span(argv[4]));
    } else {
        std.debug.print("unknown mode: {s}\n", .{mode});
        std.process.exit(1);
    }
}
