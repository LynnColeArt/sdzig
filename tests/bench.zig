//! Times repeated SD 1.5 images on one context. Defaults to the 256×256 four-step fixture.
const std = @import("std");
const sd = @import("sd");

pub fn main(init: std.process.Init.Minimal) !void {
    const args = init.args.vector;
    if (args.len != 4 and args.len != 5 and args.len != 8 and args.len != 9) {
        std.debug.print("usage: bench <weights-dir> <tokenizer> <initial-noise.f32> [cpu|absolute-plugin-path [size steps runs [first.ppm]]]\n", .{});
        return error.InvalidArguments;
    }
    const allocator = std.heap.page_allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const threads = if (std.process.Environ.getPosix(init.environ, "SDZIG_THREADS")) |value|
        try std.fmt.parseInt(usize, value, 10)
    else
        12;
    if (threads == 0) return error.InvalidThreadCount;
    sd.conv.setThreadCount(threads);
    sd.pipeline.debug_init_latent_load_path = std.mem.span(args[3]);
    var ctx = try sd.Context.init(allocator, io, std.mem.span(args[1]), std.mem.span(args[2]));
    defer ctx.deinit();
    if (args.len >= 5 and !std.mem.eql(u8, std.mem.span(args[4]), "cpu")) try ctx.enableGpu(std.mem.span(args[4]));
    const size: usize = if (args.len >= 8) try std.fmt.parseInt(usize, std.mem.span(args[5]), 10) else 256;
    const steps: usize = if (args.len >= 8) try std.fmt.parseInt(usize, std.mem.span(args[6]), 10) else 4;
    const runs: usize = if (args.len >= 8) try std.fmt.parseInt(usize, std.mem.span(args[7]), 10) else 2;
    if (runs == 0) return error.InvalidRunCount;

    // Warm once, then toggle one residency feature in host/device/device/host order.
    const Mode = enum { normal, skips, up, prompt };
    var mode: Mode = .normal;
    inline for (.{ Mode.skips, Mode.up, Mode.prompt }, .{ "SDZIG_BENCH_SKIP_ABBA", "SDZIG_BENCH_UP_ABBA", "SDZIG_BENCH_KV_ABBA" }) |candidate, name| {
        if (std.process.Environ.getPosix(init.environ, name)) |value| {
            if (std.mem.eql(u8, value, "1")) {
                if (mode != .normal) return error.ConflictingBenchmarkModes;
                mode = candidate;
            }
        }
    }
    const up_ops = if (ctx.gpu) |gpu| gpu.up else null;
    const skip_ops = if (ctx.gpu) |gpu| gpu.skips else null;
    const prompt_branch = if (ctx.gpu) |gpu| gpu.prompt_branch else null;
    if (mode == .up and up_ops == null) return error.UpGraphUnavailable;
    if (mode == .prompt and prompt_branch == null) return error.PromptCacheUnavailable;
    if (mode != .normal and skip_ops == null) return error.SkipGraphUnavailable;
    for (0..runs) |i| {
        const host = i > 0 and (i % 4 == 1 or i % 4 == 0);
        if (mode != .normal) ctx.gpu.?.prompt_branch = if (mode == .prompt and !host) prompt_branch else null;
        if (mode == .skips) {
            ctx.gpu.?.up = null;
            ctx.gpu.?.skips = if (host) null else skip_ops;
        }
        if (mode == .up) ctx.gpu.?.up = if (host) null else up_ops;
        const start = std.Io.Timestamp.now(io, .awake);
        const rgb = try ctx.text2img("a photo of an astronaut riding a horse on mars", .{
            .width = size,
            .height = size,
            .steps = steps,
            .seed = 42,
            .guidance_scale = 7.5,
        });
        defer allocator.free(rgb);
        const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
        const label = if (i == 0) "first" else switch (mode) {
            .normal => "repeat",
            .skips => if (host) "host skips" else "device skips",
            .up => if (host) "host up" else "device up",
            .prompt => if (host) "upload K/V" else "reuse K/V",
        };
        std.debug.print("{s}: {d} ms, RGB8 hash {x}\n", .{ label, ms, std.hash.Wyhash.hash(0, rgb) });
        if (i == 0 and args.len == 9) try sd.pipeline.writePpm(io, allocator, std.mem.span(args[8]), rgb, size, size);
    }
}
