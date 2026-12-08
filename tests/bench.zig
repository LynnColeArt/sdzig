//! Same-context end-to-end benchmark for the SD 1.5 four-step fixture.
const std = @import("std");
const sd = @import("sd");

pub fn main(init: std.process.Init.Minimal) !void {
    const args = init.args.vector;
    if (args.len != 4 and args.len != 5) {
        std.debug.print("usage: bench <weights-dir> <tokenizer> <initial-noise.f32> [absolute-plugin-path]\n", .{});
        return error.InvalidArguments;
    }
    const allocator = std.heap.page_allocator;
    var threaded = std.Io.Threaded.init(allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();
    sd.conv.setThreadCount(12);
    sd.pipeline.debug_init_latent_load_path = std.mem.span(args[3]);
    var ctx = try sd.Context.init(allocator, io, std.mem.span(args[1]), std.mem.span(args[2]));
    defer ctx.deinit();
    if (args.len == 5) try ctx.enableGpu(std.mem.span(args[4]));

    for ([_][]const u8{ "first", "repeat" }) |label| {
        const start = std.Io.Timestamp.now(io, .awake);
        const rgb = try ctx.text2img("a photo of an astronaut riding a horse on mars", .{
            .width = 256,
            .height = 256,
            .steps = 4,
            .seed = 42,
            .guidance_scale = 7.5,
        });
        defer allocator.free(rgb);
        const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
        std.debug.print("{s}: {d} ms, RGB8 hash {x}\n", .{ label, ms, std.hash.Wyhash.hash(0, rgb) });
    }
}
