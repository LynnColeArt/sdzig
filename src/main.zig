//! sdzig CLI: text2img from a weights directory.
//! Usage: sdzig <weights-dir> <vocab.txt> <prompt> [out.ppm]

const std = @import("std");
const sd = @import("sd");

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.page_allocator;
    const argv = init.args.vector;
    if (argv.len < 4) {
        std.debug.print("usage: sdzig <weights-dir> <vocab.txt> <prompt> [out.ppm]\n", .{});
        std.process.exit(1);
    }
    const weights_dir = std.mem.span(argv[1]);
    const vocab_path = std.mem.span(argv[2]);
    const prompt = std.mem.span(argv[3]);
    const out_path = if (argv.len > 4) std.mem.span(argv[4]) else "out.ppm";

    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var ctx = try sd.Context.init(alloc, io, weights_dir, vocab_path);
    defer ctx.deinit();

    std.debug.print("generating: {s}\n", .{prompt});
    const img = try ctx.text2img(prompt, .{ .steps = 25, .seed = 42 });
    defer alloc.free(img);

    try sd.pipeline.writePpm(io, alloc, out_path, img, 512, 512);
    std.debug.print("wrote {s}\n", .{out_path});
}
