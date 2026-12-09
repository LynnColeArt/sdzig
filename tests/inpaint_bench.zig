//! Real-weight nine-channel benchmark. The Python parity driver supplies fixtures.
const std = @import("std");
const sd = @import("sd");

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len != 10) return error.ExpectedModelTokenizerBackendSourceMaskOutputStepsStrengthRuns;
    const image = try sd.ppm.parse(try std.Io.Dir.cwd().readFileAlloc(init.io, args[4], arena, .limited(64 << 20)), false);
    const mask = try sd.ppm.parse(try std.Io.Dir.cwd().readFileAlloc(init.io, args[5], arena, .limited(20 << 20)), true);
    if (image.width != mask.width or image.height != mask.height) return error.InvalidMaskDimensions;
    const opts = sd.Img2ImgOptions{
        .strength = try std.fmt.parseFloat(f64, args[8]),
        .generation = .{ .width = image.width, .height = image.height, .steps = try std.fmt.parseInt(usize, args[7], 10), .seed = 73, .guidance_scale = 7.5, .negative_prompt = "blurry" },
    };
    const runs = try std.fmt.parseInt(usize, args[9], 10);
    const allocator = std.heap.page_allocator;
    sd.conv.setThreadCount(12);
    var ctx = try sd.Context.init(allocator, init.io, args[1], args[2]);
    defer ctx.deinit();
    if (!std.mem.eql(u8, args[3], "cpu")) try ctx.enableGpu(args[3]);
    try std.testing.expectError(error.InpaintMaskRequired, ctx.text2img("test", opts.generation));
    var first_hash: u64 = 0;
    for (0..runs) |i| {
        const start = std.Io.Timestamp.now(init.io, .awake);
        const rgb = try ctx.inpaint("a bronze eagle statue", image.pixels, mask.pixels, opts);
        const ms = start.durationTo(std.Io.Timestamp.now(init.io, .awake)).toMilliseconds();
        defer allocator.free(rgb);
        std.debug.print("image_ms {d}\n", .{ms});
        const hash = std.hash.Wyhash.hash(0, rgb);
        if (i == 0) {
            first_hash = hash;
            try sd.pipeline.writePpm(init.io, allocator, args[6], rgb, image.width, image.height);
        } else try std.testing.expectEqual(first_hash, hash);
    }
}
