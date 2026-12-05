//! sdzig demo application: text-to-image generation.
//!
//! A lightweight demo that exercises the public sdzig API.
//! Accepts a prompt as a command-line argument and generates an image.

const std = @import("std");
const sd = @import("sd");

fn printUsage() void {
    std.debug.print(
        \\sdzig-demo - Text-to-image generation demo
        \\
        \\Usage: sdzig-demo <weights-dir> <vocab-path> <prompt> [output.ppm]
        \\
        \\Examples:
        \\  sdzig-demo .ref/weights .ref/sd15_tokenizer/vocab_clip.txt "a cat"
        \\  sdzig-demo /path/to/weights /path/to/vocab.txt "a dog" dog.ppm
        \\
    , .{});
}

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.page_allocator;
    const argv = init.args.vector;
    
    if (argv.len < 4) {
        printUsage();
        std.process.exit(1);
    }
    
    const weights_dir = std.mem.span(argv[1]);
    const vocab_path = std.mem.span(argv[2]);
    const prompt = std.mem.span(argv[3]);
    const out_path = if (argv.len > 4) std.mem.span(argv[4]) else "output.ppm";
    
    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();
    
    std.debug.print("=== sdzig Demo ===\n\n", .{});
    std.debug.print("Loading model...\n", .{});
    
    const load_start = std.Io.Timestamp.now(io, .real);
    var ctx = try sd.Context.init(alloc, io, weights_dir, vocab_path);
    defer ctx.deinit();
    if (std.process.Environ.getPosix(init.environ, "SDZIG_GPU_PLUGIN")) |path| try ctx.enableGpu(path);
    
    const load_time = load_start.durationTo(std.Io.Timestamp.now(io, .real)).toMilliseconds();
    std.debug.print("Model loaded in {d}ms\n\n", .{load_time});
    
    std.debug.print("Generating image for prompt:\n", .{});
    std.debug.print("  \"{s}\"\n\n", .{prompt});
    
    const opts = sd.Text2ImgOptions{
        .width = 512,
        .height = 512,
        .steps = 25,
        .seed = 42,
        .guidance_scale = 7.5,
    };
    
    std.debug.print("Parameters:\n", .{});
    std.debug.print("  Resolution: {d}x{d}\n", .{ opts.width, opts.height });
    std.debug.print("  Steps: {d}\n", .{opts.steps});
    std.debug.print("  CFG Scale: {d:.1}\n", .{opts.guidance_scale});
    std.debug.print("  Seed: {d}\n\n", .{opts.seed});
    
    const gen_start = std.Io.Timestamp.now(io, .real);
    const img = try ctx.text2img(prompt, opts);
    defer alloc.free(img);
    
    const gen_time = gen_start.durationTo(std.Io.Timestamp.now(io, .real)).toMilliseconds();
    std.debug.print("Generation completed in {d}ms ({d:.1}s)\n\n", .{ 
        gen_time, 
        @as(f64, @floatFromInt(gen_time)) / 1000.0 
    });
    
    try sd.pipeline.writePpm(io, alloc, out_path, img, opts.width, opts.height);
    std.debug.print("Image saved to: {s}\n", .{out_path});
    
    // Print basic statistics
    std.debug.print("\n=== Image Statistics ===\n", .{});
    var sum: u64 = 0;
    var min_val: u8 = 255;
    var max_val: u8 = 0;
    for (img) |pixel| {
        sum += pixel;
        if (pixel < min_val) min_val = pixel;
        if (pixel > max_val) max_val = pixel;
    }
    const avg = @as(f64, @floatFromInt(sum)) / @as(f64, @floatFromInt(img.len));
    std.debug.print("Mean brightness: {d:.1}\n", .{avg});
    std.debug.print("Range: [{d}, {d}]\n", .{ min_val, max_val });
    std.debug.print("Total pixels: {d}\n", .{img.len / 3});
}