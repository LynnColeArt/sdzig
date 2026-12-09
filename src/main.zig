//! sdzig CLI: text2img from a weights directory.
//! Usage: sdzig <weights-dir> <vocab.txt> <prompt> [out.ppm] [steps] [width] [height] [seed] [guidance_scale] [negative_prompt]

const std = @import("std");
const sd = @import("sd");

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.page_allocator;
    const argv = init.args.vector;
    const image_mode = argv.len > 1 and std.mem.eql(u8, std.mem.span(argv[1]), "img2img");
    const offset: usize = @intFromBool(image_mode);
    if (argv.len < 4 or (image_mode and (argv.len < 8 or argv.len > 12))) {
        std.debug.print("usage: sdzig <weights-dir> <vocab.txt> <prompt> [out.ppm] [steps] [width] [height] [seed] [guidance_scale] [negative_prompt]\n       sdzig img2img <weights> <tokenizer> <prompt> <source.ppm> <out.ppm> <strength> [steps] [seed] [guidance_scale] [negative_prompt]\n", .{});
        std.process.exit(1);
    }
    const weights_dir = std.mem.span(argv[1 + offset]);
    const vocab_path = std.mem.span(argv[2 + offset]);
    const prompt = std.mem.span(argv[3 + offset]);
    const out_path = if (image_mode) std.mem.span(argv[6]) else if (argv.len > 4) std.mem.span(argv[4]) else "out.ppm";
    const steps_idx: usize = if (image_mode) 8 else 5;
    const seed_idx: usize = if (image_mode) 9 else 8;
    const steps = if (argv.len > steps_idx) try std.fmt.parseInt(usize, std.mem.span(argv[steps_idx]), 10) else 25;
    const seed = if (argv.len > seed_idx) try std.fmt.parseInt(u64, std.mem.span(argv[seed_idx]), 10) else 42;
    const guidance_scale = if (argv.len > seed_idx + 1) try std.fmt.parseFloat(f32, std.mem.span(argv[seed_idx + 1])) else 1.0;
    const negative_prompt: ?[]const u8 = if (argv.len > seed_idx + 2) std.mem.span(argv[seed_idx + 2]) else null;

    // Optional: SDZIG_DBG_LATENT=<path> dumps the post-DDIM latent to a file.
    if (std.process.Environ.getPosix(init.environ, "SDZIG_DBG_LATENT")) |env_val| {
        sd.pipeline.debug_latent_path = env_val;
    }
    // Optional: SDZIG_DBG_EMB=<path> dumps the text embedding to a file.
    if (std.process.Environ.getPosix(init.environ, "SDZIG_DBG_EMB")) |env_val| {
        sd.pipeline.debug_emb_path = env_val;
    }
    // Optional: SDZIG_DBG_INIT_LATENT=<path> dumps the initial noise latent.
    if (std.process.Environ.getPosix(init.environ, "SDZIG_DBG_INIT_LATENT")) |env_val| {
        sd.pipeline.debug_init_latent_path = env_val;
    }
    // Optional: SDZIG_LOAD_INIT_LATENT=<path> loads an external init latent.
    if (std.process.Environ.getPosix(init.environ, "SDZIG_LOAD_INIT_LATENT")) |env_val| {
        sd.pipeline.debug_init_latent_load_path = env_val;
    }
    // Optional: SDZIG_DBG_STEPS=<prefix> dumps per-step latent as <prefix>.<i>.bin.
    if (std.process.Environ.getPosix(init.environ, "SDZIG_DBG_STEPS")) |env_val| {
        sd.pipeline.debug_steps_path = env_val;
    }

    // Optional thread-count override: SDZIG_THREADS=<n> (0 or unset = auto).
    if (std.process.Environ.getPosix(init.environ, "SDZIG_THREADS")) |env_val| {
        if (std.fmt.parseInt(usize, env_val, 10)) |n| {
            sd.conv.setThreadCount(n);
        } else |_| {}
    }

    var threaded = std.Io.Threaded.init(alloc, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const source_data = if (image_mode) try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(argv[5]), alloc, .limited(4096 * 4096 * 3 + 65536)) else null;
    defer if (source_data) |data| alloc.free(data);
    const source = if (source_data) |data| try sd.ppm.parse(data, false) else null;
    const width = if (source) |im| im.width else if (argv.len > 6) try std.fmt.parseInt(usize, std.mem.span(argv[6]), 10) else 512;
    const height = if (source) |im| im.height else if (argv.len > 7) try std.fmt.parseInt(usize, std.mem.span(argv[7]), 10) else 512;
    var ctx = try sd.Context.init(alloc, io, weights_dir, vocab_path);
    defer ctx.deinit();
    if (std.process.Environ.getPosix(init.environ, "SDZIG_GPU_PLUGIN")) |path| try ctx.enableGpu(path);

    std.debug.print("generating: {s} ({d}x{d}, {d} steps, seed {d}, cfg {d})\n", .{ prompt, width, height, steps, seed, guidance_scale });
    const opts = sd.Text2ImgOptions{ .steps = steps, .seed = seed, .width = width, .height = height, .guidance_scale = guidance_scale, .negative_prompt = negative_prompt };
    const img = if (source) |im| try ctx.img2img(prompt, im.pixels, .{ .generation = opts, .strength = try std.fmt.parseFloat(f64, std.mem.span(argv[7])) }) else try ctx.text2img(prompt, opts);
    defer alloc.free(img);

    if (ctx.gpu) |gpu| std.debug.print("OpenCL dispatches: {d}\n", .{gpu.dispatches});
    try sd.pipeline.writePpm(io, alloc, out_path, img, width, height);
    std.debug.print("wrote {s}\n", .{out_path});
}
