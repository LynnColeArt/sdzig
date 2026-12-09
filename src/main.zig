const std = @import("std");
const sd = @import("sd");

const Mode = enum { text2img, img2img, upscale, inpaint, controlnet };
const usage =
    \\Optional before any command: --sampler ddim|ddim_trailing|dpmpp
    \\sdzig controlnet <weights> <tokenizer> <prompt> <hint.ppm> <control-model-dir> <out.ppm> <scale> [steps] [seed] [cfg] [negative_prompt]
    \\sdzig <weights> <tokenizer> <prompt> [out.ppm] [steps] [width] [height] [seed] [cfg] [negative_prompt]
    \\sdzig img2img <weights> <tokenizer> <prompt> <source.ppm> <out.ppm> <strength> [steps] [seed] [cfg] [negative_prompt]
    \\sdzig upscale <weights> <tokenizer> <prompt> <source.ppm> <out.ppm> <width> <height> <strength> [steps] [seed] [cfg] [negative_prompt]
    \\sdzig inpaint <weights> <tokenizer> <prompt> <source.ppm> <mask.pgm> <out.ppm> <strength> [steps] [seed] [cfg] [negative_prompt]
;

pub fn main(init: std.process.Init.Minimal) !void {
    const alloc = std.heap.page_allocator;
    var argv = init.args.vector;
    var sampler: sd.sampler.Sampler = .ddim;
    if (argv.len > 1 and std.mem.eql(u8, std.mem.span(argv[1]), "--sampler")) {
        if (argv.len < 3) return error.MissingSampler;
        sampler = std.meta.stringToEnum(sd.sampler.Sampler, std.mem.span(argv[2])) orelse return error.InvalidSampler;
        argv = argv[2..];
    }
    const mode = if (argv.len > 1) std.meta.stringToEnum(Mode, std.mem.span(argv[1])) orelse Mode.text2img else Mode.text2img;
    const image_mode = mode != .text2img;
    const offset: usize = @intFromBool(image_mode);
    const steps_idx: usize = switch (mode) {
        .text2img => 5,
        .img2img => 8,
        .upscale => 10,
        .inpaint, .controlnet => 9,
    };
    if (argv.len < 4 or (image_mode and (argv.len < steps_idx or argv.len > steps_idx + 4))) {
        std.debug.print("{s}\n", .{usage});
        std.process.exit(1);
    }
    const weights_dir = std.mem.span(argv[1 + offset]);
    const vocab_path = std.mem.span(argv[2 + offset]);
    const prompt = std.mem.span(argv[3 + offset]);
    const out_path = switch (mode) {
        .text2img => if (argv.len > 4) std.mem.span(argv[4]) else "out.ppm",
        .img2img, .upscale => std.mem.span(argv[6]),
        .inpaint, .controlnet => std.mem.span(argv[7]),
    };
    const seed_idx = if (image_mode) steps_idx + 1 else 8;
    const steps = if (argv.len > steps_idx) (std.fmt.parseInt(usize, std.mem.span(argv[steps_idx]), 10) catch |err| if (image_mode) return err else 25) else 25;
    const seed = if (argv.len > seed_idx) (std.fmt.parseInt(u64, std.mem.span(argv[seed_idx]), 10) catch |err| if (image_mode) return err else 42) else 42;
    const guidance_scale = if (argv.len > seed_idx + 1) (std.fmt.parseFloat(f32, std.mem.span(argv[seed_idx + 1])) catch |err| if (image_mode) return err else 1.0) else 1.0;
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
    sd.pipeline.debug_masked_noise_load_path = std.process.Environ.getPosix(init.environ, "SDZIG_LOAD_MASKED_NOISE");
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
    const width = if (mode == .upscale) try std.fmt.parseInt(usize, std.mem.span(argv[7]), 10) else if (source) |im| im.width else if (argv.len > 6) std.fmt.parseInt(usize, std.mem.span(argv[6]), 10) catch 512 else 512;
    const height = if (mode == .upscale) try std.fmt.parseInt(usize, std.mem.span(argv[8]), 10) else if (source) |im| im.height else if (argv.len > 7) std.fmt.parseInt(usize, std.mem.span(argv[7]), 10) catch 512 else 512;
    var ctx = try sd.Context.init(alloc, io, weights_dir, vocab_path);
    defer ctx.deinit();
    if (std.process.Environ.getPosix(init.environ, "SDZIG_GPU_PLUGIN")) |path| try ctx.enableGpu(path);

    std.debug.print("generating: {s} ({d}x{d}, {d} steps, seed {d}, cfg {d})\n", .{ prompt, width, height, steps, seed, guidance_scale });
    const opts = sd.Text2ImgOptions{ .steps = steps, .sampler = sampler, .seed = seed, .width = width, .height = height, .guidance_scale = guidance_scale, .negative_prompt = negative_prompt };
    const image_opts = sd.Img2ImgOptions{ .generation = opts, .strength = if (image_mode and mode != .controlnet) try std.fmt.parseFloat(f64, std.mem.span(argv[steps_idx - 1])) else 1 };
    const img = switch (mode) {
        .text2img => try ctx.text2img(prompt, opts),
        .img2img => try ctx.img2img(prompt, source.?.pixels, image_opts),
        .upscale => try ctx.upscale(prompt, .{ .pixels = source.?.pixels, .width = source.?.width, .height = source.?.height }, image_opts),
        .controlnet => controlled: {
            const scale = try std.fmt.parseFloat(f32, std.mem.span(argv[8]));
            if (scale != 0) try ctx.loadControlNet(std.mem.span(argv[6]));
            break :controlled try ctx.control2img(prompt, source.?.pixels, scale, opts);
        },
        .inpaint => edit: {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, std.mem.span(argv[6]), alloc, .limited(4096 * 4096 + 65536));
            defer alloc.free(bytes);
            const mask = try sd.ppm.parse(bytes, true);
            if (mask.width != width or mask.height != height) return error.InvalidMaskDimensions;
            break :edit try ctx.inpaint(prompt, source.?.pixels, mask.pixels, image_opts);
        },
    };
    defer alloc.free(img);

    if (ctx.gpu) |gpu| std.debug.print("OpenCL logical operations (approximate): {d}\n", .{gpu.dispatches});
    try sd.pipeline.writePpm(io, alloc, out_path, img, width, height);
    std.debug.print("wrote {s}\n", .{out_path});
}
