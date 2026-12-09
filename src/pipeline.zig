//! SD 1.5 text- and image-conditioned diffusion pipelines.
//!
//! Context holds loaded weights + tokenizer + schedule. text2img():
//!   1. tokenize prompt (CLIP BPE, 77 tokens)
//!   2. text encoder forward -> [77, 768] embeddings
//!   3. Denoising loop: UNet noise prediction at each timestep
//!   4. VAE decode latent -> RGB
//!   5. scale/clamp -> u8
//!
//! Weight names follow the diffusers/HF SD1.5 checkpoint layout.

const std = @import("std");
const weights_mod = @import("weights.zig");
const tokenizer_mod = @import("tokenizer.zig");
const unet_mod = @import("unet.zig");
const vae_mod = @import("vae.zig");
const sampler_mod = @import("sampler.zig");
const controlnet = @import("controlnet.zig");
const math = @import("math.zig");

/// Progress callback signature. Called after each denoising step with:
///   - current_step: 0-indexed step number (0 to steps-1)
///   - total_steps: total number of steps
///   - user_data: opaque pointer passed through from options
/// Return true to continue generation, false to cancel.
pub const ProgressCallback = *const fn (
    current_step: usize,
    total_steps: usize,
    user_data: ?*anyopaque,
) callconv(.c) bool;

pub const Text2ImgOptions = struct {
    width: usize = 512,
    height: usize = 512,
    steps: usize = 25,
    sampler: sampler_mod.Sampler = .ddim,
    seed: u64 = 42,
    /// Classifier-free guidance scale. 1.0 = single UNet pass (no guidance);
    /// >1.0 runs the UNet twice per step (conditional + unconditional) and
    /// combines: eps = eps_uncond + scale * (eps_cond - eps_uncond).
    guidance_scale: f32 = 1.0,
    /// Negative prompt for classifier-free guidance. When null or empty, the
    /// unconditional pass uses the empty prompt (diffusers default). Set a
    /// non-empty string to steer away from specific content.
    negative_prompt: ?[]const u8 = null,
    /// Optional progress callback. Called after each denoising step. Return false
    /// from the callback to cancel generation early.
    progress_callback: ?ProgressCallback = null,
    /// Opaque user data passed to progress_callback.
    progress_user_data: ?*anyopaque = null,
};

pub const Img2ImgOptions = struct {
    generation: Text2ImgOptions = .{},
    strength: f64 = 0.75,
};

fn denoisingSteps(steps: usize, strength: f64) !usize {
    if (!std.math.isFinite(strength) or strength < 0 or strength > 1) return error.InvalidStrength;
    return @intFromFloat(@as(f64, @floatFromInt(steps)) * strength);
}

/// Optional path (set via SDZIG_DBG_LATENT) to dump the final denoised latent.
pub var debug_latent_path: ?[]const u8 = null;
/// Optional path (set via SDZIG_DBG_EMB) to dump the text embedding.
pub var debug_emb_path: ?[]const u8 = null;
/// Optional path (set via SDZIG_DBG_INIT_LATENT) to dump the initial noise.
pub var debug_init_latent_path: ?[]const u8 = null;
/// Optional path (set via SDZIG_LOAD_INIT_LATENT) to load an external init
/// latent (f32, length = latent_n) instead of generating from the seed.
pub var debug_init_latent_load_path: ?[]const u8 = null;
/// Optional validation draw for the dedicated masked-image VAE posterior.
pub var debug_masked_noise_load_path: ?[]const u8 = null;

fn loadNoise(io: std.Io, allocator: std.mem.Allocator, path: []const u8, dst: []f32) !void {
    const bytes = std.mem.sliceAsBytes(dst);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(bytes.len + 1));
    defer allocator.free(raw);
    if (raw.len != bytes.len) return error.InvalidLatent;
    @memcpy(bytes, raw);
}

/// Optional path prefix (set via SDZIG_DBG_STEPS) to dump per-step latent as
/// <prefix>.<i>.bin for each denoising step i.
pub var debug_steps_path: ?[]const u8 = null;

const ControlModel = struct {
    ws: weights_mod.WeightSet,
    encoder: unet_mod.Weights,
    heads: controlnet.Heads,
};
const ControlInput = struct { rgb: []const u8, scale: f32 };

pub const Context = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    ws: weights_mod.WeightSet,
    gpu: ?@import("gpu.zig").Backend = null,
    weight_arena: std.heap.ArenaAllocator,
    control: ?ControlModel = null,
    tok: tokenizer_mod.Tokenizer,
    schedule: sampler_mod.Schedule,

    /// Cached weight structures (loaded once, reused across generations).
    /// These hold pointers into ws.cache, so they remain valid as long as ws lives.
    cached_unet_weights: ?*unet_mod.Weights = null,
    cached_vae_weights: ?*const vae_mod.VaeWeights = null,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, weights_dir: []const u8, vocab_path: []const u8) !Context {
        const ws = try weights_mod.WeightSet.loadDir(allocator, io, weights_dir);
        errdefer {
            var w = ws;
            w.deinit();
        }
        const vocab_content = std.Io.Dir.cwd().readFileAlloc(io, vocab_path, allocator, .limited(64 * 1024 * 1024)) catch |err| {
            std.debug.print("pipeline: cannot read vocab {s}: {s}\n", .{ vocab_path, @errorName(err) });
            return err;
        };
        defer allocator.free(vocab_content);
        const tok = if (std.mem.endsWith(u8, vocab_path, ".json")) blk: {
            if (std.mem.eql(u8, std.fs.path.basename(vocab_path), "vocab.json")) {
                const path = try std.fs.path.join(allocator, &.{ std.fs.path.dirname(vocab_path) orelse ".", "merges.txt" });
                defer allocator.free(path);
                const merges = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
                defer allocator.free(merges);
                break :blk try tokenizer_mod.Tokenizer.loadJson(allocator, vocab_content, merges);
            }
            break :blk try tokenizer_mod.Tokenizer.loadJson(allocator, vocab_content, null);
        } else try tokenizer_mod.Tokenizer.load(allocator, vocab_content);
        errdefer {
            var t = tok;
            t.deinit();
        }
        return .{
            .allocator = allocator,
            .io = io,
            .ws = ws,
            .weight_arena = std.heap.ArenaAllocator.init(allocator),
            .tok = tok,
            .schedule = sampler_mod.Schedule.initScaledLinear(),
        };
    }

    /// Load the optional sdzig OpenCL plugin. Call between generations.
    pub fn enableGpu(self: *Context, plugin_path: []const u8) !void {
        const backend = try @import("gpu.zig").Backend.init(plugin_path);
        if (self.gpu) |*old| old.deinit();
        self.gpu = backend;
    }

    pub fn disableGpu(self: *Context) void {
        if (self.gpu) |*gpu| gpu.deinit();
        self.gpu = null;
    }

    pub fn deinit(self: *Context) void {
        self.disableGpu();
        if (self.control) |*model| model.ws.deinit();
        self.weight_arena.deinit();
        self.ws.deinit();
        self.tok.deinit();
        self.* = undefined;
    }

    /// Get or load UNet weights (cached after first call).
    fn getUnetWeights(self: *Context) !*unet_mod.Weights {
        if (self.cached_unet_weights) |uw| return uw;
        var temp = std.heap.ArenaAllocator.init(self.allocator);
        defer temp.deinit();
        const loaded = try loadUnetWeights(self, temp.allocator());
        const uw = try self.weight_arena.allocator().create(unet_mod.Weights);
        uw.* = loaded.*;
        self.cached_unet_weights = uw;
        return uw;
    }

    /// Get or load VAE weights (cached after first call).
    fn getVaeWeights(self: *Context) !*const vae_mod.VaeWeights {
        if (self.cached_vae_weights) |vw| return vw;
        var temp = std.heap.ArenaAllocator.init(self.allocator);
        defer temp.deinit();
        const loaded = try loadVaeWeights(self, temp.allocator());
        const vw = try self.weight_arena.allocator().create(vae_mod.VaeWeights);
        vw.* = loaded.*;
        self.cached_vae_weights = vw;
        return vw;
    }

    /// Tokenize + embed prompt through the CLIP text encoder.
    pub fn embedPrompt(self: *Context, scratch: *unet_mod.Scratch, prompt: []const u8) ![]f32 {
        const ids = try self.tok.encode(prompt);
        defer self.allocator.free(ids);
        return textEncoderForwardCap(scratch, &self.ws, ids, null, if (self.gpu) |*gpu| gpu else null);
    }

    fn retainEmbedding(self: *Context, prompt: []const u8, dest: std.mem.Allocator) ![]f32 {
        var encoder_scratch = unet_mod.Scratch.init(self.allocator);
        defer encoder_scratch.deinit();
        return dest.dupe(f32, try self.embedPrompt(&encoder_scratch, prompt));
    }

    /// Run the full pipeline. Returns owned RGB8 buffer (width*height*3).
    pub fn text2img(self: *Context, prompt: []const u8, opts: Text2ImgOptions) ![]u8 {
        return self.generate(prompt, opts, null, 1.0, null, null);
    }

    /// Load an RGB SD 1.5 ControlNet in Diffusers format for this context.
    pub fn loadControlNet(self: *Context, directory: []const u8) !void {
        if (self.control != null) return error.ControlNetAlreadyLoaded;
        var ws = try controlnet.open(self.allocator, self.io, directory, &self.ws);
        errdefer ws.deinit();
        var tmp = unet_mod.Scratch.init(self.allocator);
        defer tmp.deinit();
        const heads = try controlnet.Heads.load(&ws);
        // Reuse the encoder structure and executor. Only the down and mid
        // blocks run on this copy, and all their weights come from ControlNet.
        var encoder = (try self.getUnetWeights()).*;
        try loadEncoderWeights(&ws, tmp.allocator(), &encoder);
        self.control = .{ .ws = ws, .encoder = encoder, .heads = heads };
    }

    pub fn control2img(self: *Context, prompt: []const u8, conditioning_rgb: []const u8, scale: f32, opts: Text2ImgOptions) ![]u8 {
        return self.generate(prompt, opts, null, 1.0, null, .{ .rgb = conditioning_rgb, .scale = scale });
    }

    /// Source and result are tightly packed RGB8 at the generation dimensions.
    pub fn img2img(self: *Context, prompt: []const u8, rgb: []const u8, opts: Img2ImgOptions) ![]u8 {
        return self.generate(prompt, opts.generation, rgb, opts.strength, null, null);
    }

    /// Enlarge the source with bilinear interpolation and refine at the target dimensions.
    pub fn upscale(self: *Context, prompt: []const u8, source: @import("image.zig").RgbImage, opts: Img2ImgOptions) ![]u8 {
        const resized = try @import("image.zig").resize(self.allocator, source, opts.generation.width, opts.generation.height);
        defer self.allocator.free(resized);
        return self.img2img(prompt, resized, opts);
    }

    /// Base or dedicated nine-channel SD 1.5 inpainting. Mask values >= 128 select pixels to edit.
    pub fn inpaint(self: *Context, prompt: []const u8, rgb: []const u8, mask: []const u8, opts: Img2ImgOptions) ![]u8 {
        return self.generate(prompt, opts.generation, rgb, opts.strength, mask, null);
    }

    fn encodeImage(self: *Context, rgb: []const u8, mask: ?[]const u8, width: usize, height: usize, rng: *sampler_mod.Rng, latent: []f32) !void {
        const start = std.Io.Timestamp.now(self.io, .real);
        var enc = vae_mod.Scratch.init(self.allocator);
        defer enc.deinit();
        const pixels = try enc.allocator().alloc(f32, rgb.len);
        const plane = width * height;
        for (0..plane) |i| for (0..3) |c| {
            pixels[c * plane + i] = if (mask != null and mask.?[i] >= 128) 0 else @as(f32, @floatFromInt(rgb[i * 3 + c])) / 127.5 - 1;
        };
        const vw = try self.getVaeWeights();
        const moments = try enc.allocator().alloc(f32, 2 * latent.len);
        const quant = try enc.allocator().alloc(f32, moments.len);
        try vae_mod.encode(&enc, vw, pixels, height, width, moments);
        try vae_mod.quantConv(&enc, vw, moments, height / 8, width / 8, quant);
        if (mask != null and debug_masked_noise_load_path != null) {
            try loadNoise(self.io, self.allocator, debug_masked_noise_load_path.?, latent);
        } else sampler_mod.fillNoise(rng, latent);
        for (latent, quant[0..latent.len], quant[latent.len..]) |*x, mean, logvar| {
            const stddev = @exp(0.5 * std.math.clamp(logvar, -30, 20));
            x.* = (mean + x.* * stddev) * vae_mod.scaling_factor;
        }
        std.debug.print("[timing] vae encode: {d}ms\n", .{start.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds()});
    }

    fn generate(self: *Context, prompt: []const u8, opts: Text2ImgOptions, source: ?[]const u8, strength: f64, mask: ?[]const u8, control_input: ?ControlInput) ![]u8 {
        if (opts.steps == 0 or opts.steps >= sampler_mod.num_train_timesteps) return error.InvalidSteps;
        // The VAE downsamples by 8; width/height must be multiples of 8.
        if (opts.width == 0 or opts.width % 8 != 0) return error.InvalidResolution;
        if (opts.height == 0 or opts.height % 8 != 0) return error.InvalidResolution;
        if (opts.width > 4096 or opts.height > 4096) return error.InvalidResolution;
        if (!std.math.isFinite(opts.guidance_scale)) return error.InvalidGuidance;
        if (control_input) |c| {
            if (c.rgb.len != opts.width * opts.height * 3) return error.InvalidImageLength;
            if (!std.math.isFinite(c.scale) or c.scale < 0) return error.InvalidControlScale;
            if (c.scale != 0 and self.control == null) return error.ControlNetRequired;
        }
        const input_channels = try unetInputChannels(&self.ws);
        const dedicated = input_channels == 9;
        if (dedicated and mask == null) return error.InpaintMaskRequired;
        const active_steps = try denoisingSteps(opts.steps, strength);
        if (source) |rgb| {
            if (rgb.len != opts.width * opts.height * 3) return error.InvalidImageLength;
            if (mask) |m| {
                if (m.len != rgb.len / 3) return error.InvalidMaskLength;
                if (std.mem.max(u8, m) < 128) return self.allocator.dupe(u8, rgb);
            }
            if (active_steps == 0) return self.allocator.dupe(u8, rgb);
        }
        const backend = @import("gpu.zig");
        const previous = backend.active;
        backend.active = if (self.gpu) |*gpu| gpu else null;
        defer backend.active = previous;
        if (self.gpu) |*gpu| gpu.failed = false;
        const t_start = std.Io.Timestamp.now(self.io, .real);
        var scratch = unet_mod.Scratch.init(self.allocator);
        defer scratch.deinit();
        const alloc = scratch.allocator();

        const lw = self.widthHeight(opts);
        const latent_h = lw.height / 8;
        const latent_w = lw.width / 8;
        const latent_n = 4 * latent_h * latent_w;

        // Keep only the final embedding across sampling steps.
        const text_emb = try self.retainEmbedding(prompt, alloc);
        if (debug_emb_path) |dbg_path| {
            const df = try std.Io.Dir.cwd().createFile(self.io, dbg_path, .{});
            defer df.close(self.io);
            try df.writeStreamingAll(self.io, std.mem.sliceAsBytes(text_emb));
            std.debug.print("[dbg] dumped embedding to {s}\n", .{dbg_path});
        }
        std.debug.print("[timing] text encoder: {d}ms\n", .{t_start.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds()});

        // 2. initial noise. The UNet operates on the SCALED latent space
        // (latent * vae.scaling_factor). diffusers initializes the denoising
        // latent as randn * scheduler.init_noise_sigma, and DDIM's
        // init_noise_sigma is 1.0 — i.e. plain standard normal, NOT multiplied
        // by the VAE scaling factor. The VAE scaling_factor (0.18215) is applied
        // only at the encode/decode boundary (see step 5 below).
        const scaling_factor: f32 = vae_mod.scaling_factor;
        var rng = sampler_mod.Rng.init(opts.seed);
        // The first four planes are also the sampler state. The other five
        // planes of a dedicated inpainting input are constant across steps.
        const model_input = try alloc.alloc(f32, input_channels * latent_h * latent_w);
        const x = model_input[0..latent_n];
        const first_index = opts.steps - active_steps;
        const clean = if (source != null and !(dedicated and strength == 1)) init: {
            const z = try alloc.alloc(f32, latent_n);
            try self.encodeImage(source.?, null, opts.width, opts.height, &rng, z);
            break :init z;
        } else null;
        // Preserve the RNG position of the subsequent masked-image posterior
        // even when a validation run overrides scheduler noise.
        if (debug_init_latent_load_path == null or dedicated) sampler_mod.fillNoise(&rng, x);
        if (debug_init_latent_load_path) |load_path| {
            // Validation hook: load an externally-provided init latent (raw f32,
            // length latent_n) instead of generating from the seed. Used to
            // compare against an oracle with identical starting noise.
            try loadNoise(self.io, self.allocator, load_path, x);
        }
        if (dedicated) {
            const plane = latent_h * latent_w;
            const mask_plane = model_input[latent_n..][0..plane];
            fillMaskPlane(mask_plane, mask.?, opts.width);
            try self.encodeImage(source.?, mask, opts.width, opts.height, &rng, model_input[latent_n + plane ..]);
        }
        const blend_mask = if (dedicated) null else mask;
        const original_noise = if (blend_mask != null) try alloc.dupe(f32, x) else null;
        // Any selected pixel activates its 8x8 latent cell. Restore protected
        // RGB pixels after decoding, including cells that cross the mask edge.
        const latent_mask = if (blend_mask) |m| build: {
            const cells = try alloc.alloc(bool, latent_w * latent_h);
            @memset(cells, false);
            for (m, 0..) |v, p| if (v >= 128) {
                cells[(p / opts.width / 8) * latent_w + (p % opts.width / 8)] = true;
            };
            break :build cells;
        } else null;
        if (clean) |z| {
            const alpha = self.schedule.alphas_cumprod[opts.sampler.timestep(opts.steps, first_index)];
            for (x, z) |*v, orig| v.* = @sqrt(alpha) * orig + @sqrt(1 - alpha) * v.*;
        }
        if (debug_init_latent_path) |dbg_path| {
            const df = try std.Io.Dir.cwd().createFile(self.io, dbg_path, .{});
            defer df.close(self.io);
            try df.writeStreamingAll(self.io, std.mem.sliceAsBytes(x));
        }

        // 3. load UNet weights (cached in Context after first call)
        const t1 = std.Io.Timestamp.now(self.io, .real);
        const uw = try self.getUnetWeights();
        std.debug.print("[timing] unet weights: {d}ms\n", .{t1.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds()});
        const t2 = std.Io.Timestamp.now(self.io, .real);

        // 4. Denoising loop. A fresh scratch per step keeps peak memory at one
        // step's intermediates and avoids arena growth across steps; the
        // reset cost is negligible next to a forward pass.
        //
        // Classifier-free guidance (scale > 1): run the UNet twice per step,
        // once with the prompt embedding and once with the empty-prompt
        // embedding, then combine eps = eps_uncond + scale*(eps_cond - eps_uncond).
        // The unconditional embedding is constant across steps, so it is
        // computed once (and its cross-attention K/V cache stays warm).
        const use_cfg = opts.guidance_scale > 1.0;
        var uncond_emb: ?[]f32 = null;
        if (use_cfg) {
            // diffusers: negative_prompt defaults to "" when not provided.
            const neg = opts.negative_prompt orelse "";
            uncond_emb = try self.retainEmbedding(neg, alloc);
        }
        var dpmpp: ?sampler_mod.DpmppHistory = if (opts.sampler == .dpmpp)
            .{ .previous_x0 = try alloc.alloc(f32, latent_n) }
        else
            null;
        const hint = if (control_input != null and control_input.?.scale != 0)
            try self.control.?.heads.encode(self.allocator, control_input.?.rgb, opts.height, opts.width)
        else
            null;
        defer if (hint) |v| self.allocator.free(v);
        const out_buf = try alloc.alloc(f32, latent_n);
        const eps_uncond = try alloc.alloc(f32, latent_n);
        var i: usize = 0;
        while (i < active_steps) : (i += 1) {
            const index = first_index + i;
            const t_idx = opts.sampler.timestep(opts.steps, index);
            const next_t = if (index + 1 < opts.steps) opts.sampler.timestep(opts.steps, index + 1) else null;
            const ts = std.Io.Timestamp.now(self.io, .real);
            var input = unet_mod.UnetInput{
                .latent = model_input,
                .shape = .{ .h = latent_h, .w = latent_w },
                .timestep = @floatFromInt(t_idx),
                .text_emb = text_emb,
                .text_seq = tokenizer_mod.Tokenizer.context_length,
            };
            if (hint) |encoded| {
                const model = &self.control.?;
                const branches: usize = if (use_cfg) 2 else 1;
                for (0..branches) |branch| {
                    var step_scratch = unet_mod.Scratch.init(self.allocator);
                    defer step_scratch.deinit();
                    if (branch == 1) input.text_emb = uncond_emb.?;
                    try unet_mod.forwardControlled(&step_scratch, uw, &model.encoder, &model.heads, encoded, control_input.?.scale, self.weight_arena.allocator(), input, if (branch == 0) out_buf else eps_uncond);
                }
            } else if (use_cfg) {
                try unet_mod.forwardGuided(self.allocator, uw, self.weight_arena.allocator(), input, uncond_emb.?, out_buf, eps_uncond);
            } else {
                var step_scratch = unet_mod.Scratch.init(self.allocator);
                defer step_scratch.deinit();
                try unet_mod.forward(&step_scratch, uw, self.weight_arena.allocator(), input, out_buf);
            }
            if (use_cfg) for (out_buf, eps_uncond) |*ec, eu| {
                ec.* = eu + opts.guidance_scale * (ec.* - eu);
            };
            std.debug.print("[timing] unet step {d}: {d}ms\n", .{ i, ts.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds() });
            if (self.gpu) |gpu| if (gpu.failed) return error.GpuDispatchFailed;
            if (dpmpp) |*history| {
                history.step(&self.schedule, x, out_buf, t_idx, next_t);
            } else {
                // Diffusers DDIM advances by the floored stride even on a
                // trailing grid, where consecutive timesteps can differ by one more.
                const stride = sampler_mod.num_train_timesteps / opts.steps;
                const prev_t = if (t_idx >= stride) t_idx - stride else sampler_mod.num_train_timesteps;
                sampler_mod.ddimStep(&self.schedule, x, out_buf, t_idx, prev_t, x);
            }
            if (latent_mask) |cells| {
                const alpha = if (next_t) |t| self.schedule.alphas_cumprod[t] else 1;
                for (x, clean.?, original_noise.?, 0..) |*v, orig, noise, j| {
                    if (!cells[j % cells.len]) v.* = @sqrt(alpha) * orig + @sqrt(1 - alpha) * noise;
                }
            }
            if (debug_steps_path) |dbg_path| {
                const sp = try std.fmt.allocPrint(self.allocator, "{s}.{d}.bin", .{ dbg_path, i });
                defer self.allocator.free(sp);
                const df = try std.Io.Dir.cwd().createFile(self.io, sp, .{});
                defer df.close(self.io);
                try df.writeStreamingAll(self.io, std.mem.sliceAsBytes(x));
            }
            // Progress callback: allow GUI to update and support cancellation.
            if (opts.progress_callback) |cb| {
                const current = backend.active;
                backend.active = null;
                defer backend.active = current;
                const should_continue = cb(i, active_steps, opts.progress_user_data);
                if (!should_continue) {
                    std.debug.print("[info] generation cancelled at step {d}/{d}\n", .{ i + 1, active_steps });
                    return error.Cancelled;
                }
            }
        }
        std.debug.print("[timing] {s} total: {d}ms\n", .{ if (dpmpp != null) "dpmpp" else "ddimer", t2.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds() });
        if (debug_latent_path) |dbg_path| {
            const df = try std.Io.Dir.cwd().createFile(self.io, dbg_path, .{});
            defer df.close(self.io);
            try df.writeStreamingAll(self.io, std.mem.sliceAsBytes(x));
            std.debug.print("[dbg] dumped latent to {s}\n", .{dbg_path});
        }
        const t3 = std.Io.Timestamp.now(self.io, .real);

        // 5. VAE decode (undo latent scaling first; weights cached in Context)
        const vw = try self.getVaeWeights();
        const x_unscaled = try alloc.alloc(f32, latent_n);
        for (x, 0..) |v, idx| x_unscaled[idx] = v / scaling_factor;
        const rgb = try alloc.alloc(f32, 3 * lw.width * lw.height);
        try vae_mod.decode(&scratch, vw, x_unscaled, latent_h, latent_w, rgb);
        std.debug.print("[timing] vae decode: {d}ms\n", .{t3.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds()});
        std.debug.print("[timing] TOTAL: {d}ms\n", .{t_start.durationTo(std.Io.Timestamp.now(self.io, .real)).toMilliseconds()});

        if (self.gpu) |gpu| if (gpu.failed) return error.GpuDispatchFailed;

        // 6. scale to u8 (SD VAE output is roughly [-1, 1]).
        // vae.decode emits channel-planar CHW [3, H, W]; PPM/PNG want
        // pixel-interleaved HWC [H, W, 3]. Transpose while converting so the
        // channels land in the right pixel slots (writing CHW flat as HWC
        // scrambles the image into a tiled artifact).
        const out = try self.allocator.alloc(u8, lw.width * lw.height * 3);
        const plane = lw.width * lw.height;
        for (0..plane) |p| {
            for (0..3) |c| {
                const v = rgb[c * plane + p];
                const clamped = @max(-1.0, @min(1.0, v));
                out[p * 3 + c] = @intFromFloat(@round((clamped + 1.0) * 127.5));
            }
        }
        if (mask) |m| for (m, 0..) |v, p| {
            if (v < 128) @memcpy(out[p * 3 ..][0..3], source.?[p * 3 ..][0..3]);
        };
        return out;
    }

    fn widthHeight(self: *Context, opts: Text2ImgOptions) struct { width: usize, height: usize } {
        _ = self;
        return .{ .width = opts.width, .height = opts.height };
    }
};

fn loadResnetWeights(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator, prefix: []const u8) !unet_mod.ResnetW {
    const gn1_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm1.weight", .{prefix}));
    const gn1_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm1.bias", .{prefix}));
    // conv_shortcut is optional (only present when in_channels != out_channels)
    const sc_w = try ws.getOptional(try std.fmt.allocPrint(alloc, "{s}.conv_shortcut.weight", .{prefix}));
    const sc_b = try ws.getOptional(try std.fmt.allocPrint(alloc, "{s}.conv_shortcut.bias", .{prefix}));
    return .{
        .conv1_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv1.weight", .{prefix})),
        .conv1_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv1.bias", .{prefix})),
        .gn1_w = gn1_w,
        .gn1_b = gn1_b,
        .conv2_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv2.weight", .{prefix})),
        .conv2_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv2.bias", .{prefix})),
        .gn2_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.weight", .{prefix})),
        .gn2_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.bias", .{prefix})),
        .temb_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.time_emb_proj.weight", .{prefix})),
        .temb_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.time_emb_proj.bias", .{prefix})),
        .shortcut_w = sc_w,
        .shortcut_b = sc_b,
    };
}

fn loadAttnWeights(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator, prefix: []const u8) !unet_mod.AttnW {
    const tb = try std.fmt.allocPrint(alloc, "{s}.transformer_blocks.0", .{prefix});
    return .{
        .norm_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm.weight", .{prefix})),
        .norm_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm.bias", .{prefix})),
        .proj_in_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.proj_in.weight", .{prefix})),
        .proj_in_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.proj_in.bias", .{prefix})),
        .proj_out_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.proj_out.weight", .{prefix})),
        .proj_out_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.proj_out.bias", .{prefix})),
        .ln1_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm1.weight", .{tb})),
        .ln1_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm1.bias", .{tb})),
        .ln2_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.weight", .{tb})),
        .ln2_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.bias", .{tb})),
        .ln3_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm3.weight", .{tb})),
        .ln3_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm3.bias", .{tb})),
        // attn1 (self): to_q/k/v have NO bias; to_out.0 has weight+bias
        .a1_q = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_q.weight", .{tb})),
        .a1_k = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_k.weight", .{tb})),
        .a1_v = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_v.weight", .{tb})),
        .a1_out_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_out.0.weight", .{tb})),
        .a1_out_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_out.0.bias", .{tb})),
        // attn2 (cross): same, no q/k/v bias
        .a2_q = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_q.weight", .{tb})),
        .a2_k = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_k.weight", .{tb})),
        .a2_v = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_v.weight", .{tb})),
        .a2_out_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_out.0.weight", .{tb})),
        .a2_out_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_out.0.bias", .{tb})),
        // FF (GEGLU): ff.net.0.proj [2*inner, dim], ff.net.2 [dim, inner]
        .ff_proj_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.ff.net.0.proj.weight", .{tb})),
        .ff_proj_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.ff.net.0.proj.bias", .{tb})),
        .ff_out_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.ff.net.2.weight", .{tb})),
        .ff_out_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.ff.net.2.bias", .{tb})),
    };
}

fn loadUnetWeights(ctx: *Context, alloc: std.mem.Allocator) !*unet_mod.Weights {
    return loadUnetWeightsPublic(&ctx.ws, alloc);
}

/// Public loader used by the validation harness (and potentially embedders).
pub fn loadUnetWeightsPublic(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator) !*unet_mod.Weights {
    return loadUnetWeightsImpl(ws, alloc);
}

// Match Diffusers' nearest-neighbor downsampling of the binary mask.
fn fillMaskPlane(out: []f32, mask: []const u8, width: usize) void {
    const latent_width = width / 8;
    for (out, 0..) |*v, i| {
        const p = i / latent_width * 8 * width + i % latent_width * 8;
        v.* = if (mask[p] >= 128) 1 else 0;
    }
}

fn unetInputChannels(ws: *const weights_mod.WeightSet) !usize {
    for (ws.readers.items) |*reader| {
        if (reader.get("conv_in.weight")) |tensor| {
            const shape = tensor.shape;
            if (shape.len != 4 or shape[0] != 320 or shape[2] != 3 or shape[3] != 3 or
                (shape[1] != 4 and shape[1] != 9)) return error.UnsupportedUnetInput;
            return @intCast(shape[1]);
        }
    }
    return error.TensorNotFound;
}

fn loadEncoderWeights(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator, uw_mut: *unet_mod.Weights) !void {
    uw_mut.input_channels = try unetInputChannels(ws);
    uw_mut.conv_in_w = try ws.get("conv_in.weight");
    uw_mut.conv_in_b = try ws.get("conv_in.bias");
    uw_mut.time_linear1_w = try ws.get("time_embedding.linear_1.weight");
    uw_mut.time_linear1_b = try ws.get("time_embedding.linear_1.bias");
    uw_mut.time_linear2_w = try ws.get("time_embedding.linear_2.weight");
    uw_mut.time_linear2_b = try ws.get("time_embedding.linear_2.bias");
    // down blocks: 4 blocks x 2 resnets; attention on blocks 0..2
    for (0..4) |b| {
        for (0..2) |rn| {
            const prefix = try std.fmt.allocPrint(alloc, "down_blocks.{d}.resnets.{d}", .{ b, rn });
            uw_mut.down_resnets[b][rn] = try loadResnetWeights(ws, alloc, prefix);
        }
        if (b < 3) {
            for (0..2) |an| {
                const aprefix = try std.fmt.allocPrint(alloc, "down_blocks.{d}.attentions.{d}", .{ b, an });
                uw_mut.down_attn[b][an] = try loadAttnWeights(ws, alloc, aprefix);
            }
            // downsampler: down_blocks.{b}.downsamplers.0.conv
            uw_mut.downsample_w[b] = try ws.get(try std.fmt.allocPrint(alloc, "down_blocks.{d}.downsamplers.0.conv.weight", .{b}));
            uw_mut.downsample_b[b] = try ws.get(try std.fmt.allocPrint(alloc, "down_blocks.{d}.downsamplers.0.conv.bias", .{b}));
        }
    }

    // mid block: resnets.{0,1}, attentions.0
    for (0..2) |rn| {
        const prefix = try std.fmt.allocPrint(alloc, "mid_block.resnets.{d}", .{rn});
        uw_mut.mid_resnets[rn] = try loadResnetWeights(ws, alloc, prefix);
    }
    uw_mut.mid_attn = try loadAttnWeights(ws, alloc, "mid_block.attentions.0");
}

fn loadUnetWeightsImpl(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator) !*unet_mod.Weights {
    var uw_mut = try alloc.create(unet_mod.Weights);
    uw_mut.* = .{
        .conv_in_w = undefined,
        .conv_in_b = undefined,
        .conv_out_w = try ws.get("conv_out.weight"),
        .conv_out_b = try ws.get("conv_out.bias"),
        .conv_norm_w = try ws.get("conv_norm_out.weight"),
        .conv_norm_b = try ws.get("conv_norm_out.bias"),
        // time embedding: linear_1 (256->1280), linear_2 (1280->1280). No time_proj.
        .time_linear1_w = undefined,
        .time_linear1_b = undefined,
        .time_linear2_w = undefined,
        .time_linear2_b = undefined,
        .down_resnets = undefined,
        .down_attn = undefined,
        .downsample_w = undefined,
        .downsample_b = undefined,
        .mid_resnets = undefined,
        .mid_attn = undefined,
        .up_resnets = undefined,
        .up_attn = undefined,
        .upsample_w = undefined,
        .upsample_b = undefined,
    };

    try loadEncoderWeights(ws, alloc, uw_mut);

    // up blocks: 4 blocks x 3 resnets; attention on blocks 1..3 (after every resnet);
    // upsampler on blocks 0..2
    for (0..4) |ub| {
        for (0..3) |rn| {
            const prefix = try std.fmt.allocPrint(alloc, "up_blocks.{d}.resnets.{d}", .{ ub, rn });
            uw_mut.up_resnets[ub][rn] = try loadResnetWeights(ws, alloc, prefix);
        }
        if (ub >= 1) {
            for (0..3) |an| {
                const aprefix = try std.fmt.allocPrint(alloc, "up_blocks.{d}.attentions.{d}", .{ ub, an });
                uw_mut.up_attn[ub - 1][an] = try loadAttnWeights(ws, alloc, aprefix);
            }
        }
        if (ub < 3) {
            uw_mut.upsample_w[ub] = try ws.get(try std.fmt.allocPrint(alloc, "up_blocks.{d}.upsamplers.0.conv.weight", .{ub}));
            uw_mut.upsample_b[ub] = try ws.get(try std.fmt.allocPrint(alloc, "up_blocks.{d}.upsamplers.0.conv.bias", .{ub}));
        }
    }

    return uw_mut;
}

fn loadResnetWeightsVae(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator, prefix: []const u8) !vae_mod.ResnetW {
    return .{
        .conv1_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv1.weight", .{prefix})),
        .conv1_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv1.bias", .{prefix})),
        .gn1_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm1.weight", .{prefix})),
        .gn1_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm1.bias", .{prefix})),
        .conv2_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv2.weight", .{prefix})),
        .conv2_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.conv2.bias", .{prefix})),
        .gn2_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.weight", .{prefix})),
        .gn2_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.bias", .{prefix})),
        .shortcut_w = try ws.getOptional(try std.fmt.allocPrint(alloc, "{s}.conv_shortcut.weight", .{prefix})),
        .shortcut_b = try ws.getOptional(try std.fmt.allocPrint(alloc, "{s}.conv_shortcut.bias", .{prefix})),
    };
}

fn vaeProjection(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator, prefix: []const u8, old_suffix: []const u8, new_suffix: []const u8) ![]f32 {
    const legacy = try std.fmt.allocPrint(alloc, "{s}.{s}", .{ prefix, old_suffix });
    defer alloc.free(legacy);
    if (try ws.getOptional(legacy)) |tensor| return tensor;
    const current = try std.fmt.allocPrint(alloc, "{s}.{s}", .{ prefix, new_suffix });
    defer alloc.free(current);
    return ws.get(current);
}

fn loadAttnWeightsVae(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator, prefix: []const u8) !vae_mod.AttnW {
    return .{
        .gn_w = try ws.get(try std.fmt.allocPrint(alloc, "{s}.group_norm.weight", .{prefix})),
        .gn_b = try ws.get(try std.fmt.allocPrint(alloc, "{s}.group_norm.bias", .{prefix})),
        .q_w = try vaeProjection(ws, alloc, prefix, "query.weight", "to_q.weight"),
        .q_b = try vaeProjection(ws, alloc, prefix, "query.bias", "to_q.bias"),
        .k_w = try vaeProjection(ws, alloc, prefix, "key.weight", "to_k.weight"),
        .k_b = try vaeProjection(ws, alloc, prefix, "key.bias", "to_k.bias"),
        .v_w = try vaeProjection(ws, alloc, prefix, "value.weight", "to_v.weight"),
        .v_b = try vaeProjection(ws, alloc, prefix, "value.bias", "to_v.bias"),
        .proj_w = try vaeProjection(ws, alloc, prefix, "proj_attn.weight", "to_out.0.weight"),
        .proj_b = try vaeProjection(ws, alloc, prefix, "proj_attn.bias", "to_out.0.bias"),
    };
}

pub fn loadVaeWeightsPublic(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator) !*const vae_mod.VaeWeights {
    return loadVaeWeightsImpl(ws, alloc);
}

fn loadVaeWeights(ctx: *Context, alloc: std.mem.Allocator) !*const vae_mod.VaeWeights {
    return loadVaeWeightsImpl(&ctx.ws, alloc);
}

fn loadVaeWeightsImpl(ws: *weights_mod.WeightSet, alloc: std.mem.Allocator) !*const vae_mod.VaeWeights {
    var vw_mut = try alloc.create(vae_mod.VaeWeights);
    vw_mut.* = .{
        .enc_conv_in_w = try ws.get("encoder.conv_in.weight"),
        .enc_conv_in_b = try ws.get("encoder.conv_in.bias"),
        .enc_resnets = undefined,
        .enc_ds_w = undefined,
        .enc_ds_b = undefined,
        .enc_mid_resnets = undefined,
        .enc_mid_attn = try loadAttnWeightsVae(ws, alloc, "encoder.mid_block.attentions.0"),
        .enc_norm_out_w = try ws.get("encoder.conv_norm_out.weight"),
        .enc_norm_out_b = try ws.get("encoder.conv_norm_out.bias"),
        .enc_conv_out_w = try ws.get("encoder.conv_out.weight"),
        .enc_conv_out_b = try ws.get("encoder.conv_out.bias"),
        .quant_conv_w = try ws.get("quant_conv.weight"),
        .quant_conv_b = try ws.get("quant_conv.bias"),
        .post_quant_conv_w = try ws.get("post_quant_conv.weight"),
        .post_quant_conv_b = try ws.get("post_quant_conv.bias"),
        .dec_conv_in_w = try ws.get("decoder.conv_in.weight"),
        .dec_conv_in_b = try ws.get("decoder.conv_in.bias"),
        .dec_mid_resnets = undefined,
        .dec_mid_attn = try loadAttnWeightsVae(ws, alloc, "decoder.mid_block.attentions.0"),
        .dec_resnets = undefined,
        .dec_up_w = undefined,
        .dec_up_b = undefined,
        .dec_norm_out_w = try ws.get("decoder.conv_norm_out.weight"),
        .dec_norm_out_b = try ws.get("decoder.conv_norm_out.bias"),
        .dec_conv_out_w = try ws.get("decoder.conv_out.weight"),
        .dec_conv_out_b = try ws.get("decoder.conv_out.bias"),
    };

    // encoder down blocks: 4 x 2 resnets (conv_shortcut optional)
    for (0..4) |b| {
        for (0..2) |rn| {
            vw_mut.enc_resnets[b][rn] = try loadResnetWeightsVae(ws, alloc, try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.resnets.{d}", .{ b, rn }));
        }
        if (b < 3) {
            vw_mut.enc_ds_w[b] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.downsamplers.0.conv.weight", .{b}));
            vw_mut.enc_ds_b[b] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.downsamplers.0.conv.bias", .{b}));
        } else {
            vw_mut.enc_ds_w[b] = &[_]f32{};
            vw_mut.enc_ds_b[b] = &[_]f32{};
        }
    }
    // encoder mid: 2 resnets
    for (0..2) |rn| {
        vw_mut.enc_mid_resnets[rn] = try loadResnetWeightsVae(ws, alloc, try std.fmt.allocPrint(alloc, "encoder.mid_block.resnets.{d}", .{rn}));
    }

    // decoder up blocks: 4 x 3 resnets (conv_shortcut optional)
    for (0..4) |ub| {
        for (0..3) |rn| {
            vw_mut.dec_resnets[ub][rn] = try loadResnetWeightsVae(ws, alloc, try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.resnets.{d}", .{ ub, rn }));
        }
        if (ub < 3) {
            vw_mut.dec_up_w[ub] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.upsamplers.0.conv.weight", .{ub}));
            vw_mut.dec_up_b[ub] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.upsamplers.0.conv.bias", .{ub}));
        } else {
            vw_mut.dec_up_w[ub] = &[_]f32{};
            vw_mut.dec_up_b[ub] = &[_]f32{};
        }
    }
    // decoder mid: 2 resnets
    for (0..2) |rn| {
        vw_mut.dec_mid_resnets[rn] = try loadResnetWeightsVae(ws, alloc, try std.fmt.allocPrint(alloc, "decoder.mid_block.resnets.{d}", .{rn}));
    }

    return vw_mut;
}

/// CLIP ViT-L/14 text encoder forward: token+pos embedding -> 12 transformer
/// layers -> final layer norm -> [77, 768].
pub fn textEncoderForwardPublic(scratch: *unet_mod.Scratch, ws: *weights_mod.WeightSet, token_ids: []const u32) ![]f32 {
    return textEncoderForwardCap(scratch, ws, token_ids, null, null);
}

pub fn textEncoderForwardCapturePublic(scratch: *unet_mod.Scratch, ws: *weights_mod.WeightSet, token_ids: []const u32, cap: *TeCapture) ![]f32 {
    return textEncoderForwardCap(scratch, ws, token_ids, cap, null);
}

/// Optional per-layer capture for validation: records each layer output and
/// the final norm output under keys "layer.0".."layer.11", "final_ln".
pub const TeCapture = struct {
    map: std.StringHashMap([]const f32),
    allocator: std.mem.Allocator,
    pub fn init(allocator: std.mem.Allocator) TeCapture {
        return .{ .map = std.StringHashMap([]const f32).init(allocator), .allocator = allocator };
    }
    pub fn deinit(self: *TeCapture) void {
        var it = self.map.valueIterator();
        while (it.next()) |v| self.allocator.free(v.*);
        self.map.deinit();
    }
    pub fn record(self: *TeCapture, name: []const u8, data: []const f32) !void {
        const copy = try self.allocator.dupe(f32, data);
        try self.map.put(try self.allocator.dupe(u8, name), copy);
    }
};

fn clipProjection(gpu: ?*@import("gpu.zig").Backend, out: []f32, input: []const f32, seq: usize, depth: usize, channels: usize, weights: []const f32, bias: []const f32) !void {
    if (gpu) |g| if (g.clip_projection) |dispatch| {
        switch (dispatch(g.handle, input.ptr, weights.ptr, bias.ptr, out.ptr, @intCast(seq), @intCast(depth), @intCast(channels))) {
            0 => {
                g.dispatches += 1;
                return;
            },
            1 => {}, // Unsupported shape, optional kernel or insufficient resources.
            else => return error.GpuDispatchFailed,
        }
    };
    @import("projection.zig").rows(.scalar, out, input, seq, depth, channels, weights, bias);
}

fn textEncoderForwardCap(scratch: *unet_mod.Scratch, ws: *weights_mod.WeightSet, token_ids: []const u32, cap: ?*TeCapture, gpu: ?*@import("gpu.zig").Backend) ![]f32 {
    const alloc = scratch.allocator();
    const seq = token_ids.len;
    const dim = 768;
    const layers = 12;
    const vocab_size = 49408;

    const tok_w = try ws.get("text_model.embeddings.token_embedding.weight"); // [49408, 768]
    const pos_w = try ws.get("text_model.embeddings.position_embedding.weight"); // [77, 768]
    const ln_final_w = try ws.get("text_model.final_layer_norm.weight");
    const ln_final_b = try ws.get("text_model.final_layer_norm.bias");
    if (ln_final_w.len != dim or ln_final_b.len != dim) return error.InvalidClipWeights;

    var x = try scratch.allocator().alloc(f32, seq * dim);
    for (0..seq) |s| {
        const id = token_ids[s];
        if (id >= vocab_size) {
            @memset(x[s * dim .. (s + 1) * dim], 0);
            continue;
        }
        for (0..dim) |d| {
            x[s * dim + d] = tok_w[id * dim + d] + pos_w[s * dim + d];
        }
    }
    if (cap) |c| try c.record("embeddings", x);

    var layer_weights: [layers]@import("gpu.zig").ClipLayerWeights = undefined;
    for (&layer_weights, 0..) |*layer, l| {
        const prefix = try std.fmt.allocPrint(scratch.allocator(), "text_model.encoder.layers.{d}", .{l});
        const ln1_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.layer_norm1.weight", .{prefix}));
        const ln1_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.layer_norm1.bias", .{prefix}));
        const q_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.q_proj.weight", .{prefix}));
        const q_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.q_proj.bias", .{prefix}));
        const k_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.k_proj.weight", .{prefix}));
        const k_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.k_proj.bias", .{prefix}));
        const v_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.v_proj.weight", .{prefix}));
        const v_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.v_proj.bias", .{prefix}));
        const proj_w = try ws.getOptional(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.out_proj.weight", .{prefix})) orelse
            try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.dense.weight", .{prefix}));
        const proj_b = try ws.getOptional(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.out_proj.bias", .{prefix})) orelse
            try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.dense.bias", .{prefix}));
        const ln2_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.layer_norm2.weight", .{prefix}));
        const ln2_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.layer_norm2.bias", .{prefix}));
        // CLIP MLP: diffusers/transformers use fc1/fc2; some exports use dense_h_to_4h
        const fc1_w = try ws.getOptional(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.fc1.weight", .{prefix})) orelse
            try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.dense_h_to_4h.weight", .{prefix}));
        const fc1_b = try ws.getOptional(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.fc1.bias", .{prefix})) orelse
            try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.dense_h_to_4h.bias", .{prefix}));
        const fc2_w = try ws.getOptional(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.fc2.weight", .{prefix})) orelse
            try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.dense_4h_to_h.weight", .{prefix}));
        const fc2_b = try ws.getOptional(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.fc2.bias", .{prefix})) orelse
            try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.mlp.dense_4h_to_h.bias", .{prefix}));

        layer.* = .{
            .ln1 = try .init(ln1_w, ln1_b),
            .q = try .init(q_w, q_b),
            .k = try .init(k_w, k_b),
            .v = try .init(v_w, v_b),
            .proj = try .init(proj_w, proj_b),
            .ln2 = try .init(ln2_w, ln2_b),
            .fc1 = try .init(fc1_w, fc1_b),
            .fc2 = try .init(fc2_w, fc2_b),
        };
    }

    const result = try alloc.alloc(f32, seq * dim);
    if (cap == null and seq == 77) {
        if (gpu) |g| if (g.clip_encode) |encode| {
            switch (encode(g.handle, x.ptr, result.ptr, &layer_weights, ln_final_w.ptr, ln_final_b.ptr)) {
                0 => {
                    g.dispatches += 1;
                    return result;
                },
                1 => {}, // Recompute from the untouched host token embeddings.
                else => return error.GpuDispatchFailed,
            }
        };
    }
    for (&layer_weights, 0..) |*layer, l| {
        // layernorm1
        const xn = try scratch.allocator().alloc(f32, seq * dim);
        layerNorm(x, xn, seq, dim, layer.ln1.weight, layer.ln1.bias);
        if (cap) |c| if (l == 0) try c.record("L0.ln1", xn);
        // separate q/k/v projections (diffusers CLIPTextModel)
        const q_out = try scratch.allocator().alloc(f32, seq * dim);
        const k_out = try scratch.allocator().alloc(f32, seq * dim);
        const v_out = try scratch.allocator().alloc(f32, seq * dim);
        try clipProjection(gpu, q_out, xn, seq, dim, dim, layer.q.weight, layer.q.bias);
        try clipProjection(gpu, k_out, xn, seq, dim, dim, layer.k.weight, layer.k.bias);
        try clipProjection(gpu, v_out, xn, seq, dim, dim, layer.v.weight, layer.v.bias);
        if (cap) |c| {
            if (l == 0) {
                try c.record("L0.q", q_out);
                try c.record("L0.k", k_out);
                try c.record("L0.v", v_out);
            }
        }
        // attention per head (12 heads, dim 64)
        const heads = 12;
        const head_dim = dim / heads;
        const attn_out = try scratch.allocator().alloc(f32, seq * dim);
        const scores = try scratch.allocator().alloc(f32, seq);
        for (0..heads) |h_i| {
            const off = h_i * head_dim;
            for (0..seq) |s| {
                // The causal mask gives future tokens zero weight.
                const causal = scores[0 .. s + 1];
                for (causal, 0..) |*score, j| {
                    var dot: f32 = 0;
                    for (0..head_dim) |d| dot += q_out[s * dim + off + d] * k_out[j * dim + off + d];
                    score.* = dot / @sqrt(@as(f32, @floatFromInt(head_dim)));
                }
                math.softmaxRow(causal);
                // Walk contiguous value channels, preserving key order for each sum.
                var sums = [_]f32{0} ** head_dim;
                for (causal, 0..) |weight, j| {
                    const values = v_out[j * dim + off ..][0..head_dim];
                    for (&sums, values) |*sum, value| sum.* += weight * value;
                }
                @memcpy(attn_out[s * dim + off ..][0..head_dim], &sums);
            }
        }
        if (cap) |c| if (l == 0) try c.record("L0.att", attn_out);
        // proj + residual
        const proj = try scratch.allocator().alloc(f32, seq * dim);
        try clipProjection(gpu, proj, attn_out, seq, dim, dim, layer.proj.weight, layer.proj.bias);
        for (proj, x) |*value, residual| value.* += residual;
        if (cap) |c| {
            if (l == 0) try c.record("L0.proj_res", proj);
        }
        // layernorm2 + MLP
        const xn2 = try scratch.allocator().alloc(f32, seq * dim);
        layerNorm(proj, xn2, seq, dim, layer.ln2.weight, layer.ln2.bias);
        if (cap) |c| if (l == 0) try c.record("L0.ln2", xn2);
        const hidden = try scratch.allocator().alloc(f32, seq * 4 * dim);
        try clipProjection(gpu, hidden, xn2, seq, dim, 4 * dim, layer.fc1.weight, layer.fc1.bias);
        for (hidden) |*value| value.* /= 1.0 + @exp(-1.702 * value.*);
        if (cap) |c| if (l == 0) try c.record("L0.mlp1", hidden);
        const out = try scratch.allocator().alloc(f32, seq * dim);
        try clipProjection(gpu, out, hidden, seq, 4 * dim, dim, layer.fc2.weight, layer.fc2.bias);
        for (out, proj) |*value, residual| value.* += residual;
        if (cap) |c| if (l == 0) try c.record("L0.mlp2_res", out);
        x = out;
        if (cap) |c| try c.record(try std.fmt.allocPrint(alloc, "layer.{d}", .{l}), x);
    }

    // final layer norm
    layerNorm(x, result, seq, dim, ln_final_w, ln_final_b);
    if (cap) |c| try c.record("final_ln", result);
    return result;
}

fn layerNorm(x: []const f32, out: []f32, seq: usize, dim: usize, weight: []const f32, bias: []const f32) void {
    for (0..seq) |s| {
        var mean: f32 = 0;
        for (0..dim) |d| mean += x[s * dim + d];
        mean /= @as(f32, @floatFromInt(dim));
        var varsum: f32 = 0;
        for (0..dim) |d| {
            const dd = x[s * dim + d] - mean;
            varsum += dd * dd;
        }
        const inv = 1.0 / @sqrt(varsum / @as(f32, @floatFromInt(dim)) + 1e-5);
        for (0..dim) |d| {
            out[s * dim + d] = (x[s * dim + d] - mean) * inv * weight[d] + bias[d];
        }
    }
}

/// Write RGB8 buffer as a P6 PPM file.
pub fn writePpm(io: std.Io, allocator: std.mem.Allocator, path: []const u8, rgb: []const u8, width: usize, height: usize) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    const header = try std.fmt.allocPrint(allocator, "P6\n{d} {d}\n255\n", .{ width, height });
    defer allocator.free(header);
    var buf = std.array_list.Managed(u8).init(allocator);
    defer buf.deinit();
    try buf.appendSlice(header);
    try buf.appendSlice(rgb);
    try file.writeStreamingAll(io, buf.items);
}

test "reject invalid sampling options before loading model weights" {
    var ctx: Context = undefined;
    for ([_]usize{ 0, 1000, 1001 }) |steps| {
        try std.testing.expectError(error.InvalidSteps, ctx.text2img("test", .{ .steps = steps }));
    }
    for ([_]usize{ 0, 63, 4104 }) |dimension| {
        try std.testing.expectError(error.InvalidResolution, ctx.text2img("test", .{ .width = dimension }));
        try std.testing.expectError(error.InvalidResolution, ctx.text2img("test", .{ .height = dimension }));
    }
    try std.testing.expectError(error.InvalidGuidance, ctx.text2img("test", .{ .guidance_scale = std.math.nan(f32) }));
}

test "image strength selects a suffix of the full schedule" {
    try std.testing.expectEqual(0, try denoisingSteps(4, 0.24));
    try std.testing.expectEqual(1, try denoisingSteps(4, 0.25));
    try std.testing.expectEqual(4, try denoisingSteps(4, 1));
    for ([_]f64{ -0.1, 1.1, std.math.nan(f64), std.math.inf(f64) }) |s|
        try std.testing.expectError(error.InvalidStrength, denoisingSteps(4, s));
}

test "dedicated latent mask samples the top left pixel of each 8x8 cell" {
    var mask = [_]u8{0} ** (16 * 16);
    mask[1] = 255;
    mask[8] = 128;
    mask[8 * 16] = 127;
    mask[8 * 16 + 8] = 255;
    var out: [4]f32 = undefined;
    fillMaskPlane(&out, &mask, 16);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 0, 1 }, &out);
}
