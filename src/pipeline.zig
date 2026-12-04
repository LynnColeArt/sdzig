//! End-to-end text→image pipeline.
//!
//! Context holds loaded weights + tokenizer + schedule. text2img():
//!   1. tokenize prompt (CLIP BPE, 77 tokens)
//!   2. text encoder forward -> [77, 768] embeddings
//!   3. DDIM loop: UNet noise prediction at each timestep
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
const math = @import("math.zig");

pub const Text2ImgOptions = struct {
    width: usize = 512,
    height: usize = 512,
    steps: usize = 25,
    seed: u64 = 42,
    guidance_scale: f32 = 1.0, // v1: single pass (CFG requires double UNet cost)
};

pub const Context = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    ws: weights_mod.WeightSet,
    tok: tokenizer_mod.Tokenizer,
    schedule: sampler_mod.Schedule,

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
        const tok = try tokenizer_mod.Tokenizer.load(allocator, vocab_content);
        errdefer {
            var t = tok;
            t.deinit();
        }
        return .{
            .allocator = allocator,
            .io = io,
            .ws = ws,
            .tok = tok,
            .schedule = sampler_mod.Schedule.initScaledLinear(),
        };
    }

    pub fn deinit(self: *Context) void {
        self.ws.deinit();
        self.tok.deinit();
        self.* = undefined;
    }

    /// Tokenize + embed prompt through the CLIP text encoder.
    fn embedPrompt(self: *Context, scratch: *unet_mod.Scratch, prompt: []const u8) ![]f32 {
        const ids = try self.tok.encode(prompt);
        defer self.allocator.free(ids);
        return textEncoderForward(scratch, &self.ws, ids);
    }

    /// Run the full pipeline. Returns owned RGB8 buffer (width*height*3).
    pub fn text2img(self: *Context, prompt: []const u8, opts: Text2ImgOptions) ![]u8 {
        if (opts.steps == 0) return error.InvalidSteps;
        var scratch = unet_mod.Scratch.init(self.allocator);
        defer scratch.deinit();
        const alloc = scratch.allocator();

        const lw = self.widthHeight(opts);
        const latent_h = lw.height / 8;
        const latent_w = lw.width / 8;
        const latent_n = 4 * latent_h * latent_w;

        // 1. text embeddings
        const text_emb = try self.embedPrompt(&scratch, prompt);

        // 2. initial noise (SD1.5 VAE latents are scaled by ~0.18215 in
        // diffusers; the UNet operates on scaled latents)
        const scaling_factor: f32 = 0.18215;
        var rng = sampler_mod.Rng.init(opts.seed);
        const x = try alloc.alloc(f32, latent_n);
        sampler_mod.fillNoise(&rng, x);
        for (x) |*v| v.* *= scaling_factor;

        // 3. load UNet weights
        const uw = try loadUnetWeights(self, alloc);

        // 4. DDIM loop
        const step_dt = @as(f32, @floatFromInt(sampler_mod.num_train_timesteps)) / @as(f32, @floatFromInt(opts.steps));
        var t_f: f32 = @floatFromInt(sampler_mod.num_train_timesteps - 1);
        const out_buf = try alloc.alloc(f32, latent_n);
        var i: usize = 0;
        while (i < opts.steps) : (i += 1) {
            const t_idx: usize = @intFromFloat(@min(@as(f32, @floatFromInt(sampler_mod.num_train_timesteps - 1)), @max(0, t_f)));
            const input = unet_mod.UnetInput{
                .latent = x,
                .timestep = t_f,
                .text_emb = text_emb,
                .text_seq = tokenizer_mod.Tokenizer.context_length,
            };
            try unet_mod.forward(&scratch, uw, input, out_buf);
            sampler_mod.ddimStep(&self.schedule, x, out_buf, t_idx, x);
            t_f -= step_dt;
        }

        // 5. VAE decode (undo latent scaling first)
        const vw = try loadVaeWeights(self, alloc);
        const x_unscaled = try alloc.alloc(f32, latent_n);
        for (x, 0..) |v, idx| x_unscaled[idx] = v / scaling_factor;
        const rgb = try alloc.alloc(f32, 3 * lw.width * lw.height);
        try vae_mod.decode(&scratch, vw, x_unscaled, latent_h, latent_w, rgb);

        // 6. scale to u8 (SD VAE output is roughly [-1, 1])
        const out = try self.allocator.alloc(u8, lw.width * lw.height * 3);
        for (rgb, 0..) |v, idx| {
            const clamped = @max(-1.0, @min(1.0, v));
            out[idx] = @intFromFloat(@round((clamped + 1.0) * 127.5));
        }
        return out;
    }

    fn widthHeight(self: *Context, opts: Text2ImgOptions) struct { width: usize, height: usize } {
        _ = self;
        return .{ .width = opts.width, .height = opts.height };
    }
};

fn loadUnetWeights(ctx: *Context, alloc: std.mem.Allocator) !*const unet_mod.Weights {
    const ws = &ctx.ws;
    var uw_mut = try alloc.create(unet_mod.Weights);
    uw_mut.* = .{
        .conv_in_w = try ws.get("conv_in.weight"),
        .conv_in_b = try ws.get("conv_in.bias"),
        .down_res_w = undefined,
        .down_res_b = undefined,
        .down_gn_w = undefined,
        .down_gn_b = undefined,
        .downsample_w = undefined,
        .downsample_b = undefined,
        .attn_to_q = undefined,
        .attn_to_k = undefined,
        .attn_to_v = undefined,
        .attn_to_out = undefined,
        .attn_to_qb = undefined,
        .attn_to_kb = undefined,
        .attn_to_vb = undefined,
        .attn_to_ob = undefined,
        .attn_norm_w = undefined,
        .attn_norm_b = undefined,
        .xattn_to_q = undefined,
        .xattn_to_k = undefined,
        .xattn_to_v = undefined,
        .xattn_to_out = undefined,
        .xattn_to_qb = undefined,
        .xattn_to_kb = undefined,
        .xattn_to_vb = undefined,
        .xattn_to_ob = undefined,
        .xattn_norm_w = undefined,
        .xattn_norm_b = undefined,
        .mid_res_w = undefined,
        .mid_res_b = undefined,
        .mid_gn_w = undefined,
        .mid_gn_b = undefined,
        .mid_attn1_q = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_q.weight"),
        .mid_attn1_k = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_k.weight"),
        .mid_attn1_v = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_v.weight"),
        .mid_attn1_out = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0.weight"),
        .mid_attn1_qb = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_q.bias"),
        .mid_attn1_kb = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_k.bias"),
        .mid_attn1_vb = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_v.bias"),
        .mid_attn1_ob = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0.bias"),
        .mid_attn2_q = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_q.weight"),
        .mid_attn2_k = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight"),
        .mid_attn2_v = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_v.weight"),
        .mid_attn2_out = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0.weight"),
        .mid_attn2_qb = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_q.bias"),
        .mid_attn2_kb = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_k.bias"),
        .mid_attn2_vb = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_v.bias"),
        .mid_attn2_ob = try ws.get("mid_block.attentions.0.transformer_blocks.0.attn2.to_out.0.bias"),
        .mid_attn_norm_w = try ws.get("mid_block.attentions.0.transformer_blocks.0.norm.weight"),
        .mid_attn_norm_b = try ws.get("mid_block.attentions.0.transformer_blocks.0.norm.bias"),
        .up_res_w = undefined,
        .up_res_b = undefined,
        .up_gn_w = undefined,
        .up_gn_b = undefined,
        .up_attn_to_q = undefined,
        .up_attn_to_k = undefined,
        .up_attn_to_v = undefined,
        .up_attn_to_out = undefined,
        .up_attn_to_qb = undefined,
        .up_attn_to_kb = undefined,
        .up_attn_to_vb = undefined,
        .up_attn_to_ob = undefined,
        .up_attn_norm_w = undefined,
        .up_attn_norm_b = undefined,
        .up_xattn_to_q = undefined,
        .up_xattn_to_k = undefined,
        .up_xattn_to_v = undefined,
        .up_xattn_to_out = undefined,
        .up_xattn_to_qb = undefined,
        .up_xattn_to_kb = undefined,
        .up_xattn_to_vb = undefined,
        .up_xattn_to_ob = undefined,
        .up_xattn_norm_w = undefined,
        .up_xattn_norm_b = undefined,
        .conv_out_w = try ws.get("conv_out.weight"),
        .conv_out_b = try ws.get("conv_out.bias"),
        // Final GroupNorm before conv_out. Name varies between checkpoint
        // variants; fail loudly if absent (empty weights would panic in
        // groupNormInPlace).
        .conv_norm_w = try ws.getOptional("conv_norm.weight") orelse
            try ws.getOptional("group_norm.weight") orelse return error.MissingConvNorm,
        .conv_norm_b = try ws.getOptional("conv_norm.bias") orelse
            try ws.getOptional("group_norm.bias") orelse return error.MissingConvNorm,
        .time_linear1_w = try ws.get("time_embedding.linear_1.weight"),
        .time_linear1_b = try ws.get("time_embedding.linear_1.bias"),
        .time_linear2_w = try ws.get("time_embedding.linear_2.weight"),
        .time_linear2_b = try ws.get("time_embedding.linear_2.bias"),
        .time_proj_w = try ws.get("time_proj.weight"),
        .time_proj_b = try ws.get("time_proj.bias"),
    };

    // down blocks: 4 blocks x 2 resnets x 2 convs
    for (0..4) |b| {
        for (0..2) |rn| {
            for (0..2) |cv| {
                const wname = try std.fmt.allocPrint(alloc, "down_blocks.{d}.resnets.{d}.conv{s}.weight", .{ b, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                const bname = try std.fmt.allocPrint(alloc, "down_blocks.{d}.resnets.{d}.conv{s}.bias", .{ b, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                uw_mut.down_res_w[b][rn][cv] = try ws.get(wname);
                uw_mut.down_res_b[b][rn][cv] = try ws.get(bname);
                const gn1 = try std.fmt.allocPrint(alloc, "down_blocks.{d}.resnets.{d}.norm{s}.weight", .{ b, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                const gn1b = try std.fmt.allocPrint(alloc, "down_blocks.{d}.resnets.{d}.norm{s}.bias", .{ b, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                uw_mut.down_gn_w[b][rn][cv] = try ws.get(gn1);
                uw_mut.down_gn_b[b][rn][cv] = try ws.get(gn1b);
            }
        }
        // downsample conv for blocks 1..3 (block 0 has none)
        if (b > 0) {
            uw_mut.downsample_w[b] = try ws.get(try std.fmt.allocPrint(alloc, "down_blocks.{d}.downsample.conv.weight", .{b}));
            uw_mut.downsample_b[b] = try ws.get(try std.fmt.allocPrint(alloc, "down_blocks.{d}.downsample.conv.bias", .{b}));
        } else {
            uw_mut.downsample_w[b] = &[_]f32{};
            uw_mut.downsample_b[b] = &[_]f32{};
        }
        // attention for blocks 1..3
        if (b >= 1) {
            const prefix = try std.fmt.allocPrint(alloc, "down_blocks.{d}.attentions.0.transformer_blocks.0", .{b});
            uw_mut.attn_to_q[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_q.weight", .{prefix}));
            uw_mut.attn_to_k[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_k.weight", .{prefix}));
            uw_mut.attn_to_v[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_v.weight", .{prefix}));
            uw_mut.attn_to_out[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_out.0.weight", .{prefix}));
            uw_mut.attn_to_qb[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_q.bias", .{prefix}));
            uw_mut.attn_to_kb[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_k.bias", .{prefix}));
            uw_mut.attn_to_vb[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_v.bias", .{prefix}));
            uw_mut.attn_to_ob[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_out.0.bias", .{prefix}));
            uw_mut.attn_norm_w[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm.weight", .{prefix}));
            uw_mut.attn_norm_b[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm.bias", .{prefix}));
            // cross-attention (attn2)
            uw_mut.xattn_to_q[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_q.weight", .{prefix}));
            uw_mut.xattn_to_k[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_k.weight", .{prefix}));
            uw_mut.xattn_to_v[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_v.weight", .{prefix}));
            uw_mut.xattn_to_out[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_out.0.weight", .{prefix}));
            uw_mut.xattn_to_qb[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_q.bias", .{prefix}));
            uw_mut.xattn_to_kb[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_k.bias", .{prefix}));
            uw_mut.xattn_to_vb[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_v.bias", .{prefix}));
            uw_mut.xattn_to_ob[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_out.0.bias", .{prefix}));
            uw_mut.xattn_norm_w[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.weight", .{prefix}));
            uw_mut.xattn_norm_b[b] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.bias", .{prefix}));
        } else {
            uw_mut.attn_to_q[b] = &[_]f32{};
            uw_mut.attn_to_k[b] = &[_]f32{};
            uw_mut.attn_to_v[b] = &[_]f32{};
            uw_mut.attn_to_out[b] = &[_]f32{};
            uw_mut.attn_to_qb[b] = &[_]f32{};
            uw_mut.attn_to_kb[b] = &[_]f32{};
            uw_mut.attn_to_vb[b] = &[_]f32{};
            uw_mut.attn_to_ob[b] = &[_]f32{};
            uw_mut.attn_norm_w[b] = &[_]f32{};
            uw_mut.attn_norm_b[b] = &[_]f32{};
            uw_mut.xattn_to_q[b] = &[_]f32{};
            uw_mut.xattn_to_k[b] = &[_]f32{};
            uw_mut.xattn_to_v[b] = &[_]f32{};
            uw_mut.xattn_to_out[b] = &[_]f32{};
            uw_mut.xattn_to_qb[b] = &[_]f32{};
            uw_mut.xattn_to_kb[b] = &[_]f32{};
            uw_mut.xattn_to_vb[b] = &[_]f32{};
            uw_mut.xattn_to_ob[b] = &[_]f32{};
            uw_mut.xattn_norm_w[b] = &[_]f32{};
            uw_mut.xattn_norm_b[b] = &[_]f32{};
        }
    }

    // mid block resnets: resnets.{0,1}.conv{1,2}
    for (0..2) |rn| {
        for (0..2) |cv| {
            const cvstr = if (cv == 0) @as([]const u8, "1") else "2";
            uw_mut.mid_res_w[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "mid_block.resnets.{d}.conv{s}.weight", .{ rn, cvstr }));
            uw_mut.mid_res_b[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "mid_block.resnets.{d}.conv{s}.bias", .{ rn, cvstr }));
        }
    }
    for (0..2) |gn| {
        for (0..2) |cv| {
            uw_mut.mid_gn_w[gn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "mid_block.resnets.{d}.norm{s}.weight", .{ gn, if (cv == 0) @as([]const u8, "1") else "2" }));
            uw_mut.mid_gn_b[gn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "mid_block.resnets.{d}.norm{s}.bias", .{ gn, if (cv == 0) @as([]const u8, "1") else "2" }));
        }
    }

    // up blocks: 3 blocks x 3 resnets x 2 convs
    for (0..3) |ub| {
        for (0..3) |rn| {
            for (0..2) |cv| {
                const wname = try std.fmt.allocPrint(alloc, "up_blocks.{d}.resnets.{d}.conv{s}.weight", .{ ub, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                const bname = try std.fmt.allocPrint(alloc, "up_blocks.{d}.resnets.{d}.conv{s}.bias", .{ ub, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                uw_mut.up_res_w[ub][rn][cv] = try ws.get(wname);
                uw_mut.up_res_b[ub][rn][cv] = try ws.get(bname);
                const gn1 = try std.fmt.allocPrint(alloc, "up_blocks.{d}.resnets.{d}.norm{s}.weight", .{ ub, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                const gn1b = try std.fmt.allocPrint(alloc, "up_blocks.{d}.resnets.{d}.norm{s}.bias", .{ ub, rn, if (cv == 0) @as([]const u8, "1") else "2" });
                uw_mut.up_gn_w[ub][rn][cv] = try ws.get(gn1);
                uw_mut.up_gn_b[ub][rn][cv] = try ws.get(gn1b);
            }
        }
        if (ub < 2) {
            const prefix = try std.fmt.allocPrint(alloc, "up_blocks.{d}.attentions.0.transformer_blocks.0", .{ub});
            uw_mut.up_attn_to_q[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_q.weight", .{prefix}));
            uw_mut.up_attn_to_k[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_k.weight", .{prefix}));
            uw_mut.up_attn_to_v[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_v.weight", .{prefix}));
            uw_mut.up_attn_to_out[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_out.0.weight", .{prefix}));
            uw_mut.up_attn_to_qb[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_q.bias", .{prefix}));
            uw_mut.up_attn_to_kb[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_k.bias", .{prefix}));
            uw_mut.up_attn_to_vb[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_v.bias", .{prefix}));
            uw_mut.up_attn_to_ob[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn1.to_out.0.bias", .{prefix}));
            uw_mut.up_attn_norm_w[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm.weight", .{prefix}));
            uw_mut.up_attn_norm_b[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm.bias", .{prefix}));
            // cross-attention (attn2)
            uw_mut.up_xattn_to_q[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_q.weight", .{prefix}));
            uw_mut.up_xattn_to_k[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_k.weight", .{prefix}));
            uw_mut.up_xattn_to_v[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_v.weight", .{prefix}));
            uw_mut.up_xattn_to_out[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_out.0.weight", .{prefix}));
            uw_mut.up_xattn_to_qb[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_q.bias", .{prefix}));
            uw_mut.up_xattn_to_kb[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_k.bias", .{prefix}));
            uw_mut.up_xattn_to_vb[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_v.bias", .{prefix}));
            uw_mut.up_xattn_to_ob[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.attn2.to_out.0.bias", .{prefix}));
            uw_mut.up_xattn_norm_w[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.weight", .{prefix}));
            uw_mut.up_xattn_norm_b[ub] = try ws.get(try std.fmt.allocPrint(alloc, "{s}.norm2.bias", .{prefix}));
        } else {
            uw_mut.up_attn_to_q[ub] = &[_]f32{};
            uw_mut.up_attn_to_k[ub] = &[_]f32{};
            uw_mut.up_attn_to_v[ub] = &[_]f32{};
            uw_mut.up_attn_to_out[ub] = &[_]f32{};
            uw_mut.up_attn_to_qb[ub] = &[_]f32{};
            uw_mut.up_attn_to_kb[ub] = &[_]f32{};
            uw_mut.up_attn_to_vb[ub] = &[_]f32{};
            uw_mut.up_attn_to_ob[ub] = &[_]f32{};
            uw_mut.up_attn_norm_w[ub] = &[_]f32{};
            uw_mut.up_attn_norm_b[ub] = &[_]f32{};
            uw_mut.up_xattn_to_q[ub] = &[_]f32{};
            uw_mut.up_xattn_to_k[ub] = &[_]f32{};
            uw_mut.up_xattn_to_v[ub] = &[_]f32{};
            uw_mut.up_xattn_to_out[ub] = &[_]f32{};
            uw_mut.up_xattn_to_qb[ub] = &[_]f32{};
            uw_mut.up_xattn_to_kb[ub] = &[_]f32{};
            uw_mut.up_xattn_to_vb[ub] = &[_]f32{};
            uw_mut.up_xattn_to_ob[ub] = &[_]f32{};
            uw_mut.up_xattn_norm_w[ub] = &[_]f32{};
            uw_mut.up_xattn_norm_b[ub] = &[_]f32{};
        }
    }

    return uw_mut;
}

fn loadVaeWeights(ctx: *Context, alloc: std.mem.Allocator) !*const vae_mod.VaeWeights {
    const ws = &ctx.ws;
    var vw_mut = try alloc.create(vae_mod.VaeWeights);
    vw_mut.* = .{
        .enc_conv_in_w = try ws.get("encoder.conv_in.weight"),
        .enc_conv_in_b = try ws.get("encoder.conv_in.bias"),
        .enc_down_w = undefined,
        .enc_down_b = undefined,
        .enc_gn_w = undefined,
        .enc_gn_b = undefined,
        .enc_ds_w = undefined,
        .enc_ds_b = undefined,
        .enc_mid_w = undefined,
        .enc_mid_b = undefined,
        .enc_mid_gn_w = undefined,
        .enc_mid_gn_b = undefined,
        .enc_norm_out_w = try ws.get("encoder.norm_out.weight"),
        .enc_norm_out_b = try ws.get("encoder.norm_out.bias"),
        .enc_conv_out_w = try ws.get("encoder.conv_out.weight"),
        .enc_conv_out_b = try ws.get("encoder.conv_out.bias"),
        .dec_conv_in_w = try ws.get("decoder.conv_in.weight"),
        .dec_conv_in_b = try ws.get("decoder.conv_in.bias"),
        .dec_up_w = undefined,
        .dec_up_b = undefined,
        .dec_gn_w = undefined,
        .dec_gn_b = undefined,
        .dec_mid_w = undefined,
        .dec_mid_b = undefined,
        .dec_mid_gn_w = undefined,
        .dec_mid_gn_b = undefined,
        .dec_norm_out_w = try ws.get("decoder.norm_out.weight"),
        .dec_norm_out_b = try ws.get("decoder.norm_out.bias"),
        .dec_conv_out_w = try ws.get("decoder.conv_out.weight"),
        .dec_conv_out_b = try ws.get("decoder.conv_out.bias"),
    };

    // encoder down blocks: 4 blocks x 2 resnets x 2 convs
    for (0..4) |b| {
        for (0..2) |rn| {
            for (0..2) |cv| {
                const cvstr = if (cv == 0) @as([]const u8, "1") else "2";
                vw_mut.enc_down_w[b][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.resnets.{d}.conv{s}.weight", .{ b, rn, cvstr }));
                vw_mut.enc_down_b[b][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.resnets.{d}.conv{s}.bias", .{ b, rn, cvstr }));
                vw_mut.enc_gn_w[b][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.resnets.{d}.norm{s}.weight", .{ b, rn, cvstr }));
                vw_mut.enc_gn_b[b][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.resnets.{d}.norm{s}.bias", .{ b, rn, cvstr }));
            }
        }
        if (b < 3) {
            vw_mut.enc_ds_w[b] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.downsample.conv.weight", .{b}));
            vw_mut.enc_ds_b[b] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.down_blocks.{d}.downsample.conv.bias", .{b}));
        } else {
            vw_mut.enc_ds_w[b] = &[_]f32{};
            vw_mut.enc_ds_b[b] = &[_]f32{};
        }
    }
    // encoder mid: 2 resnets x 2 convs
    for (0..2) |rn| {
        for (0..2) |cv| {
            const cvstr = if (cv == 0) @as([]const u8, "1") else "2";
            vw_mut.enc_mid_w[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.mid_block.resnets.{d}.conv{s}.weight", .{ rn, cvstr }));
            vw_mut.enc_mid_b[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.mid_block.resnets.{d}.conv{s}.bias", .{ rn, cvstr }));
            vw_mut.enc_mid_gn_w[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.mid_block.resnets.{d}.norm{s}.weight", .{ rn, cvstr }));
            vw_mut.enc_mid_gn_b[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "encoder.mid_block.resnets.{d}.norm{s}.bias", .{ rn, cvstr }));
        }
    }

    // decoder up blocks: 4 blocks x 3 resnets x 2 convs
    for (0..4) |ub| {
        for (0..3) |rn| {
            for (0..2) |cv| {
                const cvstr = if (cv == 0) @as([]const u8, "1") else "2";
                vw_mut.dec_up_w[ub][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.resnets.{d}.conv{s}.weight", .{ ub, rn, cvstr }));
                vw_mut.dec_up_b[ub][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.resnets.{d}.conv{s}.bias", .{ ub, rn, cvstr }));
                vw_mut.dec_gn_w[ub][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.resnets.{d}.norm{s}.weight", .{ ub, rn, cvstr }));
                vw_mut.dec_gn_b[ub][rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.up_blocks.{d}.resnets.{d}.norm{s}.bias", .{ ub, rn, cvstr }));
            }
        }
    }
    // decoder mid: 2 resnets x 2 convs
    for (0..2) |rn| {
        for (0..2) |cv| {
            const cvstr = if (cv == 0) @as([]const u8, "1") else "2";
            vw_mut.dec_mid_w[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.mid_block.resnets.{d}.conv{s}.weight", .{ rn, cvstr }));
            vw_mut.dec_mid_b[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.mid_block.resnets.{d}.conv{s}.bias", .{ rn, cvstr }));
            vw_mut.dec_mid_gn_w[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.mid_block.resnets.{d}.norm{s}.weight", .{ rn, cvstr }));
            vw_mut.dec_mid_gn_b[rn][cv] = try ws.get(try std.fmt.allocPrint(alloc, "decoder.mid_block.resnets.{d}.norm{s}.bias", .{ rn, cvstr }));
        }
    }

    return vw_mut;
}

/// CLIP ViT-L/14 text encoder forward: token+pos embedding -> 12 transformer
/// layers -> final layer norm -> [77, 768].
fn textEncoderForward(scratch: *unet_mod.Scratch, ws: *weights_mod.WeightSet, token_ids: []const u32) ![]f32 {
    const seq = token_ids.len;
    const dim = 768;
    const layers = 12;
    const vocab_size = 49408;

    const tok_w = try ws.get("text_model.embeddings.token_embedding.weight"); // [49408, 768]
    const pos_w = try ws.get("text_model.embeddings.position_embedding.weight"); // [77, 768]
    const ln_final_w = try ws.get("text_model.final_layer_norm.weight");
    const ln_final_b = try ws.get("text_model.final_layer_norm.bias");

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

    // transformer layers
    for (0..layers) |l| {
        const prefix = try std.fmt.allocPrint(scratch.allocator(), "text_model.encoder.layers.{d}", .{l});
        const ln1_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.layer_norm1.weight", .{prefix}));
        const ln1_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.layer_norm1.bias", .{prefix}));
        const q_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.q_proj.weight", .{prefix}));
        const q_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.q_proj.bias", .{prefix}));
        const k_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.k_proj.weight", .{prefix}));
        const k_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.k_proj.bias", .{prefix}));
        const v_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.v_proj.weight", .{prefix}));
        const v_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.v_proj.bias", .{prefix}));
        const proj_w = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.dense.weight", .{prefix}));
        const proj_b = try ws.get(try std.fmt.allocPrint(scratch.allocator(), "{s}.self_attn.dense.bias", .{prefix}));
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

        // layernorm1
        const xn = try scratch.allocator().alloc(f32, seq * dim);
        layerNorm(x, xn, seq, dim, ln1_w, ln1_b);
        // separate q/k/v projections (diffusers CLIPTextModel)
        const q_out = try scratch.allocator().alloc(f32, seq * dim);
        const k_out = try scratch.allocator().alloc(f32, seq * dim);
        const v_out = try scratch.allocator().alloc(f32, seq * dim);
        for (0..seq) |s| {
            for (0..dim) |o| {
                var qa: f32 = q_b[o];
                var ka: f32 = k_b[o];
                var va: f32 = v_b[o];
                for (0..dim) |i| {
                    const xv = xn[s * dim + i];
                    qa += xv * q_w[o * dim + i];
                    ka += xv * k_w[o * dim + i];
                    va += xv * v_w[o * dim + i];
                }
                q_out[s * dim + o] = qa;
                k_out[s * dim + o] = ka;
                v_out[s * dim + o] = va;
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
                for (0..seq) |j| {
                    var dot: f32 = 0;
                    for (0..head_dim) |d| dot += q_out[s * dim + off + d] * k_out[j * dim + off + d];
                    scores[j] = dot / @sqrt(@as(f32, @floatFromInt(head_dim)));
                }
                math.softmaxRow(scores[0..seq]);
                for (0..head_dim) |d| {
                    var acc: f32 = 0;
                    for (0..seq) |j| acc += scores[j] * v_out[j * dim + off + d];
                    attn_out[s * dim + off + d] = acc;
                }
            }
        }
        // proj + residual
        const proj = try scratch.allocator().alloc(f32, seq * dim);
        for (0..seq) |s| {
            for (0..dim) |o| {
                var acc: f32 = proj_b[o];
                for (0..dim) |i| acc += attn_out[s * dim + i] * proj_w[o * dim + i];
                proj[s * dim + o] = acc + x[s * dim + o];
            }
        }
        // layernorm2 + MLP
        const xn2 = try scratch.allocator().alloc(f32, seq * dim);
        layerNorm(proj, xn2, seq, dim, ln2_w, ln2_b);
        const hidden = try scratch.allocator().alloc(f32, seq * 4 * dim);
        for (0..seq) |s| {
            for (0..4 * dim) |o| {
                var acc: f32 = fc1_b[o];
                for (0..dim) |i| acc += xn2[s * dim + i] * fc1_w[o * dim + i];
                hidden[s * 4 * dim + o] = math.gelu(acc);
            }
        }
        const out = try scratch.allocator().alloc(f32, seq * dim);
        for (0..seq) |s| {
            for (0..dim) |o| {
                var acc: f32 = fc2_b[o];
                for (0..4 * dim) |i| acc += hidden[s * 4 * dim + i] * fc2_w[o * 4 * dim + i];
                out[s * dim + o] = acc + proj[s * dim + o];
            }
        }
        x = out;
    }

    // final layer norm
    const result = try scratch.allocator().alloc(f32, seq * dim);
    layerNorm(x, result, seq, dim, ln_final_w, ln_final_b);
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