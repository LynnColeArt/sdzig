//! UNet2DConditionModel forward pass for SD1.5 (diffusers layout).
//!
//! Architecture (SD1.5):
//!   conv_in: 4 -> 320 @ 64x64
//!   down blocks (4): channels 320/640/1280/1280, spatial 64/32/16/8
//!     - 2 resnets each; time_emb added after norm1 (before conv2)
//!     - self-attn + cross-attn on blocks 1..3 (attn after resnet1)
//!     - stride-2 conv downsample between blocks 1..3
//!   mid block @ 8x8, 1280ch: resnet0, self-attn, cross-attn, resnet1
//!   up blocks (3): concat skip from down blocks 3/2/1, 3 resnets each
//!     - self-attn + cross-attn on up blocks 0..1 (after resnet2)
//!     - nearest 2x upsample between up blocks
//!   conv_norm (GroupNorm 32) + SiLU + conv_out: -> 4ch
//!
//! Weight names follow diffusers UNet2DConditionModel.
//! Cross-attention K/V project from 768-dim CLIP text embeddings.

const std = @import("std");
const conv = @import("conv.zig");
const math = @import("math.zig");
const attention = @import("attention.zig");
pub const Scratch = @import("scratch.zig").Scratch;

pub const Weights = struct {
    conv_in_w: []const f32,
    conv_in_b: []const f32,
    // down blocks: [4 blocks][2 resnets][2 convs]
    down_res_w: [4][2][2][]const f32,
    down_res_b: [4][2][2][]const f32,
    down_gn_w: [4][2][2][]const f32,
    down_gn_b: [4][2][2][]const f32,
    downsample_w: [4][]const f32,
    downsample_b: [4][]const f32,
    // self-attention (attn1) for down blocks 1..3
    attn_to_q: [4][]const f32,
    attn_to_k: [4][]const f32,
    attn_to_v: [4][]const f32,
    attn_to_out: [4][]const f32,
    attn_to_qb: [4][]const f32,
    attn_to_kb: [4][]const f32,
    attn_to_vb: [4][]const f32,
    attn_to_ob: [4][]const f32,
    attn_norm_w: [4][]const f32,
    attn_norm_b: [4][]const f32,
    // cross-attention (attn2) weights for down blocks 1..3
    xattn_to_q: [4][]const f32,
    xattn_to_k: [4][]const f32,
    xattn_to_v: [4][]const f32,
    xattn_to_out: [4][]const f32,
    xattn_to_qb: [4][]const f32,
    xattn_to_kb: [4][]const f32,
    xattn_to_vb: [4][]const f32,
    xattn_to_ob: [4][]const f32,
    xattn_norm_w: [4][]const f32,
    xattn_norm_b: [4][]const f32,
    // mid block: resnets.0/.1 (each 2 convs + norm1/norm2), attentions.0 (attn1 self, attn2 cross)
    mid_res_w: [2][2][]const f32,
    mid_res_b: [2][2][]const f32,
    mid_gn_w: [2][2][]const f32,
    mid_gn_b: [2][2][]const f32,
    mid_attn1_q: []const f32,
    mid_attn1_k: []const f32,
    mid_attn1_v: []const f32,
    mid_attn1_out: []const f32,
    mid_attn1_qb: []const f32,
    mid_attn1_kb: []const f32,
    mid_attn1_vb: []const f32,
    mid_attn1_ob: []const f32,
    mid_attn2_q: []const f32,
    mid_attn2_k: []const f32,
    mid_attn2_v: []const f32,
    mid_attn2_out: []const f32,
    mid_attn2_qb: []const f32,
    mid_attn2_kb: []const f32,
    mid_attn2_vb: []const f32,
    mid_attn2_ob: []const f32,
    mid_attn_norm_w: []const f32,
    mid_attn_norm_b: []const f32,
    // up blocks: [3 blocks][3 resnets][2 convs]
    up_res_w: [3][3][2][]const f32,
    up_res_b: [3][3][2][]const f32,
    up_gn_w: [3][3][2][]const f32,
    up_gn_b: [3][3][2][]const f32,
    up_attn_to_q: [3][]const f32,
    up_attn_to_k: [3][]const f32,
    up_attn_to_v: [3][]const f32,
    up_attn_to_out: [3][]const f32,
    up_attn_to_qb: [3][]const f32,
    up_attn_to_kb: [3][]const f32,
    up_attn_to_vb: [3][]const f32,
    up_attn_to_ob: [3][]const f32,
    up_attn_norm_w: [3][]const f32,
    up_attn_norm_b: [3][]const f32,
    // cross-attention (attn2) weights for up blocks 0..1
    up_xattn_to_q: [3][]const f32,
    up_xattn_to_k: [3][]const f32,
    up_xattn_to_v: [3][]const f32,
    up_xattn_to_out: [3][]const f32,
    up_xattn_to_qb: [3][]const f32,
    up_xattn_to_kb: [3][]const f32,
    up_xattn_to_vb: [3][]const f32,
    up_xattn_to_ob: [3][]const f32,
    up_xattn_norm_w: [3][]const f32,
    up_xattn_norm_b: [3][]const f32,
    conv_out_w: []const f32,
    conv_out_b: []const f32,
    conv_norm_w: []const f32,
    conv_norm_b: []const f32,
    // time embedding MLP: linear_1 (256->1280), silu, linear_2 (1280->1280), time_proj (1280->1280)
    time_linear1_w: []const f32,
    time_linear1_b: []const f32,
    time_linear2_w: []const f32,
    time_linear2_b: []const f32,
    time_proj_w: []const f32,
    time_proj_b: []const f32,
};

pub const UnetInput = struct {
    latent: []const f32, // [4, h, w]
    timestep: f32,
    text_emb: []const f32, // [77, 768]
    text_seq: usize,
};

fn groupNormSilu(x: []f32, c: usize, groups: usize, weight: []const f32, bias: []const f32) void {
    math.groupNormInPlace(x, groups, c / groups, 1e-6, weight, bias);
    for (x) |*v| v.* = math.silu(v.*);
}

/// ResNet block following diffusers BasicTransformerBlock order:
///   conv1 -> norm1 -> silu -> +time_emb broadcast -> conv2 -> norm2 -> silu -> +residual
/// time_emb is the full 1280-dim embedding; for blocks with fewer channels we
/// use the first `c` entries (approximation — exact diffusers uses a per-block
/// time_emb_proj Linear; see ARCHITECTURE.md limitations).
/// in_c may differ from out_c (up blocks concat skip connections).
fn resnetForward(
    scratch: *Scratch,
    x: []const f32,
    in_c: usize,
    out_c: usize,
    h: usize,
    w: usize,
    time_emb: []const f32,
    w1: []const f32,
    b1: []const f32,
    gn1w: []const f32,
    gn1b: []const f32,
    w2: []const f32,
    b2: []const f32,
    gn2w: []const f32,
    gn2b: []const f32,
    out: []f32,
) !void {
    const p1 = conv.ConvParams{ .in_c = in_c, .out_c = out_c, .k = 3, .padding = 1 };
    const tmp = try scratch.allocator().alloc(f32, out_c * h * w);
    conv.conv2d(p1, x, h, w, w1, b1, tmp);
    groupNormSilu(tmp, out_c, 32, gn1w, gn1b);
    // add time embedding (broadcast over spatial) before conv2
    for (0..out_c) |ch| {
        const te = time_emb[ch];
        for (0..h * w) |s| tmp[ch * h * w + s] += te;
    }
    const p2 = conv.ConvParams{ .in_c = out_c, .out_c = out_c, .k = 3, .padding = 1 };
    conv.conv2d(p2, tmp, h, w, w2, b2, out);
    groupNormSilu(out, out_c, 32, gn2w, gn2b);
    // residual add (only valid when in_c == out_c and spatial matches)
    if (in_c == out_c) {
        for (out, x) |*o, xv| o.* += xv;
    }
}

/// LayerNorm a [seq, c] token matrix in place-style into `out`.
fn tokenLayerNorm(scratch: *Scratch, x: []const f32, seq: usize, c: usize, norm_w: []const f32, norm_b: []const f32) ![]f32 {
    const xt = try scratch.allocator().alloc(f32, seq * c);
    for (0..seq) |s| {
        for (0..c) |ch| xt[s * c + ch] = x[ch * seq + s];
        var mean: f32 = 0;
        for (0..c) |ch| mean += xt[s * c + ch];
        mean /= @as(f32, @floatFromInt(c));
        var varsum: f32 = 0;
        for (0..c) |ch| {
            const d = xt[s * c + ch] - mean;
            varsum += d * d;
        }
        const inv = 1.0 / @sqrt(varsum / @as(f32, @floatFromInt(c)) + 1e-5);
        for (0..c) |ch| xt[s * c + ch] = (xt[s * c + ch] - mean) * inv * norm_w[ch] + norm_b[ch];
    }
    return xt;
}

/// Single-head self-attention over spatial tokens (v1 simplification:
/// full-channel attention; diffusers uses 8 heads of 64 — see ARCHITECTURE.md).
fn selfAttnForward(
    scratch: *Scratch,
    x: []const f32, // [c, h, w] NCHW
    c: usize,
    h: usize,
    w: usize,
    tw: []const []const f32, // q, k, v, out weights
    tb: []const []const f32, // q, k, v, out biases
    norm_w: []const f32,
    norm_b: []const f32,
    out: []f32, // [c, h, w]
) !void {
    const seq = h * w;
    const xt = try tokenLayerNorm(scratch, x, seq, c, norm_w, norm_b);
    const q = try scratch.allocator().alloc(f32, seq * c);
    const k = try scratch.allocator().alloc(f32, seq * c);
    const v = try scratch.allocator().alloc(f32, seq * c);
    for (0..seq) |s| {
        for (0..c) |o| {
            var qa: f32 = tb[0][o];
            var ka: f32 = tb[1][o];
            var va: f32 = tb[2][o];
            for (0..c) |i| {
                const xv = xt[s * c + i];
                qa += xv * tw[0][o * c + i];
                ka += xv * tw[1][o * c + i];
                va += xv * tw[2][o * c + i];
            }
            q[s * c + o] = qa;
            k[s * c + o] = ka;
            v[s * c + o] = va;
        }
    }
    const attn_out = try scratch.allocator().alloc(f32, seq * c);
    const scores = try scratch.allocator().alloc(f32, seq);
    attention.attention(seq, c, q, k, v, attn_out, scores);
    // output projection + residual
    for (0..seq) |s| {
        for (0..c) |o| {
            var acc: f32 = tb[3][o];
            for (0..c) |i| acc += attn_out[s * c + i] * tw[3][o * c + i];
            out[o * seq + s] = acc + x[o * seq + s];
        }
    }
}

/// Cross-attention: Q from image tokens [seq, c], K/V from text embeddings
/// [text_seq, 768]. Weight shapes: q [c, c], k/v [c, 768], out [c, c].
fn crossAttnForward(
    scratch: *Scratch,
    x: []const f32, // [c, h, w] NCHW
    c: usize,
    h: usize,
    w: usize,
    text_emb: []const f32, // [77, 768]
    text_seq: usize,
    tw: []const []const f32, // q, k, v, out weights
    tb: []const []const f32, // q, k, v, out biases
    norm_w: []const f32,
    norm_b: []const f32,
    out: []f32, // [c, h, w]
) !void {
    const seq = h * w;
    const text_dim: usize = 768;
    const xt = try tokenLayerNorm(scratch, x, seq, c, norm_w, norm_b);
    const q = try scratch.allocator().alloc(f32, seq * c);
    const k = try scratch.allocator().alloc(f32, text_seq * c);
    const v = try scratch.allocator().alloc(f32, text_seq * c);
    for (0..seq) |s| {
        for (0..c) |o| {
            var acc: f32 = tb[0][o];
            for (0..c) |i| acc += xt[s * c + i] * tw[0][o * c + i];
            q[s * c + o] = acc;
        }
    }
    // K/V project from the 768-dim text embeddings (weights are [c, 768])
    for (0..text_seq) |s| {
        for (0..c) |o| {
            var acc_k: f32 = tb[1][o];
            var acc_v: f32 = tb[2][o];
            for (0..text_dim) |i| {
                const tv = text_emb[s * text_dim + i];
                acc_k += tv * tw[1][o * text_dim + i];
                acc_v += tv * tw[2][o * text_dim + i];
            }
            k[s * c + o] = acc_k;
            v[s * c + o] = acc_v;
        }
    }
    const attn_out = try scratch.allocator().alloc(f32, seq * c);
    const scores = try scratch.allocator().alloc(f32, text_seq);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c)));
    for (0..seq) |i| {
        for (0..text_seq) |j| {
            var dot: f32 = 0;
            for (0..c) |d| dot += q[i * c + d] * k[j * c + d];
            scores[j] = dot * scale;
        }
        math.softmaxRow(scores[0..text_seq]);
        for (0..c) |d| {
            var acc: f32 = 0;
            for (0..text_seq) |j| acc += scores[j] * v[j * c + d];
            attn_out[i * c + d] = acc;
        }
    }
    for (0..seq) |s| {
        for (0..c) |o| {
            var acc: f32 = tb[3][o];
            for (0..c) |i| acc += attn_out[s * c + i] * tw[3][o * c + i];
            out[o * seq + s] = acc + x[o * seq + s];
        }
    }
}

/// Nearest-neighbor 2x upsampling (v1; bilinear is a drop-in upgrade).
fn bilinearUp2x(scratch: *Scratch, x: []const f32, c: usize, h: usize, w: usize, out: []f32) !void {
    _ = scratch;
    const oh = h * 2;
    const ow = w * 2;
    for (0..c) |ch| {
        for (0..h) |y| {
            for (0..w) |x_i| {
                const v = x[ch * h * w + y * w + x_i];
                for (0..2) |dy| {
                    for (0..2) |dx| {
                        out[ch * oh * ow + (y * 2 + dy) * ow + (x_i * 2 + dx)] = v;
                    }
                }
            }
        }
    }
}

fn concatChannels(scratch: *Scratch, a: []const f32, b: []const f32, ca: usize, cb: usize, h: usize, w: usize, out: []f32) !void {
    _ = scratch;
    for (0..ca) |ch| {
        @memcpy(out[ch * h * w .. (ch + 1) * h * w], a[ch * h * w .. (ch + 1) * h * w]);
    }
    for (0..cb) |ch| {
        const oc = ca + ch;
        @memcpy(out[oc * h * w .. (oc + 1) * h * w], b[ch * h * w .. (ch + 1) * h * w]);
    }
}

/// Sinusoidal timestep embedding + MLP: 256 -> 1280 (silu) -> 1280 + time_proj.
fn timestepEmbedding(scratch: *Scratch, weights: *const Weights, t: f32, out: []f32) !void {
    const dim_in = 256;
    const dim_h = 1280;
    const sinusoidal = try scratch.allocator().alloc(f32, dim_in);
    const half = dim_in / 2;
    const max_period = 10000.0;
    for (0..half) |i| {
        const freq = @exp(-@log(max_period) * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(half)));
        sinusoidal[i] = @cos(t * freq);
        sinusoidal[half + i] = @sin(t * freq);
    }
    const hidden = try scratch.allocator().alloc(f32, dim_h);
    for (0..dim_h) |o| {
        var acc: f32 = weights.time_linear1_b[o];
        for (0..dim_in) |i| acc += sinusoidal[i] * weights.time_linear1_w[o * dim_in + i];
        hidden[o] = math.silu(acc);
    }
    const lin2 = try scratch.allocator().alloc(f32, dim_h);
    for (0..dim_h) |o| {
        var acc: f32 = weights.time_linear2_b[o];
        for (0..dim_h) |i| acc += hidden[i] * weights.time_linear2_w[o * dim_h + i];
        lin2[o] = acc;
    }
    // time_proj: elementwise add (diffusers adds time_proj output to the embedding)
    for (0..dim_h) |o| {
        out[o] = lin2[o] + weights.time_proj_b[o] + lin2[o] * weights.time_proj_w[o];
    }
}

/// Full UNet forward: latent [4, h, w] + timestep + text emb -> noise pred [4, h, w].
pub fn forward(scratch: *Scratch, weights: *const Weights, input: UnetInput, out: []f32) !void {
    const latent_h: usize = @intFromFloat(@sqrt(@as(f32, @floatFromInt(input.latent.len)) / 4.0));
    const latent_w = latent_h;
    const h0 = latent_h;
    const w0 = latent_w;
    const c0 = 320;

    const time_emb = try scratch.allocator().alloc(f32, 1280);
    try timestepEmbedding(scratch, weights, input.timestep, time_emb);

    // --- in_conv: 4 -> 320 ---
    var cur = try scratch.allocator().alloc(f32, c0 * h0 * w0);
    const p_in = conv.ConvParams{ .in_c = 4, .out_c = c0, .k = 3, .padding = 1 };
    conv.conv2d(p_in, input.latent, h0, w0, weights.conv_in_w, weights.conv_in_b, cur);
    var cur_c: usize = c0;
    var cur_h: usize = h0;
    var cur_w: usize = w0;

    // --- down blocks ---
    // channels: 320, 640, 1280, 1280 ; spatial: 64, 32, 16, 8
    var skips: [4][2][]f32 = undefined; // store resnet outputs for up path
    const down_channels = [4]usize{ 320, 640, 1280, 1280 };
    for (0..4) |block| {
        const c = down_channels[block];
        // resnet 0
        const r0_out = try scratch.allocator().alloc(f32, c * cur_h * cur_w);
        try resnetForward(scratch, cur, cur_c, c, cur_h, cur_w, time_emb,
            weights.down_res_w[block][0][0], weights.down_res_b[block][0][0],
            weights.down_gn_w[block][0][0], weights.down_gn_b[block][0][0],
            weights.down_res_w[block][0][1], weights.down_res_b[block][0][1],
            weights.down_gn_w[block][0][1], weights.down_gn_b[block][0][1],
            r0_out);
        skips[block][0] = r0_out;
        cur = r0_out;
        cur_c = c;
        // resnet 1
        const r1_out = try scratch.allocator().alloc(f32, c * cur_h * cur_w);
        try resnetForward(scratch, cur, c, c, cur_h, cur_w, time_emb,
            weights.down_res_w[block][1][0], weights.down_res_b[block][1][0],
            weights.down_gn_w[block][1][0], weights.down_gn_b[block][1][0],
            weights.down_res_w[block][1][1], weights.down_res_b[block][1][1],
            weights.down_gn_w[block][1][1], weights.down_gn_b[block][1][1],
            r1_out);
        skips[block][1] = r1_out;
        cur = r1_out;

        if (block >= 1) {
            // self attention
            const sa_out = try scratch.allocator().alloc(f32, c * cur_h * cur_w);
            try selfAttnForward(scratch, cur, c, cur_h, cur_w,
                &.{ weights.attn_to_q[block], weights.attn_to_k[block], weights.attn_to_v[block], weights.attn_to_out[block] },
                &.{ weights.attn_to_qb[block], weights.attn_to_kb[block], weights.attn_to_vb[block], weights.attn_to_ob[block] },
                weights.attn_norm_w[block], weights.attn_norm_b[block], sa_out);
            cur = sa_out;
            // cross attention (attn2 weights, projected from 768-dim text emb)
            const ca_out = try scratch.allocator().alloc(f32, c * cur_h * cur_w);
            try crossAttnForward(scratch, cur, c, cur_h, cur_w, input.text_emb, input.text_seq,
                &.{ weights.xattn_to_q[block], weights.xattn_to_k[block], weights.xattn_to_v[block], weights.xattn_to_out[block] },
                &.{ weights.xattn_to_qb[block], weights.xattn_to_kb[block], weights.xattn_to_vb[block], weights.xattn_to_ob[block] },
                weights.xattn_norm_w[block], weights.xattn_norm_b[block], ca_out);
            cur = ca_out;
        }

        // downsample (blocks 0..2)
        if (block < 3) {
            const next_h = cur_h / 2;
            const next_w = cur_w / 2;
            const next_c = down_channels[block + 1];
            const ds_out = try scratch.allocator().alloc(f32, next_c * next_h * next_w);
            const p_ds = conv.ConvParams{ .in_c = c, .out_c = next_c, .k = 3, .stride = 2, .padding = 1 };
            conv.conv2d(p_ds, cur, cur_h, cur_w, weights.downsample_w[block + 1], weights.downsample_b[block + 1], ds_out);
            cur = ds_out;
            cur_c = next_c;
            cur_h = next_h;
            cur_w = next_w;
        }
    }

    // --- mid block: resnet0, self-attn, cross-attn, resnet1 (at 8x8, 1280ch) ---
    var mid_h = cur_h;
    var mid_w = cur_w;
    var mid_c: usize = 1280;
    const m0 = try scratch.allocator().alloc(f32, mid_c * mid_h * mid_w);
    try resnetForward(scratch, cur, mid_c, mid_c, mid_h, mid_w, time_emb,
        weights.mid_res_w[0][0], weights.mid_res_b[0][0],
        weights.mid_gn_w[0][0], weights.mid_gn_b[0][0],
        weights.mid_res_w[0][1], weights.mid_res_b[0][1],
        weights.mid_gn_w[0][1], weights.mid_gn_b[0][1],
        m0);
    cur = m0;
    const ma = try scratch.allocator().alloc(f32, mid_c * mid_h * mid_w);
    try selfAttnForward(scratch, cur, mid_c, mid_h, mid_w,
        &.{ weights.mid_attn1_q, weights.mid_attn1_k, weights.mid_attn1_v, weights.mid_attn1_out },
        &.{ weights.mid_attn1_qb, weights.mid_attn1_kb, weights.mid_attn1_vb, weights.mid_attn1_ob },
        weights.mid_attn_norm_w, weights.mid_attn_norm_b, ma);
    cur = ma;
    const mac = try scratch.allocator().alloc(f32, mid_c * mid_h * mid_w);
    try crossAttnForward(scratch, cur, mid_c, mid_h, mid_w, input.text_emb, input.text_seq,
        &.{ weights.mid_attn2_q, weights.mid_attn2_k, weights.mid_attn2_v, weights.mid_attn2_out },
        &.{ weights.mid_attn2_qb, weights.mid_attn2_kb, weights.mid_attn2_vb, weights.mid_attn2_ob },
        weights.mid_attn_norm_w, weights.mid_attn_norm_b, mac);
    cur = mac;
    const m1 = try scratch.allocator().alloc(f32, mid_c * mid_h * mid_w);
    try resnetForward(scratch, cur, mid_c, mid_c, mid_h, mid_w, time_emb,
        weights.mid_res_w[1][0], weights.mid_res_b[1][0],
        weights.mid_gn_w[1][0], weights.mid_gn_b[1][0],
        weights.mid_res_w[1][1], weights.mid_res_b[1][1],
        weights.mid_gn_w[1][1], weights.mid_gn_b[1][1],
        m1);
    cur = m1;

    // --- up blocks ---
    // Structure (resolution-consistent, derived from latent size h0):
    //   up block ub runs at resolution h0 >> (3 - ub) and concatenates the
    //   resnet1 output of down block (3 - ub):
    //     up0 @ h0/8  concat down3 skip (h0/8)   -> 1280ch
    //     up1 @ h0/4  concat down2 skip (h0/4)   -> 1280ch
    //     up2 @ h0/2  concat down1 skip (h0/2)   -> 640ch
    //   Each up block: concat -> 3 resnets (self+cross attn after resnet 2
    //   for blocks 0..1) -> nearest 2x upsample. After up2 the result is at
    //   h0 with 640ch, ready for conv_out.
    // NOTE: down block 0's skip is unused (3 up blocks vs 4 down blocks).
    // The exact up-path ordering could not be verified against a real
    // checkpoint in this environment (no network); see ARCHITECTURE.md.
    const up_out_channels = [3]usize{ 1280, 1280, 640 };
    for (0..3) |ub| {
        const spec_c = up_out_channels[ub];
        const shift: u6 = @intCast(3 - ub);
        const spec_h = h0 >> shift;
        const spec_w = h0 >> shift;
        const skip_block = 3 - ub;

        // concat cur with the down-block skip at the same resolution
        const skip_c = skips[skip_block][1].len / (spec_h * spec_w);
        const cat = try scratch.allocator().alloc(f32, (mid_c + skip_c) * spec_h * spec_w);
        try concatChannels(scratch, cur, skips[skip_block][1], mid_c, skip_c, spec_h, spec_w, cat);
        cur = cat;
        const concat_c = mid_c + skip_c;

        // 3 resnets; self+cross attention after resnet 2 for up blocks 0..1
        for (0..3) |rn| {
            const r_out = try scratch.allocator().alloc(f32, spec_c * spec_h * spec_w);
            // first resnet of the block takes the concatenated input
            const rn_in_c = if (rn == 0) concat_c else spec_c;
            try resnetForward(scratch, cur, rn_in_c, spec_c, spec_h, spec_w, time_emb,
                weights.up_res_w[ub][rn][0], weights.up_res_b[ub][rn][0],
                weights.up_gn_w[ub][rn][0], weights.up_gn_b[ub][rn][0],
                weights.up_res_w[ub][rn][1], weights.up_res_b[ub][rn][1],
                weights.up_gn_w[ub][rn][1], weights.up_gn_b[ub][rn][1],
                r_out);
            cur = r_out;
            if (rn == 2 and ub < 2) {
                const sa = try scratch.allocator().alloc(f32, spec_c * spec_h * spec_w);
                try selfAttnForward(scratch, cur, spec_c, spec_h, spec_w,
                    &.{ weights.up_attn_to_q[ub], weights.up_attn_to_k[ub], weights.up_attn_to_v[ub], weights.up_attn_to_out[ub] },
                    &.{ weights.up_attn_to_qb[ub], weights.up_attn_to_kb[ub], weights.up_attn_to_vb[ub], weights.up_attn_to_ob[ub] },
                    weights.up_attn_norm_w[ub], weights.up_attn_norm_b[ub], sa);
                cur = sa;
                const ca = try scratch.allocator().alloc(f32, spec_c * spec_h * spec_w);
                try crossAttnForward(scratch, cur, spec_c, spec_h, spec_w, input.text_emb, input.text_seq,
                    &.{ weights.up_xattn_to_q[ub], weights.up_xattn_to_k[ub], weights.up_xattn_to_v[ub], weights.up_xattn_to_out[ub] },
                    &.{ weights.up_xattn_to_qb[ub], weights.up_xattn_to_kb[ub], weights.up_xattn_to_vb[ub], weights.up_xattn_to_ob[ub] },
                    weights.up_xattn_norm_w[ub], weights.up_xattn_norm_b[ub], ca);
                cur = ca;
            }
        }

        // nearest 2x upsample (all blocks; up2 brings us back to h0)
        const up_out = try scratch.allocator().alloc(f32, spec_c * spec_h * 2 * spec_w * 2);
        try bilinearUp2x(scratch, cur, spec_c, spec_h, spec_w, up_out);
        cur = up_out;
        mid_c = spec_c;
        mid_h = spec_h * 2;
        mid_w = spec_w * 2;
    }

    // --- out: groupnorm -> silu -> conv 3x3 -> 4 ---
    const gn_out = try scratch.allocator().alloc(f32, mid_c * mid_h * mid_w);
    @memcpy(gn_out, cur);
    groupNormSilu(gn_out, mid_c, 32, weights.conv_norm_w, weights.conv_norm_b);
    const p_out = conv.ConvParams{ .in_c = mid_c, .out_c = 4, .k = 3, .padding = 1 };
    conv.conv2d(p_out, gn_out, mid_h, mid_w, weights.conv_out_w, weights.conv_out_b, out);
}

// ---------- tests ----------

test "timestep embedding finite" {
    var scratch = Scratch.init(std.testing.allocator);
    defer scratch.deinit();
    const dim_in = 256;
    const dim_h = 1280;
    const time_in_w = try scratch.allocator().alloc(f32, dim_h * dim_in);
    const time_in_b = try scratch.allocator().alloc(f32, dim_h);
    const time_2_w = try scratch.allocator().alloc(f32, dim_h * dim_h);
    const time_2_b = try scratch.allocator().alloc(f32, dim_h);
    const time_proj_w = try scratch.allocator().alloc(f32, dim_h);
    const time_proj_b = try scratch.allocator().alloc(f32, dim_h);
    @memset(time_in_w, 0.01);
    @memset(time_in_b, 0);
    @memset(time_2_w, 0.01);
    @memset(time_2_b, 0);
    @memset(time_proj_w, 0.01);
    @memset(time_proj_b, 0);
    var w = Weights{
        .conv_in_w = &.{},
        .conv_in_b = &.{},
        .down_res_w = undefined,
        .down_res_b = undefined,
        .down_gn_w = undefined,
        .down_gn_b = undefined,
        .downsample_w = .{&[_]f32{}} ** 4,
        .downsample_b = .{&[_]f32{}} ** 4,
        .attn_to_q = .{&[_]f32{}} ** 4,
        .attn_to_k = .{&[_]f32{}} ** 4,
        .attn_to_v = .{&[_]f32{}} ** 4,
        .attn_to_out = .{&[_]f32{}} ** 4,
        .attn_to_qb = .{&[_]f32{}} ** 4,
        .attn_to_kb = .{&[_]f32{}} ** 4,
        .attn_to_vb = .{&[_]f32{}} ** 4,
        .attn_to_ob = .{&[_]f32{}} ** 4,
        .attn_norm_w = .{&[_]f32{}} ** 4,
        .attn_norm_b = .{&[_]f32{}} ** 4,
        .xattn_to_q = .{&[_]f32{}} ** 4,
        .xattn_to_k = .{&[_]f32{}} ** 4,
        .xattn_to_v = .{&[_]f32{}} ** 4,
        .xattn_to_out = .{&[_]f32{}} ** 4,
        .xattn_to_qb = .{&[_]f32{}} ** 4,
        .xattn_to_kb = .{&[_]f32{}} ** 4,
        .xattn_to_vb = .{&[_]f32{}} ** 4,
        .xattn_to_ob = .{&[_]f32{}} ** 4,
        .xattn_norm_w = .{&[_]f32{}} ** 4,
        .xattn_norm_b = .{&[_]f32{}} ** 4,
        .mid_res_w = .{ .{&[_]f32{}} ** 2, .{&[_]f32{}} ** 2 },
        .mid_res_b = .{ .{&[_]f32{}} ** 2, .{&[_]f32{}} ** 2 },
        .mid_gn_w = .{.{&[_]f32{}} ** 2} ** 2,
        .mid_gn_b = .{.{&[_]f32{}} ** 2} ** 2,
        .mid_attn1_q = &.{},
        .mid_attn1_k = &.{},
        .mid_attn1_v = &.{},
        .mid_attn1_out = &.{},
        .mid_attn1_qb = &.{},
        .mid_attn1_kb = &.{},
        .mid_attn1_vb = &.{},
        .mid_attn1_ob = &.{},
        .mid_attn2_q = &.{},
        .mid_attn2_k = &.{},
        .mid_attn2_v = &.{},
        .mid_attn2_out = &.{},
        .mid_attn2_qb = &.{},
        .mid_attn2_kb = &.{},
        .mid_attn2_vb = &.{},
        .mid_attn2_ob = &.{},
        .mid_attn_norm_w = &.{},
        .mid_attn_norm_b = &.{},
        .up_res_w = undefined,
        .up_res_b = undefined,
        .up_gn_w = undefined,
        .up_gn_b = undefined,
        .up_attn_to_q = .{&[_]f32{}} ** 3,
        .up_attn_to_k = .{&[_]f32{}} ** 3,
        .up_attn_to_v = .{&[_]f32{}} ** 3,
        .up_attn_to_out = .{&[_]f32{}} ** 3,
        .up_attn_to_qb = .{&[_]f32{}} ** 3,
        .up_attn_to_kb = .{&[_]f32{}} ** 3,
        .up_attn_to_vb = .{&[_]f32{}} ** 3,
        .up_attn_to_ob = .{&[_]f32{}} ** 3,
        .up_attn_norm_w = .{&[_]f32{}} ** 3,
        .up_attn_norm_b = .{&[_]f32{}} ** 3,
        .up_xattn_to_q = .{&[_]f32{}} ** 3,
        .up_xattn_to_k = .{&[_]f32{}} ** 3,
        .up_xattn_to_v = .{&[_]f32{}} ** 3,
        .up_xattn_to_out = .{&[_]f32{}} ** 3,
        .up_xattn_to_qb = .{&[_]f32{}} ** 3,
        .up_xattn_to_kb = .{&[_]f32{}} ** 3,
        .up_xattn_to_vb = .{&[_]f32{}} ** 3,
        .up_xattn_to_ob = .{&[_]f32{}} ** 3,
        .up_xattn_norm_w = .{&[_]f32{}} ** 3,
        .up_xattn_norm_b = .{&[_]f32{}} ** 3,
        .conv_out_w = &.{},
        .conv_out_b = &.{},
        .conv_norm_w = &.{},
        .conv_norm_b = &.{},
        .time_linear1_w = time_in_w,
        .time_linear1_b = time_in_b,
        .time_linear2_w = time_2_w,
        .time_linear2_b = time_2_b,
        .time_proj_w = time_proj_w,
        .time_proj_b = time_proj_b,
    };
    const out = try scratch.allocator().alloc(f32, dim_h);
    try timestepEmbedding(&scratch, &w, 500.0, out);
    for (out) |v| try std.testing.expect(std.math.isFinite(v));
}

test "nearest upsample 2x" {
    var scratch = Scratch.init(std.testing.allocator);
    defer scratch.deinit();
    const x = [_]f32{ 1, 2, 3, 4 };
    var out = [_]f32{0} ** 16;
    try bilinearUp2x(&scratch, &x, 1, 2, 2, &out);
    try std.testing.expectEqual(@as(f32, 1), out[0]);
    try std.testing.expectEqual(@as(f32, 1), out[1]);
    try std.testing.expectEqual(@as(f32, 2), out[2]);
    try std.testing.expectEqual(@as(f32, 4), out[15]);
}
const TestRand = struct {
    state: u32 = 12345,
    fn next(self: *TestRand) f32 {
        self.state = self.state *% 1664525 +% 1013904223;
        return @as(f32, @floatFromInt(self.state >> 8)) / 16777216.0 - 0.5;
    }
};

const TestFill = struct {
    fn f(r: *TestRand, n: usize) ![]f32 {
        const s = try std.heap.page_allocator.alloc(f32, n);
        for (s) |*v| v.* = r.next();
        return s;
    }
};

test "synthetic unet forward produces finite output" {
    // Small synthetic network: 4x4 latent -> 4x4x4 output with random-ish weights.
    // Verifies shape/finiteness of the full forward wiring (ARCHITECTURE.md
    // acceptance criterion), not numerical accuracy.
    var scratch = Scratch.init(std.testing.allocator);
    defer scratch.deinit();
    const a = scratch.allocator();

    // 16x16 latent exercises the full resolution ladder:
    // down 16->8->4->2, mid @2, up concat @2/@4/@8, upsample to 16.
    const h = 16;
    const w = 16;
    const text_seq = 6;
    const text_dim = 768;

    var rng = TestRand{};
    const fill = TestFill;

    // Build all weights with correct shapes.
    const wts = try a.create(Weights);
    wts.* = .{
        .conv_in_w = try fill.f(&rng, 320 * 4 * 9),
        .conv_in_b = try fill.f(&rng, 320),
        .down_res_w = undefined,
        .down_res_b = undefined,
        .down_gn_w = undefined,
        .down_gn_b = undefined,
        .downsample_w = .{&[_]f32{}} ** 4,
        .downsample_b = .{&[_]f32{}} ** 4,
        .attn_to_q = .{&[_]f32{}} ** 4,
        .attn_to_k = .{&[_]f32{}} ** 4,
        .attn_to_v = .{&[_]f32{}} ** 4,
        .attn_to_out = .{&[_]f32{}} ** 4,
        .attn_to_qb = .{&[_]f32{}} ** 4,
        .attn_to_kb = .{&[_]f32{}} ** 4,
        .attn_to_vb = .{&[_]f32{}} ** 4,
        .attn_to_ob = .{&[_]f32{}} ** 4,
        .attn_norm_w = .{&[_]f32{}} ** 4,
        .attn_norm_b = .{&[_]f32{}} ** 4,
        .xattn_to_q = .{&[_]f32{}} ** 4,
        .xattn_to_k = .{&[_]f32{}} ** 4,
        .xattn_to_v = .{&[_]f32{}} ** 4,
        .xattn_to_out = .{&[_]f32{}} ** 4,
        .xattn_to_qb = .{&[_]f32{}} ** 4,
        .xattn_to_kb = .{&[_]f32{}} ** 4,
        .xattn_to_vb = .{&[_]f32{}} ** 4,
        .xattn_to_ob = .{&[_]f32{}} ** 4,
        .xattn_norm_w = .{&[_]f32{}} ** 4,
        .xattn_norm_b = .{&[_]f32{}} ** 4,
        .mid_res_w = .{ .{&[_]f32{}} ** 2, .{&[_]f32{}} ** 2 },
        .mid_res_b = .{ .{&[_]f32{}} ** 2, .{&[_]f32{}} ** 2 },
        .mid_gn_w = .{.{&[_]f32{}} ** 2} ** 2,
        .mid_gn_b = .{.{&[_]f32{}} ** 2} ** 2,
        .mid_attn1_q = &.{},
        .mid_attn1_k = &.{},
        .mid_attn1_v = &.{},
        .mid_attn1_out = &.{},
        .mid_attn1_qb = &.{},
        .mid_attn1_kb = &.{},
        .mid_attn1_vb = &.{},
        .mid_attn1_ob = &.{},
        .mid_attn2_q = &.{},
        .mid_attn2_k = &.{},
        .mid_attn2_v = &.{},
        .mid_attn2_out = &.{},
        .mid_attn2_qb = &.{},
        .mid_attn2_kb = &.{},
        .mid_attn2_vb = &.{},
        .mid_attn2_ob = &.{},
        .mid_attn_norm_w = &.{},
        .mid_attn_norm_b = &.{},
        .up_res_w = undefined,
        .up_res_b = undefined,
        .up_gn_w = undefined,
        .up_gn_b = undefined,
        .up_attn_to_q = .{&[_]f32{}} ** 3,
        .up_attn_to_k = .{&[_]f32{}} ** 3,
        .up_attn_to_v = .{&[_]f32{}} ** 3,
        .up_attn_to_out = .{&[_]f32{}} ** 3,
        .up_attn_to_qb = .{&[_]f32{}} ** 3,
        .up_attn_to_kb = .{&[_]f32{}} ** 3,
        .up_attn_to_vb = .{&[_]f32{}} ** 3,
        .up_attn_to_ob = .{&[_]f32{}} ** 3,
        .up_attn_norm_w = .{&[_]f32{}} ** 3,
        .up_attn_norm_b = .{&[_]f32{}} ** 3,
        .up_xattn_to_q = .{&[_]f32{}} ** 3,
        .up_xattn_to_k = .{&[_]f32{}} ** 3,
        .up_xattn_to_v = .{&[_]f32{}} ** 3,
        .up_xattn_to_out = .{&[_]f32{}} ** 3,
        .up_xattn_to_qb = .{&[_]f32{}} ** 3,
        .up_xattn_to_kb = .{&[_]f32{}} ** 3,
        .up_xattn_to_vb = .{&[_]f32{}} ** 3,
        .up_xattn_to_ob = .{&[_]f32{}} ** 3,
        .up_xattn_norm_w = .{&[_]f32{}} ** 3,
        .up_xattn_norm_b = .{&[_]f32{}} ** 3,
        .conv_out_w = try fill.f(&rng, 4 * 640 * 9),
        .conv_out_b = try fill.f(&rng, 4),
        .conv_norm_w = try fill.f(&rng, 640),
        .conv_norm_b = try fill.f(&rng, 640),
        .time_linear1_w = try fill.f(&rng, 1280 * 256),
        .time_linear1_b = try fill.f(&rng, 1280),
        .time_linear2_w = try fill.f(&rng, 1280 * 1280),
        .time_linear2_b = try fill.f(&rng, 1280),
        .time_proj_w = try fill.f(&rng, 1280),
        .time_proj_b = try fill.f(&rng, 1280),
    };

    // down blocks: 320/640/1280/1280 channels; resnets 2 per block, 2 convs each
    const down_channels = [4]usize{ 320, 640, 1280, 1280 };
    for (0..4) |b| {
        const c = down_channels[b];
        for (0..2) |rn| {
            for (0..2) |cv| {
                wts.down_res_w[b][rn][cv] = try fill.f(&rng, c * c * 9);
                wts.down_res_b[b][rn][cv] = try fill.f(&rng, c);
                wts.down_gn_w[b][rn][cv] = try fill.f(&rng, c);
                wts.down_gn_b[b][rn][cv] = try fill.f(&rng, c);
            }
        }
        if (b < 3) {
            const nc = down_channels[b + 1];
            wts.downsample_w[b + 1] = try fill.f(&rng, nc * c * 9);
            wts.downsample_b[b + 1] = try fill.f(&rng, nc);
        }
        if (b >= 1) {
            wts.attn_to_q[b] = try fill.f(&rng, c * c);
            wts.attn_to_k[b] = try fill.f(&rng, c * c);
            wts.attn_to_v[b] = try fill.f(&rng, c * c);
            wts.attn_to_out[b] = try fill.f(&rng, c * c);
            wts.attn_to_qb[b] = try fill.f(&rng, c);
            wts.attn_to_kb[b] = try fill.f(&rng, c);
            wts.attn_to_vb[b] = try fill.f(&rng, c);
            wts.attn_to_ob[b] = try fill.f(&rng, c);
            wts.attn_norm_w[b] = try fill.f(&rng, c);
            wts.attn_norm_b[b] = try fill.f(&rng, c);
            wts.xattn_to_q[b] = try fill.f(&rng, c * c);
            wts.xattn_to_k[b] = try fill.f(&rng, c * text_dim);
            wts.xattn_to_v[b] = try fill.f(&rng, c * text_dim);
            wts.xattn_to_out[b] = try fill.f(&rng, c * c);
            wts.xattn_to_qb[b] = try fill.f(&rng, c);
            wts.xattn_to_kb[b] = try fill.f(&rng, c);
            wts.xattn_to_vb[b] = try fill.f(&rng, c);
            wts.xattn_to_ob[b] = try fill.f(&rng, c);
            wts.xattn_norm_w[b] = try fill.f(&rng, c);
            wts.xattn_norm_b[b] = try fill.f(&rng, c);
        }
    }
    // mid block
    for (0..2) |rn| {
        for (0..2) |cv| {
            wts.mid_res_w[rn][cv] = try fill.f(&rng, 1280 * 1280 * 9);
            wts.mid_res_b[rn][cv] = try fill.f(&rng, 1280);
            wts.mid_gn_w[rn][cv] = try fill.f(&rng, 1280);
            wts.mid_gn_b[rn][cv] = try fill.f(&rng, 1280);
        }
    }
    wts.mid_attn1_q = try fill.f(&rng, 1280 * 1280);
    wts.mid_attn1_k = try fill.f(&rng, 1280 * 1280);
    wts.mid_attn1_v = try fill.f(&rng, 1280 * 1280);
    wts.mid_attn1_out = try fill.f(&rng, 1280 * 1280);
    wts.mid_attn1_qb = try fill.f(&rng, 1280);
    wts.mid_attn1_kb = try fill.f(&rng, 1280);
    wts.mid_attn1_vb = try fill.f(&rng, 1280);
    wts.mid_attn1_ob = try fill.f(&rng, 1280);
    wts.mid_attn2_q = try fill.f(&rng, 1280 * 1280);
    wts.mid_attn2_k = try fill.f(&rng, 1280 * text_dim);
    wts.mid_attn2_v = try fill.f(&rng, 1280 * text_dim);
    wts.mid_attn2_out = try fill.f(&rng, 1280 * 1280);
    wts.mid_attn2_qb = try fill.f(&rng, 1280);
    wts.mid_attn2_kb = try fill.f(&rng, 1280);
    wts.mid_attn2_vb = try fill.f(&rng, 1280);
    wts.mid_attn2_ob = try fill.f(&rng, 1280);
    wts.mid_attn_norm_w = try fill.f(&rng, 1280);
    wts.mid_attn_norm_b = try fill.f(&rng, 1280);

    // up blocks: 3 blocks x 3 resnets; channels 1280/1280/640 after concat
    const up_out_channels = [3]usize{ 1280, 1280, 640 };
    const up_in_channels = [3]usize{ 2560, 2560, 1920 }; // concat with down skips
    for (0..3) |ub| {
        for (0..3) |rn| {
            for (0..2) |cv| {
                const ic = if (rn == 0) up_in_channels[ub] else up_out_channels[ub];
                wts.up_res_w[ub][rn][cv] = try fill.f(&rng, up_out_channels[ub] * ic * 9);
                wts.up_res_b[ub][rn][cv] = try fill.f(&rng, up_out_channels[ub]);
                wts.up_gn_w[ub][rn][cv] = try fill.f(&rng, up_out_channels[ub]);
                wts.up_gn_b[ub][rn][cv] = try fill.f(&rng, up_out_channels[ub]);
            }
        }
        if (ub < 2) {
            const c = up_out_channels[ub];
            wts.up_attn_to_q[ub] = try fill.f(&rng, c * c);
            wts.up_attn_to_k[ub] = try fill.f(&rng, c * c);
            wts.up_attn_to_v[ub] = try fill.f(&rng, c * c);
            wts.up_attn_to_out[ub] = try fill.f(&rng, c * c);
            wts.up_attn_to_qb[ub] = try fill.f(&rng, c);
            wts.up_attn_to_kb[ub] = try fill.f(&rng, c);
            wts.up_attn_to_vb[ub] = try fill.f(&rng, c);
            wts.up_attn_to_ob[ub] = try fill.f(&rng, c);
            wts.up_attn_norm_w[ub] = try fill.f(&rng, c);
            wts.up_attn_norm_b[ub] = try fill.f(&rng, c);
            wts.up_xattn_to_q[ub] = try fill.f(&rng, c * c);
            wts.up_xattn_to_k[ub] = try fill.f(&rng, c * text_dim);
            wts.up_xattn_to_v[ub] = try fill.f(&rng, c * text_dim);
            wts.up_xattn_to_out[ub] = try fill.f(&rng, c * c);
            wts.up_xattn_to_qb[ub] = try fill.f(&rng, c);
            wts.up_xattn_to_kb[ub] = try fill.f(&rng, c);
            wts.up_xattn_to_vb[ub] = try fill.f(&rng, c);
            wts.up_xattn_to_ob[ub] = try fill.f(&rng, c);
            wts.up_xattn_norm_w[ub] = try fill.f(&rng, c);
            wts.up_xattn_norm_b[ub] = try fill.f(&rng, c);
        }
    }

    // inputs
    const latent = try fill.f(&rng, 4 * h * w);
    const text_emb = try fill.f(&rng, text_seq * text_dim);
    const out = try a.alloc(f32, 4 * h * w);
    try forward(&scratch, wts, .{
        .latent = latent,
        .timestep = 500.0,
        .text_emb = text_emb,
        .text_seq = text_seq,
    }, out);

    for (out) |v| try std.testing.expect(std.math.isFinite(v));
}
