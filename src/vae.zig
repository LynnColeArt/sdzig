//! VAE encoder/decoder for SD1.5 (diffusers v0.6.0 AutoencoderKL), verified
//! against the real vae.safetensors header (248 keys) and the upstream v0.6.0 model sources.
//!
//! Encoder: 3 -> 8ch@H/8 (mean+logvar moments). Each down block has two
//! ResNets, with output widths 128, 256, 512, 512 across the four blocks.
//! Blocks 0..2 end in a stride-2 convolution padded on the right and bottom.
//! mid: r0 -> AttentionBlock(512, 1 head) -> r1 (eps 1e-6)
//! conv_norm_out(GN 32, eps 1e-6) -> silu -> conv_out 512->8.
//! Then quant_conv 8->8 1x1 (caller); latent = moments[0:4] (mode).
//!
//! Decoder: post_quant_conv 4->4 1x1 (caller). conv_in 4->512, mid (same as
//! encoder mid), up blocks (3 resnets each; resnet0 of blocks 2/3 has a
//! 1x1 conv_shortcut): out channels [512, 512, 256, 128]; upsampler
//! (nearest 2x + 3x3 conv pad 1) on blocks 0..2. Then conv_norm_out(GN 32)
//! -> silu -> conv_out 128->3. Pipeline scales decode input by 1/0.18215.
//!
//! VAE ResnetBlock2D order (temb=None, v0.6.0): h = GN1(x) [in_c]; silu;
//! h = conv1(h) [in_c->out_c]; h = GN2(h) [out_c]; silu; h = conv2(h);
//! out = (shortcut?(x) or x) + h. GN1 weights have in_c entries, GN2 out_c.

const std = @import("std");
const conv = @import("conv.zig");
const math = @import("math.zig");
const attention = @import("attention.zig");

pub const Scratch = @import("scratch.zig").Scratch;

pub const eps: f32 = 1e-6;
pub const groups: usize = 32;
pub const scaling_factor: f32 = 0.18215;

fn groupNormSilu(x: []f32, c: usize, weight: []const f32, bias: []const f32) void {
    math.groupNormInPlace(x, groups, c / groups, eps, weight, bias);
    for (x) |*v| v.* = math.silu(v.*);
}

pub const ResnetW = struct {
    conv1_w: []const f32,
    conv1_b: []const f32,
    gn1_w: []const f32,
    gn1_b: []const f32,
    conv2_w: []const f32,
    conv2_b: []const f32,
    gn2_w: []const f32,
    gn2_b: []const f32,
    shortcut_w: ?[]const f32 = null, // 1x1, present when in_c != out_c
    shortcut_b: ?[]const f32 = null,
};

pub const AttnW = struct {
    gn_w: []const f32,
    gn_b: []const f32,
    q_w: []const f32,
    q_b: []const f32,
    k_w: []const f32,
    k_b: []const f32,
    v_w: []const f32,
    v_b: []const f32,
    proj_w: []const f32,
    proj_b: []const f32,
};

pub const VaeWeights = struct {
    // encoder
    enc_conv_in_w: []const f32,
    enc_conv_in_b: []const f32,
    enc_resnets: [4][2]ResnetW,
    enc_ds_w: [4][]const f32,
    enc_ds_b: [4][]const f32,
    enc_mid_resnets: [2]ResnetW,
    enc_mid_attn: AttnW,
    enc_norm_out_w: []const f32,
    enc_norm_out_b: []const f32,
    enc_conv_out_w: []const f32,
    enc_conv_out_b: []const f32,
    quant_conv_w: []const f32, // 8->8 1x1
    quant_conv_b: []const f32,
    // decoder
    post_quant_conv_w: []const f32, // 4->4 1x1
    post_quant_conv_b: []const f32,
    dec_conv_in_w: []const f32,
    dec_conv_in_b: []const f32,
    dec_mid_resnets: [2]ResnetW,
    dec_mid_attn: AttnW,
    dec_resnets: [4][3]ResnetW,
    dec_up_w: [4][]const f32,
    dec_up_b: [4][]const f32,
    dec_norm_out_w: []const f32,
    dec_norm_out_b: []const f32,
    dec_conv_out_w: []const f32,
    dec_conv_out_b: []const f32,
};

/// VAE ResnetBlock2D (no temb), v0.6.0 order:
///   h = GN1(x) [in_c]; silu; h = conv1(h) [in_c->out_c];
///   h = GN2(h) [out_c]; silu; h = conv2(h) [out_c];
///   out = (shortcut?(x) or x) + h.
/// GN1 weight/bias have in_c entries, GN2 have out_c (verified against the
/// real header: down_blocks.1.resnets.0.norm1.weight is [128], norm2 [256]).
fn resnetForward(
    scratch: *Scratch,
    x: []const f32, // [in_c, h, w]
    in_c: usize,
    out_c: usize,
    h: usize,
    w: usize,
    rw: *const ResnetW,
    out: []f32, // [out_c, h, w]
) !void {
    const seq = h * w;
    // GN1 + silu over the input (in_c channels)
    const hbuf = try scratch.allocator().alloc(f32, in_c * seq);
    @memcpy(hbuf, x);
    groupNormSilu(hbuf, in_c, rw.gn1_w, rw.gn1_b);
    // conv1: in_c -> out_c
    const c1 = try scratch.allocator().alloc(f32, out_c * seq);
    const p1 = conv.ConvParams{ .in_c = in_c, .out_c = out_c, .k = 3, .padding = 1 };
    conv.conv2d(p1, hbuf, h, w, rw.conv1_w, rw.conv1_b, c1);
    // GN2 + silu over conv1 output (out_c channels)
    groupNormSilu(c1, out_c, rw.gn2_w, rw.gn2_b);
    // conv2: out_c -> out_c
    const p2 = conv.ConvParams{ .in_c = out_c, .out_c = out_c, .k = 3, .padding = 1 };
    conv.conv2d(p2, c1, h, w, rw.conv2_w, rw.conv2_b, out);
    // residual (or 1x1 shortcut when channels change)
    if (rw.shortcut_w) |sw| {
        const psc = conv.ConvParams{ .in_c = in_c, .out_c = out_c, .k = 1, .padding = 0 };
        const sc = try scratch.allocator().alloc(f32, out_c * seq);
        conv.conv2d(psc, x, h, w, sw, rw.shortcut_b, sc);
        for (out, sc) |*o, sv| o.* += sv;
    } else {
        std.debug.assert(in_c == out_c);
        for (out, x) |*o, xv| o.* += xv;
    }
}

/// AttentionBlock (v0.6.0): res = x; h = GN(x); q/k/v = Linear(h) (single
/// head, bias); scores = (q*s) @ (k*s)^T with s = 1/sqrt(sqrt(C)); softmax;
/// out = (proj(attn @ v) + res). seq = h*w can be 4096+ so scores need O(n^2).
fn attentionBlock(
    scratch: *Scratch,
    x: []const f32, // [c, h, w]
    c: usize,
    h: usize,
    w: usize,
    aw: *const AttnW,
    out: []f32, // [c, h, w]
) !void {
    const seq = h * w;
    const hbuf = try scratch.allocator().alloc(f32, c * seq);
    @memcpy(hbuf, x);
    math.groupNormInPlace(hbuf, groups, c / groups, eps, aw.gn_w, aw.gn_b);

    // q/k/v projections: [c, seq] = W [c, c] @ hbuf [c, seq] + b
    const q = try scratch.allocator().alloc(f32, c * seq);
    const k = try scratch.allocator().alloc(f32, c * seq);
    const v = try scratch.allocator().alloc(f32, c * seq);
    linearLayer(aw.q_w, aw.q_b, hbuf, c, seq, q);
    linearLayer(aw.k_w, aw.k_b, hbuf, c, seq, k);
    linearLayer(aw.v_w, aw.v_b, hbuf, c, seq, v);

    // v0.6.0 scales q and k each by 1/sqrt(sqrt(c)); the product equals
    // 1/sqrt(c), which attention.attention already applies via head_dim.
    // Do NOT pre-scale here (that would double-scale the scores).

    // Single-head attention. The attention kernel wants [seq, head_dim];
    // transpose q/k/v from channel-major [c, seq] to seq-major [seq, c].
    const qt = try scratch.allocator().alloc(f32, seq * c);
    const kt = try scratch.allocator().alloc(f32, seq * c);
    const vt = try scratch.allocator().alloc(f32, seq * c);
    for (0..seq) |i| {
        for (0..c) |ch_| {
            qt[i * c + ch_] = q[ch_ * seq + i];
            kt[i * c + ch_] = k[ch_ * seq + i];
            vt[i * c + ch_] = v[ch_ * seq + i];
        }
    }
    const attn_out = try scratch.allocator().alloc(f32, seq * c); // [seq, c]
    if (!try @import("gpu.zig").tryAttention(seq, seq, 1, c, qt, kt, vt, attn_out)) {
        const scores = try scratch.allocator().alloc(f32, seq);
        attention.attention(seq, seq, c, qt, kt, vt, attn_out, scores);
    }

    // Transpose back to channel-major [c, seq] for the linear layer.
    const attn_t = try scratch.allocator().alloc(f32, c * seq);
    for (0..seq) |i| {
        for (0..c) |ch_| {
            attn_t[ch_ * seq + i] = attn_out[i * c + ch_];
        }
    }
    // proj_attn then residual
    linearLayer(aw.proj_w, aw.proj_b, attn_t, c, seq, out);
    for (out, x) |*o, xv| o.* += xv;
}

/// y[o, i] = sum_c W[o, c] * x[c, i] + b[o]; x and y are [c, seq] / [o, seq].
fn linearLayer(w: []const f32, b: []const f32, x: []const f32, c: usize, seq: usize, y: []f32) void {
    conv.conv2d(.{ .in_c = c, .out_c = c, .k = 1 }, x, 1, seq, w, b, y);
}

/// Nearest 2x upsample: out [c, 2h, 2w].
fn upsampleNearest(x: []const f32, c: usize, h: usize, w: usize, out: []f32) void {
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

/// Downsample2D with padding=0 (VAE): asymmetric pad right/bottom (+1), then
/// stride-2 3x3 conv. in [c, h, w] -> out [c, h/2, w/2].
fn downsampleVae(
    scratch: *Scratch,
    x: []const f32,
    c: usize,
    h: usize,
    w: usize,
    cw: []const f32,
    cb: []const f32,
    out: []f32,
) !void {
    const ph = h + 1;
    const pw = w + 1;
    const padded = try scratch.allocator().alloc(f32, c * ph * pw);
    @memset(padded, 0);
    for (0..c) |ch| {
        for (0..h) |y| {
            @memcpy(padded[ch * ph * pw + y * pw .. ch * ph * pw + y * pw + w], x[ch * h * w + y * w .. ch * h * w + (y + 1) * w]);
        }
    }
    const p = conv.ConvParams{ .in_c = c, .out_c = c, .k = 3, .stride = 2, .padding = 0 };
    conv.conv2d(p, padded, ph, pw, cw, cb, out);
}

/// Upsample2D(use_conv=True): nearest 2x then 3x3 conv pad 1, same channels.
fn upsampleConv(
    scratch: *Scratch,
    x: []const f32,
    c: usize,
    h: usize,
    w: usize,
    cw: []const f32,
    cb: []const f32,
    out: []f32,
) !void {
    const oh = h * 2;
    const ow = w * 2;
    const up = try scratch.allocator().alloc(f32, c * oh * ow);
    upsampleNearest(x, c, h, w, up);
    const p = conv.ConvParams{ .in_c = c, .out_c = c, .k = 3, .padding = 1 };
    conv.conv2d(p, up, oh, ow, cw, cb, out);
}

/// Optional capture sink (shared shape with unet.Capture).
pub const Capture = struct {
    map: std.StringHashMap([]const f32),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) Capture {
        return .{ .map = std.StringHashMap([]const f32).init(allocator), .allocator = allocator };
    }
    pub fn deinit(self: *Capture) void {
        var it = self.map.valueIterator();
        while (it.next()) |v| self.allocator.free(v.*);
        self.map.deinit();
    }
    pub fn record(self: *Capture, name: []const u8, data: []const f32) !void {
        const copy = try self.allocator.dupe(f32, data);
        try self.map.put(try self.allocator.dupe(u8, name), copy);
    }
};

fn midWeights(r0: *const ResnetW, aw: *const AttnW, r1: *const ResnetW) @import("gpu.zig").VaeMidWeights {
    return .{
        .resnet = .{ vaeResidual(r0.*), vaeResidual(r1.*) },
        .norm_w = aw.gn_w.ptr,
        .norm_b = aw.gn_b.ptr,
        .qkv_w = .{ aw.q_w.ptr, aw.k_w.ptr, aw.v_w.ptr },
        .qkv_b = .{ aw.q_b.ptr, aw.k_b.ptr, aw.v_b.ptr },
        .out_w = aw.proj_w.ptr,
        .out_b = aw.proj_b.ptr,
    };
}

/// Mid block: resnet0 -> AttentionBlock -> resnet1 (512ch).
fn midForward(
    scratch: *Scratch,
    x: []const f32,
    h: usize,
    w: usize,
    r0: *const ResnetW,
    aw: *const AttnW,
    r1: *const ResnetW,
    out: []f32,
    cap: ?*Capture,
    prefix: []const u8,
) !void {
    if (cap == null and h * w <= 4096) {
        if (@import("gpu.zig").active) |gpu| if (!gpu.failed) {
            if (gpu.vae_mid) |dispatch| {
                const weights = midWeights(r0, aw, r1);
                const scale = 1.0 / @sqrt(@as(f32, 512));
                const status = dispatch(gpu.handle, x.ptr, out.ptr, @intCast(h), @intCast(w), scale, &weights);
                if (status == 0) {
                    gpu.dispatches += 16;
                    return;
                }
                if (status != 1) return error.GpuDispatchFailed;
            }
        };
    }
    const m0 = try scratch.allocator().alloc(f32, 512 * h * w);
    try resnetForward(scratch, x, 512, 512, h, w, r0, m0);
    if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "{s}.resnet.0", .{prefix}), m0);
    const ma = try scratch.allocator().alloc(f32, 512 * h * w);
    try attentionBlock(scratch, m0, 512, h, w, aw, ma);
    if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "{s}.attn", .{prefix}), ma);
    try resnetForward(scratch, ma, 512, 512, h, w, r1, out);
    if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "{s}.resnet.1", .{prefix}), out);
}

/// Encode [3, H, W] RGB -> moments [8, H/8, W/8] (pre-quant_conv).
/// Apply quantConv before sampling the posterior mean and log variance.
pub fn encode(scratch: *Scratch, weights: *const VaeWeights, rgb: []const f32, h: usize, w: usize, out: []f32) !void {
    try encodeCap(scratch, weights, rgb, h, w, out, null);
}

fn encoderDownWeights(weights: *const VaeWeights) @import("gpu.zig").EncoderDownWeights {
    var graph: @import("gpu.zig").EncoderDownWeights = undefined;
    graph.input_w = weights.enc_conv_in_w.ptr;
    graph.input_b = weights.enc_conv_in_b.ptr;
    for (weights.enc_resnets, &graph.blocks) |block, *dst| {
        for (block, dst) |rw, *r| r.* = vaeResidual(rw);
    }
    for (0..3) |b| {
        graph.down_w[b] = weights.enc_ds_w[b].ptr;
        graph.down_b[b] = weights.enc_ds_b[b].ptr;
    }
    return graph;
}

/// Encode through quant_conv. The sampling step consumes eight CHW moment channels.
pub fn encodeQuantized(scratch: *Scratch, weights: *const VaeWeights, rgb: []const f32, h: usize, w: usize, out: []f32) !void {
    if (h < 8 or w < 8 or h > std.math.maxInt(usize) / 3 / w) return error.InvalidResolution;
    const spatial = (h / 8) * (w / 8);
    if (rgb.len != 3 * h * w or out.len != 8 * spatial) return error.InvalidImageLength;
    resident: {
        const gpu = @import("gpu.zig").active orelse break :resident;
        const dispatch = gpu.encoder orelse break :resident;
        if (gpu.failed or gpu.encoder_down == null or gpu.vae_mid == null or spatial > 4096) break :resident;
        const down = encoderDownWeights(weights);
        const mid = midWeights(&weights.enc_mid_resnets[0], &weights.enc_mid_attn, &weights.enc_mid_resnets[1]);
        const tail = @import("gpu.zig").EncoderOutputWeights{
            .norm_w = weights.enc_norm_out_w.ptr,
            .norm_b = weights.enc_norm_out_b.ptr,
            .conv_w = weights.enc_conv_out_w.ptr,
            .conv_b = weights.enc_conv_out_b.ptr,
            .quant_w = weights.quant_conv_w.ptr,
            .quant_b = weights.quant_conv_b.ptr,
        };
        const scale = 1.0 / @sqrt(@as(f32, 512));
        const status = dispatch(gpu.handle, rgb.ptr, out.ptr, @intCast(h), @intCast(w), scale, &down, &mid, &tail);
        if (status == 0) {
            gpu.dispatches += 46 + 16 + 3;
            return;
        }
        if (status != 1) return error.GpuDispatchFailed;
    }
    const moments = try scratch.allocator().alloc(f32, out.len);
    try encode(scratch, weights, rgb, h, w, moments);
    try quantConv(scratch, weights, moments, h / 8, w / 8, out);
}

fn encoderDown(scratch: *Scratch, weights: *const VaeWeights, rgb: []const f32, h: usize, w: usize, cap: ?*Capture) ![]f32 {
    if (cap == null) {
        if (@import("gpu.zig").active) |gpu| if (gpu.encoder_down) |dispatch| {
            const graph = encoderDownWeights(weights);
            const result = try scratch.allocator().alloc(f32, 512 * (h / 8) * (w / 8));
            const status = dispatch(gpu.handle, rgb.ptr, result.ptr, @intCast(h), @intCast(w), &graph);
            if (status == 0) {
                gpu.dispatches += 46;
                return result;
            }
            if (status != 1) return error.GpuDispatchFailed;
            scratch.allocator().free(result);
        };
    }
    // conv_in: 3 -> 128
    var cur = try scratch.allocator().alloc(f32, 128 * h * w);
    const p_in = conv.ConvParams{ .in_c = 3, .out_c = 128, .k = 3, .padding = 1 };
    conv.conv2d(p_in, rgb, h, w, weights.enc_conv_in_w, weights.enc_conv_in_b, cur);
    if (cap) |c| try c.record("enc_conv_in", cur);
    var ch = h;
    var cw = w;

    // Down blocks (v0.6.0 DownEncoderBlock2D): resnets first, then the
    // downsampler (if any). Real header shows downsamplers on blocks 0,1,2
    // (128->128, 256->256, 512->512), none on block 3:
    //   block0: r0,r1 128 @H    -> ds 128 @H/2
    //   block1: r0 128->256, r1 256 @H/2 -> ds 256 @H/4
    //   block2: r0 256->512, r1 512 @H/4 -> ds 512 @H/8
    //   block3: r0,r1 512 @H/8 (no ds)
    // For 512px input the mid block runs at 64x64 -> latent 64x64.
    const block_ch = [4]usize{ 128, 256, 512, 512 };
    for (0..4) |block| {
        // resnet0 (changes channels if block >= 1)
        const in_c = if (block == 0) 128 else block_ch[block - 1];
        const out_c = block_ch[block];
        const r0 = try scratch.allocator().alloc(f32, out_c * ch * cw);
        try resnetForward(scratch, cur, in_c, out_c, ch, cw, &weights.enc_resnets[block][0], r0);
        if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "enc_down.{d}.resnet.0", .{block}), r0);
        cur = r0;
        // resnet1 (same channels)
        const r1 = try scratch.allocator().alloc(f32, out_c * ch * cw);
        try resnetForward(scratch, cur, out_c, out_c, ch, cw, &weights.enc_resnets[block][1], r1);
        if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "enc_down.{d}.resnet.1", .{block}), r1);
        cur = r1;
        // downsampler (blocks 0..2)
        if (block < 3) {
            const nh = ch / 2;
            const nw = cw / 2;
            const ds = try scratch.allocator().alloc(f32, out_c * nh * nw);
            try downsampleVae(scratch, cur, out_c, ch, cw, weights.enc_ds_w[block], weights.enc_ds_b[block], ds);
            if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "enc_down.{d}.downsample", .{block}), ds);
            cur = ds;
            ch = nh;
            cw = nw;
        }
    }

    return cur;
}

pub fn encodeCap(scratch: *Scratch, weights: *const VaeWeights, rgb: []const f32, h: usize, w: usize, out: []f32, cap: ?*Capture) !void {
    var cur = try encoderDown(scratch, weights, rgb, h, w, cap);
    const ch = h / 8;
    const cw = w / 8;
    // mid: resnet0 -> attention -> resnet1 @ 512 x H/8
    const m = try scratch.allocator().alloc(f32, 512 * ch * cw);
    try midForward(scratch, cur, ch, cw, &weights.enc_mid_resnets[0], &weights.enc_mid_attn, &weights.enc_mid_resnets[1], m, cap, "enc_mid");
    cur = m;

    // conv_norm_out -> silu -> conv_out 512->8
    // Capture records the GroupNorm output (pre-silu) to match the torch
    // forward hook on the conv_norm_out module.
    const gn = try scratch.allocator().alloc(f32, 512 * ch * cw);
    @memcpy(gn, cur);
    math.groupNormInPlace(gn, groups, 512 / groups, eps, weights.enc_norm_out_w, weights.enc_norm_out_b);
    if (cap) |c| try c.record("enc_norm_out", gn);
    for (gn) |*v| v.* = math.silu(v.*);
    const p_out = conv.ConvParams{ .in_c = 512, .out_c = 8, .k = 3, .padding = 1 };
    conv.conv2d(p_out, gn, ch, cw, weights.enc_conv_out_w, weights.enc_conv_out_b, out);
    if (cap) |c| try c.record("enc_conv_out", out);
}

/// Apply quant_conv 8->8 1x1 to moments [8, h, w].
pub fn quantConv(scratch: *Scratch, weights: *const VaeWeights, moments: []const f32, h: usize, w: usize, out: []f32) !void {
    _ = scratch;
    const p = conv.ConvParams{ .in_c = 8, .out_c = 8, .k = 1, .padding = 0 };
    conv.conv2d(p, moments, h, w, weights.quant_conv_w, weights.quant_conv_b, out);
}

fn vaeResidual(rw: ResnetW) @import("gpu.zig").ResidualWeights {
    return .{
        .norm1_w = rw.gn1_w.ptr,
        .norm1_b = rw.gn1_b.ptr,
        .conv1_w = rw.conv1_w.ptr,
        .conv1_b = rw.conv1_b.ptr,
        .norm2_w = rw.gn2_w.ptr,
        .norm2_b = rw.gn2_b.ptr,
        .conv2_w = rw.conv2_w.ptr,
        .conv2_b = rw.conv2_b.ptr,
        .shortcut_w = if (rw.shortcut_w) |weight| weight.ptr else null,
        .shortcut_b = if (rw.shortcut_b) |b| b.ptr else null,
    };
}

/// Decode [4, h, w] latent -> [3, h*8, w*8] RGB. Input should already be
/// divided by scaling_factor (0.18215) per the diffusers pipeline.
pub fn decode(scratch: *Scratch, weights: *const VaeWeights, latent: []const f32, h: usize, w: usize, out: []f32) !void {
    try decodeCap(scratch, weights, latent, h, w, out, null);
}

pub fn decodeCap(scratch: *Scratch, weights: *const VaeWeights, latent: []const f32, h: usize, w: usize, out: []f32, cap: ?*Capture) !void {
    const t0 = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real);
    // post_quant_conv 4->4 1x1
    const pq = try scratch.allocator().alloc(f32, 4 * h * w);
    {
        const p = conv.ConvParams{ .in_c = 4, .out_c = 4, .k = 1, .padding = 0 };
        conv.conv2d(p, latent, h, w, weights.post_quant_conv_w, weights.post_quant_conv_b, pq);
    }
    if (cap) |c| try c.record("dec_post_quant", pq);

    // conv_in: 4 -> 512
    var cur = try scratch.allocator().alloc(f32, 512 * h * w);
    const p_in = conv.ConvParams{ .in_c = 4, .out_c = 512, .k = 3, .padding = 1 };
    conv.conv2d(p_in, pq, h, w, weights.dec_conv_in_w, weights.dec_conv_in_b, cur);
    if (cap) |c| try c.record("dec_conv_in", cur);
    std.debug.print("[vae] conv_in: {d}ms\n", .{t0.durationTo(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real)).toMilliseconds()});
    const t1 = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real);

    // mid: resnet0 -> attention -> resnet1 @ 512 x h
    const m = try scratch.allocator().alloc(f32, 512 * h * w);
    try midForward(scratch, cur, h, w, &weights.dec_mid_resnets[0], &weights.dec_mid_attn, &weights.dec_mid_resnets[1], m, cap, "dec_mid");
    cur = m;
    std.debug.print("[vae] mid: {d}ms\n", .{t1.durationTo(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real)).toMilliseconds()});
    if (cap == null) {
        if (@import("gpu.zig").active) |gpu| if (gpu.decoder_up) |dispatch| {
            var graph: @import("gpu.zig").DecoderUpWeights = undefined;
            for (weights.dec_resnets, &graph.blocks) |block, *dst| {
                for (block, dst) |rw, *r| r.* = vaeResidual(rw);
            }
            for (0..3) |b| {
                graph.up_w[b] = weights.dec_up_w[b].ptr;
                graph.up_b[b] = weights.dec_up_b[b].ptr;
            }
            graph.norm_w = weights.dec_norm_out_w.ptr;
            graph.norm_b = weights.dec_norm_out_b.ptr;
            graph.rgb_w = weights.dec_conv_out_w.ptr;
            graph.rgb_b = weights.dec_conv_out_b.ptr;
            const status = dispatch(gpu.handle, cur.ptr, out.ptr, @intCast(h), @intCast(w), &graph);
            if (status == 0) {
                gpu.dispatches += 70;
                return;
            }
            if (status != 1) return error.GpuDispatchFailed;
        };
    }
    const t2 = std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real);
    var ch = h;
    var cw = w;

    // up blocks: 3 resnets each; out channels [512, 512, 256, 128].
    // resnet0 of blocks 2/3 has conv_shortcut (in != out); resnet0 of block 1
    // takes the upsampler output (512ch) so in==out==512.
    const up_out_c = [4]usize{ 512, 512, 256, 128 };
    for (0..4) |ub| {
        const out_c = up_out_c[ub];
        if (ub == 3 and cap == null) {
            if (@import("gpu.zig").active) |gpu| if (gpu.decoder_last) |dispatch| {
                const result = try scratch.allocator().alloc(f32, out_c * ch * cw);
                var blocks: [3]@import("gpu.zig").DecoderResidual = undefined;
                for (weights.dec_resnets[ub], &blocks) |rw, *dst| dst.* = vaeResidual(rw);
                const status = dispatch(gpu.handle, cur.ptr, result.ptr, @intCast(ch), @intCast(cw), &blocks);
                if (status == 0) {
                    gpu.dispatches += 16;
                    cur = result;
                    break;
                }
                if (status != 1) return error.GpuDispatchFailed;
                scratch.allocator().free(result);
            };
        }
        for (0..3) |rn| {
            const in_c = if (rn == 0) (if (ub == 0) 512 else up_out_c[ub - 1]) else out_c;
            const r = try scratch.allocator().alloc(f32, out_c * ch * cw);
            try resnetForward(scratch, cur, in_c, out_c, ch, cw, &weights.dec_resnets[ub][rn], r);
            if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "dec_up.{d}.resnet.{d}", .{ ub, rn }), r);
            cur = r;
        }
        if (ub < 3) {
            const nh = ch * 2;
            const nw = cw * 2;
            const us = try scratch.allocator().alloc(f32, out_c * nh * nw);
            try upsampleConv(scratch, cur, out_c, ch, cw, weights.dec_up_w[ub], weights.dec_up_b[ub], us);
            if (cap) |c| try c.record(try std.fmt.allocPrint(scratch.allocator(), "dec_up.{d}.upsample", .{ub}), us);
            cur = us;
            ch = nh;
            cw = nw;
        }
        std.debug.print("[vae] up block {d} (ch={d}): {d}ms\n", .{ ub, ch, t2.durationTo(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .real)).toMilliseconds() });
    }

    // conv_norm_out -> silu -> conv_out 128->3
    // Capture records the GroupNorm output (pre-silu) to match the torch
    // forward hook on the conv_norm_out module.
    const gn = try scratch.allocator().alloc(f32, 128 * ch * cw);
    @memcpy(gn, cur);
    math.groupNormInPlace(gn, groups, 128 / groups, eps, weights.dec_norm_out_w, weights.dec_norm_out_b);
    if (cap) |c| try c.record("dec_norm_out", gn);
    for (gn) |*v| v.* = math.silu(v.*);
    const p_out = conv.ConvParams{ .in_c = 128, .out_c = 3, .k = 3, .padding = 1 };
    conv.conv2d(p_out, gn, ch, cw, weights.dec_conv_out_w, weights.dec_conv_out_b, out);
    if (cap) |c| try c.record("dec_conv_out", out);
}

// ---------- tests ----------

test "VAE downsample pad-0 asymmetric halves odd sizes" {
    // 3x3 input -> pad right/bottom to 4x4 -> stride-2 3x3 conv -> 2x2 out
    var scratch = Scratch.init(std.testing.allocator);
    defer scratch.deinit();
    const x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }; // 1x3x3
    const cb = [_]f32{0};
    var out = [_]f32{0} ** 4;
    // center-tap kernel: out = center pixel of each 3x3 window
    var center = [_]f32{ 0, 0, 0, 0, 1, 0, 0, 0, 0 };
    try downsampleVae(&scratch, &x, 1, 3, 3, &center, &cb, &out);
    // padded 4x4: [1 2 3 0; 4 5 6 0; 7 8 9 0; 0 0 0 0]
    // stride-2 3x3 center taps at (1,1),(1,3),(3,1),(3,3): 5, 0, 0, 0
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[3], 1e-6);
}

test "nearest upsample 2x" {
    const x = [_]f32{ 1, 2, 3, 4 };
    var out = [_]f32{0} ** 16;
    upsampleNearest(&x, 1, 2, 2, &out);
    try std.testing.expectEqual(@as(f32, 1), out[0]);
    try std.testing.expectEqual(@as(f32, 1), out[1]);
    try std.testing.expectEqual(@as(f32, 2), out[2]);
    try std.testing.expectEqual(@as(f32, 4), out[15]);
}
