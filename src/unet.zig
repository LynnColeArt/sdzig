//! SD1.5 UNet forward — faithful port of diffusers v0.6.0
//! (UNet2DConditionModel + CrossAttnDownBlock2D / DownBlock2D /
//!  UNetMidBlock2DCrossAttn / UpBlock2D / CrossAttnUpBlock2D +
//!  ResnetBlock2D + SpatialTransformer + BasicTransformerBlock).
//!
//! Ground truth verified against:
//!   - the real SD1.5 safetensors key inventory (.ref/unet_header.json, 686 keys)
//!   - upstream Diffusers v0.6.0 model sources
//!   - the real unet/config.json (attention_head_dim=8, norm_eps=1e-5,
//!     norm_num_groups=32, block_out_channels=[320,640,1280,1280],
//!     downsample_padding=1, layers_per_block=2)
//!
//! Layout: NCHW f32, batch 1. All tensors are flat row-major slices; shapes
//! are asserted at load time by the loader (see pipeline.zig).
//!
//! Exact orderings implemented here (diffusers v0.6.0):
//!   ResnetBlock2D:  h = GN1(x); h = silu(h); h = conv1(h);
//!                   h += time_emb_proj(silu(temb)); h = GN2(h); h = silu(h);
//!                   h = conv2(h); out = (conv_shortcut?(x) : x) + h
//!   SpatialTransformer: residual = x; h = GN(x); h = proj_in(h);
//!                   h = BasicTransformerBlock(h, context); h = proj_out(h);
//!                   out = h + residual
//!   BasicTransformerBlock:
//!                   x += attn1(LN1(x)); x += attn2(LN2(x), context);
//!                   x += FF(LN3(x));  FF = GEGLU: net.0.proj -> [a, gate],
//!                   a * gelu(gate) -> net.2
//!   CrossAttention: q/k/v have NO bias; to_out.0 has bias; heads=8,
//!                   scale = d_head^-0.5; softmax over keys.
//!   DownBlock (CrossAttn): for each (resnet, attn) pair: resnet then attn;
//!                   then downsamplers.0 (pad-0 asymmetric + stride-2 conv).
//!   UNet top level: down_block_res_samples = (conv_in_out, *resnet outs);
//!                   up block i pops the LAST n_resnets entries as skips.

const std = @import("std");
const conv = @import("conv.zig");
const math = @import("math.zig");
const attention = @import("attention.zig");
pub const Scratch = @import("scratch.zig").Scratch;

/// SD1.5 UNet constants (from unet/config.json).
pub const num_heads: usize = 8;
pub const cross_dim: usize = 768; // CLIP text embedding dim
pub const down_channels: [4]usize = .{ 320, 640, 1280, 1280 };
pub const up_out_channels: [4]usize = .{ 1280, 1280, 640, 320 };
pub const resnet_eps: f32 = 1e-6; // ResnetBlock2D GroupNorm eps (hardcoded in diffusers)
pub const gn_eps: f32 = 1e-5; // unet config norm_eps (SpatialTransformer norm + conv_norm_out)

/// One attention module = SpatialTransformer with one BasicTransformerBlock:
/// GN -> proj_in (1x1) -> {attn1 self, attn2 cross, GEGLU ff} -> proj_out (1x1) -> +residual.
/// q/k/v weights have no bias; only to_out.0.weight/bias exist.
pub const AttnW = struct {
    norm_w: []const f32,
    norm_b: []const f32,
    proj_in_w: []const f32,
    proj_in_b: []const f32,
    proj_out_w: []const f32,
    proj_out_b: []const f32,
    ln1_w: []const f32,
    ln1_b: []const f32,
    ln2_w: []const f32,
    ln2_b: []const f32,
    ln3_w: []const f32,
    ln3_b: []const f32,
    a1_q: []const f32,
    a1_k: []const f32,
    a1_v: []const f32,
    a1_out_w: []const f32,
    a1_out_b: []const f32,
    a2_q: []const f32,
    a2_k: []const f32,
    a2_v: []const f32,
    a2_out_w: []const f32,
    a2_out_b: []const f32,
    ff_proj_w: []const f32, // [2*inner, dim]
    ff_proj_b: []const f32,
    ff_out_w: []const f32, // [dim, inner]
    ff_out_b: []const f32,
    // Lazily-filled cross-attention K/V projections of the text embedding.
    // Per-module: each attention block has its own a2_k/a2_v weights, so the
    // cache lives on the module, not shared across blocks. Constant across DDIM
    // steps (same text embedding), filled on first use.
    cross_kv: ?CrossKVCache = null,
    previous_kv: ?CrossKVCache = null,
};

/// Cached cross-attention K/V projections for one (dim, text_seq) shape.
pub const CrossKV = struct {
    dim: usize,
    text_seq: usize,
    k: []f32, // [text_seq, dim]
    v: []f32, // [text_seq, dim]
};

/// One ResnetBlock2D. `shortcut` is non-null only where in_c != out_c
/// (down_blocks.1/2.resnets.0 and up_blocks.2/3.resnets.0).
pub const ResnetW = struct {
    conv1_w: []const f32,
    conv1_b: []const f32,
    gn1_w: []const f32,
    gn1_b: []const f32,
    conv2_w: []const f32,
    conv2_b: []const f32,
    gn2_w: []const f32,
    gn2_b: []const f32,
    temb_w: []const f32, // time_emb_proj [out_c, 1280]
    temb_b: []const f32,
    shortcut_w: ?[]const f32 = null, // conv_shortcut [out_c, in_c, 1, 1]
    shortcut_b: ?[]const f32 = null,
};

/// Full UNet weight set. Flat slices; the loader asserts shapes.
pub const Weights = struct {
    input_channels: usize = 4,
    conv_in_w: []const f32,
    conv_in_b: []const f32,
    conv_out_w: []const f32,
    conv_out_b: []const f32,
    conv_norm_w: []const f32, // conv_norm_out (GroupNorm)
    conv_norm_b: []const f32,
    // time embedding: linear_1 (320->1280), linear_2 (1280->1280). No time_proj.
    time_linear1_w: []const f32,
    time_linear1_b: []const f32,
    time_linear2_w: []const f32,
    time_linear2_b: []const f32,
    // down blocks 0..2: 2 (resnet, attn) pairs + 1 downsampler; block 3: 2 resnets only
    down_resnets: [4][2]ResnetW,
    down_attn: [3][2]AttnW, // down_blocks.{0,1,2}.attentions.{0,1}
    downsample_w: [3][]const f32, // downsamplers.0.conv.weight [out_c, in_c, 3, 3]
    downsample_b: [3][]const f32,
    // mid block: resnets.0, attentions.0, resnets.1
    mid_resnets: [2]ResnetW,
    mid_attn: AttnW,
    // up blocks 0..3: 3 resnets each; attention after EVERY resnet for blocks 1..3;
    // upsampler at end of blocks 0..2 (block 3 has none)
    up_resnets: [4][3]ResnetW,
    up_attn: [3][3]AttnW, // up_blocks.{1,2,3}.attentions.{0,1,2}
    upsample_w: [3][]const f32, // up_blocks.{0,1,2}.upsamplers.0.conv.weight
    upsample_b: [3][]const f32,
};

/// One attention module’s projected keys and values for one embedding.
pub const CrossKVCache = struct {
    dim: usize,
    text_seq: usize,
    /// FNV-1a hash of the text embedding bytes. The cache is only reused when
    /// the embedding content matches, so two different prompts in one process
    /// (e.g. an Acamorph Context reused across generations) never share K/V.
    content_hash: u64,
    /// Changes every time this module projects a host pair, including when
    /// it recomputes the same embedding after eviction or a backend change.
    revision: u64 = 0,
    k: []f32,
    v: []f32,
};

pub const UnetInput = struct {
    shape: ?struct { h: usize, w: usize } = null,
    latent: []const f32, // [input_channels, h, w]
    timestep: f32,
    text_emb: []const f32, // [text_seq, 768]
    text_seq: usize,
};

// ---------- helpers ----------

fn groupNormSilu(x: []f32, c: usize, groups: usize, weight: []const f32, bias: []const f32, eps: f32) void {
    if (weight.len != c) {
        std.debug.print("GROUPNORM MISMATCH: x.len={d} c={d} groups={d} weight.len={d}\n", .{ x.len, c, groups, weight.len });
    }
    math.groupNormInPlace(x, groups, c / groups, eps, weight, bias);
    for (x) |*v| v.* = math.silu(v.*);
}

/// GroupNorm (no activation) in place.
fn groupNorm(x: []f32, c: usize, groups: usize, weight: []const f32, bias: []const f32, eps: f32) void {
    math.groupNormInPlace(x, groups, c / groups, eps, weight, bias);
}

/// LayerNorm [seq, c] token matrix into `out` (diffusers nn.LayerNorm, eps 1e-5).
fn tokenLayerNorm(scratch: *Scratch, x: []const f32, seq: usize, c: usize, norm_w: []const f32, norm_b: []const f32) ![]f32 {
    const xt = try scratch.allocator().alloc(f32, seq * c);
    for (0..seq) |s| {
        var mean: f32 = 0;
        for (0..c) |ch| mean += x[s * c + ch];
        mean /= @as(f32, @floatFromInt(c));
        var varsum: f32 = 0;
        for (0..c) |ch| {
            const d = x[s * c + ch] - mean;
            varsum += d * d;
        }
        const inv = 1.0 / @sqrt(varsum / @as(f32, @floatFromInt(c)) + 1e-5);
        for (0..c) |ch| xt[s * c + ch] = (x[s * c + ch] - mean) * inv * norm_w[ch] + norm_b[ch];
    }
    return xt;
}

/// Linear projection: out[s, o] = sum_i in[s, i] * w[o, i] (+ b[o]).
/// in [seq, in_dim], w [out_dim, in_dim], out [seq, out_dim].
fn linearRows(out: []f32, inp: []const f32, seq: usize, in_dim: usize, out_dim: usize, w: []const f32, bias: ?[]const f32) void {
    if (@import("gpu.zig").active) |gpu| {
        if (!gpu.failed) {
            const rc = gpu.convolve(gpu.handle, inp.ptr, w.ptr, if (bias) |b| b.ptr else null, out.ptr, 1, @intCast(seq), @intCast(in_dim), @intCast(out_dim), 1, 1, 0, 1);
            if (rc == 0) {
                gpu.dispatches += 1;
                return;
            }
            gpu.failed = true;
        }
    }

    @import("projection.zig").rows(.vector, out, inp, seq, in_dim, out_dim, w, bias);
}

/// Multi-head attention wrapper. Q [seq_q, dim], K/V [seq_k, dim],
/// out [seq_q, dim]. heads = num_heads, scale = d_head^-0.5.
pub fn attnMultiHeadPublic(
    scratch: *Scratch,
    seq_q: usize,
    seq_k: usize,
    dim: usize,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
) !void {
    const d_head = dim / num_heads;
    if (try @import("gpu.zig").tryAttention(seq_q, seq_k, num_heads, d_head, q, k, v, out)) return;
    // Gather all heads into contiguous [num_heads, seq, d_head] blocks in one
    // pass, run the batched kernel, then scatter back. This avoids the
    // per-head gather/softmax/scatter round trips of the old loop.
    const qh = try scratch.allocator().alloc(f32, num_heads * seq_q * d_head);
    const kh = try scratch.allocator().alloc(f32, num_heads * seq_k * d_head);
    const vh = try scratch.allocator().alloc(f32, num_heads * seq_k * d_head);
    for (0..num_heads) |h| {
        const off = h * d_head;
        for (0..seq_q) |s| @memcpy(qh[(h * seq_q + s) * d_head ..][0..d_head], q[s * dim + off ..][0..d_head]);
        for (0..seq_k) |s| {
            @memcpy(kh[(h * seq_k + s) * d_head ..][0..d_head], k[s * dim + off ..][0..d_head]);
            @memcpy(vh[(h * seq_k + s) * d_head ..][0..d_head], v[s * dim + off ..][0..d_head]);
        }
    }
    const oh = try scratch.allocator().alloc(f32, num_heads * seq_q * d_head);
    const scores = try scratch.allocator().alloc(f32, num_heads * seq_k);
    attention.attentionBatched(num_heads, seq_q, seq_k, d_head, qh, kh, vh, oh, scores);
    for (0..num_heads) |h| {
        const off = h * d_head;
        for (0..seq_q) |s| {
            @memcpy(out[s * dim + off ..][0..d_head], oh[(h * seq_q + s) * d_head ..][0..d_head]);
        }
    }
}

// The embedding stays immutable during a conditioned UNet pass. All cross-attention
// modules can look up their own projections using the same content fingerprint.
const Conditioning = struct {
    embedding: []const f32,
    tokens: usize,
    hash: u64,

    fn init(input: UnetInput) !Conditioning {
        if (input.text_seq > input.text_emb.len / cross_dim) return error.InvalidEmbeddingShape;
        const active_rows = input.text_emb[0 .. input.text_seq * cross_dim];
        return .{
            .embedding = active_rows,
            .tokens = input.text_seq,
            .hash = fnv1aBytes(std.mem.sliceAsBytes(active_rows)),
        };
    }
};

/// Return (and on first call, compute) the cached cross-attention K/V
/// projections for the given text embedding and output dim. `alloc` is the
/// long-lived weights allocator (the cache must outlive the per-step scratch).
fn getCrossKV(
    aw: *AttnW,
    alloc: std.mem.Allocator,
    text: Conditioning,
    dim: usize,
) !*const CrossKVCache {
    const text_seq = text.tokens;
    if (aw.cross_kv) |*cached| {
        if (cached.dim == dim and cached.text_seq == text_seq and cached.content_hash == text.hash) return cached;
    }
    if (aw.previous_kv) |*previous| {
        if (previous.dim == dim and previous.text_seq == text_seq and previous.content_hash == text.hash) return previous;
    }
    const count = text_seq * dim;
    const reuse = if (aw.previous_kv) |previous| previous.k.len == count else false;
    const k = if (reuse) aw.previous_kv.?.k else try alloc.alloc(f32, count);
    errdefer if (!reuse) alloc.free(k);
    const v = if (reuse) aw.previous_kv.?.v else try alloc.alloc(f32, count);
    if (!reuse) if (aw.previous_kv) |old| {
        alloc.free(old.k);
        alloc.free(old.v);
    };
    const revision = if (aw.cross_kv) |last| last.revision + 1 else 1;
    aw.previous_kv = aw.cross_kv;
    linearRows(k, text.embedding, text_seq, cross_dim, dim, aw.a2_k, null);
    linearRows(v, text.embedding, text_seq, cross_dim, dim, aw.a2_v, null);
    aw.cross_kv = .{ .dim = dim, .text_seq = text_seq, .content_hash = text.hash, .revision = revision, .k = k, .v = v };
    return &aw.cross_kv.?;
}

/// FNV-1a 64-bit hash over raw bytes; used to identify text embeddings so the
/// per-module cross-attention K/V cache is only reused for identical content.
fn fnv1aBytes(bytes: []const u8) u64 {
    var hash: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        hash ^= b;
        hash = hash *% 0x100000001b3;
    }
    return hash;
}

fn selfAttention(scratch: *Scratch, x: []const f32, seq: usize, dim: usize, aw: *AttnW, out: []f32) !void {
    const ln1 = try tokenLayerNorm(scratch, x, seq, dim, aw.ln1_w, aw.ln1_b);
    try selfAttentionProjection(scratch, ln1, seq, dim, aw, out);
    for (out, x) |*o, residual| o.* = residual + o.*;
}

fn selfAttentionProjection(scratch: *Scratch, normalized: []const f32, seq: usize, dim: usize, aw: *const AttnW, out: []f32) !void {
    resident: {
        const gpu = @import("gpu.zig").active orelse break :resident;
        const dispatch = gpu.self_attention orelse break :resident;
        if (gpu.failed or seq == 0 or seq > 4096) break :resident;
        const width = dim / num_heads;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        const rc = dispatch(gpu.handle, normalized.ptr, out.ptr, @intCast(seq), num_heads, @intCast(width), scale, aw.a1_q.ptr, aw.a1_k.ptr, aw.a1_v.ptr, aw.a1_out_w.ptr, aw.a1_out_b.ptr);
        if (rc == 0) {
            gpu.dispatches += 5;
            return;
        }
        if (rc != 1) return error.GpuDispatchFailed;
    }
    const q1 = try scratch.allocator().alloc(f32, seq * dim);
    const k1 = try scratch.allocator().alloc(f32, seq * dim);
    const v1 = try scratch.allocator().alloc(f32, seq * dim);
    linearRows(q1, normalized, seq, dim, dim, aw.a1_q, null);
    linearRows(k1, normalized, seq, dim, dim, aw.a1_k, null);
    linearRows(v1, normalized, seq, dim, dim, aw.a1_v, null);
    const a1 = try scratch.allocator().alloc(f32, seq * dim);
    try attnMultiHeadPublic(scratch, seq, seq, dim, q1, k1, v1, a1);
    linearRows(out, a1, seq, dim, dim, aw.a1_out_w, aw.a1_out_b);
}

fn crossQuery(scratch: *Scratch, tokens: []const f32, seq: usize, dim: usize, aw: *AttnW) ![]f32 {
    const normalized = try tokenLayerNorm(scratch, tokens, seq, dim, aw.ln2_w, aw.ln2_b);
    const query = try scratch.allocator().alloc(f32, seq * dim);
    linearRows(query, normalized, seq, dim, dim, aw.a2_q, null);
    return query;
}

fn addCrossAttention(scratch: *Scratch, alloc: std.mem.Allocator, out: []f32, seq: usize, dim: usize, text: Conditioning, aw: *AttnW, q2: []const f32) !void {
    const kv = try getCrossKV(aw, alloc, text, dim);
    const k2 = kv.k;
    const v2 = kv.v;
    const a2 = try scratch.allocator().alloc(f32, seq * dim);
    try attnMultiHeadPublic(scratch, seq, text.tokens, dim, q2, k2, v2, a2);
    const a2o = try scratch.allocator().alloc(f32, seq * dim);
    linearRows(a2o, a2, seq, dim, dim, aw.a2_out_w, aw.a2_out_b);
    for (out, a2o) |*o, av| o.* += av;
}

fn feedForward(scratch: *Scratch, normalized: []const f32, seq: usize, dim: usize, aw: *const AttnW, ff_out: []f32) !void {
    if (@import("gpu.zig").active) |gpu| if (!gpu.failed) {
        if (gpu.feed_forward) |dispatch| {
            const rc = dispatch(gpu.handle, normalized.ptr, ff_out.ptr, @intCast(seq), @intCast(dim), aw.ff_proj_w.ptr, aw.ff_proj_b.ptr, aw.ff_out_w.ptr, aw.ff_out_b.ptr);
            if (rc == 0) {
                gpu.dispatches += 2;
                return;
            }
            if (rc != 1) return error.GpuDispatchFailed;
        }
    };
    const inner_dim = dim * 4;
    const proj = try scratch.allocator().alloc(f32, seq * inner_dim * 2);
    linearRows(proj, normalized, seq, dim, inner_dim * 2, aw.ff_proj_w, aw.ff_proj_b);
    const gated = try scratch.allocator().alloc(f32, seq * inner_dim);
    for (0..seq) |s| {
        for (0..inner_dim) |i| {
            const a = proj[s * inner_dim * 2 + i];
            const gate = proj[s * inner_dim * 2 + inner_dim + i];
            gated[s * inner_dim + i] = a * math.geluExact(gate);
        }
    }
    linearRows(ff_out, gated, seq, inner_dim, dim, aw.ff_out_w, aw.ff_out_b);
}

/// SpatialTransformer forward: residual = x; h = GN(x); h = proj_in(h);
/// tokens [seq, dim]; BasicTransformerBlock; proj_out; out = h + residual.
fn spatialPrefix(scratch: *Scratch, x: []const f32, c: usize, seq: usize, aw: *AttnW) ![]f32 {
    const groups: usize = 32;
    // GN in NCHW
    const g = try scratch.allocator().alloc(f32, c * seq);
    @memcpy(g, x);
    groupNorm(g, c, groups, aw.norm_w, aw.norm_b, gn_eps);
    // proj_in: 1x1 conv == per-token linear [c, c]. Transpose to token-major
    // once so the linear and the whole transformer block run on contiguous
    // rows; proj_out transposes back into NCHW with the residual add.
    const g_t = try scratch.allocator().alloc(f32, seq * c);
    for (0..c) |i| {
        for (0..seq) |s| g_t[s * c + i] = g[i * seq + s];
    }
    const tok_in = try scratch.allocator().alloc(f32, seq * c);
    linearRows(tok_in, g_t, seq, c, c, aw.proj_in_w, aw.proj_in_b);
    const tok_out = try scratch.allocator().alloc(f32, seq * c);
    try selfAttention(scratch, tok_in, seq, c, aw, tok_out);
    return tok_out;
}

fn outputWeights(aw: *const AttnW) @import("gpu.zig").TransformerOutputWeights {
    return .{
        .gate_w = aw.ff_proj_w.ptr,
        .gate_b = aw.ff_proj_b.ptr,
        .ff_out_w = aw.ff_out_w.ptr,
        .ff_out_b = aw.ff_out_b.ptr,
        .proj_out_w = aw.proj_out_w.ptr,
        .proj_out_b = aw.proj_out_b.ptr,
    };
}

fn residualWeights(rw: *const ResnetW) @import("gpu.zig").ResidualWeights {
    return .{
        .norm1_w = rw.gn1_w.ptr,
        .norm1_b = rw.gn1_b.ptr,
        .conv1_w = rw.conv1_w.ptr,
        .conv1_b = rw.conv1_b.ptr,
        .norm2_w = rw.gn2_w.ptr,
        .norm2_b = rw.gn2_b.ptr,
        .conv2_w = rw.conv2_w.ptr,
        .conv2_b = rw.conv2_b.ptr,
        .shortcut_w = if (rw.shortcut_w) |v| v.ptr else null,
        .shortcut_b = if (rw.shortcut_b) |v| v.ptr else null,
    };
}

// Owned by one block, or by the shared prefix spanning both CFG branches.
const DevicePrefix = struct {
    gpu: *@import("gpu.zig").Backend,
    ops: @import("gpu.zig").ResidentTransformer,
    handle: *anyopaque,

    fn release(p: DevicePrefix) void {
        p.ops.release(p.handle);
    }
};

fn prefixWeights(attn: *const AttnW) @import("gpu.zig").PrefixWeights {
    return .{
        .norm_w = attn.norm_w.ptr,
        .norm_b = attn.norm_b.ptr,
        .proj_w = attn.proj_in_w.ptr,
        .proj_b = attn.proj_in_b.ptr,
        .ln1_w = attn.ln1_w.ptr,
        .ln1_b = attn.ln1_b.ptr,
        .q = attn.a1_q.ptr,
        .k = attn.a1_k.ptr,
        .v = attn.a1_v.ptr,
        .out_w = attn.a1_out_w.ptr,
        .out_b = attn.a1_out_b.ptr,
        .ln2_w = attn.ln2_w.ptr,
        .ln2_b = attn.ln2_b.ptr,
        .cross_q = attn.a2_q.ptr,
    };
}

const ProjectedTime = union(enum) { host: []const f32, device: *anyopaque };

const SkipGraph = struct {
    gpu: *@import("gpu.zig").Backend,
    ops: @import("gpu.zig").SkipOps,
    transformer: @import("gpu.zig").ResidentTransformer,

    fn recycle(g: SkipGraph, activation: *anyopaque, elements: usize) void {
        if (g.ops.recycle) |give_back| give_back(g.gpu.handle, activation, elements) else g.ops.release(activation);
    }

    fn available() ?SkipGraph {
        const gpu = @import("gpu.zig").active orelse return null;
        if (gpu.failed) return null;
        return .{ .gpu = gpu, .ops = gpu.skips orelse return null, .transformer = gpu.resident_transformer orelse return null };
    }

    fn check(rc: c_int) !void {
        if (rc == 1) return error.RetryDeviceSkips;
        if (rc != 0) return error.GpuDispatchFailed;
    }

    fn conv(g: SkipGraph, host: ?[*]const f32, device: ?*anyopaque, h: usize, w: usize, in_c: usize, c: usize, stride: usize, weights: []const f32, bias: []const f32) !*anyopaque {
        var result: ?*anyopaque = null;
        try check(g.ops.conv(g.gpu.handle, host, device, @intCast(h), @intCast(w), @intCast(in_c), @intCast(c), @intCast(stride), weights.ptr, bias.ptr, &result));
        g.gpu.dispatches += 1;
        return result.?;
    }

    // An attention block returns its prefix, a saved plain block returns a
    // device tensor, and a plain up block writes directly to its host consumer.
    fn resnet(g: SkipGraph, skip: *anyopaque, current: ?[*]const f32, current_c: usize, h: usize, w: usize, in_c: usize, c: usize, time: ProjectedTime, rw: *const ResnetW, aw: ?*const AttnW, host_out: ?[*]f32) !?*anyopaque {
        const weights = if (aw) |attn| prefixWeights(attn) else undefined;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c / num_heads)));
        var result: ?*anyopaque = null;
        switch (time) {
            inline else => |value, kind| {
                const dispatch = if (kind == .device) g.gpu.time_ops.?.resnet else g.ops.resnet;
                const arg = if (kind == .device) value else value.ptr;
                try check(dispatch(g.gpu.handle, skip, current, @intCast(current_c), @intCast(h), @intCast(w), @intCast(in_c), @intCast(c), arg, &residualWeights(rw), if (aw != null) &weights else null, scale, host_out, &result));
            },
        }
        g.gpu.dispatches += @as(usize, if (rw.shortcut_w != null) 7 else 6) + @as(usize, if (aw != null) 10 else 0);
        return result;
    }

    fn prefix(g: SkipGraph, handle: *anyopaque) DevicePrefix {
        return .{ .gpu = g.gpu, .ops = g.transformer, .handle = handle };
    }
};
// A successful device prefix leaves the host spatial output unmaterialized.
fn prepareResnet(scratch: *Scratch, x: []const f32, in_c: usize, c: usize, h: usize, w: usize, time: []const f32, rw: *const ResnetW, aw: ?*const AttnW, out: []f32) !?DevicePrefix {
    resident: {
        const attn = aw orelse break :resident;
        const gpu = @import("gpu.zig").active orelse break :resident;
        const ops = gpu.resident_transformer orelse break :resident;
        if (gpu.failed or h * w > 4096) break :resident;
        const weights = prefixWeights(attn);
        var handle: ?*anyopaque = null;
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c / num_heads)));
        const rc = ops.prepare(gpu.handle, x.ptr, @intCast(h), @intCast(w), @intCast(in_c), @intCast(c), time.ptr, &residualWeights(rw), &weights, scale, &handle);
        if (rc == 0) {
            gpu.dispatches += if (rw.shortcut_w != null) @as(usize, 17) else 16;
            return .{ .gpu = gpu, .ops = ops, .handle = handle.? };
        }
        if (rc != 1) return error.GpuDispatchFailed;
    }
    try resnetForward(scratch, x, in_c, c, h, w, time, rw, out);
    return null;
}

fn spatialTransformer(
    scratch: *Scratch,
    alloc: std.mem.Allocator,
    x: []f32, // [c, h, w] NCHW
    c: usize,
    h: usize,
    w: usize,
    text: Conditioning,
    aw: *AttnW,
    shared: ?*const Prefix,
    device: ?DevicePrefix,
    retained: ?*?*anyopaque,
    out: []f32, // [c, h, w]
) !void {
    const seq = h * w;
    if (device) |p| {
        const kv = try getCrossKV(aw, alloc, text, c);
        const weights = @import("gpu.zig").BranchWeights{
            .cross_w = aw.a2_out_w.ptr,
            .cross_b = aw.a2_out_b.ptr,
            .ln3_w = aw.ln3_w.ptr,
            .ln3_b = aw.ln3_b.ptr,
            .ff = outputWeights(aw),
        };
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c / num_heads)));
        const cached_branch = if (kv.revision != 0) p.gpu.prompt_branch else null;
        const rc = if (cached_branch) |branch|
            branch(p.gpu.handle, p.handle, aw, kv.revision, kv.k.ptr, kv.v.ptr, @intCast(text.tokens), scale, &weights, if (retained == null) out.ptr else null, retained)
        else if (retained) |slot|
            p.gpu.skips.?.branch(p.gpu.handle, p.handle, kv.k.ptr, kv.v.ptr, @intCast(text.tokens), scale, &weights, slot)
        else
            p.ops.branch(p.gpu.handle, p.handle, kv.k.ptr, kv.v.ptr, @intCast(text.tokens), scale, &weights, out.ptr);
        if (retained != null) try SkipGraph.check(rc);
        if (rc == 0) {
            p.gpu.dispatches += 6;
            return;
        }
        if (rc != 1 or p.ops.read(p.gpu.handle, p.handle, x.ptr) != 0) return error.GpuDispatchFailed;
    }
    const host_prefix = if (device == null) shared else null;
    const tok_out = if (host_prefix) |prefix| try scratch.allocator().dupe(f32, prefix.tokens) else try spatialPrefix(scratch, x, c, seq, aw);
    const query = if (host_prefix) |prefix| prefix.query else try crossQuery(scratch, tok_out, seq, c, aw);
    try addCrossAttention(scratch, alloc, tok_out, seq, c, text, aw, query);
    const ln3 = try tokenLayerNorm(scratch, tok_out, seq, c, aw.ln3_w, aw.ln3_b);

    resident: {
        const backend = @import("gpu.zig");
        const gpu = backend.active orelse break :resident;
        const dispatch = gpu.transformer_output orelse break :resident;
        if (gpu.failed) break :resident;
        const weights = outputWeights(aw);
        const rc = dispatch(gpu.handle, ln3.ptr, tok_out.ptr, x.ptr, out.ptr, @intCast(seq), @intCast(c), &weights);
        if (rc == 0) {
            gpu.dispatches += 3;
            return;
        }
        if (rc != 1) return error.GpuDispatchFailed;
    }
    const ff_out = try scratch.allocator().alloc(f32, seq * c);
    try feedForward(scratch, ln3, seq, c, aw, ff_out);
    for (tok_out, ff_out) |*o, fv| o.* += fv;
    const proj_out_t = try scratch.allocator().alloc(f32, seq * c);
    linearRows(proj_out_t, tok_out, seq, c, c, aw.proj_out_w, aw.proj_out_b);
    for (0..seq) |s| {
        for (0..c) |o| {
            out[o * seq + s] = proj_out_t[s * c + o] + x[o * seq + s];
        }
    }
}

fn projectTime(allocator: std.mem.Allocator, activated_time_emb: []const f32, rw: *const ResnetW) ![]f32 {
    const out_c = rw.temb_b.len;
    const temb_proj = try allocator.alloc(f32, out_c);
    for (0..out_c) |o| {
        var acc: f32 = rw.temb_b[o];
        for (0..1280) |i| acc += activated_time_emb[i] * rw.temb_w[o * 1280 + i];
        temb_proj[o] = acc;
    }
    return temb_proj;
}

/// ResnetBlock2D (diffusers v0.6.0 order):
///   h = GN1(x); h = silu(h); h = conv1(h); h += time_emb_proj(silu(temb));
///   h = GN2(h); h = silu(h); h = conv2(h); out = shortcut?(x) + h
fn resnetForward(
    scratch: *Scratch,
    x: []const f32, // [in_c, h, w]
    in_c: usize,
    out_c: usize,
    h: usize,
    w: usize,
    temb_proj: []const f32,
    rw: *const ResnetW,
    out: []f32, // [out_c, h, w]
) !void {
    const backend = @import("gpu.zig");
    if (backend.active) |gpu| if (!gpu.failed) {
        if (gpu.unet_residual) |dispatch| {
            const weights = residualWeights(rw);
            const rc = dispatch(gpu.handle, x.ptr, out.ptr, @intCast(h), @intCast(w), @intCast(in_c), @intCast(out_c), temb_proj.ptr, &weights);
            if (rc == 0) {
                gpu.dispatches += if (rw.shortcut_w != null) @as(usize, 7) else 6;
                return;
            }
            if (rc != 1) {
                gpu.failed = true;
                return error.GpuDispatchFailed;
            }
        }
    };
    const seq = h * w;
    const groups: usize = 32;
    // GN1 + silu
    const hbuf = try scratch.allocator().alloc(f32, in_c * seq);
    @memcpy(hbuf, x);
    groupNormSilu(hbuf, in_c, groups, rw.gn1_w, rw.gn1_b, resnet_eps);
    // conv1
    const p1 = conv.ConvParams{ .in_c = in_c, .out_c = out_c, .k = 3, .padding = 1 };
    const c1 = try scratch.allocator().alloc(f32, out_c * seq);
    conv.conv2d(p1, hbuf, h, w, rw.conv1_w, rw.conv1_b, c1);
    // + time_emb_proj(silu(temb)) broadcast over spatial
    for (0..out_c) |o| {
        const t = temb_proj[o];
        for (0..seq) |s| c1[o * seq + s] += t;
    }
    // GN2 + silu
    groupNormSilu(c1, out_c, groups, rw.gn2_w, rw.gn2_b, resnet_eps);
    // conv2
    const p2 = conv.ConvParams{ .in_c = out_c, .out_c = out_c, .k = 3, .padding = 1 };
    conv.conv2d(p2, c1, h, w, rw.conv2_w, rw.conv2_b, out);
    // residual + optional conv_shortcut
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

/// Downsample2D (UNet): padding=1 (from config downsample_padding=1) ->
/// plain stride-2 3x3 conv with pad 1. (The VAE uses padding=0 asymmetric.)
fn downsample2x(
    scratch: *Scratch,
    x: []const f32, // [c, h, w]
    c: usize,
    h: usize,
    w: usize,
    out_c: usize,
    cw: []const f32,
    cb: []const f32,
    out: []f32,
) !void {
    _ = scratch;
    const p = conv.ConvParams{ .in_c = c, .out_c = out_c, .k = 3, .stride = 2, .padding = 1 };
    conv.conv2d(p, x, h, w, cw, cb, out);
}

/// Resize to the corresponding skip shape with nearest-neighbor interpolation, then convolve.
fn upsampleTo(
    scratch: *Scratch,
    x: []const f32, // [c, h, w]
    c: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    cw: []const f32,
    cb: []const f32,
    out: []f32, // [c, oh, ow]
) !void {
    const up = try scratch.allocator().alloc(f32, c * oh * ow);
    for (0..c) |ch| {
        for (0..oh) |y| {
            for (0..ow) |col| {
                up[(ch * oh + y) * ow + col] = x[(ch * h + y * h / oh) * w + col * w / ow];
            }
        }
    }
    const p = conv.ConvParams{ .in_c = c, .out_c = c, .k = 3, .padding = 1 };
    conv.conv2d(p, up, oh, ow, cw, cb, out);
}

fn concatChannels(a: []const f32, b: []const f32, ca: usize, cb: usize, h: usize, w: usize, out: []f32) void {
    for (0..ca) |ch| {
        @memcpy(out[ch * h * w .. (ch + 1) * h * w], a[ch * h * w .. (ch + 1) * h * w]);
    }
    for (0..cb) |ch| {
        const oc = ca + ch;
        @memcpy(out[oc * h * w .. (oc + 1) * h * w], b[ch * h * w .. (ch + 1) * h * w]);
    }
}

fn sinusoidalTime(t: f32, sinusoidal: *[320]f32) void {
    // Timesteps(num_channels=320, flip_sin_to_cos=true, freq_shift=0):
    //   half_dim = 160; freq_i = exp(-log(10000) * i / 160); emb = t * freq_i;
    //   flip_sin_to_cos=true -> concat [cos(emb), sin(emb)].
    const dim_in = 320;
    const half = dim_in / 2; // 160
    const max_period = 10000.0;
    for (0..half) |i| {
        const freq = @exp(-@log(max_period) * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(half)));
        const arg = t * freq;
        sinusoidal[i] = @cos(arg);
        sinusoidal[half + i] = @sin(arg);
    }
}

/// Sinusoidal timestep embedding + 2-layer MLP (diffusers Timesteps +
/// TimestepEmbedding). flip_sin_to_cos=true, freq_shift=0, max_period=10000.
/// Output is the raw 1280-dimensional timestep embedding.
fn timestepEmbedding(scratch: *Scratch, weights: *const Weights, t: f32, out: []f32) !void {
    var sinusoidal: [320]f32 = undefined;
    sinusoidalTime(t, &sinusoidal);
    const dim_in = 320;
    const dim_h = 1280;
    const hidden = try scratch.allocator().alloc(f32, dim_h);
    for (0..dim_h) |o| {
        var acc: f32 = weights.time_linear1_b[o];
        for (0..dim_in) |i| acc += sinusoidal[i] * weights.time_linear1_w[o * dim_in + i];
        hidden[o] = math.silu(acc);
    }
    for (0..dim_h) |o| {
        var acc: f32 = weights.time_linear2_b[o];
        for (0..dim_h) |i| acc += hidden[i] * weights.time_linear2_w[o * dim_h + i];
        out[o] = acc;
    }
}

/// Predict four noise planes from a four- or nine-plane model input, timestep and text embedding.
pub fn forward(scratch: *Scratch, weights: *Weights, alloc: std.mem.Allocator, input: UnetInput, out: []f32) !void {
    try forwardWithCapture(scratch, weights, alloc, input, out, null);
}

/// Public capture-enabled forward (used by the validation harness).
pub fn forwardWithCapturePublic(scratch: *Scratch, weights: *Weights, alloc: std.mem.Allocator, input: UnetInput, out: []f32, cap: ?*Capture) !void {
    return forwardWithCapture(scratch, weights, alloc, input, out, cap);
}

/// Optional capture sink: records a copy of named tensors for validation.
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

const controlnet = @import("controlnet.zig");
const ControlPass = union(enum) {
    none,
    collect: struct { heads: *const controlnet.Heads, scale: f32, allocator: std.mem.Allocator, result: *controlnet.Residuals },
    inject: *const controlnet.Residuals,
};

/// Standard ControlNet runs its own down and mid blocks with the same text,
/// latent and timestep as the corresponding classifier-free guidance branch.
pub fn forwardControlled(scratch: *Scratch, base: *Weights, control: *Weights, heads: *const controlnet.Heads, hint: []const f32, scale: f32, weight_alloc: std.mem.Allocator, input: UnetInput, out: []f32) !void {
    var residuals: controlnet.Residuals = undefined;
    {
        var enc = Scratch.init(scratch.arena.child_allocator);
        defer enc.deinit();
        const prefix = try preparePrefix(&enc, control, input, out, null, false, hint);
        defer prefix.releaseDevice();
        try forwardConditioned(&enc, control, weight_alloc, input, out, null, &prefix, .{ .collect = .{
            .heads = heads,
            .scale = scale,
            .allocator = scratch.allocator(),
            .result = &residuals,
        } });
    }
    const prefix = try preparePrefix(scratch, base, input, out, null, false, null);
    defer prefix.releaseDevice();
    try forwardConditioned(scratch, base, weight_alloc, input, out, null, &prefix, .{ .inject = &residuals });
}

const StepTimes = union(enum) {
    host: [22][]const f32,
    device: @import("gpu.zig").TimeBuffers,

    fn block(times: *const StepTimes, index: usize) ProjectedTime {
        return switch (times.*) {
            .host => |*values| .{ .host = values[index] },
            .device => |*buffers| .{ .device = buffers.blocks[index] },
        };
    }

    fn down(times: *const StepTimes, b: usize, r: usize) ProjectedTime {
        return times.block(b * 2 + r);
    }
    fn mid(times: *const StepTimes, r: usize) ProjectedTime {
        return times.block(8 + r);
    }
    fn up(times: *const StepTimes, b: usize, r: usize) ProjectedTime {
        return times.block(10 + b * 3 + r);
    }

    fn release(times: *const StepTimes, graph: ?SkipGraph) void {
        if (times.* == .device) {
            const drop = graph.?.ops.release;
            for (times.device.blocks) |handle| drop(handle);
            for (times.device.embedding) |handle| drop(handle);
        }
    }
};

fn timeAffine(w: []const f32, b: []const f32, depth: usize, channels: usize) !@import("gpu.zig").TimeAffine {
    if (b.len != channels or w.len != depth * channels) return error.InvalidTimeWeights;
    return .{ .weight = w.ptr, .bias = b.ptr, .channels = @intCast(b.len) };
}

fn activatedTime(scratch: *Scratch, weights: *Weights, t: f32, cap: ?*Capture) ![]const f32 {
    const embedding = try scratch.allocator().alloc(f32, 1280);
    try timestepEmbedding(scratch, weights, t, embedding);
    if (cap) |c| try c.record("time_emb", embedding);
    for (embedding) |*value| value.* = math.silu(value.*);
    return embedding;
}

fn prepareTimes(scratch: *Scratch, weights: *Weights, t: f32, host_embedding: ?[]const f32, graph: ?SkipGraph, encoder_only: bool) !StepTimes {
    var blocks: [22]*const ResnetW = undefined;
    for (&weights.down_resnets, 0..) |*block, b| for (block, 0..) |*rw, r| {
        blocks[b * 2 + r] = rw;
    };
    for (&weights.mid_resnets, 0..) |*rw, r| blocks[8 + r] = rw;
    if (!encoder_only) {
        for (&weights.up_resnets, 0..) |*block, b| for (block, 0..) |*rw, r| {
            blocks[10 + b * 3 + r] = rw;
        };
    }

    if (graph) |g| if (g.gpu.time_ops) |ops| {
        std.debug.assert(!encoder_only and host_embedding == null);
        var layers: [24]@import("gpu.zig").TimeAffine = undefined;
        layers[0] = try timeAffine(weights.time_linear1_w, weights.time_linear1_b, 320, 1280);
        layers[1] = try timeAffine(weights.time_linear2_w, weights.time_linear2_b, 1280, 1280);
        for (layers[2..], blocks, 0..) |*layer, rw, i| {
            const channels = if (i < 8) down_channels[i / 2] else if (i < 10) 1280 else up_out_channels[(i - 10) / 3];
            layer.* = try timeAffine(rw.temb_w, rw.temb_b, 1280, channels);
        }
        var sinusoidal: [320]f32 = undefined;
        sinusoidalTime(t, &sinusoidal);
        var buffers: @import("gpu.zig").TimeBuffers = undefined;
        switch (ops.prepare(g.gpu.handle, &sinusoidal, &layers, &buffers)) {
            0 => {
                g.gpu.dispatches += layers.len;
                return .{ .device = buffers };
            },
            1 => {}, // A missing kernel or resource shortage keeps the host path available.
            else => return error.GpuDispatchFailed,
        }
    };
    const embedding = host_embedding orelse try activatedTime(scratch, weights, t, null);
    var times = StepTimes{ .host = undefined };
    const count: usize = if (encoder_only) 10 else 22;
    for (blocks[0..count], times.host[0..count]) |rw, *dst| dst.* = try projectTime(scratch.allocator(), embedding, rw);
    return times;
}

const Prefix = struct {
    height: usize,
    width: usize,
    conv_in: []f32,
    graph: ?SkipGraph,
    input_skip: ?*anyopaque,
    first_resnet: []f32,
    device: ?DevicePrefix,
    tokens: []f32,
    query: []f32,
    time: StepTimes,

    fn releaseDevice(p: *const Prefix) void {
        if (p.device) |device| device.release();
        if (p.input_skip) |skip| p.graph.?.ops.release(skip);
        p.time.release(p.graph);
    }
};

fn preparePrefix(scratch: *Scratch, weights: *Weights, input: UnetInput, out: []f32, cap: ?*Capture, enable_skips: bool, hint: ?[]const f32) !Prefix {
    const latent_n = input.latent.len;
    const in_c = weights.input_channels;
    if (in_c != 4 and in_c != 9) return error.UnsupportedUnetInput;
    const spatial = latent_n / in_c;
    const side = std.math.sqrt(spatial);
    const h0 = if (input.shape) |shape| shape.h else side;
    const w0 = if (input.shape) |shape| shape.w else side;
    if (h0 == 0 or w0 == 0 or latent_n % in_c != 0 or spatial / h0 != w0 or spatial % h0 != 0 or out.len != 4 * spatial) return error.InvalidLatentShape;

    // --- conv_in: 4 or 9 -> 320 ---
    const graph = if (enable_skips and cap == null and h0 * w0 <= 4096) SkipGraph.available() else null;
    // Without resident up blocks the second mid ResNet consumes a host vector.
    const time_graph = if (graph != null and graph.?.gpu.up != null and graph.?.gpu.time_ops != null) graph else null;
    const host_embedding = if (time_graph != null)
        null
    else
        try activatedTime(scratch, weights, input.timestep, cap);
    const cur: []f32 = if (graph == null) try scratch.allocator().alloc(f32, 320 * h0 * w0) else &.{};
    var prefix: Prefix = undefined;
    prefix.graph = graph;
    prefix.input_skip = if (graph) |g| try g.conv(input.latent.ptr, null, h0, w0, in_c, 320, 1, weights.conv_in_w, weights.conv_in_b) else null;
    errdefer if (prefix.input_skip) |skip| graph.?.ops.release(skip);
    if (graph == null) {
        const p_in = conv.ConvParams{ .in_c = in_c, .out_c = 320, .k = 3, .padding = 1 };
        conv.conv2d(p_in, input.latent, h0, w0, weights.conv_in_w, weights.conv_in_b, cur);
        if (hint) |condition| {
            if (condition.len != cur.len) return error.InvalidControlNetShape;
            for (cur, condition) |*v, feature| v.* += feature;
        }
        if (cap) |c| try c.record("conv_in", cur);
    }
    prefix.height = h0;
    prefix.width = w0;
    prefix.conv_in = cur;
    prefix.time = try prepareTimes(scratch, weights, input.timestep, host_embedding, time_graph, hint != null);
    errdefer prefix.time.release(graph);
    prefix.first_resnet = if (graph == null) try scratch.allocator().alloc(f32, cur.len) else &.{};
    var temporary = Scratch.init(scratch.arena.child_allocator);
    defer temporary.deinit();
    prefix.device = if (graph) |g| device: {
        const handle = try g.resnet(
            prefix.input_skip.?,
            null,
            0,
            h0,
            w0,
            320,
            320,
            prefix.time.down(0, 0),
            &weights.down_resnets[0][0],
            &weights.down_attn[0][0],
            null,
        );
        break :device g.prefix(handle.?);
    } else try prepareResnet(&temporary, cur, 320, 320, h0, w0, prefix.time.down(0, 0).host, &weights.down_resnets[0][0], if (cap == null) &weights.down_attn[0][0] else null, prefix.first_resnet);
    if (prefix.device != null) {
        prefix.tokens = &.{};
        prefix.query = &.{};
        return prefix;
    }
    prefix.tokens = try scratch.allocator().dupe(f32, try spatialPrefix(&temporary, prefix.first_resnet, 320, h0 * w0, &weights.down_attn[0][0]));
    prefix.query = try scratch.allocator().dupe(f32, try crossQuery(&temporary, prefix.tokens, h0 * w0, 320, &weights.down_attn[0][0]));
    return prefix;
}

fn forwardWithCapture(scratch: *Scratch, weights: *Weights, alloc: std.mem.Allocator, input: UnetInput, out: []f32, cap: ?*Capture) !void {
    forwardAttempt(scratch, weights, alloc, input, out, cap, true) catch |err| {
        if (err != error.RetryDeviceSkips) return err;
        try forwardAttempt(scratch, weights, alloc, input, out, cap, false);
    };
}

fn forwardAttempt(scratch: *Scratch, weights: *Weights, alloc: std.mem.Allocator, input: UnetInput, out: []f32, cap: ?*Capture, enable_skips: bool) !void {
    const prefix = try preparePrefix(scratch, weights, input, out, cap, enable_skips, null);
    defer prefix.releaseDevice();
    try forwardConditioned(scratch, weights, alloc, input, out, cap, &prefix, .none);
}

/// Both guidance branches use the same latent and timestep. Keep common
/// results until both predictions finish and release each branch's scratch.
pub fn forwardGuided(allocator: std.mem.Allocator, weights: *Weights, weight_alloc: std.mem.Allocator, input: UnetInput, negative: []const f32, positive_out: []f32, negative_out: []f32) !void {
    guidedAttempt(allocator, weights, weight_alloc, input, negative, positive_out, negative_out, true) catch |err| {
        if (err != error.RetryDeviceSkips) return err;
        try guidedAttempt(allocator, weights, weight_alloc, input, negative, positive_out, negative_out, false);
    };
}

fn guidedAttempt(allocator: std.mem.Allocator, weights: *Weights, weight_alloc: std.mem.Allocator, input: UnetInput, negative: []const f32, positive_out: []f32, negative_out: []f32, enable_skips: bool) !void {
    if (negative_out.len != positive_out.len) return error.InvalidLatentShape;
    var shared = Scratch.init(allocator);
    defer shared.deinit();
    const prefix = try preparePrefix(&shared, weights, input, positive_out, null, enable_skips, null);
    defer prefix.releaseDevice();
    for ([_][]const f32{ input.text_emb, negative }, [_][]f32{ positive_out, negative_out }) |text, dst| {
        var branch = Scratch.init(allocator);
        defer branch.deinit();
        var conditioned = input;
        conditioned.text_emb = text;
        try forwardConditioned(&branch, weights, weight_alloc, conditioned, dst, null, &prefix, .none);
    }
}

fn forwardConditioned(scratch: *Scratch, weights: *Weights, alloc: std.mem.Allocator, input: UnetInput, out: []f32, cap: ?*Capture, prefix: *const Prefix, pass: ControlPass) !void {
    const text = try Conditioning.init(input);
    // Host block outputs live in the branch arena. Recycle temporary storage
    // independently of the skip tensors, which live until their up-block pop.
    var work = Scratch.init(scratch.arena.child_allocator);
    defer work.deinit();
    var cur = prefix.conv_in;
    const h0 = prefix.height;
    const w0 = prefix.width;
    var skip_shapes: [3][2]usize = undefined;

    // --- down blocks ---
    // Each down block b: resnet.0 takes the same-resolution input (cur_c) and
    // changes channels to down_channels[b]; resnet.1 is down_channels[b]->down_channels[b];
    // then a same-channel downsampler (down_channels[b]->down_channels[b]) halves spatial.
    // conv_shortcut exists on resnet.0 of blocks 1..2 (in != out).
    // v0.6.0 CrossAttnDownBlock2D pushes THREE entries per block: (resnet0_out,
    // resnet1_out, downsampled_out); DownBlock2D (block 3) pushes two (no downsample).
    // Total skips = 1 (conv_in) + 3*3 + 2 = 12.
    const graph = prefix.graph;
    // Slot zero is borrowed from the shared prefix. All other skips belong
    // to this branch until popped, including on a partial graph failure.
    var saved = [_]?*anyopaque{null} ** 12;
    saved[0] = prefix.input_skip;
    defer if (graph) |g| {
        for (saved[1..]) |slot| if (slot) |handle| g.ops.release(handle);
    };
    var skips: [12][]const f32 = undefined;
    var skip_i: usize = 0;
    skips[skip_i] = cur; // conv_in output
    skip_i += 1;
    var cur_c: usize = 320;
    var cur_h: usize = h0;
    var cur_w: usize = w0;

    for (0..4) |block| {
        const c = down_channels[block];
        const has_attn = block < 3;
        for (0..2) |rn| {
            _ = work.arena.reset(.retain_capacity);
            const first = block == 0 and rn == 0;
            const r_out: []f32 = if (first) prefix.first_resnet else if (graph == null) try scratch.allocator().alloc(f32, c * cur_h * cur_w) else &.{};
            const in_c = if (rn == 0) cur_c else c;
            // conv_shortcut on down_blocks.{1,2}.resnets.0 (in != out)
            const has_sc = block >= 1 and rn == 0;
            const rw = ResnetW{
                .conv1_w = weights.down_resnets[block][rn].conv1_w,
                .conv1_b = weights.down_resnets[block][rn].conv1_b,
                .gn1_w = weights.down_resnets[block][rn].gn1_w,
                .gn1_b = weights.down_resnets[block][rn].gn1_b,
                .conv2_w = weights.down_resnets[block][rn].conv2_w,
                .conv2_b = weights.down_resnets[block][rn].conv2_b,
                .gn2_w = weights.down_resnets[block][rn].gn2_w,
                .gn2_b = weights.down_resnets[block][rn].gn2_b,
                .temb_w = weights.down_resnets[block][rn].temb_w,
                .temb_b = weights.down_resnets[block][rn].temb_b,
                .shortcut_w = if (has_sc) weights.down_resnets[block][rn].shortcut_w else null,
                .shortcut_b = if (has_sc) weights.down_resnets[block][rn].shortcut_b else null,
            };
            const attn = if (has_attn) &weights.down_attn[block][rn] else null;
            const device = if (first) prefix.device else if (graph) |g| device: {
                const result = (try g.resnet(saved[skip_i - 1].?, null, 0, cur_h, cur_w, in_c, c, prefix.time.down(block, rn), &rw, attn, null)).?;
                if (has_attn) break :device g.prefix(result);
                saved[skip_i] = result;
                break :device null;
            } else try prepareResnet(&work, cur, in_c, c, cur_h, cur_w, prefix.time.down(block, rn).host, &rw, if (has_attn and cap == null) &weights.down_attn[block][rn] else null, r_out);
            defer if (!first) {
                if (device) |p| p.release();
            };
            if (cap) |cp| try cp.record(try std.fmt.allocPrint(scratch.allocator(), "down.{d}.resnet.{d}", .{ block, rn }), r_out);
            cur = r_out;
            cur_c = c;
            if (has_attn) {
                const a_out: []f32 = if (graph == null) try scratch.allocator().alloc(f32, c * cur_h * cur_w) else &.{};
                try spatialTransformer(&work, alloc, cur, c, cur_h, cur_w, text, &weights.down_attn[block][rn], if (first) prefix else null, device, if (graph != null) &saved[skip_i] else null, a_out);
                if (cap) |cp| try cp.record(try std.fmt.allocPrint(scratch.allocator(), "down.{d}.attn.{d}", .{ block, rn }), a_out);
                cur = a_out;
                // v0.6.0 stores hidden_states AFTER resnet+attention as the skip.
                skips[skip_i] = a_out;
            } else {
                // DownBlock2D (block 3) has no attention; skip is the resnet output.
                skips[skip_i] = r_out;
            }
            skip_i += 1;
        }
        // downsampler (blocks 0..2): same channel, halve spatial; pushed as a skip
        if (block < 3) {
            skip_shapes[block] = .{ cur_h, cur_w };
            const next_h = (cur_h + 1) / 2;
            const next_w = (cur_w + 1) / 2;
            const ds_out: []f32 = if (graph == null) try scratch.allocator().alloc(f32, c * next_h * next_w) else &.{};
            if (graph) |g| {
                saved[skip_i] = try g.conv(null, saved[skip_i - 1], cur_h, cur_w, c, c, 2, weights.downsample_w[block], weights.downsample_b[block]);
            } else try downsample2x(scratch, cur, c, cur_h, cur_w, c, weights.downsample_w[block], weights.downsample_b[block], ds_out);
            if (cap) |cp| try cp.record(try std.fmt.allocPrint(scratch.allocator(), "down.{d}.downsample", .{block}), ds_out);
            cur = ds_out;
            skips[skip_i] = ds_out;
            skip_i += 1;
            cur_h = next_h;
            cur_w = next_w;
        }
    }

    // --- mid block: resnet0 -> attn -> resnet1 (at 8x8, 1280ch) ---
    _ = work.arena.reset(.retain_capacity);
    const mid_c: usize = 1280;
    const up_ops = if (graph) |g| g.gpu.up else null;
    var current_device: ?*anyopaque = null;
    // Own one current CHW tensor between blocks. Attention prefixes own their
    // separate buffers until the conditioned branch has enqueued its output.
    defer if (current_device) |handle| graph.?.ops.release(handle);
    const m0: []f32 = if (up_ops == null) try scratch.allocator().alloc(f32, mid_c * cur_h * cur_w) else &.{};
    const ma: []f32 = if (up_ops == null) try scratch.allocator().alloc(f32, mid_c * cur_h * cur_w) else &.{};
    {
        const device = if (graph) |g| device: {
            const handle = try g.resnet(saved[skip_i - 1].?, null, 0, cur_h, cur_w, mid_c, mid_c, prefix.time.mid(0), &weights.mid_resnets[0], &weights.mid_attn, null);
            break :device g.prefix(handle.?);
        } else try prepareResnet(&work, cur, mid_c, mid_c, cur_h, cur_w, prefix.time.mid(0).host, &weights.mid_resnets[0], if (cap == null) &weights.mid_attn else null, m0);
        defer if (device) |p| p.release();
        if (cap) |cp| try cp.record("mid.resnet.0", m0);
        try spatialTransformer(&work, alloc, m0, mid_c, cur_h, cur_w, text, &weights.mid_attn, null, device, if (up_ops != null) &current_device else null, ma);
    }
    if (cap) |cp| try cp.record("mid.attn", ma);
    if (current_device) |mid_attention| {
        current_device = try graph.?.resnet(mid_attention, null, 0, cur_h, cur_w, mid_c, mid_c, prefix.time.mid(1), &weights.mid_resnets[1], null, null);
        graph.?.ops.release(mid_attention);
    } else {
        const m1 = try scratch.allocator().alloc(f32, mid_c * cur_h * cur_w);
        try resnetForward(&work, ma, mid_c, mid_c, cur_h, cur_w, prefix.time.mid(1).host, &weights.mid_resnets[1], m1);
        if (cap) |cp| try cp.record("mid.resnet.1", m1);
        cur = m1;
    }

    switch (pass) {
        .none => {},
        .collect => |d| {
            d.result.* = try d.heads.project(d.allocator, skips, cur, d.scale);
            return;
        },
        .inject => |res| {
            for (cur, res.mid) |*v, delta| v.* += delta;
        },
    }

    // --- up blocks ---
    // UpBlock2D (block 0): 3 resnets, no attention, upsampler at end.
    // CrossAttnUpBlock2D (blocks 1..3): 3 resnets, attention after EVERY
    // resnet, upsampler at end except block 3.
    // v0.6.0 pops the LAST n_resnets (3) skips per up block from the 12-entry
    // tuple: up0 takes [9,10,11], up1 takes [6,7,8], up2 takes [3,4,5],
    // up3 takes [0,1,2]. Skip channels per resnet (from conv_shortcut shapes):
    //   up0 [1280,1280,1280], up1 [1280,1280,640], up2 [640,640,640],
    //   up3 [320,320,320].
    // EVERY up resnet has a conv_shortcut (concat in_c != out_c always).
    const up_skip_c = [4][3]usize{
        .{ 1280, 1280, 1280 },
        .{ 1280, 1280, 640 },
        .{ 640, 640, 320 },
        .{ 320, 320, 320 },
    };
    var up_c: usize = mid_c;
    var up_h: usize = cur_h;
    var up_w: usize = cur_w;
    var skip_ptr: usize = 12; // points one past the last unused skip
    for (0..4) |ub| {
        const out_c = up_out_channels[ub];
        const has_attn = ub >= 1;
        const has_upsample = ub < 3;
        for (0..3) |rn| {
            _ = work.arena.reset(.retain_capacity);
            // pop skip (last remaining)
            skip_ptr -= 1;
            const skip = skips[skip_ptr];
            const skip_c = up_skip_c[ub][rn];
            const concat_c = up_c + skip_c;
            const device_skip = saved[skip_ptr];
            saved[skip_ptr] = null;
            defer if (skip_ptr != 0) {
                if (device_skip) |handle| graph.?.recycle(handle, skip_c * up_h * up_w);
            };
            if (graph == null) {
                const cat = try work.allocator().alloc(f32, concat_c * up_h * up_w);
                concatChannels(cur, skip, up_c, skip_c, up_h, up_w, cat);
                if (pass == .inject) {
                    for (cat[up_c * up_h * up_w ..], pass.inject.down[skip_ptr]) |*v, delta| v.* += delta;
                }
                cur = cat;
            }
            const r_out: []f32 = if (up_ops == null) try scratch.allocator().alloc(f32, out_c * up_h * up_w) else &.{};
            const rw = &weights.up_resnets[ub][rn];
            const attn = if (has_attn) &weights.up_attn[ub - 1][rn] else null;
            const device = if (graph) |g| device: {
                var concat: ?*anyopaque = null;
                var owned_concat: ?*anyopaque = null;
                defer if (owned_concat) |h| g.ops.release(h);
                if (up_ops) |ops| {
                    const pixels: c_int = @intCast(up_h * up_w);
                    if (ops.concat_scratch) |borrow| {
                        const rc = borrow(g.gpu.handle, current_device.?, device_skip.?, @intCast(up_c), @intCast(skip_c), pixels, &concat);
                        if (rc != 1) try SkipGraph.check(rc);
                    }
                    if (concat == null) {
                        try SkipGraph.check(ops.concat(g.gpu.handle, current_device.?, device_skip.?, @intCast(up_c), @intCast(skip_c), pixels, &owned_concat));
                        concat = owned_concat;
                    }
                    // Both copies precede the ResNet on the same queue. Its
                    // output can immediately reuse the consumed activation.
                    g.recycle(current_device.?, up_c * up_h * up_w);
                    current_device = null;
                }
                const handle = try g.resnet(
                    concat orelse device_skip.?,
                    if (concat == null) cur.ptr else null,
                    if (concat == null) up_c else 0,
                    up_h,
                    up_w,
                    concat_c,
                    out_c,
                    prefix.time.up(ub, rn),
                    rw,
                    attn,
                    if (has_attn or up_ops != null) null else r_out.ptr,
                );
                if (has_attn) break :device g.prefix(handle.?);
                current_device = handle;
                break :device null;
            } else try prepareResnet(&work, cur, concat_c, out_c, up_h, up_w, prefix.time.up(ub, rn).host, rw, if (cap == null) attn else null, r_out);
            defer if (device) |p| p.release();
            if (cap) |cp| try cp.record(try std.fmt.allocPrint(scratch.allocator(), "up.{d}.resnet.{d}", .{ ub, rn }), r_out);
            cur = r_out;
            up_c = out_c;
            if (has_attn) {
                const a_out: []f32 = if (up_ops == null) try scratch.allocator().alloc(f32, out_c * up_h * up_w) else &.{};
                try spatialTransformer(&work, alloc, cur, out_c, up_h, up_w, text, &weights.up_attn[ub - 1][rn], null, device, if (up_ops != null) &current_device else null, a_out);
                if (cap) |cp| try cp.record(try std.fmt.allocPrint(scratch.allocator(), "up.{d}.attn.{d}", .{ ub, rn }), a_out);
                cur = a_out;
            }
        }
        if (has_upsample) {
            const size = skip_shapes[2 - ub];
            if (up_ops) |ops| {
                const g = graph.?;
                var resized: ?*anyopaque = null;
                const resize = ops.resize_scratch orelse ops.resize;
                try SkipGraph.check(resize(g.gpu.handle, current_device.?, @intCast(out_c), @intCast(up_h), @intCast(up_w), @intCast(size[0]), @intCast(size[1]), weights.upsample_w[ub].ptr, weights.upsample_b[ub].ptr, &resized));
                // The resize has consumed the input at its original dimensions.
                g.recycle(current_device.?, out_c * up_h * up_w);
                current_device = resized;
                g.gpu.dispatches += 2;
            } else {
                const us_out = try scratch.allocator().alloc(f32, out_c * size[0] * size[1]);
                try upsampleTo(&work, cur, out_c, up_h, up_w, size[0], size[1], weights.upsample_w[ub], weights.upsample_b[ub], us_out);
                cur = us_out;
            }
            up_h = size[0];
            up_w = size[1];
        }
    }

    // --- out: conv_norm_out (GroupNorm) -> silu -> conv_out 3x3 -> 4 ---
    if (up_ops) |ops| {
        const g = graph.?;
        try SkipGraph.check(ops.finish(g.gpu.handle, current_device.?, @intCast(up_c), @intCast(up_h), @intCast(up_w), weights.conv_norm_w.ptr, weights.conv_norm_b.ptr, weights.conv_out_w.ptr, weights.conv_out_b.ptr, out.ptr));
        g.gpu.dispatches += 2;
        return;
    }
    // Capture records the GroupNorm output (pre-silu) to match the torch
    // forward hook on the conv_norm_out module.
    const gn_out = try scratch.allocator().alloc(f32, up_c * up_h * up_w);
    @memcpy(gn_out, cur);
    math.groupNormInPlace(gn_out, 32, up_c / 32, gn_eps, weights.conv_norm_w, weights.conv_norm_b);
    if (cap) |cp| try cp.record("conv_norm_out", gn_out);
    for (gn_out) |*v| v.* = math.silu(v.*);
    const p_out = conv.ConvParams{ .in_c = up_c, .out_c = 4, .k = 3, .padding = 1 };
    conv.conv2d(p_out, gn_out, up_h, up_w, weights.conv_out_w, weights.conv_out_b, out);
}

// ---------- tests ----------

test "conditioning fingerprints active rows when an embedding buffer is reused" {
    var rows = [_]f32{0} ** (2 * cross_dim);
    var input = UnetInput{ .latent = &.{}, .timestep = 0, .text_emb = &rows, .text_seq = 1 };
    const original = try Conditioning.init(input);
    try std.testing.expectEqual(cross_dim, original.embedding.len);
    rows[cross_dim] = 1;
    try std.testing.expectEqual(original.hash, (try Conditioning.init(input)).hash);
    rows[0] = 1;
    try std.testing.expect(original.hash != (try Conditioning.init(input)).hash);
    input.text_seq = 3;
    try std.testing.expectError(error.InvalidEmbeddingShape, Conditioning.init(input));
}

test "timestep embedding finite and shape" {
    var scratch = Scratch.init(std.testing.allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const w = Weights{
        .conv_in_w = try a.alloc(f32, 320 * 4 * 9),
        .conv_in_b = try a.alloc(f32, 320),
        .conv_out_w = try a.alloc(f32, 4 * 320 * 9),
        .conv_out_b = try a.alloc(f32, 4),
        .conv_norm_w = try a.alloc(f32, 320),
        .conv_norm_b = try a.alloc(f32, 320),
        .time_linear1_w = try a.alloc(f32, 1280 * 320),
        .time_linear1_b = try a.alloc(f32, 1280),
        .time_linear2_w = try a.alloc(f32, 1280 * 1280),
        .time_linear2_b = try a.alloc(f32, 1280),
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
    const temb = try a.alloc(f32, 1280);
    try timestepEmbedding(&scratch, &w, 500.0, temb);
    for (temb) |v| try std.testing.expect(std.math.isFinite(v));
}

fn makeResnet(a: std.mem.Allocator, in_c: usize, out_c: usize, has_shortcut: bool) !ResnetW {
    return .{
        .conv1_w = try a.alloc(f32, out_c * in_c * 9),
        .conv1_b = try a.alloc(f32, out_c),
        .gn1_w = try a.alloc(f32, in_c),
        .gn1_b = try a.alloc(f32, in_c),
        .conv2_w = try a.alloc(f32, out_c * out_c * 9),
        .conv2_b = try a.alloc(f32, out_c),
        .gn2_w = try a.alloc(f32, out_c),
        .gn2_b = try a.alloc(f32, out_c),
        .temb_w = try a.alloc(f32, out_c * 1280),
        .temb_b = try a.alloc(f32, out_c),
        .shortcut_w = if (has_shortcut) try a.alloc(f32, out_c * in_c) else null,
        .shortcut_b = if (has_shortcut) try a.alloc(f32, out_c) else null,
    };
}

fn makeAttn(a: std.mem.Allocator, dim: usize) !AttnW {
    const inner = dim * 4;
    return .{
        .norm_w = try a.alloc(f32, dim),
        .norm_b = try a.alloc(f32, dim),
        .proj_in_w = try a.alloc(f32, dim * dim),
        .proj_in_b = try a.alloc(f32, dim),
        .proj_out_w = try a.alloc(f32, dim * dim),
        .proj_out_b = try a.alloc(f32, dim),
        .ln1_w = try a.alloc(f32, dim),
        .ln1_b = try a.alloc(f32, dim),
        .ln2_w = try a.alloc(f32, dim),
        .ln2_b = try a.alloc(f32, dim),
        .ln3_w = try a.alloc(f32, dim),
        .ln3_b = try a.alloc(f32, dim),
        .a1_q = try a.alloc(f32, dim * dim),
        .a1_k = try a.alloc(f32, dim * dim),
        .a1_v = try a.alloc(f32, dim * dim),
        .a1_out_w = try a.alloc(f32, dim * dim),
        .a1_out_b = try a.alloc(f32, dim),
        .a2_q = try a.alloc(f32, dim * dim),
        .a2_k = try a.alloc(f32, dim * cross_dim),
        .a2_v = try a.alloc(f32, dim * cross_dim),
        .a2_out_w = try a.alloc(f32, dim * dim),
        .a2_out_b = try a.alloc(f32, dim),
        .ff_proj_w = try a.alloc(f32, inner * 2 * dim),
        .ff_proj_b = try a.alloc(f32, inner * 2),
        .ff_out_w = try a.alloc(f32, dim * inner),
        .ff_out_b = try a.alloc(f32, dim),
    };
}

fn fillRandom(a: std.mem.Allocator, n: usize, seed: u32) ![]f32 {
    const buf = try a.alloc(f32, n);
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    for (buf) |*v| v.* = r.float(f32) * 0.2 - 0.1;
    return buf;
}

test "full UNet forward on synthetic weights produces finite output" {
    var scratch = Scratch.init(std.testing.allocator);
    defer scratch.deinit();
    const a = scratch.allocator();
    const h: usize = 8; // latent 8x8 -> down to 1x1 mid
    const w: usize = 8;
    const text_seq: usize = 8;

    var wts = Weights{
        .conv_in_w = try fillRandom(a, 320 * 4 * 9, 1),
        .conv_in_b = try fillRandom(a, 320, 2),
        .conv_out_w = try fillRandom(a, 4 * 320 * 9, 3),
        .conv_out_b = try fillRandom(a, 4, 4),
        .conv_norm_w = try fillRandom(a, 320, 5),
        .conv_norm_b = try fillRandom(a, 320, 6),
        .time_linear1_w = try fillRandom(a, 1280 * 320, 7),
        .time_linear1_b = try fillRandom(a, 1280, 8),
        .time_linear2_w = try fillRandom(a, 1280 * 1280, 9),
        .time_linear2_b = try fillRandom(a, 1280, 10),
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
    // Down resnets (from real weights):
    //   block0: r0 320->320 (no sc), r1 320->320
    //   block1: r0 320->640 (sc),    r1 640->640
    //   block2: r0 640->1280 (sc),   r1 1280->1280
    //   block3: r0 1280->1280,       r1 1280->1280
    // Downsamplers are same-channel (320->320, 640->640, 1280->1280).
    const down_r0_in = [4]usize{ 320, 320, 640, 1280 };
    const down_r0_out = [4]usize{ 320, 640, 1280, 1280 };
    for (0..4) |b| {
        wts.down_resnets[b][0] = try makeResnet(a, down_r0_in[b], down_r0_out[b], b == 1 or b == 2);
        wts.down_resnets[b][1] = try makeResnet(a, down_r0_out[b], down_r0_out[b], false);
    }
    for (0..3) |b| {
        for (0..2) |rn| {
            wts.down_attn[b][rn] = try makeAttn(a, down_r0_out[b]);
        }
    }
    for (0..3) |b| {
        const c = down_r0_out[b]; // same-channel downsampler
        wts.downsample_w[b] = try fillRandom(a, c * c * 9, @as(u32, 100) + @as(u32, @intCast(b)));
        wts.downsample_b[b] = try fillRandom(a, c, @as(u32, 200) + @as(u32, @intCast(b)));
    }
    wts.mid_resnets[0] = try makeResnet(a, 1280, 1280, false);
    wts.mid_resnets[1] = try makeResnet(a, 1280, 1280, false);
    wts.mid_attn = try makeAttn(a, 1280);
    // Up resnets (from real weights): every resnet has a conv_shortcut
    // (concat in_c != out_c). in_c = up_c + skip_c per resnet.
    const up_skip_c = [4][3]usize{
        .{ 1280, 1280, 1280 },
        .{ 1280, 1280, 640 },
        .{ 640, 640, 320 },
        .{ 320, 320, 320 },
    };
    const up_c_start = [4]usize{ 1280, 1280, 1280, 640 }; // up_c entering each block (carries prev output)
    for (0..4) |ub| {
        var up_c = up_c_start[ub];
        for (0..3) |rn| {
            const in_c = up_c + up_skip_c[ub][rn];
            wts.up_resnets[ub][rn] = try makeResnet(a, in_c, up_out_channels[ub], true);
            up_c = up_out_channels[ub];
        }
    }
    for (0..3) |ub| {
        for (0..3) |rn| {
            wts.up_attn[ub][rn] = try makeAttn(a, up_out_channels[ub + 1]);
        }
    }
    for (0..3) |ub| {
        const c = up_out_channels[ub]; // upsampler is same-channel as block output
        wts.upsample_w[ub] = try fillRandom(a, c * c * 9, @as(u32, 300) + @as(u32, @intCast(ub)));
        wts.upsample_b[ub] = try fillRandom(a, c, @as(u32, 400) + @as(u32, @intCast(ub)));
    }

    const latent = try fillRandom(a, 4 * h * w, 500);
    const text_emb = try fillRandom(a, text_seq * cross_dim, 501);
    const out = try a.alloc(f32, 4 * h * w);
    try forward(&scratch, &wts, a, .{
        .latent = latent,
        .timestep = 500.0,
        .text_emb = text_emb,
        .text_seq = text_seq,
    }, out);

    for (out) |v| try std.testing.expect(std.math.isFinite(v));
}
