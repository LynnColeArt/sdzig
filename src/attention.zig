//! Scaled dot-product attention for UNet spatial attention blocks.
//! Q is [seq_q, head_dim], K/V are [seq_k, head_dim]; all row-major.
//! head_dim is runtime (SD1.5 uses 40/80/160 per block).

const std = @import("std");
const math = @import("math.zig");

/// attention(Q, K, V) -> O. Q [seq_q, head_dim], K/V [seq_k, head_dim],
/// O [seq_q, head_dim]. Allocates nothing; scores are computed per query row
/// into the caller-provided scratch (>= seq_k elements).
pub fn attention(
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    scores: []f32, // [seq_k] scratch, reused per query row
) void {
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const V = @Vector(8, f32);
    const vdim = head_dim / 8;
    const tail = head_dim - vdim * 8;
    for (0..seq_q) |i| {
        const qi = q[i * head_dim ..][0..head_dim];
        // scores[j] = q[i] . k[j] * scale
        for (0..seq_k) |j| {
            const kj = k[j * head_dim ..][0..head_dim];
            var accv: V = @splat(0);
            var d: usize = 0;
            while (d < vdim) : (d += 1) {
                accv += @as(V, kj[d * 8 ..][0..8].*) * @as(V, qi[d * 8 ..][0..8].*);
            }
            var dot: f32 = @reduce(.Add, accv);
            if (tail != 0) {
                for (vdim * 8..head_dim) |dd| dot += kj[dd] * qi[dd];
            }
            scores[j] = dot * scale;
        }
        math.softmaxRow(scores[0..seq_k]);
        // Accumulate adjacent channels together while keeping the key
        // reduction in the original order for each channel.
        const output = out[i * head_dim ..][0..head_dim];
        for (0..vdim) |block| {
            const d = block * 8;
            var acc: V = @splat(0);
            for (scores[0..seq_k], 0..) |score, j| {
                const values: V = v[j * head_dim + d ..][0..8].*;
                acc += @as(V, @splat(score)) * values;
            }
            output[d..][0..8].* = acc;
        }
        for (vdim * 8..head_dim) |d| {
            var acc: f32 = 0;
            for (0..seq_k) |j| acc += scores[j] * v[j * head_dim + d];
            output[d] = acc;
        }
    }
}

/// Batched attention over `n_batch` heads sharing one Q/K/V layout.
/// Q/K/V are [n_batch, seq, head_dim] contiguous; out [n_batch, seq, head_dim].
/// Each head has its own row of scores scratch.
pub fn attentionBatched(
    n_batch: usize,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    scores: []f32,
) void {
    const qo_stride = seq_q * head_dim;
    const kv_stride = seq_k * head_dim;
    for (0..n_batch) |b| {
        const qb = q[b * qo_stride ..][0..qo_stride];
        const kb = k[b * kv_stride ..][0..kv_stride];
        const vb = v[b * kv_stride ..][0..kv_stride];
        const ob = out[b * qo_stride ..][0..qo_stride];
        const sb = scores[b * seq_k ..][0..seq_k];
        attention(seq_q, seq_k, head_dim, qb, kb, vb, ob, sb);
    }
}

// ---------- tests ----------

test "attention with identity-ish values preserves simplex" {
    // 2 tokens, head_dim 2. K=V so attention just mixes V rows by softmax(QK^T).
    const seq = 2;
    const dim = 2;
    const q = [_]f32{ 1, 0, 0, 1 };
    const k = [_]f32{ 1, 0, 0, 1 };
    const v = [_]f32{ 5, 6, 7, 8 };
    var out = [_]f32{0} ** 4;
    var scratch = [_]f32{0} ** 2;
    attention(seq, seq, dim, &q, &k, &v, &out, &scratch);
    // q0.k0 = 1 > q0.k1 = 0, so softmax favors v0: out0 closer to [5,6]
    try std.testing.expect(out[0] > 5.5);
    try std.testing.expect(out[0] < 6);
    // out row 1: q1=[0,1] favors v1=[7,8] over v0=[5,6]; weighted mean ~6.34
    try std.testing.expect(out[2] > 6.0);
    try std.testing.expect(out[2] < 6.5);
}

test "attention uniform scores average V" {
    // Q all zeros -> all scores equal -> softmax uniform -> mean of V rows
    const seq = 3;
    const dim = 2;
    const q = [_]f32{ 0, 0, 0, 0, 0, 0 };
    const k = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const v = [_]f32{ 1, 1, 3, 3, 5, 5 };
    var out = [_]f32{0} ** 6;
    var scratch = [_]f32{0} ** 3;
    attention(seq, seq, dim, &q, &k, &v, &out, &scratch);
    for (0..3) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), out[i * 2], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), out[i * 2 + 1], 1e-5);
    }
}

test "cross attention with different q/k lengths" {
    // seq_q=2, seq_k=3, head_dim=2. Q zeros -> uniform softmax over 3 keys
    // -> mean of the 3 V rows.
    const q = [_]f32{ 0, 0, 0, 0 };
    const k = [_]f32{ 1, 0, 0, 1, 1, 0 };
    const v = [_]f32{ 2, 4, 6, 8, 10, 12 };
    var out = [_]f32{0} ** 4;
    var scratch = [_]f32{0} ** 3;
    attention(2, 3, 2, &q, &k, &v, &out, &scratch);
    // mean of V rows: (2+6+10)/3 = 6, (4+8+12)/3 = 8
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), out[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), out[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), out[3], 1e-5);
}

test "batched attention mixes full vectors and trailing channels independently" {
    const heads = 2;
    const dim = 11;
    const q = [_]f32{0} ** (heads * dim);
    const k = [_]f32{0} ** (heads * 2 * dim);
    var v: [heads * 2 * dim]f32 = undefined;
    for (&v, 0..) |*value, i| value.* = @floatFromInt(i);
    var out: [heads * dim]f32 = undefined;
    var scratch: [heads * 2]f32 = undefined;
    attentionBatched(heads, 1, 2, dim, &q, &k, &v, &out, &scratch);
    for (0..heads) |head| {
        for (0..dim) |channel| {
            const first = head * 2 * dim + channel;
            try std.testing.expectEqual((v[first] + v[first + dim]) * 0.5, out[head * dim + channel]);
        }
    }
}
