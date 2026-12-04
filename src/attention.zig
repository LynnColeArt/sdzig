//! Scaled dot-product attention for UNet spatial attention blocks.
//! Q,K,V are [seq, dim] row-major; dim is comptime (head size), seq runtime.

const std = @import("std");
const math = @import("math.zig");

/// attention(Q, K, V) -> O, all [seq, head_dim]. Allocates nothing;
/// scores are computed tile-wise into the caller-provided scratch.
pub fn attention(
    seq_len: usize,
    head_dim: usize,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f32,
    scores: []f32, // [seq_len] scratch, reused per query row
) void {
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    for (0..seq_len) |i| {
        // scores[j] = q[i] . k[j] * scale
        for (0..seq_len) |j| {
            var dot: f32 = 0;
            for (0..head_dim) |d| dot += q[i * head_dim + d] * k[j * head_dim + d];
            scores[j] = dot * scale;
        }
        math.softmaxRow(scores[0..seq_len]);
        // out[i] = sum_j scores[j] * v[j]
        for (0..head_dim) |d| {
            var acc: f32 = 0;
            for (0..seq_len) |j| acc += scores[j] * v[j * head_dim + d];
            out[i * head_dim + d] = acc;
        }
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
    attention(seq, dim, &q, &k, &v, &out, &scratch);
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
    attention(seq, dim, &q, &k, &v, &out, &scratch);
    for (0..3) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), out[i * 2], 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 3.0), out[i * 2 + 1], 1e-5);
    }
}