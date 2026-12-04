//! Comptime-sized dense linear algebra. No allocation, no dispatch:
//! callers pass shapes at comptime and the compiler emits flat loops.
//! Runtime-sized buffers live in tensor.zig; this module is the
//! correctness backbone for both.

const std = @import("std");

pub fn Mat(comptime N: usize, comptime M: usize, comptime T: type) type {
    return struct {
        pub const rows = N;
        pub const cols = M;
        pub const elem = T;

        data: [N * M]T = undefined,

        const Self = @This();

        pub fn zeros() Self {
            return .{ .data = [_]T{0} ** (N * M) };
        }

        pub fn splat(v: T) Self {
            return .{ .data = [_]T{v} ** (N * M) };
        }

        pub fn identity() Self {
            var s = zeros();
            var i: usize = 0;
            while (i < @min(N, M)) : (i += 1) s.set(i, i, 1);
            return s;
        }

        /// Row-major access.
        pub fn at(self: *const Self, r: usize, c: usize) T {
            return self.data[r * M + c];
        }
        pub fn set(self: *Self, r: usize, c: usize, v: T) void {
            self.data[r * M + c] = v;
        }

        /// Row slice (runtime length N, comptime stride M).
        pub fn row(self: *Self, r: usize) []T {
            return self.data[r * M ..][0..M];
        }
        pub fn constRow(self: *const Self, r: usize) []const T {
            return self.data[r * M ..][0..M];
        }

        pub fn transpose(self: *const Self) Mat(M, N, T) {
            var out = Mat(M, N, T).zeros();
            for (0..N) |r| {
                for (0..M) |c| out.set(c, r, self.at(r, c));
            }
            return out;
        }

        pub fn add(self: *const Self, other: *const Self) Self {
            var out = Self.zeros();
            for (&out.data, self.data, other.data) |*o, a, b| o.* = a + b;
            return out;
        }

        pub fn scale(self: *const Self, k: T) Self {
            var out = Self.zeros();
            for (&out.data, self.data) |*o, a| o.* = a * k;
            return out;
        }
    };
}

/// C = A * B, shapes inferred from argument types. Free function because
/// methods inside a generic struct can't reference unrelated comptime params.
pub fn mul(a: anytype, b: anytype) Mat(
    @TypeOf(a.*).rows,
    @TypeOf(b.*).cols,
    @TypeOf(a.*).elem,
) {
    const A = @TypeOf(a.*);
    const B = @TypeOf(b.*);
    const N = A.rows;
    const M = A.cols;
    const K = B.cols;
    const T = A.elem;
    if (M != B.rows) {
        @compileError("matmul shape mismatch");
    }
    var out = Mat(N, K, T).zeros();
    for (0..N) |i| {
        for (0..M) |k| {
            const aik = a.data[i * M + k];
            if (aik == 0) continue;
            var j: usize = 0;
            while (j < K) : (j += 1) {
                out.data[i * K + j] += aik * b.data[k * K + j];
            }
        }
    }
    return out;
}

/// Row softmax (in place), runtime length.
pub fn softmaxRow(row: []f32) void {
    var max_v: f32 = -std.math.inf(f32);
    for (row) |v| max_v = @max(max_v, v);
    var sum: f32 = 0;
    for (row) |*v| {
        v.* = @exp(v.* - max_v);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (row) |*v| v.* *= inv;
}

/// Error function (Abramowitz & Stegun 7.1.26, max error 1.5e-7).
pub fn erf(x: f32) f32 {
    const sign: f32 = if (x < 0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * @exp(-ax * ax);
    return sign * y;
}

/// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))). This is what CLIP text
/// encoder (transformers) uses; diffusers' default is the tanh approximation.
pub fn geluExact(x: f32) f32 {
    return 0.5 * x * (1.0 + erf(x / @sqrt(2.0)));
}

pub fn gelu(x: f32) f32 {
    // tanh approximation, matches diffusers' gelu(approximate='tanh')
    const c: f32 = @sqrt(2.0 / std.math.pi);
    const inner = c * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std.math.tanh(inner));
}

pub fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// GroupNorm over a contiguous slice laid out as [groups][channels_per_group][spatial].
/// weight/bias have length = total channels (groups * channels_per_group).
pub fn groupNormInPlace(
    x: []f32,
    groups: usize,
    channels_per_group: usize,
    eps: f32,
    weight: []const f32,
    bias: []const f32,
) void {
    const per_group = x.len / groups;
    const spatial = per_group / channels_per_group;
    for (0..groups) |g| {
        const chunk = x[g * per_group ..][0..per_group];
        var mean: f32 = 0;
        for (chunk) |v| mean += v;
        mean /= @as(f32, @floatFromInt(per_group));
        var var_sum: f32 = 0;
        for (chunk) |v| {
            const d = v - mean;
            var_sum += d * d;
        }
        const inv_std = 1.0 / @sqrt(var_sum / @as(f32, @floatFromInt(per_group)) + eps);
        for (chunk, 0..) |*v, i| {
            const ch = g * channels_per_group + i / spatial;
            v.* = (v.* - mean) * inv_std * weight[ch] + bias[ch];
        }
    }
}

// ---------- golden tests ----------

test "matmul 2x2 golden" {
    const A = Mat(2, 2, f32){ .data = .{ 1, 2, 3, 4 } };
    const B = Mat(2, 2, f32){ .data = .{ 5, 6, 7, 8 } };
    const C = mul(&A, &B);
    try std.testing.expectEqual(@as(f32, 19), C.at(0, 0));
    try std.testing.expectEqual(@as(f32, 22), C.at(0, 1));
    try std.testing.expectEqual(@as(f32, 43), C.at(1, 0));
    try std.testing.expectEqual(@as(f32, 50), C.at(1, 1));
}

test "matmul identity" {
    const A = Mat(3, 4, f32){ .data = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 } };
    const I = Mat(4, 4, f32).identity();
    const C = mul(&A, &I);
    for (0..3) |i| for (0..4) |j| try std.testing.expectEqual(A.at(i, j), C.at(i, j));
}

test "matmul non-square 3x2 * 2x4" {
    const A = Mat(3, 2, f32){ .data = .{ 1, 0, 0, 1, 1, 1 } };
    const B = Mat(2, 4, f32){ .data = .{ 1, 2, 3, 4, 5, 6, 7, 8 } };
    const C = mul(&A, &B);
    try std.testing.expectEqual(@as(f32, 1), C.at(0, 0)); // row [1,0] * col [1,5]
    try std.testing.expectEqual(@as(f32, 2), C.at(0, 1));
    try std.testing.expectEqual(@as(f32, 5), C.at(1, 0)); // row [0,1] * col [1,5]
    try std.testing.expectEqual(@as(f32, 8), C.at(2, 1)); // row [1,1] * col [2,6]
    try std.testing.expectEqual(@as(f32, 12), C.at(2, 3)); // row [1,1] * col [4,8]
}

test "transpose and add" {
    const A = Mat(2, 3, f32){ .data = .{ 1, 2, 3, 4, 5, 6 } };
    const T = A.transpose();
    try std.testing.expectEqual(@as(f32, 4), T.at(0, 1));
    const S = A.add(&A);
    try std.testing.expectEqual(@as(f32, 2), S.at(0, 0));
}

test "softmax rows sum to 1" {
    var row = [_]f32{ 1, 2, 3, 4 };
    softmaxRow(&row);
    var sum: f32 = 0;
    for (row) |v| sum += v;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-6);
    try std.testing.expect(row[3] > row[0]);
}

test "gelu known values" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), gelu(0.0), 1e-6);
    try std.testing.expect(gelu(2.0) > 1.9);
    try std.testing.expect(gelu(-2.0) < -0.04);
}

test "groupnorm normalizes" {
    // 2 groups of 8 values; 4 channels per group -> spatial = 2
    var x = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 30, 40, 50, 60, 70, 80 };
    const w = [_]f32{1} ** 8;
    const b = [_]f32{0} ** 8;
    groupNormInPlace(&x, 2, 4, 1e-5, &w, &b);
    var mean: f32 = 0;
    for (x[0..8]) |v| mean += v;
    mean /= 8;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean, 1e-4);
    var mean2: f32 = 0;
    for (x[8..16]) |v| mean2 += v;
    mean2 /= 8;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean2, 1e-4);
}