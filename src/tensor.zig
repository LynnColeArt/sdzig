//! Runtime-sized flat tensor with an NCHW (batch, channels, height, width)
//! layout convention for image data, plus reshape/slice helpers.

const std = @import("std");
const math = @import("math.zig");

pub const Tensor = struct {
    data: []f32,
    /// Total element count (== data.len). Shape is tracked separately by callers.
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, n: usize) !Tensor {
        const buf = try allocator.alloc(f32, n);
        return .{ .data = buf, .allocator = allocator };
    }

    pub fn deinit(self: *Tensor) void {
        self.allocator.free(self.data);
        self.* = undefined;
    }

    pub fn zeros(allocator: std.mem.Allocator, n: usize) !Tensor {
        const t = try init(allocator, n);
        @memset(t.data, 0);
        return t;
    }

    pub fn at(self: *const Tensor, idx: usize) f32 {
        return self.data[idx];
    }
    pub fn set(self: *Tensor, idx: usize, v: f32) void {
        self.data[idx] = v;
    }

    pub const Shape = struct {
        c: usize,
        h: usize,
        w: usize,
        pub fn size(s: Shape) usize {
            return s.c * s.h * s.w;
        }
    };

    /// Interpret this flat buffer as [C,H,W] (batch 1) and return an NCHW getter.
    pub fn asImage(self: *const Tensor, comptime shape: Shape) ImageView(shape) {
        return .{ .t = self };
    }
};

/// Typed view over a flat buffer with comptime-known shape.
pub fn ImageView(comptime S: Tensor.Shape) type {
    return struct {
        t: *const Tensor,

        const Self = @This();

        pub fn get(self: Self, c: usize, h: usize, w: usize) f32 {
            return self.t.data[(c * S.h + h) * S.w + w];
        }
        pub fn set(self: Self, c: usize, h: usize, w: usize, v: f32) void {
            self.t.data[(c * S.h + h) * S.w + w] = v;
        }
        pub fn ptr(self: Self) []f32 {
            return self.t.data[0 .. S.size()];
        }
    };
}

// ---------- tests ----------

test "tensor init and nchw indexing" {
    var buf = [_]f32{ 0 } ** 24; // [2,3,4]
    const t = Tensor{ .data = &buf, .allocator = undefined };
    const img = t.asImage(.{ .c = 2, .h = 3, .w = 4 });
    img.set(1, 2, 3, 7.5);
    try std.testing.expectEqual(@as(f32, 7.5), img.get(1, 2, 3));
    try std.testing.expectEqual(@as(f32, 0), img.get(0, 0, 0));
    try std.testing.expectEqual(@as(usize, 24), img.ptr().len);
}