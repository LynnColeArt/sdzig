const std = @import("std");

pub const RgbImage = struct { pixels: []const u8, width: usize, height: usize };

pub fn resize(allocator: std.mem.Allocator, image: RgbImage, w: usize, h: usize) ![]u8 {
    if (image.width == 0 or image.height == 0 or w > 4096 or h > 4096 or
        w < image.width or h < image.height or w % 8 != 0 or h % 8 != 0) return error.InvalidResolution;
    if (image.pixels.len != image.width * image.height * 3) return error.InvalidImageLength;
    const output = try allocator.alloc(u8, w * h * 3);
    for (0..h) |y| {
        const row = coordinate(y, image.height, h);
        for (0..w) |x| {
            const col = coordinate(x, image.width, w);
            for (0..3) |c| {
                const a = interpolate(image.pixels, image.width, row.lo, col, c);
                const b = interpolate(image.pixels, image.width, row.hi, col, c);
                output[(y * w + x) * 3 + c] = @intFromFloat(@round(a + (b - a) * row.frac));
            }
        }
    }
    return output;
}

const Coordinate = struct { lo: usize, hi: usize, frac: f64 };
fn coordinate(i: usize, src: usize, dst: usize) Coordinate {
    const p = (@as(f64, @floatFromInt(i)) + 0.5) * @as(f64, @floatFromInt(src)) / @as(f64, @floatFromInt(dst)) - 0.5;
    const bounded = std.math.clamp(p, 0, @as(f64, @floatFromInt(src - 1)));
    const lo: usize = @intFromFloat(bounded);
    return .{ .lo = lo, .hi = @min(lo + 1, src - 1), .frac = bounded - @as(f64, @floatFromInt(lo)) };
}
fn interpolate(pixels: []const u8, w: usize, y: usize, col: Coordinate, c: usize) f64 {
    const a: f64 = @floatFromInt(pixels[(y * w + col.lo) * 3 + c]);
    const b: f64 = @floatFromInt(pixels[(y * w + col.hi) * 3 + c]);
    return a + (b - a) * col.frac;
}

test "upscaler uses pixel centers and clamps edges" {
    const row = [_]u8{ 0, 0, 0, 200, 200, 200 };
    const out = try resize(std.testing.allocator, .{ .pixels = &row, .width = 2, .height = 1 }, 8, 8);
    defer std.testing.allocator.free(out);
    const expected = [_]u8{ 0, 0, 25, 75, 125, 175, 200, 200 };
    for (0..8) |y| for (expected, 0..) |v, x| {
        try std.testing.expectEqual(v, out[3 * (y * 8 + x) + 1]);
    };
}
