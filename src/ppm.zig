//! Binary Netpbm input. Consume exactly one raster separator so a whitespace
//! byte or '#' at the beginning of the raster remains a pixel.
const std = @import("std");

fn token(data: []const u8, pos: *usize) ![]const u8 {
    while (pos.* < data.len) {
        if (data[pos.*] == '#') {
            while (pos.* < data.len and data[pos.*] != '\n') pos.* += 1;
        } else if (std.ascii.isWhitespace(data[pos.*])) pos.* += 1 else break;
    }
    const start = pos.*;
    while (pos.* < data.len and !std.ascii.isWhitespace(data[pos.*]) and data[pos.*] != '#') pos.* += 1;
    if (start == pos.*) return error.InvalidPpm;
    return data[start..pos.*];
}

pub const Image = struct { pixels: []const u8, width: usize, height: usize };

pub fn parse(data: []const u8, grayscale: bool) !Image {
    var pos: usize = 0;
    if (!std.mem.eql(u8, try token(data, &pos), if (grayscale) "P5" else "P6")) return error.InvalidPpm;
    const w = try std.fmt.parseInt(usize, try token(data, &pos), 10);
    const h = try std.fmt.parseInt(usize, try token(data, &pos), 10);
    if (w == 0 or w > 4096 or h == 0 or h > 4096) return error.InvalidResolution;
    if (!std.mem.eql(u8, try token(data, &pos), "255") or pos >= data.len or !std.ascii.isWhitespace(data[pos])) return error.InvalidPpm;
    if (std.mem.startsWith(u8, data[pos..], "\r\n")) pos += 2 else pos += 1;
    if (data.len - pos != w * h * @as(usize, if (grayscale) 1 else 3)) return error.InvalidImageLength;
    return .{ .width = w, .height = h, .pixels = data[pos..] };
}

test "binary pixels after header" {
    const im = try parse("P6\n# comment\n1 1\n255\n\n# ", false);
    try std.testing.expectEqualSlices(u8, "\n# ", im.pixels);
    try std.testing.expectError(error.InvalidImageLength, parse("P6\n1 1\n255\nxx", false));
}
