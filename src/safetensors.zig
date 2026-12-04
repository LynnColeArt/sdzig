//! Minimal safetensors reader: parses the JSON header, validates dtypes we
//! support, and exposes zero-copy views into the mapped file.
//!
//! Supported dtypes on read: F32, F16 (converted to f32), F64 (narrowed),
//! I32/I64/U32/U8 (converted). BF16 is decoded via bit-shift (exact).
//!
//! Zig 0.16 note: file IO goes through std.Io; an Io instance is threaded
//! through open() so the caller controls the IO backend.

const std = @import("std");
const json = std.json;

pub const DType = enum {
    f32,
    f64,
    f16,
    bf16,
    i64,
    i32,
    u32,
    u8,
    bool_,
    unsupported,
};

pub fn parseDtype(s: []const u8) DType {
    const table = .{
        .{ "F32", DType.f32 },   .{ "F64", DType.f64 },
        .{ "F16", DType.f16 },   .{ "BF16", DType.bf16 },
        .{ "I64", DType.i64 },   .{ "I32", DType.i32 },
        .{ "U32", DType.u32 },   .{ "U8", DType.u8 },
        .{ "BOOL", DType.bool_ },
    };
    inline for (table) |pair| {
        if (std.mem.eql(u8, s, pair[0])) return pair[1];
    }
    return .unsupported;
}

pub fn dtypeElemSize(dt: DType) ?usize {
    return switch (dt) {
        .f32, .i32, .u32, .bf16 => 4,
        .f16 => 2,
        .f64, .i64 => 8,
        .u8, .bool_ => 1,
        .unsupported => null,
    };
}

pub const TensorMeta = struct {
    dtype: DType,
    shape: []const u64,
    data_offset: [2]u64, // [begin, end) into the file's data section
    name: []const u8,
};

pub const Reader = struct {
    io: std.Io,
    file: std.Io.File,
    header_json: []const u8,
    data_offset: u64, // byte offset in file where tensor data begins
    tensors: std.StringHashMap(TensorMeta),
    mapped: []align(std.heap.page_size_min) const u8,
    mapped_len: usize,
    arena: std.heap.ArenaAllocator,

    pub fn open(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Reader {
        const file = std.Io.Dir.openFileAbsolute(io, path, .{}) catch |err| {
            std.debug.print("safetensors: cannot open {s}: {s}\n", .{ path, @errorName(err) });
            return err;
        };
        errdefer file.close(io);

        const stat = try file.stat(io);
        const file_len: u64 = stat.size;
        if (file_len < 8) return error.BadHeader;

        // First 8 bytes: little-endian u64 header length.
        var len_buf: [8]u8 = undefined;
        const n = try file.readPositionalAll(io, &len_buf, 0);
        if (n != 8) return error.BadHeader;
        const header_len = std.mem.readInt(u64, &len_buf, .little);
        if (header_len > file_len - 8) return error.BadHeader;

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        const header_json = try a.alloc(u8, header_len);
        const hn = try file.readPositionalAll(io, header_json, 8);
        if (hn != header_len) return error.BadHeader;

        const parsed = try json.parseFromSlice(json.Value, a, header_json, .{
            .ignore_unknown_fields = true,
            .duplicate_field_behavior = .use_last,
        });
        const root = parsed.value;
        if (root != .object) return error.BadHeader;
        const obj = root.object;

        var tensors = std.StringHashMap(TensorMeta).init(a);
        var it = obj.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            const val = entry.value_ptr.*;
            if (val != .object) continue;
            const vobj = val.object;
            // Skip non-tensor entries (e.g. "__metadata__": {"format": "pt"}).
            // A real tensor entry always has dtype + shape + data_offsets.
            if (vobj.get("dtype") == null or vobj.get("data_offsets") == null) continue;
            const dtype_val = vobj.get("dtype").?;
            const dtype_str = switch (dtype_val) {
                .string => |s| s,
                else => return error.BadDtype,
            };
            const dtype = parseDtype(dtype_str);
            const shape_val = vobj.get("shape") orelse return error.MissingField;
            const off_val = vobj.get("data_offsets").?;

            var shape_buf = std.array_list.Managed(u64).init(a);
            switch (shape_val) {
                .array => |arr| {
                    for (arr.items) |dim| {
                        switch (dim) {
                            .integer => |iv| {
                                if (iv < 0) return error.BadShape;
                                try shape_buf.append(@intCast(iv));
                            },
                            else => return error.BadShape,
                        }
                    }
                },
                else => return error.BadShape,
            }
            if (off_val != .array or off_val.array.items.len != 2) return error.BadOffsets;
            const begin: u64 = switch (off_val.array.items[0]) {
                .integer => |iv| blk: {
                    if (iv < 0) return error.BadOffsets;
                    break :blk @intCast(iv);
                },
                else => return error.BadOffsets,
            };
            const end: u64 = switch (off_val.array.items[1]) {
                .integer => |iv| blk: {
                    if (iv < 0) return error.BadOffsets;
                    break :blk @intCast(iv);
                },
                else => return error.BadOffsets,
            };
            // Validate offsets against the mapped file length (tensor data
            // begins after 8 header-len bytes + header_len).
            if (begin > end) return error.BadOffsets;
            const data_start: u64 = 8 + header_len;
            if (data_start + end > file_len) return error.BadOffsets;

            try tensors.put(try a.dupe(u8, name), .{
                .dtype = dtype,
                .shape = shape_buf.items,
                .data_offset = .{ begin, end },
                .name = name,
            });
        }

        // Map the whole file for zero-copy access.
        const page_size = std.heap.page_size_min;
        const map_len = std.mem.alignForward(usize, file_len, page_size);
        const mapped_ptr = std.posix.mmap(
            null,
            map_len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        ) catch return error.MapFailed;
        const mapped: []align(page_size) const u8 = @ptrCast(mapped_ptr[0..map_len]);

        return .{
            .io = io,
            .file = file,
            .header_json = header_json,
            .data_offset = 8 + header_len,
            .tensors = tensors,
            .mapped = mapped,
            .mapped_len = @intCast(file_len),
            .arena = arena,
        };
    }

    pub fn deinit(self: *Reader) void {
        std.posix.munmap(self.mapped[0..self.mapped_len]);
        self.arena.deinit();
        self.file.close(self.io);
        self.* = undefined;
    }

    pub fn get(self: *const Reader, name: []const u8) ?TensorMeta {
        return self.tensors.get(name);
    }

    /// Returns a raw f32 slice for a tensor, converting from storage dtype if needed.
    /// Conversion allocates from the reader's arena (valid until deinit).
    pub fn f32Slice(self: *Reader, meta: TensorMeta) ![]f32 {
        const count = elemCount(meta.shape);
        const elem_size: usize = switch (meta.dtype) {
            .f32, .u32, .i32 => 4,
            .f64, .i64 => 8,
            .f16, .bf16 => 2,
            .u8, .bool_ => 1,
            .unsupported => return error.UnsupportedDtype,
        };
        const need = self.data_offset + meta.data_offset[0] + count * elem_size;
        if (need > self.mapped_len) return error.OutOfBounds;
        const base = self.mapped[self.data_offset + meta.data_offset[0] ..];
        if (meta.dtype == .f32) {
            const raw = std.mem.bytesAsSlice(f32, base[0 .. count * 4]);
            const out = try self.arena.allocator().alloc(f32, count);
            @memcpy(out, raw);
            return out;
        }
        const out = try self.arena.allocator().alloc(f32, count);
        switch (meta.dtype) {
            .f64 => {
                const raw = std.mem.bytesAsSlice(f64, base[0 .. count * 8]);
                for (raw, 0..) |v, i| out[i] = @floatCast(v);
            },
            .f16 => {
                const raw = std.mem.bytesAsSlice(u16, base[0 .. count * 2]);
                for (raw, 0..) |v, i| out[i] = f16ToF32(v);
            },
            .bf16 => {
                const raw = std.mem.bytesAsSlice(u32, base[0 .. count * 4]);
                for (raw, 0..) |v, i| {
                    var buf: [4]u8 align(4) = .{ 0, 0, 0, 0 };
                    std.mem.writeInt(u32, &buf, v << 16, .little);
                    out[i] = @as(*const f32, @ptrCast(&buf)).*;
                }
            },
            .i64 => {
                const raw = std.mem.bytesAsSlice(i64, base[0 .. count * 8]);
                for (raw, 0..) |v, i| out[i] = @floatFromInt(v);
            },
            .i32 => {
                const raw = std.mem.bytesAsSlice(i32, base[0 .. count * 4]);
                for (raw, 0..) |v, i| out[i] = @floatFromInt(v);
            },
            .u32 => {
                const raw = std.mem.bytesAsSlice(u32, base[0 .. count * 4]);
                for (raw, 0..) |v, i| out[i] = @floatFromInt(v);
            },
            .u8 => {
                const raw = base[0..count];
                for (raw, 0..) |v, i| out[i] = @floatFromInt(v);
            },
            .bool_ => {
                const raw = base[0..count];
                for (raw, 0..) |v, i| out[i] = if (v != 0) 1 else 0;
            },
            .f32, .unsupported => unreachable,
        }
        return out;
    }
};

pub fn elemCount(shape: []const u64) usize {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    return n;
}

pub fn f16ToF32(bits: u16) f32 {
    const sign: u32 = @as(u32, bits >> 15) << 31;
    const exp: u32 = @as(u32, (bits >> 10) & 0x1F);
    const frac: u32 = @as(u32, bits & 0x3FF);
    if (exp == 0) {
        if (frac == 0) return @bitCast(sign);
        // subnormal: normalize
        var e: u32 = 113; // 127 - 14
        var f = frac;
        while (f != 0 and (f & 0x400) == 0) {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        const v: u32 = sign | (e << 23) | (f << 13);
        return @bitCast(v);
    } else if (exp == 31) {
        return @bitCast(sign | 0x7F800000 | (frac << 13));
    }
    const v: u32 = sign | ((exp + 112) << 23) | (frac << 13);
    return @bitCast(v);
}

// ---------- writer (test support) ----------

/// A tensor to write: name, shape, and f32 data (row-major, C order).
pub const WriteTensor = struct {
    name: []const u8,
    shape: []const u64,
    data: []const f32,
};

/// Write a minimal safetensors file (F32 dtype) to `path`. Used by tests to
/// build synthetic checkpoints with exact diffusers key names. The layout is:
///   [u64 header_len][header JSON][tensor data, concatenated in write order]
pub fn writeF32(allocator: std.mem.Allocator, io: std.Io, path: []const u8, tensors: []const WriteTensor) !void {
    // Build header JSON and compute data offsets.
    var header = std.array_list.Managed(u8).init(allocator);
    defer header.deinit();
    try header.appendSlice("{");

    var data = std.array_list.Managed(u8).init(allocator);
    defer data.deinit();

    var offset: u64 = 0;
    for (tensors, 0..) |t, i| {
        if (i != 0) try header.appendSlice(",");
        try header.print("\"{s}\":{{\"dtype\":\"F32\",\"shape\":[", .{t.name});
        for (t.shape, 0..) |d, j| {
            if (j != 0) try header.appendSlice(",");
            try header.print("{d}", .{d});
        }
        try header.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + @as(u64, @intCast(t.data.len)) * 4 });
        // Append raw f32 data (little-endian, matches safetensors F32).
        const bytes = std.mem.sliceAsBytes(t.data);
        try data.appendSlice(bytes);
        offset += @as(u64, @intCast(t.data.len)) * 4;
    }
    try header.appendSlice("}");

    const header_len: u64 = header.items.len;
    const file = std.Io.Dir.cwd().createFile(io, path, .{}) catch |err| {
        std.debug.print("safetensors: cannot create {s}: {s}\n", .{ path, @errorName(err) });
        return err;
    };
    defer file.close(io);

    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header_len, .little);
    try file.writePositionalAll(io, &len_buf, 0);
    try file.writePositionalAll(io, header.items, 8);
    try file.writePositionalAll(io, data.items, 8 + header_len);
}

// ---------- tests ----------

test "parseDtype" {
    try std.testing.expectEqual(DType.f32, parseDtype("F32"));
    try std.testing.expectEqual(DType.f16, parseDtype("F16"));
    try std.testing.expectEqual(DType.unsupported, parseDtype("WEIRD"));
    try std.testing.expectEqual(@as(?usize, 2), dtypeElemSize(.f16));
}

test "f16 conversion golden" {
    // 1.0 in f16 = 0x3C00
    try std.testing.expectEqual(@as(f32, 1.0), f16ToF32(0x3C00));
    // -2.0 in f16 = 0xC000
    try std.testing.expectEqual(@as(f32, -2.0), f16ToF32(0xC000));
    // 0.5 = 0x3800
    try std.testing.expectEqual(@as(f32, 0.5), f16ToF32(0x3800));
}

test "elemCount" {
    try std.testing.expectEqual(@as(usize, 24), elemCount(&.{ 2, 3, 4 }));
    try std.testing.expectEqual(@as(usize, 1), elemCount(&.{}));
}

test "writeF32 round-trips through Reader" {
    const path = "/tmp/sdzig_test_st.safetensors";
    const tensors = [_]WriteTensor{
        .{ .name = "a.conv1.weight", .shape = &.{ 2, 3 }, .data = &.{ 1, 2, 3, 4, 5, 6 } },
        .{ .name = "b.bias", .shape = &.{2}, .data = &.{ 7, 8 } },
    };
    try writeF32(std.testing.allocator, std.testing.io, path, &tensors);
    defer std.Io.Dir.cwd().deleteFile(std.testing.io, path) catch {};

    var reader = try Reader.open(std.testing.allocator, std.testing.io, path);
    defer reader.deinit();

    const meta_a = reader.get("a.conv1.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(DType.f32, meta_a.dtype);
    const data_a = try reader.f32Slice(meta_a);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, data_a);

    const meta_b = reader.get("b.bias") orelse return error.TestUnexpectedResult;
    const data_b = try reader.f32Slice(meta_b);
    try std.testing.expectEqualSlices(f32, &.{ 7, 8 }, data_b);
}