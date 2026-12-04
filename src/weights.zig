//! Weight set: loads all *.safetensors in a directory and exposes typed
//! tensor access by name. Wraps safetensors.Reader with a flat namespace.

const std = @import("std");
const safetensors = @import("safetensors.zig");

pub const WeightSet = struct {
    readers: std.array_list.Managed(safetensors.Reader),
    allocator: std.mem.Allocator,
    io: std.Io,

    pub fn loadDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !WeightSet {
        var readers = std.array_list.Managed(safetensors.Reader).init(allocator);
        errdefer {
            for (readers.items) |*r| {
                var rr = r;
                rr.deinit();
            }
            readers.deinit();
        }

        const dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch |err| {
            std.debug.print("weights: cannot open dir {s}: {s}\n", .{ dir_path, @errorName(err) });
            return err;
        };
        defer dir.close(io);

        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            const full = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
            defer allocator.free(full);
            const reader = try safetensors.Reader.open(allocator, io, full);
            try readers.append(reader);
        }

        if (readers.items.len == 0) {
            std.debug.print("weights: no .safetensors files found in {s}\n", .{dir_path});
            return error.NoWeights;
        }

        return .{ .readers = readers, .allocator = allocator, .io = io };
    }

    pub fn deinit(self: *WeightSet) void {
        for (self.readers.items) |*r| {
            var rr = r;
            rr.deinit();
        }
        self.readers.deinit();
        self.* = undefined;
    }

    /// Find a tensor by name across all files. Returns f32 slice (converted
    /// if needed; valid until WeightSet.deinit).
    pub fn get(self: *WeightSet, name: []const u8) ![]f32 {
        for (self.readers.items) |*reader| {
            if (reader.get(name)) |meta| {
                return try reader.f32Slice(meta);
            }
        }
        std.debug.print("weights: tensor '{s}' not found\n", .{name});
        return error.TensorNotFound;
    }

    /// Like get, but returns null instead of erroring when the tensor is
    /// absent. Use for tensors that vary between checkpoint variants
    /// (e.g. conv_norm vs group_norm naming).
    pub fn getOptional(self: *WeightSet, name: []const u8) !?[]f32 {
        for (self.readers.items) |*reader| {
            if (reader.get(name)) |meta| {
                return try reader.f32Slice(meta);
            }
        }
        return null;
    }

    /// Get tensor and also return its shape.
    pub fn getWithShape(self: *WeightSet, name: []const u8) !struct { data: []f32, shape: []const u64 } {
        for (self.readers.items) |*reader| {
            if (reader.get(name)) |meta| {
                const data = try reader.f32Slice(meta);
                return .{ .data = data, .shape = meta.shape };
            }
        }
        return error.TensorNotFound;
    }
};

// ---------- tests ----------

test "WeightSet missing tensor returns error" {
    var ws = WeightSet{
        .readers = std.array_list.Managed(safetensors.Reader).init(std.testing.allocator),
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };
    defer {
        ws.readers.deinit();
    }
    try std.testing.expectError(error.TensorNotFound, ws.get("nonexistent"));
}