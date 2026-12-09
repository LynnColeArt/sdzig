//! Weight set: loads all *.safetensors in a directory and exposes typed
//! tensor access by name. Wraps safetensors.Reader with a flat namespace.

const std = @import("std");
const safetensors = @import("safetensors.zig");

pub const WeightSet = struct {
    readers: std.array_list.Managed(safetensors.Reader),
    allocator: std.mem.Allocator,
    io: std.Io,
    /// Memoized tensor conversions (name -> f32). The safetensors files store
    /// fp16; converting on every `get` made weight loading dominate short
    /// runs (2.5s per image). Converted slices live in this arena, valid for
    /// the WeightSet's lifetime.
    cache: std.StringHashMap([]f32),

    pub fn loadFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !WeightSet {
        var reader = try safetensors.Reader.open(allocator, io, path);
        errdefer reader.deinit();
        var readers = std.array_list.Managed(safetensors.Reader).init(allocator);
        try readers.append(reader);
        return .{ .readers = readers, .allocator = allocator, .io = io, .cache = std.StringHashMap([]f32).init(allocator) };
    }

    pub fn loadDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !WeightSet {
        var readers = std.array_list.Managed(safetensors.Reader).init(allocator);
        errdefer {
            for (readers.items) |*r| {
                var rr = r;
                rr.deinit();
            }
            readers.deinit();
        }

        const dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch |err| {
            std.debug.print("weights: cannot open dir {s}: {s}\n", .{ dir_path, @errorName(err) });
            return err;
        };
        defer dir.close(io);

        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file and entry.kind != .sym_link) continue;
            if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
            const full = try std.fs.path.join(allocator, &.{ dir_path, entry.name });
            defer allocator.free(full);
            var reader = try safetensors.Reader.open(allocator, io, full);
            errdefer reader.deinit();
            try readers.append(reader);
        }

        if (readers.items.len == 0) {
            for ([_][]const u8{ "text_encoder", "unet", "vae" }, [_][]const u8{ "model", "diffusion_pytorch_model", "diffusion_pytorch_model" }) |component, stem| {
                for ([_][]const u8{ ".safetensors", ".fp16.safetensors" }) |suffix| {
                    const path = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}{s}", .{ dir_path, component, stem, suffix });
                    defer allocator.free(path);
                    var reader = safetensors.Reader.open(allocator, io, path) catch |err| switch (err) {
                        error.FileNotFound => continue,
                        else => return err,
                    };
                    errdefer reader.deinit();
                    try readers.append(reader);
                    break;
                } else return error.NoWeights;
            }
        }
        return .{
            .readers = readers,
            .allocator = allocator,
            .io = io,
            .cache = std.StringHashMap([]f32).init(allocator),
        };
    }

    pub fn deinit(self: *WeightSet) void {
        for (self.readers.items) |*r| {
            var rr = r;
            rr.deinit();
        }
        self.readers.deinit();

        self.cache.deinit();
        self.* = undefined;
    }

    /// Find a tensor by name across all files. Returns f32 slice (converted
    /// if needed; valid until WeightSet.deinit). Converted tensors are
    /// memoized so repeated `get` calls are O(1) after the first.
    pub fn get(self: *WeightSet, name: []const u8) ![]f32 {
        if (try self.getOptional(name)) |tensor| return tensor;
        std.debug.print("weights: tensor '{s}' not found\n", .{name});
        return error.TensorNotFound;
    }

    /// Like get, but returns null instead of erroring when the tensor is
    /// absent. Use for tensors that vary between checkpoint variants
    /// (e.g. conv_norm vs group_norm naming).
    pub fn getOptional(self: *WeightSet, name: []const u8) !?[]f32 {
        if (self.cache.get(name)) |cached| return cached;
        for (self.readers.items) |*reader| {
            if (reader.get(name)) |meta| {
                const converted = try reader.f32Slice(meta);
                try self.cache.put(meta.name, converted);
                return converted;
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
        .cache = std.StringHashMap([]f32).init(std.testing.allocator),
    };
    defer {
        ws.readers.deinit();
        ws.cache.deinit();
    }
    try std.testing.expectError(error.TensorNotFound, ws.get("nonexistent"));
}
