//! Optional Linux OpenCL backend. Each Context owns one command queue.
const std = @import("std");
const Open = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
const Close = *const fn (*anyopaque) callconv(.c) void;
const Convolve = *const fn (*anyopaque, [*]const f32, [*]const f32, ?[*]const f32, [*]f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int) callconv(.c) c_int;

const Attention = *const fn (*anyopaque, [*]const f32, [*]const f32, [*]const f32, [*]f32, c_int, c_int, c_int, c_int, f32) callconv(.c) c_int;

pub const Backend = struct {
    lib: std.DynLib,
    handle: *anyopaque,
    close: Close,
    convolve: Convolve,
    attention: ?Attention = null,
    failed: bool = false,
    dispatches: usize = 0,

    pub fn init(path: []const u8) !Backend {
        if (!@import("builtin").link_libc) return error.GpuNeedsLibc;
        if (!std.fs.path.isAbsolute(path)) return error.ExpectedAbsolutePluginPath;
        var lib = try std.DynLib.open(path);
        errdefer lib.close();
        const open = lib.lookup(Open, "sdzig_gpu_open") orelse return error.InvalidGpuBackend;
        const close = lib.lookup(Close, "sdzig_gpu_close") orelse return error.InvalidGpuBackend;
        const convolve = lib.lookup(Convolve, "sdzig_gpu_conv") orelse return error.InvalidGpuBackend;
        const source = @embedFile("gpu/convolution.cl") ++ "\n" ++ @embedFile("gpu/attention.cl");
        return .{
            .lib = lib,
            .handle = open(source) orelse return error.GpuUnavailable,
            .close = close,
            .convolve = convolve,
            .attention = lib.lookup(Attention, "sdzig_gpu_attention"),
        };
    }

    pub fn deinit(self: *Backend) void {
        self.close(self.handle);
        self.lib.close();
    }
};

pub threadlocal var active: ?*Backend = null;

/// Dispatch token-major attention when a score row fits local memory.
pub fn tryAttention(queries: usize, keys: usize, heads: usize, width: usize, q: []const f32, k: []const f32, v: []const f32, out: []f32) !bool {
    const gpu = active orelse return false;
    const dispatch = gpu.attention orelse return false;
    if (keys == 0 or keys > 4096 or queries == 0 or width == 0) return false;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
    if (dispatch(gpu.handle, q.ptr, k.ptr, v.ptr, out.ptr, @intCast(queries), @intCast(keys), @intCast(heads), @intCast(width), scale) != 0) {
        gpu.failed = true;
        return error.GpuDispatchFailed;
    }
    gpu.dispatches += 1;
    return true;
}
