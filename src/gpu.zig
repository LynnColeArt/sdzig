//! Optional Linux OpenCL backend. Each Context owns one command queue.
const std = @import("std");
const Open = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
const Close = *const fn (*anyopaque) callconv(.c) void;
const Convolve = *const fn (*anyopaque, [*]const f32, [*]const f32, ?[*]const f32, [*]f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int) callconv(.c) c_int;

pub const Backend = struct {
    lib: std.DynLib,
    handle: *anyopaque,
    close: Close,
    convolve: Convolve,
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
        return .{ .lib = lib, .handle = open(@embedFile("gpu/convolution.cl")) orelse return error.GpuUnavailable, .close = close, .convolve = convolve };
    }

    pub fn deinit(self: *Backend) void {
        self.close(self.handle);
        self.lib.close();
    }
};

pub threadlocal var active: ?*Backend = null;
