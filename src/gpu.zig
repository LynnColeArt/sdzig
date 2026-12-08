//! Optional Linux OpenCL backend. Each Context owns one command queue.
const std = @import("std");
const Open = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
const InitUnetNorm = *const fn (*anyopaque, [*:0]const u8) callconv(.c) void;
const Close = *const fn (*anyopaque) callconv(.c) void;
const Convolve = *const fn (*anyopaque, [*]const f32, [*]const f32, ?[*]const f32, [*]f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int) callconv(.c) c_int;

const Attention = *const fn (*anyopaque, [*]const f32, [*]const f32, [*]const f32, [*]f32, c_int, c_int, c_int, c_int, f32) callconv(.c) c_int;

pub const ResidualWeights = extern struct {
    norm1_w: [*]const f32,
    norm1_b: [*]const f32,
    conv1_w: [*]const f32,
    conv1_b: [*]const f32,
    norm2_w: [*]const f32,
    norm2_b: [*]const f32,
    conv2_w: [*]const f32,
    conv2_b: [*]const f32,
    shortcut_w: ?[*]const f32,
    shortcut_b: ?[*]const f32,
};
pub const DecoderResidual = ResidualWeights;
const UnetResidual = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, c_int, c_int, [*]const f32, *const ResidualWeights) callconv(.c) c_int;
const SelfAttention = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, c_int, f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32) callconv(.c) c_int;
const FeedForward = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, [*]const f32, [*]const f32, [*]const f32, [*]const f32) callconv(.c) c_int;
pub const TransformerOutputWeights = extern struct {
    gate_w: [*]const f32,
    gate_b: [*]const f32,
    ff_out_w: [*]const f32,
    ff_out_b: [*]const f32,
    proj_out_w: [*]const f32,
    proj_out_b: [*]const f32,
};
const TransformerOutput = *const fn (*anyopaque, [*]const f32, [*]const f32, [*]const f32, [*]f32, c_int, c_int, *const TransformerOutputWeights) callconv(.c) c_int;
const DecoderLast = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, *const [3]DecoderResidual) callconv(.c) c_int;

pub const Backend = struct {
    lib: std.DynLib,
    handle: *anyopaque,
    close: Close,
    convolve: Convolve,
    attention: ?Attention = null,
    self_attention: ?SelfAttention = null,
    feed_forward: ?FeedForward = null,
    transformer_output: ?TransformerOutput = null,
    decoder_last: ?DecoderLast = null,
    unet_residual: ?UnetResidual = null,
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
        const source = @embedFile("gpu/convolution.cl") ++ "\n" ++ @embedFile("gpu/attention.cl") ++ "\n" ++ @embedFile("gpu/decoder.cl") ++ "\n" ++ @embedFile("gpu/geglu.cl");
        const handle = open(source) orelse return error.GpuUnavailable;
        if (lib.lookup(InitUnetNorm, "sdzig_gpu_init_unet_norm")) |init_norm|
            init_norm(handle, @embedFile("gpu/unet_norm.cl"));
        return .{
            .lib = lib,
            .handle = handle,
            .close = close,
            .convolve = convolve,
            .self_attention = lib.lookup(SelfAttention, "sdzig_gpu_self_attention"),
            .feed_forward = lib.lookup(FeedForward, "sdzig_gpu_feed_forward"),
            .transformer_output = lib.lookup(TransformerOutput, "sdzig_gpu_transformer_output"),
            .unet_residual = lib.lookup(UnetResidual, "sdzig_gpu_unet_residual"),
            .decoder_last = lib.lookup(DecoderLast, "sdzig_gpu_decoder_last"),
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
