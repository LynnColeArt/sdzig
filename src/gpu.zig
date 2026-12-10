//! Optional Linux OpenCL backend. Each Context owns one command queue.
const std = @import("std");
const Open = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
const InitUnetNorm = *const fn (*anyopaque, [*:0]const u8) callconv(.c) void;
const Close = *const fn (*anyopaque) callconv(.c) void;
const Convolve = *const fn (*anyopaque, [*]const f32, [*]const f32, ?[*]const f32, [*]f32, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int) callconv(.c) c_int;

// The SD 1.5 CLIP encoder has width 768 and MLP width 3072. Fixed slice
// lengths keep the same weight layout usable by the host and the C plugin.
fn ClipAffine(comptime inputs: usize, comptime outputs: usize) type {
    return extern struct {
        weight: *const [inputs * outputs]f32,
        bias: *const [outputs]f32,

        pub fn init(weight: []const f32, bias: []const f32) !@This() {
            if (weight.len != inputs * outputs or bias.len != outputs) return error.InvalidClipWeights;
            return .{ .weight = weight[0 .. inputs * outputs], .bias = bias[0..outputs] };
        }
    };
}

pub const ClipLayerWeights = extern struct {
    ln1: ClipAffine(1, 768),
    q: ClipAffine(768, 768),
    k: ClipAffine(768, 768),
    v: ClipAffine(768, 768),
    proj: ClipAffine(768, 768),
    ln2: ClipAffine(1, 768),
    fc1: ClipAffine(768, 3072),
    fc2: ClipAffine(3072, 768),
};
const ClipEncode = *const fn (*anyopaque, [*]const f32, [*]f32, *const [12]ClipLayerWeights, [*]const f32, [*]const f32) callconv(.c) c_int;
const ClipProjection = *const fn (*anyopaque, [*]const f32, [*]const f32, [*]const f32, [*]f32, c_int, c_int, c_int) callconv(.c) c_int;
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
pub const PrefixWeights = extern struct {
    norm_w: [*]const f32,
    norm_b: [*]const f32,
    proj_w: [*]const f32,
    proj_b: [*]const f32,
    ln1_w: [*]const f32,
    ln1_b: [*]const f32,
    q: [*]const f32,
    k: [*]const f32,
    v: [*]const f32,
    out_w: [*]const f32,
    out_b: [*]const f32,
    ln2_w: [*]const f32,
    ln2_b: [*]const f32,
    cross_q: [*]const f32,
};
pub const BranchWeights = extern struct {
    cross_w: [*]const f32,
    cross_b: [*]const f32,
    ln3_w: [*]const f32,
    ln3_b: [*]const f32,
    ff: TransformerOutputWeights,
};
const PromptBranch = *const fn (*anyopaque, *anyopaque, *const anyopaque, u64, [*]const f32, [*]const f32, c_int, f32, *const BranchWeights, ?[*]f32, ?*?*anyopaque) callconv(.c) c_int;

pub const ResidentTransformer = struct {
    prepare: *const fn (*anyopaque, [*]const f32, c_int, c_int, c_int, c_int, [*]const f32, *const ResidualWeights, *const PrefixWeights, f32, *?*anyopaque) callconv(.c) c_int,
    branch: *const fn (*anyopaque, *anyopaque, [*]const f32, [*]const f32, c_int, f32, *const BranchWeights, [*]f32) callconv(.c) c_int,
    read: *const fn (*anyopaque, *anyopaque, [*]f32) callconv(.c) c_int,
    release: *const fn (*anyopaque) callconv(.c) void,

    fn load(lib: *std.DynLib) ?ResidentTransformer {
        return .{
            .prepare = lib.lookup(@FieldType(ResidentTransformer, "prepare"), "sdzig_gpu_transformer_prefix") orelse return null,
            .branch = lib.lookup(@FieldType(ResidentTransformer, "branch"), "sdzig_gpu_transformer_branch") orelse return null,
            .read = lib.lookup(@FieldType(ResidentTransformer, "read"), "sdzig_gpu_prefix_read") orelse return null,
            .release = lib.lookup(@FieldType(ResidentTransformer, "release"), "sdzig_gpu_prefix_release") orelse return null,
        };
    }
};
pub const SkipOps = struct {
    const Recycle = *const fn (*anyopaque, *anyopaque, usize) callconv(.c) void;
    conv: *const fn (*anyopaque, ?[*]const f32, ?*anyopaque, c_int, c_int, c_int, c_int, c_int, [*]const f32, [*]const f32, *?*anyopaque) callconv(.c) c_int,
    resnet: *const fn (*anyopaque, *anyopaque, ?[*]const f32, c_int, c_int, c_int, c_int, c_int, [*]const f32, *const ResidualWeights, ?*const PrefixWeights, f32, ?[*]f32, *?*anyopaque) callconv(.c) c_int,
    branch: *const fn (*anyopaque, *anyopaque, [*]const f32, [*]const f32, c_int, f32, *const BranchWeights, *?*anyopaque) callconv(.c) c_int,
    release: *const fn (*anyopaque) callconv(.c) void,
    // Takes ownership of a device activation and its exact f32 element count.
    recycle: ?Recycle = null,

    fn load(lib: *std.DynLib) ?SkipOps {
        return .{
            .conv = lib.lookup(@FieldType(SkipOps, "conv"), "sdzig_gpu_skip_conv") orelse return null,
            .resnet = lib.lookup(@FieldType(SkipOps, "resnet"), "sdzig_gpu_skip_resnet") orelse return null,
            .branch = lib.lookup(@FieldType(SkipOps, "branch"), "sdzig_gpu_skip_branch") orelse return null,
            .recycle = lib.lookup(Recycle, "sdzig_gpu_skip_recycle"),
            .release = lib.lookup(@FieldType(SkipOps, "release"), "sdzig_gpu_skip_release") orelse return null,
        };
    }
};
pub const TimeAffine = extern struct { weight: [*]const f32, bias: [*]const f32, channels: c_int };
pub const TimeBuffers = extern struct {
    // Keep intermediates alive until the queue has consumed all projections.
    embedding: [3]*anyopaque,
    blocks: [22]*anyopaque,
};
pub const TimeOps = struct {
    prepare: *const fn (*anyopaque, *const [320]f32, *const [24]TimeAffine, *TimeBuffers) callconv(.c) c_int,
    resnet: *const fn (*anyopaque, *anyopaque, ?[*]const f32, c_int, c_int, c_int, c_int, c_int, *anyopaque, *const ResidualWeights, ?*const PrefixWeights, f32, ?[*]f32, *?*anyopaque) callconv(.c) c_int,

    fn load(lib: *std.DynLib) ?TimeOps {
        return .{
            .prepare = lib.lookup(@FieldType(TimeOps, "prepare"), "sdzig_gpu_prepare_times") orelse return null,
            .resnet = lib.lookup(@FieldType(TimeOps, "resnet"), "sdzig_gpu_skip_resnet_device_time") orelse return null,
        };
    }
};
pub const UpOps = struct {
    const Resize = *const fn (*anyopaque, *anyopaque, c_int, c_int, c_int, c_int, c_int, [*]const f32, [*]const f32, *?*anyopaque) callconv(.c) c_int;
    const Concat = *const fn (*anyopaque, *anyopaque, *anyopaque, c_int, c_int, c_int, *?*anyopaque) callconv(.c) c_int;
    // concat returns owned storage. A borrowed concatenation expires at
    // the next concat_scratch, resize_scratch or resource recovery.
    concat: Concat,
    concat_scratch: ?Concat = null,
    resize: Resize,
    resize_scratch: ?Resize = null,
    finish: *const fn (*anyopaque, *anyopaque, c_int, c_int, c_int, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]f32) callconv(.c) c_int,

    fn load(lib: *std.DynLib) ?UpOps {
        return .{
            .concat = lib.lookup(@FieldType(UpOps, "concat"), "sdzig_gpu_up_concat") orelse return null,
            .concat_scratch = lib.lookup(Concat, "sdzig_gpu_up_concat_scratch"),
            .resize = lib.lookup(Resize, "sdzig_gpu_up_resize") orelse return null,
            .resize_scratch = lib.lookup(Resize, "sdzig_gpu_up_resize_scratch"),
            .finish = lib.lookup(@FieldType(UpOps, "finish"), "sdzig_gpu_up_finish") orelse return null,
        };
    }
};
pub const VaeMidWeights = extern struct {
    resnet: [2]ResidualWeights,
    norm_w: [*]const f32,
    norm_b: [*]const f32,
    qkv_w: [3][*]const f32,
    qkv_b: [3][*]const f32,
    out_w: [*]const f32,
    out_b: [*]const f32,
};
const VaeMid = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, f32, *const VaeMidWeights) callconv(.c) c_int;
pub const EncoderDownWeights = extern struct {
    input_w: [*]const f32,
    input_b: [*]const f32,
    blocks: [4][2]ResidualWeights,
    down_w: [3][*]const f32,
    down_b: [3][*]const f32,
};
const EncoderDown = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, *const EncoderDownWeights) callconv(.c) c_int;
pub const EncoderOutputWeights = extern struct {
    norm_w: [*]const f32,
    norm_b: [*]const f32,
    conv_w: [*]const f32,
    conv_b: [*]const f32,
    quant_w: [*]const f32,
    quant_b: [*]const f32,
};
const Encoder = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, f32, *const EncoderDownWeights, *const VaeMidWeights, *const EncoderOutputWeights) callconv(.c) c_int;
pub const DecoderUpWeights = extern struct {
    blocks: [4][3]DecoderResidual,
    up_w: [3][*]const f32,
    up_b: [3][*]const f32,
    norm_w: [*]const f32,
    norm_b: [*]const f32,
    rgb_w: [*]const f32,
    rgb_b: [*]const f32,
};
const DecoderUp = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, *const DecoderUpWeights) callconv(.c) c_int;
const DecoderLast = *const fn (*anyopaque, [*]const f32, [*]f32, c_int, c_int, *const [3]DecoderResidual) callconv(.c) c_int;

fn attentionTileSource(comptime name: []const u8, comptime width: usize, comptime rows_per_lane: usize) []const u8 {
    return std.fmt.comptimePrint("\n#define KERNEL_NAME {s}\n#define HEAD_WIDTH {d}\n#define ROWS {d}\n", .{ name, width, rows_per_lane }) ++
        @embedFile("gpu/attention_tile.cl") ++ "\n#undef KERNEL_NAME\n#undef HEAD_WIDTH\n#undef ROWS\n";
}

fn winogradSource(comptime side: usize, comptime input: usize, comptime output: usize, comptime prefix: []const u8) []const u8 {
    const transforms = @embedFile(std.fmt.comptimePrint("gpu/winograd{d}.cl", .{side}));
    const coordinates: usize = if (side == 64) 36 else 16;
    // Each shape has a 16x16 grid of output tiles. Filters, inputs and
    // products occupy consecutive regions of the same device buffer.
    return std.fmt.comptimePrint("\n#define W_IN {d}\n#define W_OUT {d}\n#define W_TILES 256\n#define W_FILTER_SIZE {d}\n#define W_TILE_SIZE {d}\n#define W_KERNEL(op) {s}_##op\n", .{
        input, output, coordinates * input * output, coordinates * input * 256, prefix,
    }) ++ transforms ++ "\n" ++ @embedFile("gpu/winograd_product.cl") ++
        "\n#undef W_IN\n#undef W_OUT\n#undef W_TILES\n#undef W_FILTER_SIZE\n#undef W_TILE_SIZE\n#undef W_KERNEL\n";
}

pub const Backend = struct {
    lib: std.DynLib,
    handle: *anyopaque,
    close: Close,
    convolve: Convolve,
    clip_encode: ?ClipEncode = null,
    clip_projection: ?ClipProjection = null,
    attention: ?Attention = null,
    self_attention: ?SelfAttention = null,
    feed_forward: ?FeedForward = null,
    transformer_output: ?TransformerOutput = null,
    decoder_last: ?DecoderLast = null,
    vae_mid: ?VaeMid = null,
    encoder: ?Encoder = null,
    encoder_down: ?EncoderDown = null,
    decoder_up: ?DecoderUp = null,
    up: ?UpOps = null,
    skips: ?SkipOps = null,
    time_ops: ?TimeOps = null,
    prompt_branch: ?PromptBranch = null,
    resident_transformer: ?ResidentTransformer = null,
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
        const source = comptime @embedFile("gpu/convolution.cl") ++ winogradSource(32, 640, 640, "conv32") ++
            winogradSource(64, 320, 320, "conv64") ++ winogradSource(64, 640, 320, "conv64_640_320") ++ "\n" ++ @embedFile("gpu/attention.cl") ++ "\n" ++ @embedFile("gpu/attention_product.cl") ++
            attentionTileSource("attention_tile40", 40, 4) ++ // Launch geometry used by older plugins.
            attentionTileSource("attention_32x32_d40", 40, 8) ++ attentionTileSource("attention_32x32_d80", 80, 8) ++
            @embedFile("gpu/attention_d40.cl") ++ "\n" ++ @embedFile("gpu/decoder.cl") ++ "\n" ++ @embedFile("gpu/geglu.cl") ++ "\n" ++ @embedFile("gpu/clip_projection.cl");
        const handle = open(source) orelse return error.GpuUnavailable;
        if (lib.lookup(InitUnetNorm, "sdzig_gpu_init_unet_norm")) |init_norm|
            init_norm(handle, @embedFile("gpu/unet_norm.cl") ++ "\n" ++ @embedFile("gpu/clip_encoder.cl") ++ "\n" ++ @embedFile("gpu/time_projection.cl"));
        return .{
            .lib = lib,
            .handle = handle,
            .close = close,
            .convolve = convolve,
            .clip_encode = lib.lookup(ClipEncode, "sdzig_gpu_clip_encode"),
            .clip_projection = lib.lookup(ClipProjection, "sdzig_gpu_clip_projection"),
            .self_attention = lib.lookup(SelfAttention, "sdzig_gpu_self_attention"),
            .feed_forward = lib.lookup(FeedForward, "sdzig_gpu_feed_forward"),
            .transformer_output = lib.lookup(TransformerOutput, "sdzig_gpu_transformer_output"),
            .up = UpOps.load(&lib),
            .skips = SkipOps.load(&lib),
            .time_ops = TimeOps.load(&lib),
            .prompt_branch = lib.lookup(PromptBranch, "sdzig_gpu_prompt_branch"),
            .resident_transformer = ResidentTransformer.load(&lib),
            .unet_residual = lib.lookup(UnetResidual, "sdzig_gpu_unet_residual"),
            .vae_mid = lib.lookup(VaeMid, "sdzig_gpu_vae_mid"),
            .encoder = lib.lookup(Encoder, "sdzig_gpu_encoder"),
            .encoder_down = lib.lookup(EncoderDown, "sdzig_gpu_encoder_down"),
            .decoder_up = lib.lookup(DecoderUp, "sdzig_gpu_decoder_up"),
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
