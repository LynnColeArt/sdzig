//! RGB SD 1.5 ControlNet conditioning encoder and residual projections.
const std = @import("std");
const conv = @import("conv.zig");
const math = @import("math.zig");
const WeightSet = @import("weights.zig").WeightSet;
const Scratch = @import("scratch.zig").Scratch;

pub fn open(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, base: *const WeightSet) !WeightSet {
    var tmp = Scratch.init(allocator);
    defer tmp.deinit();
    const a = tmp.allocator();
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1024 * 1024));
    const Config = struct {
        _class_name: []const u8,
        controlnet_conditioning_channel_order: []const u8 = "rgb",
        cross_attention_dim: usize,
        attention_head_dim: usize,
        layers_per_block: usize,
        transformer_layers_per_block: usize = 1,
        conditioning_channels: usize = 3,
        block_out_channels: [4]usize,
        conditioning_embedding_out_channels: [4]usize = .{ 16, 32, 96, 256 },
        down_block_types: [4][]const u8,
        mid_block_type: []const u8 = "UNetMidBlock2DCrossAttn",
        mid_block_scale_factor: f32 = 1,
        norm_eps: f32 = 1e-5,
        encoder_hid_dim_type: ?[]const u8 = null,
        num_class_embeds: ?usize = null,
        in_channels: usize,
        global_pool_conditions: bool = false,
        use_linear_projection: bool = false,
        flip_sin_to_cos: bool = true,
        freq_shift: usize = 0,
        only_cross_attention: bool = false,
        downsample_padding: usize = 1,
        norm_num_groups: usize = 32,
        class_embed_type: ?[]const u8 = null,
        addition_embed_type: ?[]const u8 = null,
        act_fn: []const u8 = "silu",
        resnet_time_scale_shift: []const u8 = "default",
    };
    const cfg = (try std.json.parseFromSlice(Config, a, bytes, .{ .ignore_unknown_fields = true })).value;
    for (cfg.down_block_types, [_][]const u8{ "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D" }) |actual, expected| {
        if (!std.mem.eql(u8, actual, expected)) return error.UnsupportedControlNet;
    }
    if (!std.mem.eql(usize, &cfg.block_out_channels, &.{ 320, 640, 1280, 1280 }) or
        !std.mem.eql(usize, &cfg.conditioning_embedding_out_channels, &.{ 16, 32, 96, 256 }) or
        cfg.transformer_layers_per_block != 1 or cfg.conditioning_channels != 3 or
        cfg.mid_block_scale_factor != 1 or cfg.norm_eps != 1e-5 or cfg.encoder_hid_dim_type != null or cfg.num_class_embeds != null or
        !std.mem.eql(u8, cfg.mid_block_type, "UNetMidBlock2DCrossAttn")) return error.UnsupportedControlNet;
    if (!std.mem.eql(u8, cfg._class_name, "ControlNetModel") or !std.mem.eql(u8, cfg.controlnet_conditioning_channel_order, "rgb") or
        cfg.cross_attention_dim != 768 or cfg.attention_head_dim != 8 or cfg.layers_per_block != 2 or cfg.in_channels != 4 or
        cfg.global_pool_conditions or cfg.use_linear_projection or !cfg.flip_sin_to_cos or cfg.freq_shift != 0 or cfg.only_cross_attention or
        cfg.downsample_padding != 1 or cfg.norm_num_groups != 32 or cfg.class_embed_type != null or cfg.addition_embed_type != null or
        !std.mem.eql(u8, cfg.act_fn, "silu") or !std.mem.eql(u8, cfg.resnet_time_scale_shift, "default")) return error.UnsupportedControlNet;
    const full = try std.fs.path.join(a, &.{ dir, "diffusion_pytorch_model.safetensors" });
    var ws = WeightSet.loadFile(allocator, io, full) catch |err| switch (err) {
        error.FileNotFound => try WeightSet.loadFile(allocator, io, try std.fs.path.join(a, &.{ dir, "diffusion_pytorch_model.fp16.safetensors" })),
        else => return err,
    };
    errdefer ws.deinit();
    const control = &ws.readers.items[0];
    for (base.readers.items) |reader| {
        var tensors = reader.tensors.valueIterator();
        while (tensors.next()) |tensor| {
            const shared = for ([_][]const u8{ "conv_in.", "time_embedding.", "down_blocks.", "mid_block." }) |prefix| {
                if (std.mem.startsWith(u8, tensor.name, prefix)) break true;
            } else false;
            if (shared) {
                const other = control.get(tensor.name) orelse return error.MissingControlNetTensor;
                if (!std.mem.eql(u64, tensor.shape, other.shape)) return error.InvalidControlNetShape;
            }
        }
    }
    return ws;
}

const Layer = struct {
    weights: []const f32,
    bias: []const f32,
    params: conv.ConvParams,

    fn load(ws: *WeightSet, prefix: []const u8, in_c: usize, out_c: usize, k: usize, stride: usize) !Layer {
        var buf: [160]u8 = undefined;
        const w = try readTensor(ws, try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}), &.{ out_c, in_c, k, k });
        const b = try readTensor(ws, try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}), &.{out_c});
        return .{ .weights = w, .bias = b, .params = .{ .in_c = in_c, .out_c = out_c, .k = k, .stride = stride, .padding = k / 2 } };
    }

    fn readTensor(ws: *WeightSet, name: []const u8, shape: []const u64) ![]const f32 {
        const meta = ws.readers.items[0].get(name) orelse return error.MissingControlNetTensor;
        if (!std.mem.eql(u64, meta.shape, shape)) return error.InvalidControlNetShape;
        return ws.get(name);
    }

    fn run(self: Layer, alloc: std.mem.Allocator, input: []const f32, h: usize, w: usize) ![]f32 {
        const out = try alloc.alloc(f32, self.params.out_c * conv.outSize(h, self.params) * conv.outSize(w, self.params));
        conv.conv2d(self.params, input, h, w, self.weights, self.bias, out);
        return out;
    }
};

pub const Heads = struct {
    embed: [8]Layer,
    down: [12]Layer,
    mid: Layer,

    pub fn load(ws: *WeightSet) !Heads {
        var result: Heads = undefined;
        const channels = [_]usize{ 3, 16, 16, 32, 32, 96, 96, 256, 320 };
        var buf: [120]u8 = undefined;
        for (&result.embed, 0..) |*layer, i| {
            const name = switch (i) {
                0 => "controlnet_cond_embedding.conv_in",
                7 => "controlnet_cond_embedding.conv_out",
                else => try std.fmt.bufPrint(&buf, "controlnet_cond_embedding.blocks.{d}", .{i - 1}),
            };
            layer.* = try Layer.load(ws, name, channels[i], channels[i + 1], 3, if (i == 2 or i == 4 or i == 6) 2 else 1);
        }
        const skips = [_]usize{ 320, 320, 320, 320, 640, 640, 640, 1280, 1280, 1280, 1280, 1280 };
        for (&result.down, skips, 0..) |*layer, c, i| {
            const name = try std.fmt.bufPrint(&buf, "controlnet_down_blocks.{d}", .{i});
            layer.* = try Layer.load(ws, name, c, c, 1, 1);
        }
        result.mid = try Layer.load(ws, "controlnet_mid_block", 1280, 1280, 1, 1);
        return result;
    }

    pub fn encode(self: *const Heads, alloc: std.mem.Allocator, rgb: []const u8, height: usize, width: usize) ![]f32 {
        var tmp = Scratch.init(alloc);
        defer tmp.deinit();
        var x = try tmp.allocator().alloc(f32, rgb.len);
        for (0..height * width) |p| for (0..3) |c| {
            x[c * height * width + p] = @as(f32, @floatFromInt(rgb[p * 3 + c])) / 255;
        };
        var h = height;
        var w = width;
        for (self.embed, 0..) |layer, i| {
            if (i == self.embed.len - 1) return layer.run(alloc, x, h, w);
            x = try layer.run(tmp.allocator(), x, h, w);
            for (x) |*v| v.* = math.silu(v.*);
            h = conv.outSize(h, layer.params);
            w = conv.outSize(w, layer.params);
        }
        unreachable;
    }

    pub fn project(self: *const Heads, alloc: std.mem.Allocator, skips: [12][]const f32, mid: []const f32, scale: f32) !Residuals {
        var result: Residuals = undefined;
        for (self.down, skips, &result.down) |layer, x, *res| res.* = try projectOne(layer, alloc, x, scale);
        result.mid = try projectOne(self.mid, alloc, mid, scale);
        return result;
    }

    fn projectOne(layer: Layer, alloc: std.mem.Allocator, input: []const f32, scale: f32) ![]f32 {
        const out = try layer.run(alloc, input, 1, input.len / layer.params.in_c);
        for (out) |*v| v.* *= scale;
        return out;
    }
};

pub const Residuals = struct { down: [12][]f32, mid: []f32 };
