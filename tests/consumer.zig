//! Opt-in native consumer check using the actual model and public API.
const std = @import("std");
const sd = @import("sd");

// Check the tiled kernel's interior, zero-padded border, and OIHW reduction
// order. The second width exercises the generic path with the same weights.
fn checkGpuConvolution(ctx: *sd.Context) !void {
    const gpu = ctx.gpu orelse return;
    const in_c = 36;
    const out_c = 32;
    const h = 16;
    var input: [in_c * h * 24]f32 = undefined;
    var weights: [out_c * in_c * 9]f32 = undefined;
    var bias: [out_c]f32 = undefined;
    var output: [out_c * h * 24]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(4070);
    for ([_][]f32{ &input, &weights, &bias }) |data|
        for (data) |*v| {
            v.* = rng.random().float(f32) - 0.5;
        };

    for ([_]usize{ 24, 23 }) |w| {
        const rc = gpu.convolve(gpu.handle, &input, &weights, &bias, &output, h, @intCast(w), in_c, out_c, 3, 1, 1, 0);
        try std.testing.expectEqual(@as(c_int, 0), rc);
        for (0..out_c) |oc| {
            for (0..h) |y| {
                for (0..w) |x| {
                    var expected: f32 = 0;
                    for (0..in_c) |ic| {
                        for (0..3) |ky| {
                            if (y + ky == 0 or y + ky > h) continue;
                            for (0..3) |kx| {
                                if (x + kx == 0 or x + kx > w) continue;
                                const pixel = input[(ic * h + (y + ky - 1)) * w + (x + kx - 1)];
                                const weight = weights[((oc * in_c + ic) * 3 + ky) * 3 + kx];
                                expected = @mulAdd(f32, weight, pixel, expected);
                            }
                        }
                    }
                    try std.testing.expectEqual(expected + bias[oc], output[(oc * h + y) * w + x]);
                }
            }
        }
    }
}

// Sparse integer taps make each output and padded border exactly checkable,
// including Winograd input/filter transforms and all split-reduction groups.
fn checkGpuUNetConvolutions(ctx: *sd.Context) !void {
    const gpu = ctx.gpu orelse return;
    const alloc = ctx.allocator;
    var bias: [1280]f32 = undefined;
    for (&bias, 0..) |*v, oc| v.* = @floatFromInt(oc % 13);
    const shapes = [_][3]usize{
        .{ 8, 1280, 1280 },  .{ 16, 1280, 1280 }, .{ 8, 2560, 1280 },
        .{ 16, 2560, 1280 }, .{ 32, 640, 640 },   .{ 64, 320, 320 },
        .{ 64, 640, 320 },
    };
    for (shapes) |shape| {
        const side, const in_c, const out_c = shape;
        const pixels = side * side;
        const out = try alloc.alloc(f32, out_c * pixels);
        defer alloc.free(out);
        const input = try alloc.alloc(f32, in_c * pixels);
        defer alloc.free(input);
        const weights = try alloc.alloc(f32, out_c * in_c * 9);
        defer alloc.free(weights);
        for (input, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 37)) - 18);
        @memset(weights, 0);
        // Two F(4) filter axes divide by three. A tap divisible by nine
        // keeps every transformed coefficient exactly representable.
        const tap: f32 = if (side == 64) 9 else 1;
        const chunk = in_c / 32;
        for (0..out_c) |oc| {
            for (0..32) |split| {
                const ic = split * chunk + oc % chunk;
                weights[(oc * in_c + ic) * 9 + oc % 9] = tap;
            }
        }
        const rc = gpu.convolve(gpu.handle, input.ptr, weights.ptr, &bias, out.ptr, @intCast(side), @intCast(side), @intCast(in_c), @intCast(out_c), 3, 1, 1, 0);
        try std.testing.expectEqual(@as(c_int, 0), rc);
        for (0..out_c) |oc| {
            for (0..pixels) |pixel| {
                const y = pixel / side + (oc % 9) / 3;
                const x = pixel % side + oc % 3;
                var expected = bias[oc];
                if (y > 0 and y <= side and x > 0 and x <= side) {
                    for (0..32) |split| expected += tap * input[(split * chunk + oc % chunk) * pixels + (y - 1) * side + x - 1];
                }
                try std.testing.expectEqual(expected, out[oc * pixels + pixel]);
            }
        }
    }
}

// Identity convolutions expose both GroupNorm/SiLU stages of a residual block.
fn checkGpuResidualNorm(ctx: *sd.Context) !void {
    const gpu = ctx.gpu orelse return;
    const residual = gpu.unet_residual orelse return;
    const channels = 64;
    const pixels = 16 * 32;
    var input: [channels * pixels]f32 = undefined;
    var actual: [channels * pixels]f32 = undefined;
    var identity = [_]f32{0} ** (channels * channels * 9);
    const zeros = [_]f32{0} ** channels;
    var scale: [channels]f32 = undefined;
    var shift: [channels]f32 = undefined;
    for (0..channels) |c| {
        identity[(c * channels + c) * 9 + 4] = 1;
        scale[c] = 0.5 + @as(f32, @floatFromInt(c % 5)) / 8;
        shift[c] = @as(f32, @floatFromInt(c % 7)) / 16;
        for (0..pixels) |pixel| {
            // Include a constant group and variations around a nonzero mean.
            const noise: f32 = if (c < 2) 0 else @as(f32, @floatFromInt((13 * pixel + c) % 17)) / 64;
            input[c * pixels + pixel] = @as(f32, @floatFromInt(c / 2)) + noise;
        }
    }
    const rc = residual(gpu.handle, &input, &actual, 16, 32, channels, channels, &zeros, &.{
        .norm1_w = &scale,
        .norm1_b = &shift,
        .conv1_w = &identity,
        .conv1_b = &zeros,
        .norm2_w = &scale,
        .norm2_b = &shift,
        .conv2_w = &identity,
        .conv2_b = &zeros,
        .shortcut_w = null,
        .shortcut_b = null,
    });
    try std.testing.expectEqual(@as(c_int, 0), rc);
    var expected = input;
    for (0..2) |_| {
        sd.math.groupNormInPlace(&expected, 32, channels / 32, 1e-6, &scale, &shift);
        for (&expected) |*v| v.* = sd.math.silu(v.*);
    }
    for (actual, expected, input) |got, normalized, skip|
        try std.testing.expectApproxEqAbs(normalized + skip, got, 2e-4);
}

// Compare all 77 rows, including the partial final token tile. Use two
// different prompts so the test exercises fresh activations on cached weights.
fn checkClipEmbeddings(ctx: *sd.Context) !void {
    const gpu = &ctx.gpu.?;
    const dispatch = gpu.clip_projection orelse return;
    defer gpu.clip_projection = dispatch;
    const encode = gpu.clip_encode;
    defer gpu.clip_encode = encode;
    for ([_][]const u8{ "a red biplane", "a lighthouse in fog" }) |prompt| {
        var scratch = sd.unet.Scratch.init(ctx.allocator);
        defer scratch.deinit();
        gpu.clip_encode = null;
        gpu.clip_projection = null;
        const host = try ctx.embedPrompt(&scratch, prompt);
        gpu.clip_projection = dispatch;
        const device = try ctx.embedPrompt(&scratch, prompt);
        try std.testing.expectEqualSlices(f32, host, device);
        if (encode != null) {
            gpu.clip_encode = encode;
            const resident = try ctx.embedPrompt(&scratch, prompt);
            try std.testing.expectEqualSlices(f32, host, resident);
        }
    }
}

fn checkGpuProjection(ctx: *sd.Context) !void {
    const gpu = ctx.gpu orelse return;
    const depth = 96;
    const channels = 64;
    var input: [257 * depth]f32 = undefined;
    var weights: [channels * depth]f32 = undefined;
    var bias: [channels]f32 = undefined;
    var output: [257 * channels]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(1280);
    for ([_][]f32{ &input, &weights, &bias }) |data|
        for (data) |*v| {
            v.* = rng.random().float(f32) - 0.5;
        };

    // Cover wide tiles, smaller tiles and the partial-tile fallback in both input layouts.
    for ([_]usize{ 64, 256, 257 }) |tokens| {
        for ([_]bool{ true, false }) |use_bias| {
            for ([_]bool{ true, false }) |row_major| {
                const rc = gpu.convolve(gpu.handle, &input, &weights, if (use_bias) &bias else null, &output, 1, @intCast(tokens), depth, channels, 1, 1, 0, @intFromBool(row_major));
                try std.testing.expectEqual(@as(c_int, 0), rc);
                for (0..tokens) |t| {
                    for (0..channels) |c| {
                        var sum: f32 = 0;
                        for (0..depth) |k| {
                            const i = if (row_major) t * depth + k else k * tokens + t;
                            sum = @mulAdd(f32, weights[c * depth + k], input[i], sum);
                        }
                        const i = if (row_major) t * channels + c else c * tokens + t;
                        try std.testing.expectEqual(sum + (if (use_bias) bias[c] else 0), output[i]);
                    }
                }
            }
        }
    }
}

// Check both the cross-attention tail and the tiled self-attention path
// against the single-head CPU implementation.
fn checkGpuAttention(ctx: *sd.Context, comptime queries: usize, comptime keys: usize, comptime width: usize) !void {
    const gpu = ctx.gpu orelse return;
    const dispatch = gpu.attention orelse return;
    const heads = 2;
    const allocator = std.heap.page_allocator;
    const q = try allocator.alloc([heads][width]f32, queries);
    defer allocator.free(q);
    const k = try allocator.alloc([heads][width]f32, keys);
    defer allocator.free(k);
    const v = try allocator.alloc([heads][width]f32, keys);
    defer allocator.free(v);
    const out = try allocator.alloc([heads][width]f32, queries);
    defer allocator.free(out);
    var prng = std.Random.DefaultPrng.init(42);
    for ([_][]f32{ @ptrCast(q), @ptrCast(k), @ptrCast(v) }) |field| {
        for (field) |*x| x.* = 2 * prng.random().float(f32) - 1;
    }
    if (queries == keys) {
        // Make the maximum rise across tiles in one head and fall in the other.
        // The largest unshifted logits exceed the FP32 exp range.
        // Use one nonzero query feature for these two rows so the check
        // isolates softmax rescaling from CPU/GPU dot-product rounding.
        for ([_]usize{ 0, queries - 1 }) |i| {
            for (&q[i]) |*head| @memset(head, 0);
            q[i][0][0] = 64;
            q[i][1][0] = -64;
        }
        for (k, 0..) |*row, i| {
            const last_tile = (keys - 1) / 32;
            const trend = @as(f32, @floatFromInt(i / 32)) * (28.0 / @as(f32, last_tile)) - 14;
            for (row) |*head| head[0] = trend;
        }
    }
    const rc = dispatch(gpu.handle, @ptrCast(q.ptr), @ptrCast(k.ptr), @ptrCast(v.ptr), @ptrCast(out.ptr), queries, keys, heads, width, 1 / @sqrt(@as(f32, width)));
    try std.testing.expectEqual(@as(c_int, 0), rc);
    // Full-resolution VAE keys and values exceed the stack budget.
    const kh = try allocator.alloc(f32, keys * width);
    defer allocator.free(kh);
    const vh = try allocator.alloc(f32, keys * width);
    defer allocator.free(vh);
    for (0..heads) |head| {
        var expected: [width]f32 = undefined;
        var scores: [keys]f32 = undefined;
        for (k, v, 0..) |kr, vr, i| {
            @memcpy(kh[i * width ..][0..width], &kr[head]);
            @memcpy(vh[i * width ..][0..width], &vr[head]);
        }
        // With two heads the VAE score workspace holds 512 queries.
        const sample_rows = if (queries == 4096 and width == 512)
            [_]usize{ 0, 31, 32, 511, 512, 1023, 1024, queries - 1 }
        else if (queries < 65)
            [_]usize{ 0, 1, queries - 1 }
        else
            [_]usize{ 0, 15, 16, 31, 32, 63, 64, queries - 1 };
        for (sample_rows) |i| {
            sd.attention.attention(1, keys, width, &q[i][head], kh, vh, &expected, &scores);
            for (out[i][head], expected) |actual, ref| {
                try std.testing.expectApproxEqAbs(ref, actual, 1e-5);
            }
        }
    }
}

fn checkGpuFeedForward(ctx: *sd.Context, comptime tokens: usize, comptime dim: usize) !void {
    const gpu = ctx.gpu orelse return;
    const dispatch = gpu.feed_forward orelse return;
    const inner = 4 * dim;
    var input: [tokens * dim]f32 = undefined;
    var w1: [2 * inner * dim]f32 = undefined;
    var b1: [2 * inner]f32 = undefined;
    var w2: [dim * inner]f32 = undefined;
    var b2: [dim]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(101);
    for ([_][]f32{ &input, &w1, &b1, &w2, &b2 }) |field|
        for (field) |*x| {
            x.* = rng.random().float(f32) - 0.5;
        };
    var actual: [tokens * dim]f32 = undefined;
    const rc = dispatch(gpu.handle, &input, &actual, tokens, dim, &w1, &b1, &w2, &b2);
    try std.testing.expectEqual(@as(c_int, 0), rc);
    for (0..tokens) |t| {
        var proj: [2 * inner]f32 = undefined;
        for (&proj, 0..) |*v, j| {
            var sum: f32 = 0;
            for (0..dim) |k| sum = @mulAdd(f32, input[t * dim + k], w1[j * dim + k], sum);
            v.* = sum + b1[j];
        }
        for (0..dim) |o| {
            var sum: f32 = 0;
            for (0..inner) |k| sum = @mulAdd(f32, proj[k] * sd.math.geluExact(proj[inner + k]), w2[o * inner + k], sum);
            try std.testing.expectApproxEqAbs(sum + b2[o], actual[t * dim + o], 2e-6);
        }
    }
}

// Check that sharing across guidance branches preserves both predictions.
fn checkGuidedPair(ctx: *sd.Context) !void {
    const allocator = ctx.allocator;
    var embeddings = sd.unet.Scratch.init(allocator);
    defer embeddings.deinit();
    const positive = try ctx.embedPrompt(&embeddings, "a red car");
    const negative = try ctx.embedPrompt(&embeddings, "cloudy");
    var noise: [4 * 5 * 7]f32 = undefined;
    for (&noise, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)));
    var pair: [2][noise.len]f32 = undefined;
    const weights = ctx.cached_unet_weights.?;
    var input = sd.unet.UnetInput{
        .latent = &noise,
        .timestep = 501,
        .shape = .{ .h = 5, .w = 7 },
        .text_emb = positive,
        .text_seq = 77,
    };
    try sd.unet.forwardGuided(allocator, weights, ctx.weight_arena.allocator(), input, negative, &pair[0], &pair[1]);
    for ([_][]const f32{ positive, negative }, &pair) |text, *actual| {
        input.text_emb = text;
        var branch = sd.unet.Scratch.init(allocator);
        defer branch.deinit();
        var expected: [noise.len]f32 = undefined;
        try sd.unet.forward(&branch, weights, ctx.weight_arena.allocator(), input, &expected);
        try std.testing.expectEqualSlices(f32, &expected, actual);
    }
}

const Progress = struct {
    calls: usize = 0,
    cancel: bool = false,
    valid: bool = true,

    fn update(step: usize, total: usize, opaque_data: ?*anyopaque) callconv(.c) bool {
        const self: *Progress = @ptrCast(@alignCast(opaque_data.?));
        self.valid = self.valid and self.calls == step and total == 2;
        self.calls += 1;
        return !self.cancel;
    }
};

fn checkImageGeneration(ctx: *sd.Context) !void {
    const alloc = ctx.allocator;
    const source = try alloc.alloc(u8, 72 * 88 * 3);
    defer alloc.free(source);
    for (source, 0..) |*v, i| v.* = @truncate(i);
    var progress = Progress{};
    var opts = sd.Img2ImgOptions{
        .generation = .{ .width = 72, .height = 88, .steps = 4, .progress_callback = Progress.update, .progress_user_data = &progress },
        .strength = 0.1,
    };
    const copy = try ctx.img2img("glass", source, opts);
    defer alloc.free(copy);
    try std.testing.expectEqualSlices(u8, source, copy);
    try std.testing.expect(source.ptr != copy.ptr);
    try std.testing.expectEqual(0, progress.calls);
    try std.testing.expectError(error.InvalidImageLength, ctx.img2img("glass", source[1..], opts));
    opts.strength = 0.5;
    progress.cancel = true;
    try std.testing.expectError(error.Cancelled, ctx.img2img("glass", source, opts));
    try std.testing.expect(progress.valid and progress.calls == 1);
    progress = .{};
    const edited = try ctx.img2img("glass", source, opts);
    defer alloc.free(edited);
    try std.testing.expect(progress.valid and progress.calls == 2);
    try std.testing.expect(!std.mem.eql(u8, source, edited));
    const mask = try alloc.alloc(u8, 72 * 88);
    defer alloc.free(mask);
    @memset(mask, 0);
    opts.generation.progress_callback = null;
    const unchanged = try ctx.inpaint("glass", source, mask, opts);
    defer alloc.free(unchanged);
    try std.testing.expectEqualSlices(u8, source, unchanged);
    @memset(mask, 255);
    const all = try ctx.inpaint("glass", source, mask, opts);
    defer alloc.free(all);
    try std.testing.expectEqualSlices(u8, edited, all);
    @memset(mask[0..317], 0);
    const partial = try ctx.inpaint("glass", source, mask, opts);
    defer alloc.free(partial);
    try std.testing.expectEqualSlices(u8, source[0 .. 317 * 3], partial[0 .. 317 * 3]);
    try std.testing.expect(!std.mem.eql(u8, source[317 * 3 ..], partial[317 * 3 ..]));
    if (ctx.gpu) |*backend| if (backend.encoder) |dispatch| {
        backend.encoder = null;
        defer backend.encoder = dispatch;
        const staged = try ctx.inpaint("glass", source, mask, opts);
        defer alloc.free(staged);
        try std.testing.expectEqualSlices(u8, staged, partial);
    };
    if (ctx.gpu) |*backend| if (backend.vae_mid) |dispatch| {
        backend.vae_mid = null;
        defer backend.vae_mid = dispatch;
        const previous = try ctx.inpaint("glass", source, mask, opts);
        defer alloc.free(previous);
        try std.testing.expectEqualSlices(u8, previous, partial);
    };
    if (ctx.gpu) |*backend| if (backend.encoder_down) |dispatch| {
        backend.encoder_down = null;
        defer backend.encoder_down = dispatch;
        const previous = try ctx.inpaint("glass", source, mask, opts);
        defer alloc.free(previous);
        for (partial, previous) |a, b| try std.testing.expect(@abs(@as(i16, a) - b) <= 1);
    };
    opts.strength = 0;
    const larger = try ctx.upscale("glass", .{ .width = 36, .height = 44, .pixels = source[0 .. 36 * 44 * 3] }, opts);
    defer alloc.free(larger);
    try std.testing.expectEqual(source.len, larger.len);
}

fn checkControlNet(ctx: *sd.Context, model_dir: []const u8) !void {
    const opts = sd.Text2ImgOptions{ .width = 72, .height = 88, .steps = 2 };
    const hint = try ctx.allocator.alloc(u8, opts.width * opts.height * 3);
    defer ctx.allocator.free(hint);
    @memset(hint, 0);
    try std.testing.expectError(error.ControlNetRequired, ctx.control2img("glass", hint, 1, opts));
    try std.testing.expectError(error.InvalidImageLength, ctx.control2img("glass", hint[1..], 0, opts));
    try std.testing.expectError(error.InvalidControlScale, ctx.control2img("glass", hint, std.math.nan(f32), opts));
    try ctx.loadControlNet(model_dir);
    const first = try ctx.control2img("glass", hint, 0.75, opts);
    defer ctx.allocator.free(first);
    @memset(hint, 255);
    const second = try ctx.control2img("glass", hint, 0.75, opts);
    defer ctx.allocator.free(second);
    try std.testing.expect(!std.mem.eql(u8, first, second));
    @memset(hint, 0);
    const repeat = try ctx.control2img("glass", hint, 0.75, opts);
    defer ctx.allocator.free(repeat);
    try std.testing.expectEqualSlices(u8, first, repeat);
}

pub fn main(init: std.process.Init.Minimal) !void {
    const args = init.args.vector;
    if (args.len < 3 or args.len > 5) return error.ExpectedWeightsTokenizerAndOptionalGpuPluginAndControlNet;
    var counts = std.testing.FailingAllocator.init(std.heap.page_allocator, .{});
    const allocator = counts.allocator();
    var threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
    defer threaded.deinit();
    {
        var ctx = try sd.Context.init(allocator, threaded.io(), std.mem.span(args[1]), std.mem.span(args[2]));
        defer ctx.deinit();
        if (args.len >= 4 and !std.mem.eql(u8, std.mem.span(args[3]), "-")) {
            try ctx.enableGpu(std.mem.span(args[3]));
            try checkGpuConvolution(&ctx);
            try checkGpuProjection(&ctx);
            try checkClipEmbeddings(&ctx);
            try checkGpuAttention(&ctx, 3, 77, 40);
            try checkGpuAttention(&ctx, 4096, 77, 40);
            try checkGpuAttention(&ctx, 1024, 77, 80);
            try checkGpuAttention(&ctx, 256, 77, 160);
            try checkGpuAttention(&ctx, 256, 256, 160);
            try checkGpuAttention(&ctx, 4096, 4096, 512);
            try checkGpuAttention(&ctx, 1024, 1024, 80);
            try checkGpuAttention(&ctx, 2048, 2048, 40);
            try checkGpuAttention(&ctx, 4096, 4096, 40);
            try checkGpuAttention(&ctx, 2049, 2049, 40);
        }
        if (args.len == 5) try checkControlNet(&ctx, std.mem.span(args[4]));
        try checkImageGeneration(&ctx);
        var progress = Progress{};
        var options = sd.Text2ImgOptions{
            .width = 72,
            .height = 88,
            .steps = 2,
            .guidance_scale = 7.5,
            .negative_prompt = "cloudy",
            .progress_callback = Progress.update,
            .progress_user_data = &progress,
        };
        var first_hash: u64 = 0;
        var warm_bytes: usize = 0;
        for (0..4) |iteration| {
            progress = .{ .cancel = iteration == 2 };
            if (iteration == 3) options.negative_prompt = "blurry";
            if (progress.cancel) {
                try std.testing.expectError(error.Cancelled, ctx.text2img("a red car", options));
            } else {
                const image = try ctx.text2img("a red car", options);
                defer allocator.free(image);
                try std.testing.expectEqual(72 * 88 * 3, image.len);
                const hash = std.hash.Wyhash.hash(0, image);
                if (iteration == 0) first_hash = hash;
                if (iteration == 1) try std.testing.expectEqual(first_hash, hash);
                if (iteration == 3) try std.testing.expect(hash != first_hash);
            }
            try std.testing.expect(progress.valid and progress.calls == @as(usize, if (progress.cancel) 1 else 2));
            const live = counts.allocated_bytes - counts.freed_bytes;
            if (iteration == 0) warm_bytes = live else try std.testing.expectEqual(warm_bytes, live);
        }
        if (ctx.gpu) |*backend| {
            try std.testing.expect(backend.dispatches > 0);
            if (backend.prompt_branch) |dispatch| {
                // Exercise recycled host slots, switched guidance roles and a
                // shared positive/negative embedding against fresh uploads.
                var comparison = options;
                comparison.progress_callback = null;
                for ([_][2][]const u8{
                    .{ "a blue boat", "blurry" },
                    .{ "blurry", "a blue boat" },
                    .{ "a blue boat", "a blue boat" },
                    .{ "a red car", "cloudy" },
                }) |prompts| {
                    comparison.negative_prompt = prompts[1];
                    const cached = try ctx.text2img(prompts[0], comparison);
                    defer allocator.free(cached);
                    backend.prompt_branch = null;
                    defer backend.prompt_branch = dispatch;
                    const uploaded = try ctx.text2img(prompts[0], comparison);
                    defer allocator.free(uploaded);
                    try std.testing.expectEqualSlices(u8, uploaded, cached);
                }
            }
            if (backend.time_ops) |ops| {
                backend.time_ops = null;
                defer backend.time_ops = ops;
                var host_time_options = options;
                host_time_options.negative_prompt = "cloudy";
                host_time_options.progress_callback = null;
                const host_time = try ctx.text2img("a red car", host_time_options);
                defer allocator.free(host_time);
                try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, host_time));
            }
            if (backend.skips) |*ops| {
                if (ops.recycle) |recycle| {
                    // Compare the same odd-sized guided pass with the legacy
                    // release callback. Slot zero is shared by both branches.
                    ops.recycle = null;
                    defer ops.recycle = recycle;
                    var immediate = options;
                    immediate.negative_prompt = "cloudy";
                    immediate.progress_callback = null;
                    const image = try ctx.text2img("a red car", immediate);
                    defer allocator.free(image);
                    try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, image));
                }
            }
            if (backend.up) |*ops| {
                // Force separate storage for each operation in turn. The odd
                // latent visits 2x2, 3x3, 5x6 and 9x11 in the up blocks.
                inline for (.{ "concat_scratch", "resize_scratch" }) |name| {
                    if (@field(ops.*, name)) |dispatch| {
                        @field(ops.*, name) = null;
                        defer @field(ops.*, name) = dispatch;
                        var separate = options;
                        separate.negative_prompt = "cloudy";
                        separate.progress_callback = null;
                        const image = try ctx.text2img("a red car", separate);
                        defer allocator.free(image);
                        try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, image));
                    }
                }
            }
            if (backend.up) |ops| {
                backend.up = null;
                defer backend.up = ops;
                var previous_options = options;
                previous_options.negative_prompt = "cloudy";
                previous_options.progress_callback = null;
                const previous = try ctx.text2img("a red car", previous_options);
                defer allocator.free(previous);
                try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, previous));
            }
            if (backend.skips) |ops| {
                // The odd latent visits 9x11, 5x6, 3x3 and 2x2 skip shapes.
                backend.skips = null;
                defer backend.skips = ops;
                var previous_options = options;
                previous_options.negative_prompt = "cloudy";
                previous_options.progress_callback = null;
                const previous = try ctx.text2img("a red car", previous_options);
                defer allocator.free(previous);
                try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, previous));
            }
            // Compare the resident graph against the previous GPU path, then
            // exercise the individual fallback operations with the graph disabled.
            const graph = backend.resident_transformer;
            backend.resident_transformer = null;
            defer backend.resident_transformer = graph;
            if (graph != null) {
                var previous_options = options;
                previous_options.negative_prompt = "cloudy";
                previous_options.progress_callback = null;
                const previous = try ctx.text2img("a red car", previous_options);
                defer allocator.free(previous);
                try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, previous));
            }
            if (backend.transformer_output) |dispatch| {
                // Compare to the first guided image, whose 9×11 latent has partial tiles.
                backend.transformer_output = null;
                defer backend.transformer_output = dispatch;
                var previous_options = options;
                previous_options.negative_prompt = "cloudy";
                previous_options.progress_callback = null;
                const previous = try ctx.text2img("a red car", previous_options);
                defer allocator.free(previous);
                try std.testing.expectEqual(first_hash, std.hash.Wyhash.hash(0, previous));
            }
            if (backend.unet_residual) |dispatch| {
                options.progress_callback = null;
                const resident = try ctx.text2img("a red car", options);
                defer allocator.free(resident);
                backend.unet_residual = null;
                defer backend.unet_residual = dispatch;
                const separate = try ctx.text2img("a red car", options);
                defer allocator.free(separate);
                try std.testing.expectEqualSlices(u8, resident, separate);
            }
            if (backend.self_attention) |dispatch| {
                options.progress_callback = null;
                const resident = try ctx.text2img("a red car", options);
                defer allocator.free(resident);
                backend.self_attention = null;
                defer backend.self_attention = dispatch;
                const separate = try ctx.text2img("a red car", options);
                defer allocator.free(separate);
                try std.testing.expectEqualSlices(u8, resident, separate);
            }
            if (backend.decoder_up) |dispatch| {
                options.progress_callback = null;
                const resident = try ctx.text2img("a red car", options);
                defer allocator.free(resident);
                backend.decoder_up = null;
                defer backend.decoder_up = dispatch;
                const previous = try ctx.text2img("a red car", options);
                defer allocator.free(previous);
                for (resident, previous) |a, b| try std.testing.expect(@abs(@as(i16, a) - b) <= 1);
            }
            if (backend.decoder_last != null) {
                const up = backend.decoder_up;
                backend.decoder_up = null;
                defer backend.decoder_up = up;
                options.progress_callback = null;
                const resident = try ctx.text2img("a red car", options);
                defer allocator.free(resident);
                backend.decoder_last = null;
                const original = try ctx.text2img("a red car", options);
                defer allocator.free(original);
                for (resident, original) |a, b| try std.testing.expect(@abs(@as(i16, a) - b) <= 1);
            }
            try checkGpuFeedForward(&ctx, 19, 11);
            try checkGpuFeedForward(&ctx, 64, 32);
            try checkGpuUNetConvolutions(&ctx);
            try checkGpuResidualNorm(&ctx);
        } else try checkGuidedPair(&ctx);
    }
    try std.testing.expectEqual(counts.allocated_bytes, counts.freed_bytes);
    std.debug.print("Native consumer passed, all host allocations released.\n", .{});
}
