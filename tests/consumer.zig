//! Opt-in native consumer check using the actual model and public API.
const std = @import("std");
const sd = @import("sd");

// Compare token-major OpenCL attention against the single-head CPU routine
// with different query and key counts and a partial final workgroup of keys.
fn checkGpuAttention(ctx: *sd.Context) !void {
    const gpu = ctx.gpu orelse return;
    const dispatch = gpu.attention orelse return;
    const heads = 2;
    const width = 40;
    const queries = 3;
    const keys = 77;
    var q: [queries][heads][width]f32 = undefined;
    var k: [keys][heads][width]f32 = undefined;
    var v: [keys][heads][width]f32 = undefined;
    var out: [queries][heads][width]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(42);
    for ([_][]f32{ @ptrCast(&q), @ptrCast(&k), @ptrCast(&v) }) |field| {
        for (field) |*x| x.* = 2 * prng.random().float(f32) - 1;
    }
    const rc = dispatch(gpu.handle, @ptrCast(&q), @ptrCast(&k), @ptrCast(&v), @ptrCast(&out), queries, keys, heads, width, 1 / @sqrt(@as(f32, width)));
    try std.testing.expectEqual(@as(c_int, 0), rc);
    for (0..heads) |head| {
        var qh: [queries * width]f32 = undefined;
        var kh: [keys * width]f32 = undefined;
        var vh: [keys * width]f32 = undefined;
        var expected: [queries * width]f32 = undefined;
        var scores: [keys]f32 = undefined;
        for (q, 0..) |row, i| @memcpy(qh[i * width ..][0..width], &row[head]);
        for (k, v, 0..) |kr, vr, i| {
            @memcpy(kh[i * width ..][0..width], &kr[head]);
            @memcpy(vh[i * width ..][0..width], &vr[head]);
        }
        sd.attention.attention(queries, keys, width, &qh, &kh, &vh, &expected, &scores);
        for (out, 0..) |row, i| {
            for (row[head], expected[i * width ..][0..width]) |actual, ref| {
                try std.testing.expectApproxEqAbs(ref, actual, 1e-5);
            }
        }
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

pub fn main(init: std.process.Init.Minimal) !void {
    const args = init.args.vector;
    if (args.len < 3 or args.len > 4) return error.ExpectedWeightsTokenizerAndOptionalGpuPlugin;
    var counts = std.testing.FailingAllocator.init(std.heap.page_allocator, .{});
    const allocator = counts.allocator();
    var threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
    defer threaded.deinit();
    {
        var ctx = try sd.Context.init(allocator, threaded.io(), std.mem.span(args[1]), std.mem.span(args[2]));
        defer ctx.deinit();
        if (args.len == 4) {
            try ctx.enableGpu(std.mem.span(args[3]));
            try checkGpuAttention(&ctx);
        }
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
        if (ctx.gpu) |backend| try std.testing.expect(backend.dispatches > 0);
    }
    try std.testing.expectEqual(counts.allocated_bytes, counts.freed_bytes);
    std.debug.print("Native consumer passed, all host allocations released.\n", .{});
}
