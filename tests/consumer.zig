//! Opt-in native consumer check using the actual model and public API.
const std = @import("std");
const sd = @import("sd");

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
        if (args.len == 4) try ctx.enableGpu(std.mem.span(args[3]));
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
