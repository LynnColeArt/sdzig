//! Emit contiguous standard-normal draws for the independent image oracles.
const std = @import("std");
const sd = @import("sd");
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const seed = try std.fmt.parseInt(u64, args[1], 10);
    const count = try std.fmt.parseInt(usize, args[2], 10);
    const draws = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 2;
    const z = try init.arena.allocator().alloc(f32, draws * count);
    var rng = sd.sampler.Rng.init(seed);
    sd.sampler.fillNoise(&rng, z);
    try std.Io.File.stdout().writeStreamingAll(init.io, std.mem.sliceAsBytes(z));
}
