//! Shared scratch arena for forward passes. One per pipeline run; all
//! intermediates allocate from it and are freed together.

const std = @import("std");

pub const Scratch = struct {
    arena: std.heap.ArenaAllocator,

    pub fn init(alloc: std.mem.Allocator) Scratch {
        return .{ .arena = std.heap.ArenaAllocator.init(alloc) };
    }

    pub fn allocator(self: *Scratch) std.mem.Allocator {
        return self.arena.allocator();
    }

    pub fn deinit(self: *Scratch) void {
        self.arena.deinit();
    }
};