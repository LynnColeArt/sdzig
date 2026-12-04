//! CLIP BPE tokenizer (byte-level, vocab.txt-driven).
//!
//! Implements the standard CLIP text encoding:
//!   [start_token] + BPE tokens + [end_token], padded/truncated to length 77.
//! Byte-level BPE: text is preprocessed to byte symbols, then merged by
//! rank according to the learned merge table in vocab.txt.
//!
//! v1 limitation: non-ASCII bytes are mapped to '?' (tracked in README).

const std = @import("std");

pub const Tokenizer = struct {
    /// token string -> id
    vocab: std.StringHashMap(u32),
    /// merge rank: "left right" pair string -> rank
    merges: std.StringHashMap(u32),
    /// reverse vocab for decoding
    id_to_token: [][]const u8,
    allocator: std.mem.Allocator,
    merge_scratch: std.array_list.Managed([]const u8),

    pub const start_token_id: u32 = 49406; // <|startoftext|>
    pub const end_token_id: u32 = 49407; //  <|enderror|>
    pub const context_length: usize = 77;

    /// Parse a vocab.txt buffer. File IO is the caller's job (Zig 0.16 Io API).
    pub fn load(allocator: std.mem.Allocator, content: []const u8) !Tokenizer {
        var vocab = std.StringHashMap(u32).init(allocator);
        var merges = std.StringHashMap(u32).init(allocator);
        var tokens_list = std.array_list.Managed([]const u8).init(allocator);

        var lines = std.mem.splitScalar(u8, content, '\n');
        var rank: u32 = 0;
        while (lines.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0) continue;
            if (std.mem.indexOfScalar(u8, line, ' ') != null) {
                // merge line: "left right"
                try merges.put(try allocator.dupe(u8, line), rank);
                rank += 1;
            } else {
                const id: u32 = @intCast(tokens_list.items.len);
                try vocab.put(try allocator.dupe(u8, line), id);
                try tokens_list.append(try allocator.dupe(u8, line));
            }
        }

        return .{
            .vocab = vocab,
            .merges = merges,
            .id_to_token = try tokens_list.toOwnedSlice(),
            .allocator = allocator,
            .merge_scratch = std.array_list.Managed([]const u8).init(allocator),
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        var vit = self.vocab.keyIterator();
        while (vit.next()) |k| self.allocator.free(k.*);
        self.vocab.deinit();
        var mit = self.merges.keyIterator();
        while (mit.next()) |k| self.allocator.free(k.*);
        self.merges.deinit();
        for (self.id_to_token) |t| self.allocator.free(t);
        self.allocator.free(self.id_to_token);
        for (self.merge_scratch.items) |s| self.allocator.free(s);
        self.merge_scratch.deinit();
        self.* = undefined;
    }

    /// Encode a prompt into exactly context_length token ids.
    /// Layout: [start] + bpe ids + [end], zero-padded to 77.
    pub fn encode(self: *Tokenizer, prompt: []const u8) ![]u32 {
        var ids = std.array_list.Managed(u32).init(self.allocator);
        defer ids.deinit();
        try ids.append(start_token_id);

        const words = try self.pretokenize(prompt);
        defer self.allocator.free(words);
        for (words) |word| {
            const word_ids = try self.encodeWord(word);
            defer self.allocator.free(word_ids);
            try ids.appendSlice(word_ids);
        }
        try ids.append(end_token_id);

        const out = try self.allocator.alloc(u32, context_length);
        @memset(out, 0);
        const n = @min(ids.items.len, context_length);
        @memcpy(out[0..n], ids.items[0..n]);
        return out;
    }

    fn pretokenize(self: *Tokenizer, prompt: []const u8) ![][]const u8 {
        var words = std.array_list.Managed([]const u8).init(self.allocator);
        var i: usize = 0;
        while (i < prompt.len) {
            while (i < prompt.len and (prompt[i] == ' ' or prompt[i] == '\t' or prompt[i] == '\n')) i += 1;
            if (i >= prompt.len) break;
            const start = i;
            while (i < prompt.len and prompt[i] != ' ' and prompt[i] != '\t' and prompt[i] != '\n') i += 1;
            try words.append(prompt[start..i]);
        }
        return words.toOwnedSlice();
    }

    fn encodeWord(self: *Tokenizer, word: []const u8) ![]u32 {
        // Map each byte to a 1-char symbol string (v1: ASCII only).
        var symbol_bufs = std.array_list.Managed([]u8).init(self.allocator);
        defer {
            for (symbol_bufs.items) |b| self.allocator.free(b);
            symbol_bufs.deinit();
        }
        var symbols = std.array_list.Managed([]const u8).init(self.allocator);
        defer symbols.deinit();
        for (word) |b| {
            const buf = try self.allocator.alloc(u8, 1);
            buf[0] = if (b < 128) b else '?';
            try symbol_bufs.append(buf);
            try symbols.append(buf);
        }

        // BPE merges: repeatedly apply the lowest-rank adjacent pair.
        while (symbols.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_i: usize = 0;
            var found = false;
            for (0..symbols.items.len - 1) |i| {
                const pair = try std.fmt.allocPrint(self.allocator, "{s} {s}", .{ symbols.items[i], symbols.items[i + 1] });
                defer self.allocator.free(pair);
                if (self.merges.get(pair)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_i = i;
                        found = true;
                    }
                }
            }
            if (!found) break;
            const merged = try std.fmt.allocPrint(self.allocator, "{s}{s}", .{ symbols.items[best_i], symbols.items[best_i + 1] });
            try self.merge_scratch.append(merged);
            var new_symbols = std.array_list.Managed([]const u8).init(self.allocator);
            var j: usize = 0;
            while (j < symbols.items.len) {
                if (j == best_i) {
                    try new_symbols.append(merged);
                    j += 2;
                } else {
                    try new_symbols.append(symbols.items[j]);
                    j += 1;
                }
            }
            symbols.deinit();
            symbols = new_symbols;
        }

        // Map final symbols to ids
        var ids = std.array_list.Managed(u32).init(self.allocator);
        for (symbols.items) |sym| {
            if (self.vocab.get(sym)) |id| {
                try ids.append(id);
            } else {
                try ids.append(0); // unknown -> id 0
            }
        }
        return ids.toOwnedSlice();
    }
};

// ---------- tests ----------

test "vocab parse from synthetic buffer" {
    const content =
        \\!
        \\the
        \\cat
        \\sat
        \\the cat
        \\cat sat
        \\on
        \\the mat
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 0), tok.vocab.get("!").?);
    try std.testing.expectEqual(@as(u32, 1), tok.vocab.get("the").?);
    try std.testing.expectEqual(@as(u32, 0), tok.merges.get("the cat").?);
    try std.testing.expectEqual(@as(u32, 1), tok.merges.get("cat sat").?);
}

test "encode produces start/end tokens and length 77" {
    const content =
        \\!
        \\a
        \\b
        \\c
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("abc");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 77), ids.len);
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    try std.testing.expectEqual(@as(u32, 1), ids[1]);
    try std.testing.expectEqual(@as(u32, 2), ids[2]);
    try std.testing.expectEqual(@as(u32, 3), ids[3]);
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[4]);
}

test "encode applies merges" {
    // Realistic BPE chain within one word: t+h -> th, th+e -> the
    const content =
        \\!
        \\t
        \\h
        \\e
        \\th
        \\the
        \\th e
        \\t h
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("the");
    defer std.testing.allocator.free(ids);
    // vocab: !=0, t=1, h=2, e=3, th=4, the=5 ; merges: "th e"=0, "t h"=1
    // symbols: t,h,e -> merge "t h" (rank1) -> th,e -> merge "th e" (rank0) -> the
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    try std.testing.expectEqual(@as(u32, 5), ids[1]); // "the" merged token
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[2]);
}