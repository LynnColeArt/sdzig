//! CLIP BPE tokenizer (byte-level, vocab.txt-driven).
//!
//! Implements the standard CLIP text encoding used by Stable Diffusion:
//!   [start_token] + BPE tokens + [end_token], padded/truncated to length 77.
//!
//! vocab.txt format (standard CLIP / diffusers / HF CLIPTokenizer):
//!   - first 384 lines: byte->unicode lookup table (ignored here; the table is
//!     embedded below as `byte_to_unicode_table`)
//!   - a `#version: 0.2 -` marker line
//!   - `token id` lines for the BPE vocabulary
//!   - `left right` merge lines (rank = order in file)
//!
//! BPE algorithm (matches `tokenizers` ByteLevel + BPE):
//!   1. Pre-tokenize with the CLIP regex (contractions, letters, numbers,
//!      punctuation runs); whitespace is dropped.
//!   2. Map each byte of each pre-token through byte_to_unicode to a symbol.
//!   3. Append the end-of-word suffix `</w>` to the LAST symbol.
//!   4. Repeatedly merge the lowest-rank adjacent pair.
//!   5. Look up the resulting symbols in the vocab.

const std = @import("std");

const byte_to_unicode_table = [256]u21{
    0x0100, 0x0101, 0x0102, 0x0103, 0x0104, 0x0105, 0x0106, 0x0107,
    0x0108, 0x0109, 0x010A, 0x010B, 0x010C, 0x010D, 0x010E, 0x010F,
    0x0110, 0x0111, 0x0112, 0x0113, 0x0114, 0x0115, 0x0116, 0x0117,
    0x0118, 0x0119, 0x011A, 0x011B, 0x011C, 0x011D, 0x011E, 0x011F,
    0x0120, 0x0021, 0x0022, 0x0023, 0x0024, 0x0025, 0x0026, 0x0027,
    0x0028, 0x0029, 0x002A, 0x002B, 0x002C, 0x002D, 0x002E, 0x002F,
    0x0030, 0x0031, 0x0032, 0x0033, 0x0034, 0x0035, 0x0036, 0x0037,
    0x0038, 0x0039, 0x003A, 0x003B, 0x003C, 0x003D, 0x003E, 0x003F,
    0x0040, 0x0041, 0x0042, 0x0043, 0x0044, 0x0045, 0x0046, 0x0047,
    0x0048, 0x0049, 0x004A, 0x004B, 0x004C, 0x004D, 0x004E, 0x004F,
    0x0050, 0x0051, 0x0052, 0x0053, 0x0054, 0x0055, 0x0056, 0x0057,
    0x0058, 0x0059, 0x005A, 0x005B, 0x005C, 0x005D, 0x005E, 0x005F,
    0x0060, 0x0061, 0x0062, 0x0063, 0x0064, 0x0065, 0x0066, 0x0067,
    0x0068, 0x0069, 0x006A, 0x006B, 0x006C, 0x006D, 0x006E, 0x006F,
    0x0070, 0x0071, 0x0072, 0x0073, 0x0074, 0x0075, 0x0076, 0x0077,
    0x0078, 0x0079, 0x007A, 0x007B, 0x007C, 0x007D, 0x007E, 0x0121,
    0x0122, 0x0123, 0x0124, 0x0125, 0x0126, 0x0127, 0x0128, 0x0129,
    0x012A, 0x012B, 0x012C, 0x012D, 0x012E, 0x012F, 0x0130, 0x0131,
    0x0132, 0x0133, 0x0134, 0x0135, 0x0136, 0x0137, 0x0138, 0x0139,
    0x013A, 0x013B, 0x013C, 0x013D, 0x013E, 0x013F, 0x0140, 0x0141,
    0x0142, 0x00A1, 0x00A2, 0x00A3, 0x00A4, 0x00A5, 0x00A6, 0x00A7,
    0x00A8, 0x00A9, 0x00AA, 0x00AB, 0x00AC, 0x0143, 0x00AE, 0x00AF,
    0x00B0, 0x00B1, 0x00B2, 0x00B3, 0x00B4, 0x00B5, 0x00B6, 0x00B7,
    0x00B8, 0x00B9, 0x00BA, 0x00BB, 0x00BC, 0x00BD, 0x00BE, 0x00BF,
    0x00C0, 0x00C1, 0x00C2, 0x00C3, 0x00C4, 0x00C5, 0x00C6, 0x00C7,
    0x00C8, 0x00C9, 0x00CA, 0x00CB, 0x00CC, 0x00CD, 0x00CE, 0x00CF,
    0x00D0, 0x00D1, 0x00D2, 0x00D3, 0x00D4, 0x00D5, 0x00D6, 0x00D7,
    0x00D8, 0x00D9, 0x00DA, 0x00DB, 0x00DC, 0x00DD, 0x00DE, 0x00DF,
    0x00E0, 0x00E1, 0x00E2, 0x00E3, 0x00E4, 0x00E5, 0x00E6, 0x00E7,
    0x00E8, 0x00E9, 0x00EA, 0x00EB, 0x00EC, 0x00ED, 0x00EE, 0x00EF,
    0x00F0, 0x00F1, 0x00F2, 0x00F3, 0x00F4, 0x00F5, 0x00F6, 0x00F7,
    0x00F8, 0x00F9, 0x00FA, 0x00FB, 0x00FC, 0x00FD, 0x00FE, 0x00FF,
};

/// utf-8 encode a codepoint into buf; returns length or error.
fn utf8Encode(cp: u21, buf: []u8) ?usize {
    if (cp < 0x80) {
        if (buf.len < 1) return null;
        buf[0] = @intCast(cp);
        return 1;
    } else if (cp < 0x800) {
        if (buf.len < 2) return null;
        buf[0] = @intCast(0xC0 | (cp >> 6));
        buf[1] = @intCast(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        if (buf.len < 3) return null;
        buf[0] = @intCast(0xE0 | (cp >> 12));
        buf[1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = @intCast(0x80 | (cp & 0x3F));
        return 3;
    } else {
        if (buf.len < 4) return null;
        buf[0] = @intCast(0xF0 | (cp >> 18));
        buf[1] = @intCast(0x80 | ((cp >> 12) & 0x3F));
        buf[2] = @intCast(0x80 | ((cp >> 6) & 0x3F));
        buf[3] = @intCast(0x80 | (cp & 0x3F));
        return 4;
    }
}

pub const Tokenizer = struct {
    /// token string -> id
    vocab: std.StringHashMap(u32),
    /// merge rank: "left right" pair string -> rank
    merges: std.StringHashMap(u32),
    /// reverse vocab for decoding
    id_to_token: [][]const u8,
    allocator: std.mem.Allocator,

    pub const start_token_id: u32 = 49406; // <|startoftext|>
    pub const end_token_id: u32 = 49407; //  <|enderror|>
    pub const context_length: usize = 77;
    const end_of_word_suffix: []const u8 = "</w>";

    fn empty(allocator: std.mem.Allocator) Tokenizer {
        return .{ .vocab = .init(allocator), .merges = .init(allocator), .id_to_token = &.{}, .allocator = allocator };
    }

    fn putOwned(self: *Tokenizer, map: *std.StringHashMap(u32), key: []const u8, value: u32) !void {
        if (map.getPtr(key)) |existing| {
            existing.* = value;
            return;
        }
        const owned = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(owned);
        try map.put(owned, value);
    }

    fn indexVocabulary(self: *Tokenizer) !void {
        var length: usize = 0;
        var entries = self.vocab.iterator();
        while (entries.next()) |entry| {
            if (entry.value_ptr.* > end_token_id) return error.InvalidVocabulary;
            length = @max(length, @as(usize, entry.value_ptr.*) + 1);
        }
        self.id_to_token = try self.allocator.alloc([]const u8, length);
        @memset(self.id_to_token, "");
        entries = self.vocab.iterator();
        while (entries.next()) |entry| self.id_to_token[entry.value_ptr.*] = entry.key_ptr.*;
    }

    /// Load the original combined text vocabulary.
    pub fn load(allocator: std.mem.Allocator, content: []const u8) !Tokenizer {
        var tok = empty(allocator);
        errdefer tok.deinit();
        var lines = std.mem.splitScalar(u8, content, '\n');
        var rank: u32 = 0;
        while (lines.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (std.mem.startsWith(u8, line, "#version:")) continue;
            var it = std.mem.tokenizeScalar(u8, line, ' ');
            const first = it.next() orelse continue;
            const second = it.next() orelse continue;
            if (it.next() != null) continue;
            if (std.fmt.parseInt(u32, second, 10)) |id| {
                try tok.putOwned(&tok.vocab, first, id);
            } else |_| {
                try tok.putOwned(&tok.merges, line, rank);
                rank += 1;
            }
        }
        try tok.indexVocabulary();
        return tok;
    }

    /// Hugging Face tokenizer.json, or vocab.json paired with the supplied merges.txt.
    pub fn loadJson(allocator: std.mem.Allocator, content: []const u8, merge_text: ?[]const u8) !Tokenizer {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidVocabulary;
        const model = if (merge_text == null) parsed.value.object.get("model") else null;
        if (model) |m| if (m != .object) return error.InvalidVocabulary;
        const vocab = if (model) |m| m.object.get("vocab") orelse return error.InvalidVocabulary else parsed.value;
        if (vocab != .object) return error.InvalidVocabulary;
        var tok = empty(allocator);
        errdefer tok.deinit();
        var entries = vocab.object.iterator();
        while (entries.next()) |entry| {
            const value = entry.value_ptr.*;
            if (value != .integer or value.integer < 0 or value.integer > end_token_id) return error.InvalidVocabulary;
            try tok.putOwned(&tok.vocab, entry.key_ptr.*, @intCast(value.integer));
        }
        if (model) |m| {
            const merges = m.object.get("merges") orelse return error.InvalidVocabulary;
            if (merges != .array) return error.InvalidVocabulary;
            for (merges.array.items, 0..) |pair, rank| {
                if (pair == .string) {
                    try tok.putOwned(&tok.merges, pair.string, @intCast(rank));
                } else {
                    if (pair != .array or pair.array.items.len != 2) return error.InvalidVocabulary;
                    const parts = pair.array.items;
                    if (parts[0] != .string or parts[1] != .string) return error.InvalidVocabulary;
                    const key = try std.mem.join(allocator, " ", &.{ parts[0].string, parts[1].string });
                    defer allocator.free(key);
                    try tok.putOwned(&tok.merges, key, @intCast(rank));
                }
            }
        } else {
            var lines = std.mem.tokenizeAny(u8, merge_text orelse return error.MissingMerges, "\r\n");
            var rank: u32 = 0;
            while (lines.next()) |line| {
                if (std.mem.startsWith(u8, line, "#version:")) continue;
                try tok.putOwned(&tok.merges, line, rank);
                rank += 1;
            }
        }
        try tok.indexVocabulary();
        return tok;
    }

    pub fn deinit(self: *Tokenizer) void {
        var vit = self.vocab.keyIterator();
        while (vit.next()) |key| self.allocator.free(key.*);
        self.vocab.deinit();
        var mit = self.merges.keyIterator();
        while (mit.next()) |key| self.allocator.free(key.*);
        self.merges.deinit();
        self.allocator.free(self.id_to_token);
        self.* = undefined;
    }

    pub fn encode(self: *Tokenizer, prompt: []const u8) ![]u32 {
        var ids = std.array_list.Managed(u32).init(self.allocator);
        defer ids.deinit();
        try ids.append(start_token_id);

        // HF CLIPTokenizer applies a Lowercase() normalizer before the BPE
        // pre-tokenizer. Lowercase ASCII in place (the prompt is caller-owned;
        // copy it so we don't mutate the caller's buffer).
        const lowered = try self.allocator.dupe(u8, prompt);
        defer self.allocator.free(lowered);
        for (lowered) |*c| {
            if (c.* >= 'A' and c.* <= 'Z') c.* += 32;
        }

        const words = try self.pretokenize(lowered);
        defer self.allocator.free(words);
        for (words) |word| {
            const word_ids = try self.encodeWord(word);
            defer self.allocator.free(word_ids);
            try ids.appendSlice(word_ids);
        }
        try ids.append(end_token_id);

        const out = try self.allocator.alloc(u32, context_length);
        // Pad with end_token_id, matching the diffusers SD pipeline
        // (CLIPTokenizer padding side="right" with pad token = end token).
        @memset(out, end_token_id);
        const n = @min(ids.items.len, context_length);
        @memcpy(out[0..n], ids.items[0..n]);
        out[context_length - 1] = end_token_id;
        return out;
    }

    /// CLIP pre-tokenizer: split into runs of contractions ('s 't 're 've 'm
    /// 'll 'd), letters, numbers, or other non-whitespace. Whitespace dropped.
    fn pretokenize(self: *Tokenizer, prompt: []const u8) ![][]const u8 {
        var words = std.array_list.Managed([]const u8).init(self.allocator);
        errdefer words.deinit();
        const n = prompt.len;
        var i: usize = 0;
        while (i < n) {
            const c = prompt[i];
            if (isSpace(c)) {
                i += 1;
                continue;
            }
            // contraction: apostrophe + known suffix
            if (c == '\'') {
                const suffixes = [_][]const u8{ "s", "t", "re", "ve", "m", "ll", "d" };
                var matched = false;
                for (suffixes) |suf| {
                    if (i + 1 + suf.len <= n and std.mem.eql(u8, prompt[i + 1 .. i + 1 + suf.len], suf)) {
                        try words.append(prompt[i .. i + 1 + suf.len]);
                        i += 1 + suf.len;
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            // Digits: [\p{N}] matches a SINGLE digit, so each digit is its
            // own pre-token (42 -> "4", "2"). Letters and other chars run.
            if (charClass(c) == 2) {
                try words.append(prompt[i .. i + 1]);
                i += 1;
                continue;
            }
            const start = i;
            const cls = charClass(c);
            while (i < n and charClass(prompt[i]) == cls) i += 1;
            try words.append(prompt[start..i]);
        }
        return words.toOwnedSlice();
    }

    fn isSpace(c: u8) bool {
        return c == ' ' or c == '\t' or c == '\n' or c == '\r';
    }

    fn charClass(c: u8) u8 {
        // 0 = whitespace, 1 = letter (incl. utf-8 lead/continuation), 2 = digit, 3 = other
        if (isSpace(c)) return 0;
        if (c >= 'a' and c <= 'z') return 1;
        if (c >= 'A' and c <= 'Z') return 1;
        if (c >= 0x80) return 1; // utf-8 multibyte
        if (c >= '0' and c <= '9') return 2;
        return 3;
    }

    fn encodeWord(self: *Tokenizer, word: []const u8) ![]u32 {
        // Use an arena for all per-word temporaries; freed in one shot.
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        // Map each byte to its byte-level unicode symbol (utf-8 encoded).
        var symbols = std.array_list.Managed([]const u8).init(aa);
        for (word) |b| {
            const cp = byte_to_unicode_table[b];
            var buf: [4]u8 = undefined;
            const len = utf8Encode(cp, &buf) orelse 1;
            const s = try aa.dupe(u8, buf[0..len]);
            try symbols.append(s);
        }

        // Append </w> to the LAST symbol (before merging), matching tokenizers.
        if (symbols.items.len > 0) {
            const last = symbols.items[symbols.items.len - 1];
            const with_suffix = try std.fmt.allocPrint(aa, "{s}{s}", .{ last, end_of_word_suffix });
            symbols.items[symbols.items.len - 1] = with_suffix;
        }

        // BPE merges: repeatedly apply the lowest-rank adjacent pair.
        while (symbols.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_i: usize = 0;
            var found = false;
            for (0..symbols.items.len - 1) |i| {
                const pair = try std.fmt.allocPrint(aa, "{s} {s}", .{ symbols.items[i], symbols.items[i + 1] });
                if (self.merges.get(pair)) |r| {
                    if (r < best_rank) {
                        best_rank = r;
                        best_i = i;
                        found = true;
                    }
                }
            }
            if (!found) break;
            const merged = try std.fmt.allocPrint(aa, "{s}{s}", .{ symbols.items[best_i], symbols.items[best_i + 1] });
            var new_symbols = std.array_list.Managed([]const u8).init(aa);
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
            symbols = new_symbols;
        }

        // Map final symbols to ids (returned slice uses the caller's allocator).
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
    // Standard CLIP vocab.txt format: vocab lines are "token id", merge lines
    // are "left right" (two non-numeric tokens).
    const content =
        \\# Empty byte table section (skipped)
        \\#version: 0.2 -
        \\! 0
        \\the 1
        \\cat 2
        \\sat 3
        \\the cat
        \\cat sat
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    try std.testing.expectEqual(@as(u32, 0), tok.vocab.get("!").?);
    try std.testing.expectEqual(@as(u32, 1), tok.vocab.get("the").?);
    try std.testing.expectEqual(@as(u32, 2), tok.vocab.get("cat").?);
    try std.testing.expectEqual(@as(u32, 0), tok.merges.get("the cat").?);
    try std.testing.expectEqual(@as(u32, 1), tok.merges.get("cat sat").?);
}

test "encode produces start/end tokens and length 77" {
    const content =
        \\#version: 0.2 -
        \\! 0
        \\a 1
        \\b 2
        \\c 3
        \\a</w> 4
        \\b</w> 5
        \\c</w> 6
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("abc");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 77), ids.len);
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    // "abc" is one letter run -> symbols a,b,c -> append </w> to last -> a,b,c</w>
    // No merges apply. Lookup: a->1, b->2, c</w>->6.
    try std.testing.expectEqual(@as(u32, 1), ids[1]);
    try std.testing.expectEqual(@as(u32, 2), ids[2]);
    try std.testing.expectEqual(@as(u32, 6), ids[3]);
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[4]);
}

test "encode applies merges with end-of-word suffix" {
    // "the" -> t,h,e -> append </w> to e -> t,h,e</w>
    // merges: t h -> th (rank 0), th e</w> -> the</w> (rank 1)
    const content =
        \\#version: 0.2 -
        \\! 0
        \\t 1
        \\h 2
        \\e 3
        \\th 4
        \\the 5
        \\the</w> 6
        \\t h
        \\th e</w>
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("the");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(usize, 77), ids.len);
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    try std.testing.expectEqual(@as(u32, 6), ids[1]); // the</w>
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[2]);
}

test "encode splits digits into single-digit tokens" {
    // HF CLIP pre-tokenizer: [\p{N}] matches a single digit, so "42" -> "4","2"
    const content =
        \\#version: 0.2 -
        \\! 0
        \\4 1
        \\2 2
        \\4</w> 3
        \\2</w> 4
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("42");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    try std.testing.expectEqual(@as(u32, 3), ids[1]); // 4</w>
    try std.testing.expectEqual(@as(u32, 4), ids[2]); // 2</w>
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[3]);
}

test "encode lowercases ascii" {
    // HF CLIPTokenizer applies Lowercase() before BPE: "ABC" -> "abc"
    // Use a vocab with no merges so "abc" stays as a,b,c</w>
    const content =
        \\#version: 0.2 -
        \\! 0
        \\a 1
        \\b 2
        \\c 3
        \\a</w> 4
        \\b</w> 5
        \\c</w> 6
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("ABC");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    // "ABC" -> "abc" -> a,b,c</w> (no merges) -> 1,2,6
    try std.testing.expectEqual(@as(u32, 1), ids[1]); // a
    try std.testing.expectEqual(@as(u32, 2), ids[2]); // b
    try std.testing.expectEqual(@as(u32, 6), ids[3]); // c</w>
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[4]);
}

test "encode handles contractions" {
    // "don't" -> "don" + "'t" (contraction 't is its own pre-token)
    // No merges: "don" -> d,o,n</w> and "'t" -> ',t</w>
    const content =
        \\#version: 0.2 -
        \\! 0
        \\d 1
        \\o 2
        \\n 3
        \\n</w> 4
        \\ ' 5
        \\t 6
        \\t</w> 7
    ;
    var tok = try Tokenizer.load(std.testing.allocator, content);
    defer tok.deinit();
    const ids = try tok.encode("don't");
    defer std.testing.allocator.free(ids);
    try std.testing.expectEqual(@as(u32, Tokenizer.start_token_id), ids[0]);
    // "don" -> d,o,n</w> = 1,2,4; "'t" -> ',t</w> = 5,7
    try std.testing.expectEqual(@as(u32, 1), ids[1]); // d
    try std.testing.expectEqual(@as(u32, 2), ids[2]); // o
    try std.testing.expectEqual(@as(u32, 4), ids[3]); // n</w>
    try std.testing.expectEqual(@as(u32, 5), ids[4]); // '
    try std.testing.expectEqual(@as(u32, 7), ids[5]); // t</w>
    try std.testing.expectEqual(@as(u32, Tokenizer.end_token_id), ids[6]);
}

test "byte_to_unicode identity for printable ascii" {
    try std.testing.expectEqual(@as(u21, 'A'), byte_to_unicode_table['A']);
    try std.testing.expectEqual(@as(u21, 'z'), byte_to_unicode_table['z']);
    try std.testing.expectEqual(@as(u21, '0'), byte_to_unicode_table['0']);
    try std.testing.expectEqual(@as(u21, 0x100), byte_to_unicode_table[0]);
}

test "split Hugging Face vocabulary accepts the token model and numeric merge symbols" {
    var tokenizer = try Tokenizer.loadJson(std.testing.allocator, "{\"model\":1,\"a</w>\":2}", "#version: 0.2\na 1\n");
    defer tokenizer.deinit();
    try std.testing.expectEqual(@as(u32, 1), tokenizer.vocab.get("model").?);
    try std.testing.expectEqual(@as(u32, 0), tokenizer.merges.get("a 1").?);
}
