//! Sorted pronunciation keys, prefix-compressed within independently searchable blocks.
//! V7 stores 255 header triples before the block offsets. Anchors keep literal
//! triples, and code 255 introduces a literal triple in other records.
const std = @import("std");

const header_codes = 255;
const header_table_bytes = 3 * header_codes;

pub const Dictionary = struct {
    count: usize,
    block_size: usize,
    header_table: []const u8,
    offsets: []const u8,
    payload: []const u8,

    pub fn init(data: []const u8) error{OutOfBounds}!Dictionary {
        return initFormat(data, false);
    }

    pub fn initCoded(data: []const u8) error{OutOfBounds}!Dictionary {
        return initFormat(data, true);
    }

    fn initFormat(data: []const u8, coded_headers: bool) error{OutOfBounds}!Dictionary {
        const index_start: usize = 8 + if (coded_headers) @as(usize, header_table_bytes) else 0;
        if (data.len < index_start) return error.OutOfBounds;
        const count: usize = std.mem.readInt(u32, data[0..4], .little);
        const block_size: usize = std.mem.readInt(u32, data[4..8], .little);
        if (count == 0 or block_size == 0 or block_size > 32)
            return error.OutOfBounds;
        const blocks = 1 + (count - 1) / block_size;
        if (blocks > (data.len - index_start) / 4) return error.OutOfBounds;
        const table_end = index_start + blocks * 4;
        if (count > (data.len - table_end) / 3) return error.OutOfBounds;
        const self: Dictionary = .{
            .count = count,
            .block_size = block_size,
            .header_table = data[8..index_start],
            .offsets = data[index_start..table_end],
            .payload = data[table_end..],
        };

        // Check block boundaries and the complete keys used by binary search.
        // Inside a block, lookup validates each record before following it.
        if (self.offset(0) != 0) return error.OutOfBounds;
        var prior: []const u8 = "";
        for (0..blocks) |i| {
            const start = self.offset(i);
            const end = if (i + 1 < blocks) self.offset(i + 1) else self.payload.len;
            if (start >= end or end > self.payload.len) return error.OutOfBounds;
            const anchor = readEntry(self.payload[start..end], &.{}) orelse return error.OutOfBounds;
            if (anchor.prefix != 0 or std.mem.order(u8, prior, anchor.suffix) != .lt)
                return error.OutOfBounds;
            prior = anchor.suffix;
        }
        return self;
    }

    fn offset(self: Dictionary, block: usize) usize {
        return std.mem.readInt(u32, self.offsets[block * 4 ..][0..4], .little);
    }

    const Entry = struct {
        prefix: usize,
        suffix: []const u8,
        pronunciation: []const u8,
        rest: []const u8,
    };

    fn readEntry(bytes: []const u8, headers: []const u8) ?Entry {
        if (bytes.len == 0) return null;
        var fields_start: usize = 0;
        var body: usize = 3;
        var fields = bytes;
        if (headers.len != 0) {
            const code: usize = bytes[0];
            if (code == header_codes) {
                fields_start = 1;
                body = 4;
            } else {
                fields = headers[code * 3 ..][0..3];
                body = 1;
            }
        }
        if (bytes.len < body) return null;
        const suffix_len: usize = fields[fields_start + 1];
        const phone_len: usize = fields[fields_start + 2];
        const suffix_end = body + suffix_len;
        const end = suffix_end + phone_len;
        if (suffix_len == 0 or phone_len == 0 or end > bytes.len) return null;
        return .{
            .prefix = fields[fields_start],
            .suffix = bytes[body..suffix_end],
            .pronunciation = bytes[suffix_end..end],
            .rest = bytes[end..],
        };
    }

    pub fn lookup(self: Dictionary, word: []const u8) ?[]const u8 {
        if (word.len == 0 or word.len > 255) return null;
        const blocks = self.offsets.len / 4;
        var lo: usize = 0;
        var hi = blocks;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            // init checked every header and full anchor key.
            const anchor = self.payload[self.offset(mid)..];
            const key = anchor[3..][0..anchor[1]];
            switch (std.mem.order(u8, word, key)) {
                .lt => hi = mid,
                .eq => return anchor[3 + @as(usize, anchor[1]) ..][0..anchor[2]],
                .gt => lo = mid + 1,
            }
        }
        if (lo == 0) return null;

        const block = lo - 1;
        const end = if (lo == blocks) self.payload.len else self.offset(lo);
        var rest = self.payload[self.offset(block)..end];
        var previous_len: usize = 0;
        var matched: usize = 0;
        // Every record reuses a prefix of the preceding key in this block.
        const entries = @min(self.block_size, self.count - block * self.block_size);
        for (0..entries) |i| {
            const entry = readEntry(rest, if (i == 0) &.{} else self.header_table) orelse return null;
            const len = entry.prefix + entry.suffix.len;
            if (entry.prefix > previous_len or len > 255) return null;
            previous_len = len;
            rest = entry.rest;

            // The previous key is below the target. If the next key changes
            // before the matched prefix ends, it has already passed it.
            if (entry.prefix < matched) return null;
            if (entry.prefix > matched) continue;
            const tail = word[matched..];
            const compared = @min(tail.len, entry.suffix.len);
            var common: usize = 0;
            while (common < compared and tail[common] == entry.suffix[common]) : (common += 1) {}
            if (common == tail.len)
                return if (common == entry.suffix.len) entry.pronunciation else null;
            if (common < entry.suffix.len and tail[common] < entry.suffix[common]) return null;
            matched += common;
        }
        return null;
    }
};

test "front-coded lookup handles anchors, prefixes, misses, and truncated blocks" {
    // Block one contains acid and acids. The second has a single word.
    const bytes = "\x03\x00\x00\x00\x02\x00\x00\x00" ++
        "\x00\x00\x00\x00\x0e\x00\x00\x00" ++
        "\x00\x04\x02acid\x80\x81\x04\x01\x01s\x82" ++
        "\x00\x05\x01apple\x83";
    // The first block occupies 9 + 5 bytes.
    const dictionary = try Dictionary.init(bytes);
    try std.testing.expectEqualStrings("\x80\x81", dictionary.lookup("acid").?);
    try std.testing.expectEqualStrings("\x82", dictionary.lookup("acids").?);
    try std.testing.expectEqualStrings("\x83", dictionary.lookup("apple").?);
    for ([_][]const u8{ "", "a", "ac", "acidic", "acidss", "app", "apples", "z" }) |word|
        try std.testing.expectEqual(@as(?[]const u8, null), dictionary.lookup(word));
    try std.testing.expectError(error.OutOfBounds, Dictionary.init(bytes[0 .. bytes.len - 1]));
    var bad = bytes[0..bytes.len].*;
    bad[25] = 8; // The second word cannot share eight bytes with 'acid'.
    const malformed = try Dictionary.init(&bad);
    try std.testing.expectEqual(@as(?[]const u8, null), malformed.lookup("acids"));
}

test "coded header lookup handles table entries, escapes and invalid codes" {
    const padding: [header_table_bytes - 3]u8 = @splat(0);
    const bytes = "\x04\x00\x00\x00\x03\x00\x00\x00" ++
        "\x04\x01\x01" ++ padding ++
        "\x00\x00\x00\x00\x14\x00\x00\x00" ++
        "\x00\x04\x02acid\x80\x81" ++
        "\x00s\x82" ++
        "\xff\x02\x03\x01orn\x83" ++
        "\x00\x05\x01apple\x84";
    const dictionary = try Dictionary.initCoded(bytes);
    try std.testing.expectEqualStrings("\x80\x81", dictionary.lookup("acid").?);
    try std.testing.expectEqualStrings("\x82", dictionary.lookup("acids").?);
    try std.testing.expectEqualStrings("\x83", dictionary.lookup("acorn").?);
    try std.testing.expectEqualStrings("\x84", dictionary.lookup("apple").?);
    for ([_][]const u8{ "", "ac", "acidic", "acidss", "acorns", "app", "apples", "z" }) |word|
        try std.testing.expectEqual(@as(?[]const u8, null), dictionary.lookup(word));

    var invalid = bytes[0..bytes.len].*;
    invalid[8 + header_table_bytes + 8 + 9] = 254;
    const malformed = try Dictionary.initCoded(&invalid);
    try std.testing.expectEqual(@as(?[]const u8, null), malformed.lookup("acids"));
    try std.testing.expectEqualStrings("\x84", malformed.lookup("apple").?);
}
