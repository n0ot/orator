//! Indexed text, ARPAbet, and character-echo pronunciation frontend.
const std = @import("std");
const builtin = @import("builtin");
const ovox = @import("ovox.zig");
const g2p = @import("g2p.zig");
const reading = @import("reading.zig");
const Voice = ovox.Voice;
const alloc = if (builtin.target.cpu.arch.isWasm()) std.heap.wasm_allocator else std.heap.smp_allocator;

pub const Span = extern struct { start: usize, end: usize, row: usize };
pub const Entry = extern struct { phone: u8, stress: u8 };
const names = [_][]const u8{ "SIL", "SP", "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH" };

pub fn open(bytes: [*]const u8, len: usize) ?*Voice {
    const v = alloc.create(Voice) catch return null;
    v.* = Voice.initFromBytes(alloc, bytes[0..len]) catch {
        alloc.destroy(v);
        return null;
    };
    return v;
}
pub fn close(v: *Voice) void {
    v.deinit();
    alloc.destroy(v);
}

pub fn setReadingFlags(v: *Voice, flags: u32) c_int {
    if (flags > 511) return -1;
    v.reading = reading.fromFlags(flags);
    return 0;
}

pub fn indexChar(v: *const Voice, scalar: u32, entries: [*]Entry, capacity: usize, marks: [*]Span, limit: usize, count: *usize) usize {
    count.* = 0;
    if (scalar > 0x10ffff) return 0;
    var bytes: [4]u8 = undefined;
    const len = std.unicode.utf8Encode(@intCast(scalar), &bytes) catch return 0;
    var copy = v.*;
    copy.reading.key_echo = true;
    if (scalar == 0) copy.reading.short_keys = true;
    return index(&copy, &bytes, len, entries, capacity, marks, limit, count);
}

pub fn index(v: *const Voice, input: [*]const u8, n: usize, entries: [*]Entry, capacity: usize, marks: [*]Span, limit: usize, count: *usize) usize {
    count.* = 0;
    if (capacity < 2 or !std.unicode.utf8ValidateSlice(input[0..n])) return 0;
    var spans: std.ArrayList(g2p.TokenSpan) = .empty;
    defer spans.deinit(alloc);
    var opening: ?bool = null;
    const phones = g2p.textToPhonemesIndexed(alloc, v, input[0..n], &opening, &spans) catch return 0;
    defer alloc.free(phones);
    if (phones.len == 0 or spans.items.len > limit) return 0;
    entries[0] = .{ .phone = 42, .stress = 0 };
    var m: usize = 0;
    var j: usize = 1;
    for (phones, 0..) |target, i| {
        const name = v.phonemeName(target.phoneme_id);
        var id: u8 = for (names, 0..) |label, k| {
            if (std.mem.eql(u8, name, label)) break @intCast(k);
        } else return 0;
        if (i == 0 and id == 0) continue;
        if (id <= 1) {
            if (i != 0 and phones[i - 1].pos_in_phrase >= 4) id = 44;
        } else if (target.pos_in_word <= 1 and j > 1) {
            if (j >= capacity) return 0;
            entries[j] = .{ .phone = 41, .stress = 0 };
            j += 1;
        }
        while (m < spans.items.len and spans.items[m].first_phone <= i) : (m += 1) {
            const span = spans.items[m];
            marks[m] = .{ .start = span.start_byte, .end = span.end_byte, .row = j };
        }
        if (j >= capacity) return 0;
        entries[j] = .{ .phone = id, .stress = target.stress };
        j += 1;
    }
    if (j >= capacity or m != spans.items.len) return 0;
    entries[j] = .{ .phone = 43, .stress = 0 };
    count.* = m;
    return j + 1;
}

// The public library's historical parser substitutes silence on an unknown
// symbol. Reject a malformed override here before any audio is requested.
fn explicitPhone(token: []const u8) ?Entry {
    const digit = token[token.len - 1];
    const stressed = digit >= '0' and digit <= '2';
    const symbol = if (stressed) token[0 .. token.len - 1] else token;
    for (names, 0..) |name, id| {
        if (std.ascii.eqlIgnoreCase(symbol, name)) {
            if (id <= 1 and stressed) return null;
            return .{ .phone = @intCast(id), .stress = if (stressed) digit - '0' else 0 };
        }
    }
    return null;
}

// Space-separated ARPAbet. A standalone | delimits words. Byte offsets refer
// to the ARPAbet source, so the same marker path works for direct phone input.
pub fn arpabet(input: [*]const u8, n: usize, entries: [*]Entry, capacity: usize, marks: [*]Span, limit: usize, count: *usize) usize {
    count.* = 0;
    if (capacity < 3) return 0;
    entries[0] = .{ .phone = 42, .stress = 0 };
    var it = std.mem.tokenizeAny(u8, input[0..n], " \t\n\r");
    var j: usize = 1;
    var m: usize = 0;
    var new = true;
    var spoken = false;
    while (it.next()) |token| {
        if (j >= capacity) return 0;
        if (std.mem.eql(u8, token, "|")) {
            if (!spoken) return 0;
            new = true;
            spoken = false;
            entries[j] = .{ .phone = 41, .stress = 0 };
        } else {
            const entry = explicitPhone(token) orelse return 0;
            const start = @intFromPtr(token.ptr) - @intFromPtr(input);
            if (new) {
                if (m >= limit) return 0;
                marks[m] = .{ .start = start, .end = start, .row = j };
                m += 1;
                new = false;
            }
            marks[m - 1].end = start + token.len;
            spoken = spoken or entry.phone > 1;
            entries[j] = entry;
        }
        j += 1;
    }
    if (!spoken or j >= capacity) return 0;
    if (entries[j - 1].phone != 0) {
        entries[j] = .{ .phone = 0, .stress = 0 };
        j += 1;
    }
    if (j >= capacity) return 0;
    entries[j] = .{ .phone = 43, .stress = 0 };
    count.* = m;
    return j + 1;
}

// A replacement is a complete sequence from student_index or student_arpabet.
// Reuse it for multiple occurrences. Only its lexical content is inserted.
// Overrides address sorted marker indices, allowing per-occurrence homographs.
const Override = extern struct {
    marker: usize,
    entries: [*]const Entry,
    len: usize,
};

fn lexical(sequence: []const Entry) ?[]const Entry {
    if (sequence.len < 4 or sequence[0].phone != 42 or sequence[sequence.len - 1].phone != 43 or sequence[sequence.len - 2].phone != 0) return null;
    const body = sequence[1 .. sequence.len - 2];
    var needs_phone = true;
    for (body) |entry| {
        if (entry.phone == 41) {
            if (needs_phone or entry.stress != 0) return null;
            needs_phone = true;
        } else {
            if (entry.phone < 2 or entry.phone >= 41 or entry.stress > 2) return null;
            needs_phone = false;
        }
    }
    return if (needs_phone) null else body;
}

// Source and destination arrays must be disjoint. Outputs are valid only on
// success. Retain punctuation, sentence framing, and every source mark.
pub fn replace(original: [*]const Entry, n: usize, spans: [*]const Span, m: usize, edits: [*]const Override, num: usize, dest: [*]Entry, capacity: usize, mapped: [*]Span, limit: usize) usize {
    if (n < 3 or m > limit or num > m or original[0].phone != 42 or original[n - 1].phone != 43) return 0;
    var at: usize = 0;
    var out: usize = 0;
    var edit: usize = 0;
    for (spans[0..m], 0..) |span, i| {
        if (span.row < at or span.row >= n - 1 or span.start >= span.end) return 0;
        const prefix = original[at..span.row];
        if (prefix.len > capacity - out) return 0;
        @memcpy(dest[out..][0..prefix.len], prefix);
        out += prefix.len;
        at = span.row;
        mapped[i] = .{ .start = span.start, .end = span.end, .row = out };
        if (edit == num or edits[edit].marker != i) continue;
        const replacement = edits[edit];
        const body = lexical(replacement.entries[0..replacement.len]) orelse return 0;
        const stop = if (i + 1 < m) spans[i + 1].row else n - 1;
        if (stop <= at or stop > n - 1 or original[at].phone < 2 or original[at].phone >= 41) return 0;
        // A following word's gap precedes its own marker. A final implicit
        // silence may have no marker at all. Preserve both outside the edit.
        at = stop;
        while (at > span.row and (original[at - 1].phone <= 1 or original[at - 1].phone >= 41)) at -= 1;
        if (body.len > capacity - out) return 0;
        @memcpy(dest[out..][0..body.len], body);
        out += body.len;
        edit += 1;
    }
    if (edit != num or n - at > capacity - out) return 0;
    @memcpy(dest[out..][0 .. n - at], original[at..n]);
    return out + n - at;
}

test "explicit phones preserve stress, byte offsets and separate word events" {
    const text = "  r EH1 D | DH IH0 S ";
    var x: [10]Entry = undefined;
    var spans: [2]Span = undefined;
    var count: usize = 0;
    const n = arpabet(text, text.len, &x, x.len, &spans, spans.len, &count);
    try std.testing.expectEqual(10, n);
    try std.testing.expectEqual(2, count);
    try std.testing.expectEqualStrings("r EH1 D", text[spans[0].start..spans[0].end]);
    try std.testing.expectEqualStrings("DH IH0 S", text[spans[1].start..spans[1].end]);
    try std.testing.expectEqual(5, spans[1].row);
    try std.testing.expectEqual(1, x[2].stress);
    try std.testing.expectEqual(41, x[4].phone);
    for (0..n) |cap| {
        try std.testing.expectEqual(0, arpabet(text, text.len, &x, cap, &spans, 2, &count));
        try std.testing.expectEqual(0, count);
    }
    for ([_][]const u8{ "", "ZZZ", "IY3", "HH |", "| HH", "SIL", "HH | | IY1" }) |bad| {
        try std.testing.expectEqual(0, arpabet(bad.ptr, bad.len, &x, x.len, &spans, 2, &count));
        try std.testing.expectEqual(0, count);
    }
}

test "adjacent overrides keep one source mark each and preserve closing silence" {
    const text = "EY1 | IY1";
    const replacement = "R EH1 D | S IY1";
    var src: [8]Entry = undefined;
    var body: [12]Entry = undefined;
    var out: [20]Entry = undefined;
    var spans: [2]Span = undefined;
    var mapped: [2]Span = undefined;
    var count: usize = 0;
    const n = arpabet(text, text.len, &src, src.len, &spans, 2, &count);
    const len = arpabet(replacement, replacement.len, &body, body.len, &mapped, 2, &count);
    var edits = [_]Override{ .{ .marker = 0, .entries = &body, .len = len }, .{ .marker = 1, .entries = &body, .len = len } };
    const size = replace(&src, n, &spans, 2, &edits, 2, &out, out.len, &mapped, 2);
    try std.testing.expectEqual(16, size);
    try std.testing.expectEqual(1, mapped[0].row);
    try std.testing.expectEqual(8, mapped[1].row);
    try std.testing.expectEqualStrings("IY1", text[mapped[1].start..mapped[1].end]);
    try std.testing.expectEqual(41, out[7].phone);
    try std.testing.expectEqual(0, out[size - 2].phone);
    try std.testing.expectEqual(43, out[size - 1].phone);
    for (0..size) |cap| try std.testing.expectEqual(0, replace(&src, n, &spans, 2, &edits, 2, &out, cap, &mapped, 2));
    edits[1].marker = 0;
    try std.testing.expectEqual(0, replace(&src, n, &spans, 2, &edits, 2, &out, out.len, &mapped, 2));
}
