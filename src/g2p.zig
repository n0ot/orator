//! Deterministic 4-layer English pronunciation frontend for Orator:
//! 1. Screen-reader text normalizer (numbers, decimals, camelCase, snake_case, symbols, single chars)
//! 2. Embedded sorted binary dictionary (CMUdict + modern lexicon)
//! 3. Morphological suffix/prefix decomposition + common homograph rules
//! 4. Character-context network, legacy CART trees and rule fallback

const std = @import("std");
const reading = @import("reading.zig");
const compound_data = @import("compound_data.zig");
const biblical_names = @import("biblical_names.zig");
const ovox = @import("ovox.zig");
const homograph = @import("homograph.zig");
const weak_words = @import("orator_options").klatt_weak_words;
const options = @import("orator_options");
const tag_commas = options.klatt_compact_comma or options.klatt_comma_rime or options.klatt_comma_cadence or options.klatt_comma_register;

pub const WeakVowel = enum { none, the, to, of, article_an, modal_can, copula_is, copula_was };
const CommaKind = enum { none, ordinary, connective };

pub const PhonemeTarget = struct {
    phoneme_id: u16,
    status_prefix: enum { none, command, state } = .none,
    space_after_press: bool = false,
    duration_phone_id: ?u16 = null,
    weak_vowel: if (weak_words != .none) WeakVowel else void =
        if (weak_words != .none) .none else {},
    trailing_ellipsis: bool = false,
    strong_clause_break: bool = false,
    comma: if (tag_commas) CommaKind else void = if (tag_commas) .none else {},
    and_coda: if (options.klatt_and_coda_join and !options.klatt_context_codas) bool else void =
        if (options.klatt_and_coda_join and !options.klatt_context_codas) false else {},
    spelled_context: if (options.klatt_context_codas) bool else void =
        if (options.klatt_context_codas) false else {},
    paragraph_after: bool = false,
    literal: bool = false,
    stress: u8, // 0=none, 1=primary, 2=secondary
    pos_in_word: u8, // 0=single, 1=initial, 2=medial, 3=final
    pos_in_phrase: u8, // 0=initial, 1=medial, 2=comma, 3=period, 4=yes/no or generic question, 5=wh-question
    is_content: bool = true, // false for function words (the, of, to, and, in...) -> natural de-accenting!
    repeated_word: bool = false,
};

/// A blank line separates paragraphs only when more text follows it.
pub fn paragraphBreakAfter(text: []const u8) bool {
    var newlines: u2 = 0;
    for (text) |char| {
        switch (char) {
            '\n' => newlines +|= 1,
            ' ', '\t', '\r' => {},
            else => return newlines >= 2,
        }
    }
    return false;
}

test "paragraph boundaries recognize blank lines and ignore trailing whitespace" {
    try std.testing.expect(paragraphBreakAfter("\n\nNext"));
    try std.testing.expect(paragraphBreakAfter(" \r\n \t\r\nNext"));
    try std.testing.expect(!paragraphBreakAfter("\nNext"));
    try std.testing.expect(!paragraphBreakAfter("\n\n \t"));
    try std.testing.expect(!paragraphBreakAfter(" Next\n\nOther"));
}

/// Binary dictionary lookup (sorted lowercase ASCII keys).
pub fn lookupDict(dict_blob: []const u8, word_lower: []const u8) ?[]const u8 {
    if (dict_blob.len < 4) return null;
    const count = std.mem.readInt(u32, dict_blob[0..4], .little);
    if (count == 0 or count > (dict_blob.len - 4) / 4) return null;
    const table_bytes: usize = 4 + @as(usize, count) * 4;
    const payload = dict_blob[table_bytes..];

    var lo: usize = 0;
    var hi: usize = count;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const off_pos = 4 + mid * 4;
        const off = std.mem.readInt(u32, dict_blob[off_pos..][0..4], .little);
        if (off >= payload.len) return null;
        const rest = payload[off..];
        const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
        const line = rest[0..nl];
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return null;
        const key = line[0..tab];
        switch (std.mem.order(u8, word_lower, key)) {
            .eq => return line[tab + 1 ..],
            .lt => hi = mid,
            .gt => lo = mid + 1,
        }
    }
    return null;
}

/// Borrow a pronunciation in the voice pack's dictionary representation.
pub fn lookupVoiceDict(voice: *const ovox.Voice, word: []const u8) ?[]const u8 {
    if (voice.front_dictionary) |dictionary| return dictionary.lookup(word);
    return lookupDict(voice.dict_blob, word);
}

/// Expand a v8 pronunciation into the single-phone encoding used by v5–v7.
/// Earlier dictionary formats are returned as stored.
pub fn expandDictionaryPron(voice: *const ovox.Voice, pron: []const u8, buffer: *[255]u8) error{InvalidPronunciation}![]const u8 {
    const pairs = voice.pronunciation_pairs orelse return pron;
    var end: usize = 0;
    for (pron) |code| {
        if (code >= 128) {
            if (end == buffer.len) return error.InvalidPronunciation;
            buffer[end] = code;
            end += 1;
        } else {
            const pair = pairs[2 * @as(usize, code) ..][0..2];
            if (pair[0] == 0 or end > buffer.len - 2) return error.InvalidPronunciation;
            buffer[end..][0..2].* = pair.*;
            end += 2;
        }
    }
    return buffer[0..end];
}

/// Parse space-separated ARPAbet string (e.g. "HH AH0 L OW1") into PhonemeTargets.
pub fn parseArpabet(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    arpabet: []const u8,
) ![]PhonemeTarget {
    var out: std.ArrayList(PhonemeTarget) = .empty;
    errdefer out.deinit(allocator);

    const sil_id = voice.findPhonemeId("SIL") orelse 0;
    try out.append(allocator, .{ .phoneme_id = sil_id, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 0 });

    var it = std.mem.tokenizeAny(u8, arpabet, " \t\r\n");
    while (it.next()) |tok| {
        if (tok.len == 0) continue;
        var base = tok;
        var stress: u8 = 0;
        const last = tok[tok.len - 1];
        if (last >= '0' and last <= '2') {
            stress = last - '0';
            base = tok[0 .. tok.len - 1];
        }
        const pid = voice.findPhonemeId(base) orelse sil_id;
        try out.append(allocator, .{
            .phoneme_id = pid,
            .literal = true,
            .stress = stress,
            .pos_in_word = 2,
            .pos_in_phrase = 1,
        });
    }
    try out.append(allocator, .{ .phoneme_id = sil_id, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 2 });
    return out.toOwnedSlice(allocator);
}

/// Convert UTF-8 English text into a sequence of PhonemeTargets.
pub fn textToPhonemes(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    text: []const u8,
) ![]PhonemeTarget {
    var opening: ?bool = null;
    return textToPhonemesContinued(allocator, voice, text, &opening);
}

// A bounded stream can split a sentence before its punctuation arrives.
// null marks a new sentence, while false records a non-wh opening.
pub fn textToPhonemesContinued(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    text: []const u8,
    opening: *?bool,
) ![]PhonemeTarget {
    return textToPhonemesIndexed(allocator, voice, text, opening, null);
}

pub const TokenSpan = struct {
    first_phone: usize,
    end_phone: usize,
    start_byte: usize,
    end_byte: usize,
};

pub const NumberPart = enum { none, decimal, currency, grouped, currency_grouped, separated };
pub const NumberContext = struct {
    leading: NumberPart = .none,
    trailing: NumberPart = .none,
};

const TypographyEdit = struct {
    start: usize,
    end: usize,
    original_start: usize,
    original_end: usize,
};

pub fn textToPhonemesIndexed(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    text: []const u8,
    opening: *?bool,
    tokens: ?*std.ArrayList(TokenSpan),
) ![]PhonemeTarget {
    return textToPhonemesIndexedContinuation(allocator, voice, text, opening, tokens, .{});
}

pub fn textToPhonemesIndexedContinuation(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    text: []const u8,
    opening: *?bool,
    tokens: ?*std.ArrayList(TokenSpan),
    number: NumberContext,
) ![]PhonemeTarget {
    // Resolve a single scalar before typography can replace quotes or dashes.
    if (voice.reading.key_echo and text.len != 0) {
        const key = if (text.len == 1) text else std.mem.trim(u8, text, " \t\r\n");
        if (key.len > 0 and key.len <= 4 and (std.unicode.utf8ByteSequenceLength(key[0]) catch 0) == key.len) {
            const cp = try std.unicode.utf8Decode(key);
            const start = @intFromPtr(key.ptr) - @intFromPtr(text.ptr);
            if (voice.reading.short_keys and (cp == '.' or cp == '!' or cp == '?')) {
                const label: []const u8 = switch (cp) {
                    '.' => "dot.",
                    '!' => "bang!",
                    else => "question?",
                };
                const phones = try parseText(allocator, voice, label, opening, null, &.{}, .{});
                errdefer allocator.free(phones);
                try recordToken(allocator, tokens, &.{}, 1, phones.len - 1, start, start + key.len);
                return phones;
            }
            const legacy_glyph = cp == 0x2013 or cp == 0x2014 or cp == 0x2026 or cp == 0x2212 or keyGlyph(key) != null;
            if (!legacy_glyph and (cp >= 128 or (voice.reading.short_keys and reading.keyName(key[0]) != null))) {
                var buf: [128]u8 = undefined;
                const name = if (cp < 128) reading.keyName(key[0]).? else reading.unicodeName(cp, &buf);
                var out: std.ArrayList(PhonemeTarget) = .empty;
                errdefer out.deinit(allocator);
                const sil = voice.findPhonemeId("SIL") orelse 0;
                try out.append(allocator, .{ .phoneme_id = sil, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 0 });
                var words = std.mem.tokenizeScalar(u8, name, ' ');
                while (words.next()) |word| {
                    const pron: ?[]const u8 = if (std.mem.eql(u8, word, "semi")) "S EH1 M IY0" else if (std.mem.eql(u8, word, "graav")) "G R AA1 V" else if (std.mem.eql(u8, word, "paren")) "P ER0 EH1 N" else if (std.mem.eql(u8, word, "carat")) "K AE1 R AH0 T" else if (word.len == 1) letterPronunciation(word[0]) else null;
                    if (pron) |seq| try appendPronString(allocator, voice, &out, seq, out.items.len == 1) else if (std.mem.indexOfNone(u8, word, "0123456789") == null) try appendDigits(allocator, voice, &out, word, out.items.len == 1) else try appendWordPhonemes(allocator, voice, &out, word, out.items.len == 1, "");
                }
                try recordToken(allocator, tokens, &.{}, 1, out.items.len, start, start + key.len);
                try out.append(allocator, .{ .phoneme_id = sil, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 2 });
                return out.toOwnedSlice(allocator);
            }
        }
    }
    var edits: std.ArrayList(TypographyEdit) = .empty;
    defer edits.deinit(allocator);
    const canonical = try normalizeTypography(allocator, text, if (tokens != null) &edits else null);
    defer if (canonical) |bytes| allocator.free(bytes);
    return parseText(allocator, voice, canonical orelse text, opening, tokens, edits.items, number);
}

fn sourceByte(edits: []const TypographyEdit, offset: usize, end: bool) usize {
    var normalized: usize = 0;
    var original: usize = 0;
    for (edits) |edit| {
        if (offset < edit.start or (end and offset == edit.start)) break;
        if (offset < edit.end) return if (end) edit.original_end else edit.original_start;
        normalized = edit.end;
        original = edit.original_end;
    }
    return original + (offset - normalized);
}

fn recordToken(allocator: std.mem.Allocator, tokens: ?*std.ArrayList(TokenSpan), edits: []const TypographyEdit, first: usize, end: usize, start_byte: usize, end_byte: usize) !void {
    if (tokens) |out| if (end > first) {
        const start = sourceByte(edits, start_byte, false);
        const finish = sourceByte(edits, end_byte, true);
        // Typography can expand one source glyph into multiple spoken words.
        if (out.items.len > 0) {
            const last = &out.items[out.items.len - 1];
            if (last.start_byte == start and last.end_byte == finish) {
                last.end_phone = end;
                return;
            }
        }
        try out.append(allocator, .{ .first_phone = first, .end_phone = end, .start_byte = start, .end_byte = finish });
    };
}

// Preserve source offsets for indexed streams. Ordinary ASCII needs no edit list.
fn normalizeTypography(allocator: std.mem.Allocator, text: []const u8, edits: ?*std.ArrayList(TypographyEdit)) !?[]u8 {
    var normalized: std.ArrayList(u8) = .empty;
    defer normalized.deinit(allocator);
    var copied: usize = 0;
    var pos: usize = 0;
    var key_name: ?[]const u8 = null;
    while (std.mem.indexOfScalarPos(u8, text, pos, 0xe2)) |i| {
        pos = i + 1;
        if (text.len - i < 3) break;
        const is_ellipsis = std.mem.startsWith(u8, text[i..], "…");
        const replacement: []const u8 = if (is_ellipsis)
            "..."
        else if (std.mem.startsWith(u8, text[i..], "−"))
            "-"
        else if (text[i + 1] == 0x80) switch (text[i + 2]) {
            0x98, 0x99 => "'",
            0x9c, 0x9d => "\"",
            0x93 => enDashReplacement(text, i),
            0x94 => ", ",
            else => continue,
        } else continue;
        if (is_ellipsis or i == 0 or std.ascii.isWhitespace(text[i - 1])) {
            const key = std.mem.trim(u8, text, " \t\r\n");
            if (std.mem.eql(u8, key, "…")) key_name = "ellipsis";
            if (std.mem.eql(u8, key, "−")) key_name = "minus";
            if (std.mem.eql(u8, key, "—")) key_name = "em dash";
            if (std.mem.eql(u8, key, "–")) key_name = "en dash";
        }
        if (key_name) |name| {
            if (edits) |list| try list.append(allocator, .{ .start = 0, .end = name.len, .original_start = i, .original_end = i + 3 });
            return try allocator.dupe(u8, name);
        }
        try normalized.appendSlice(allocator, text[copied..i]);
        const start = normalized.items.len;
        try normalized.appendSlice(allocator, replacement);
        pos = i + 3;
        if (edits) |list| try list.append(allocator, .{ .start = start, .end = normalized.items.len, .original_start = i, .original_end = pos });
        copied = pos;
    }
    if (copied == 0) return null;
    try normalized.appendSlice(allocator, text[copied..]);
    return try normalized.toOwnedSlice(allocator);
}

fn enDashReplacement(text: []const u8, i: usize) []const u8 {
    const before = std.mem.trimEnd(u8, text[0..i], " \t");
    const after = std.mem.trimStart(u8, text[i + "–".len ..], " \t");
    if (before.len > 0 and after.len > 0 and
        std.ascii.isDigit(before[before.len - 1]) and std.ascii.isDigit(after[0])) return " to ";
    if (before.len < i or after.len < text.len - i - "–".len) return ", ";
    return "-";
}

fn parseText(allocator: std.mem.Allocator, voice: *const ovox.Voice, text: []const u8, opening: *?bool, tokens: ?*std.ArrayList(TokenSpan), edits: []const TypographyEdit, number: NumberContext) ![]PhonemeTarget {
    var out: std.ArrayList(PhonemeTarget) = .empty;
    errdefer out.deinit(allocator);

    const sil_id = voice.findPhonemeId("SIL") orelse 0;
    const sp_id = voice.findPhonemeId("SP") orelse sil_id;

    try out.append(allocator, .{ .phoneme_id = sil_id, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 0 });

    // Single-character screen-reader keystroke echo shortcut
    const key = if (text.len == 1) text else std.mem.trim(u8, text, " \t\r\n");
    if (voice.reading.key_echo and key.len == 1) {
        const ch = key[0];
        if (letterPronunciation(ch)) |pron| {
            try appendPronString(allocator, voice, &out, pron, true);
            const start = @intFromPtr(key.ptr) - @intFromPtr(text.ptr);
            try recordToken(allocator, tokens, edits, 1, out.items.len, start, start + key.len);
            try out.append(allocator, .{ .phoneme_id = sil_id, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 2 });
            return out.toOwnedSlice(allocator);
        }
        if (singleCharName(ch)) |name| {
            var words = std.mem.tokenizeScalar(u8, name, ' ');
            var first = true;
            while (words.next()) |word| {
                try appendWordPhonemes(allocator, voice, &out, word, first, "");
                first = false;
            }
            const start = @intFromPtr(key.ptr) - @intFromPtr(text.ptr);
            try recordToken(allocator, tokens, edits, 1, out.items.len, start, start + key.len);
            try out.append(allocator, .{ .phoneme_id = sil_id, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 2 });
            return out.toOwnedSlice(allocator);
        }
    }

    var i: usize = 0;
    var word_buf: [128]u8 = undefined;
    var prev_word_buf: [64]u8 = undefined;
    var prev_word_len: usize = 0;
    var words_in_phrase: usize = 0;
    var starts_with_wh_word = opening.*;
    var weak_vowel: ?usize = null;

    var token_start: usize = 0;
    var first_phone = out.items.len;
    while (i < text.len) {
        try recordToken(allocator, tokens, edits, first_phone, out.items.len, token_start, i);
        token_start = i;
        first_phone = out.items.len;
        const pending = weak_vowel;
        defer {
            if (pending) |index| {
                if (index + 1 < out.items.len) {
                    resolveWeakVowel(voice, &out.items[index], out.items[index + 1].phoneme_id);
                    if (weak_vowel == index) weak_vowel = null;
                }
            }
        }
        const c = text[i];
        if (i == 0 and (number.leading == .grouped or number.leading == .currency_grouped)) {
            const grouped_end = scanCommaTriplets(text, 0).end;
            if (number.leading == .currency_grouped) {
                i = try appendDollarAmount(allocator, voice, &out, text, 1, true, number.trailing, grouped_end);
            } else {
                try appendGroupedDigits(allocator, voice, &out, text[1..grouped_end], true);
                i = grouped_end;
            }
            words_in_phrase += 1;
            continue;
        }
        if (c >= 0x80) {
            if (voice.reading.currency) {
                if (currencyStart(text, i)) |cur| {
                    i += cur.symbol_len;
                    if (text[i] == '-' or text[i] == '+') {
                        try appendWordPhonemes(allocator, voice, &out, if (text[i] == '-') "minus" else "plus", words_in_phrase == 0, "");
                        words_in_phrase += 1;
                        i += 1;
                    }
                    i = try appendCurrencyAmount(allocator, voice, &out, text, i, words_in_phrase == 0, number.trailing, null, cur);
                    words_in_phrase += 1;
                    prev_word_len = 0;
                    continue;
                }
            }
            if (keyGlyph(text[i..])) |glyph| {
                var words = std.mem.tokenizeScalar(u8, glyph.name, ' ');
                while (words.next()) |word| {
                    try appendWordPhonemes(allocator, voice, &out, word, words_in_phrase == 0, "");
                    words_in_phrase += 1;
                }
                prev_word_len = 0;
                i += glyph.symbol.len;
                continue;
            }
        }
        if (isShortcutTerminal(text, i)) {
            if (letterPronunciation(c)) |pron| {
                try appendPronString(allocator, voice, &out, pron, words_in_phrase == 0);
            } else if (singleCharName(c)) |name| {
                var words = std.mem.tokenizeScalar(u8, name, ' ');
                while (words.next()) |word| {
                    try appendWordPhonemes(allocator, voice, &out, word, false, "");
                }
            }
            words_in_phrase += 1;
            prev_word_len = 0;
            i += 1;
            continue;
        }
        if (std.ascii.isWhitespace(c)) {
            const last = &out.items[out.items.len - 1];
            if (c == '\n' and last.pos_in_phrase >= 3 and last.phoneme_id == sil_id and paragraphBreakAfter(text[i..]))
                last.paragraph_after = true;
            i += 1;
            continue;
        }
        // ASCII hyphen between digits in year ranges (1922-1992) or verse/page
        // ranges (20:1-17) is spoken as "to". Keep phone numbers and IDs intact.
        if (c == '-' and i > 0 and i + 1 < text.len and std.ascii.isDigit(text[i - 1]) and std.ascii.isDigit(text[i + 1]) and isNumericRangeHyphen(text, i)) {
            try appendWordPhonemes(allocator, voice, &out, "to", words_in_phrase == 0, "");
            words_in_phrase += 1;
            prev_word_len = 0;
            i += 1;
            continue;
        }
        // A leading sign belongs to a numeric token. Hyphens inside words
        // and between numbers retain their existing separator behavior.
        if ((c == '-' or c == '+') and (numberBoundary(text, i) or isExponentSign(text, i)) and i + 1 < text.len and
            (std.ascii.isDigit(text[i + 1]) or isDecimalPoint(text, i + 1) or currencyStart(text, i + 1) != null))
        {
            try appendWordPhonemes(allocator, voice, &out, if (c == '-') "minus" else "plus", words_in_phrase == 0, "");
            words_in_phrase += 1;
            prev_word_len = 0;
            i += 1;
            continue;
        }
        // Sentence-ending punctuation (3 = declarative fall, 4 = question rise)
        const hesitation_end = if (c == '.') hesitationEnd(text, i) else null;
        if ((c == '.' or c == '!' or c == '?') and hesitation_end == null) {
            if (isDecimalPoint(text, i)) {
                try appendWordPhonemes(allocator, voice, &out, "point", words_in_phrase == 0, "");
                i += 1;
                const start = i;
                while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
                try appendDigits(allocator, voice, &out, text[start..i], false);
                if (try appendNumericUnit(allocator, voice, &out, text, i, false)) |unit_end| i = unit_end;
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            if (c == '.' and i > 0 and i + 1 < text.len and std.ascii.isAlphanumeric(text[i - 1]) and std.ascii.isAlphabetic(text[i + 1])) {
                try appendWordPhonemes(allocator, voice, &out, "dot", words_in_phrase == 0, "");
                words_in_phrase += 1;
                prev_word_len = 0;
                i += 1;
                continue;
            }
            const end = sentenceMarksEnd(text, i);
            if (words_in_phrase > 0) {
                const question_tag: u8 = if (starts_with_wh_word orelse false) 5 else 4;
                const phrase_tag: u8 = if (std.mem.indexOfScalar(u8, text[i..end], '?') != null) question_tag else 3;
                // Mark last few phones of the final word for smooth sentence-final cadence
                var back: usize = out.items.len;
                var tagged: usize = 0;
                while (back > 0 and tagged < 4) : (tagged += 1) {
                    back -= 1;
                    if (voice.phoneme(out.items[back].phoneme_id).isSilence()) break;
                    out.items[back].pos_in_phrase = phrase_tag;
                }
                try out.append(allocator, .{
                    .phoneme_id = sil_id,
                    .stress = 0,
                    .pos_in_word = 0,
                    .pos_in_phrase = phrase_tag,
                    .trailing_ellipsis = std.mem.eql(u8, text[i..end], "..."),
                });
                words_in_phrase = 0;
                starts_with_wh_word = null;
                prev_word_len = 0;
            }
            i = end;
            continue;
        }
        if (c == ',' or c == ';' or c == ':' or hesitation_end != null) {
            if (words_in_phrase > 0) {
                var back: usize = out.items.len;
                var tagged: usize = 0;
                while (back > 0 and tagged < 3) : (tagged += 1) {
                    back -= 1;
                    if (voice.phoneme(out.items[back].phoneme_id).isSilence()) break;
                    out.items[back].pos_in_phrase = 2; // continuation rise
                }
                try out.append(allocator, .{
                    .phoneme_id = sp_id,
                    .stress = 0,
                    .pos_in_word = 0,
                    .pos_in_phrase = 2,
                    .strong_clause_break = c == ';' or c == ':',
                    .comma = if (tag_commas) blk: {
                        if (c != ',' and hesitation_end == null) break :blk .none;
                        const next = followingWord(text[(hesitation_end orelse (i + 1))..]);
                        const linkers: []const []const u8 = &.{ "and", "but", "or", "for", "so", "yet", "then", "because", "though", "although", "while", "when", "which", "who", "as" };
                        break :blk if (wordAmong(next, linkers)) .connective else .ordinary;
                    } else {},
                });
            }
            i = hesitation_end orelse (i + 1);
            continue;
        }
        // Underscore splits snake_case identifiers cleanly
        if (c == '_') {
            i += 1;
            continue;
        }
        if (voice.reading.currency) {
            if (currencyStart(text, i)) |cur| {
                i += cur.symbol_len;
                if (text[i] == '-' or text[i] == '+') {
                    try appendWordPhonemes(allocator, voice, &out, if (text[i] == '-') "minus" else "plus", words_in_phrase == 0, "");
                    words_in_phrase += 1;
                    i += 1;
                }
                i = try appendCurrencyAmount(allocator, voice, &out, text, i, words_in_phrase == 0, number.trailing, null, cur);
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
        }
        // Common symbols
        if (c == '%' or c == '&' or c == '@' or c == '$' or c == '/' or c == '+') {
            const sym_word: []const u8 = switch (c) {
                '%' => "percent",
                '&' => "and",
                '@' => "at",
                '$' => "dollar",
                '/' => "slash",
                '+' => "plus",
                else => "",
            };
            try appendWordPhonemes(allocator, voice, &out, sym_word, words_in_phrase == 0, prev_word_buf[0..prev_word_len]);
            words_in_phrase += 1;
            i += 1;
            continue;
        }
        // Numbers
        if (std.ascii.isDigit(c)) {
            const start = i;
            while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {}
            if (start == 0 and (number.leading == .decimal or number.leading == .currency)) {
                // A long decimal's last chunk may contain only a few digits.
                try appendDigits(allocator, voice, &out, text[start..i], false);
                if (number.leading == .currency and (i < text.len or number.trailing != .currency)) {
                    i = try appendCurrencyUnits(allocator, voice, &out, text, i, currencyScale(text[i..]), false);
                }
                words_in_phrase += 1;
                continue;
            }
            const pref = voice.reading;
            const boundary = numberBoundary(text, start);
            if (pref.dates and boundary) {
                if (reading.date(text[start..])) |dt| {
                    try appendWordPhonemes(allocator, voice, &out, reading.months[dt.month - 1], words_in_phrase == 0, "");
                    try appendUnder1000(allocator, voice, &out, dt.day, false, true);
                    if (pref.years) try appendYear(allocator, voice, &out, dt.year, false) else {
                        var year_buf: [4]u8 = undefined;
                        try appendInteger(allocator, voice, &out, try std.fmt.bufPrint(&year_buf, "{d}", .{dt.year}), false, false);
                    }
                    i = start + dt.end;
                    words_in_phrase += 1;
                    prev_word_len = 0;
                    continue;
                }
                if (reading.monthId(prev_word_buf[0..prev_word_len])) |month| {
                    if (i - start <= 2 and (i == text.len or !std.ascii.isAlphanumeric(text[i]))) {
                        const day = try std.fmt.parseInt(u8, text[start..i], 10);
                        if (reading.validDay(2000, month, day)) {
                            try appendUnder1000(allocator, voice, &out, day, words_in_phrase == 0, true);
                            words_in_phrase += 1;
                            prev_word_len = 0;
                            continue;
                        }
                    }
                }
            }
            if (pref.clocks and boundary and i - start <= 2 and std.mem.startsWith(u8, text[i..], ":00") and (i + 3 == text.len or !std.ascii.isAlphanumeric(text[i + 3]) and text[i + 3] != ':') and clockWithMeridiem(text, start, i) == null) {
                const hour = try std.fmt.parseInt(u8, text[start..i], 10);
                if (hour >= 1 and hour <= 12) {
                    try appendUnder1000(allocator, voice, &out, hour, words_in_phrase == 0, false);
                    try appendPronString(allocator, voice, &out, "AH0 K L AA1 K", false);
                    i += 3;
                    words_in_phrase += 1;
                    prev_word_len = 0;
                    continue;
                }
            }
            if (if (pref.clocks) clockWithMeridiem(text, start, i) else null) |clock| {
                try appendUnder1000(allocator, voice, &out, clock.hour, words_in_phrase == 0, false);
                if (clock.minute > 0) {
                    if (clock.minute < 10) try appendWordPhonemes(allocator, voice, &out, "oh", false, "");
                    try appendUnder1000(allocator, voice, &out, clock.minute, false, false);
                }
                try appendPronString(allocator, voice, &out, if (clock.pm) "P IY1" else "EY1", false);
                try appendPronString(allocator, voice, &out, "EH1 M", false);
                i = clock.end;
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            const end = numberIntegerEnd(text, start, i, number);
            const ordinal = pref.ordinals and hasOrdinalSuffix(text, start, end);
            const num_start_phone = out.items.len;
            const singular_one = std.mem.eql(u8, text[start..end], "1");
            const decade_tail: usize = blk: {
                if (ordinal or pref.digits or end != i) break :blk 0;
                const dlen = i - start;
                const has_s = i < text.len and text[i] == 's' and (i + 1 == text.len or !std.ascii.isAlphanumeric(text[i + 1]));
                const has_pos_s = i + 1 < text.len and text[i] == '\'' and text[i + 1] == 's' and (i + 2 == text.len or !std.ascii.isAlphanumeric(text[i + 2]));
                if (!has_s and !has_pos_s) break :blk 0;
                const tail_len: usize = if (has_pos_s) 2 else 1;
                if (dlen == 4 and text[i - 1] == '0' and (text[start] == '1' or (text[start] == '2' and text[start + 1] == '0'))) break :blk tail_len;
                if (dlen == 2 and text[i - 1] == '0' and text[start] >= '2' and text[start] <= '9') {
                    // Require a decade/age cue or leading apostrophe ('70s) so durations like "timeout 30s" stay untouched.
                    const led_apos = start > 0 and text[start - 1] == '\'';
                    var pref_d = text[0..start];
                    const prev_d = takePrecedingWord(&pref_d);
                    if (led_apos or wordAmong(prev_d, &.{ "the", "early", "mid", "late", "my", "your", "his", "her", "their", "our", "roaring", "swinging" }))
                        break :blk tail_len;
                }
                if (has_pos_s or (has_s and start >= 2 and text[start - 1] == '-' and std.ascii.isAlphabetic(text[start - 2]))) break :blk tail_len;
                break :blk 0;
            };
            if (!ordinal and pref.digits) {
                try appendGroupedDigits(allocator, voice, &out, text[start..end], words_in_phrase == 0);
                i = end;
            } else if (decade_tail > 0) {
                if (pref.years and i - start == 4 and text[i - 1] == '0' and (text[start] == '1' or (text[start] == '2' and text[start + 1] == '0'))) {
                    try appendYear(allocator, voice, &out, try std.fmt.parseInt(u16, text[start..i], 10), words_in_phrase == 0);
                } else {
                    try appendNumberPhonemes(allocator, voice, &out, text[start..i], words_in_phrase == 0);
                }
                if (out.items.len > num_start_phone)
                    try appendInflectedEnding(allocator, voice, &out, num_start_phone, "s", "Z", false);
                i += decade_tail;
            } else if (!ordinal and pref.years and (boundary or (start > 0 and text[start - 1] == '-')) and i == end and i - start == 4 and (i == text.len or !std.ascii.isAlphanumeric(text[i])) and reading.yearContext(text[0..start], text[i..]) and blk: {
                const yr = std.fmt.parseInt(u16, text[start..i], 10) catch break :blk false;
                break :blk yr >= 1000 and yr <= 2199;
            }) {
                try appendYear(allocator, voice, &out, try std.fmt.parseInt(u16, text[start..i], 10), words_in_phrase == 0);
            } else if (end > i or ordinal) {
                try appendInteger(allocator, voice, &out, text[start..end], words_in_phrase == 0, ordinal);
                i = if (ordinal) end + 2 else end;
            } else {
                try appendNumberPhonemes(allocator, voice, &out, text[start..i], words_in_phrase == 0);
            }
            if (!ordinal and decade_tail == 0 and !(i < text.len and isDecimalPoint(text, i))) {
                if (try appendNumericUnit(allocator, voice, &out, text, i, singular_one)) |unit_end| i = unit_end;
            }
            words_in_phrase += 1;
            prev_word_len = 0;
            continue;
        }
        // Alphabetic words (with camelCase splitting and apostrophe support)
        if (std.ascii.isAlphabetic(c)) {
            // Dotted initialisms (A.I., U.S., U.K.'s, e.g., i.e., p.m., a.m.)
            if (try appendDottedInitialism(allocator, voice, &out, text, i, words_in_phrase == 0)) |dot_end| {
                i = dot_end;
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            const start = i;
            i += 1;
            while (i < text.len and (std.ascii.isAlphabetic(text[i]) or text[i] == '\'')) {
                if (identifierBoundary(text, i)) break;
                i += 1;
            }
            const raw_word = text[start..i];
            const len = @min(raw_word.len, word_buf.len);
            var all_upper = raw_word.len >= 2 and raw_word.len <= 4;
            for (0..len) |k| {
                if (!std.ascii.isUpper(raw_word[k])) all_upper = false;
                word_buf[k] = std.ascii.toLower(raw_word[k]);
            }
            const typed_word = word_buf[0..len];
            if (words_in_phrase == 0 and starts_with_wh_word == null and voice.acoustic_model != null)
                starts_with_wh_word = isWhOpening(typed_word);
            if (voice.reading.clocks and std.mem.eql(u8, typed_word, "o'clock")) {
                try appendPronString(allocator, voice, &out, "AH0 K L AA1 K", words_in_phrase == 0);
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            // Roman numerals (Vatican II, John Paul II, Leo XIII, Part I-II, Session VI)
            if (parseRomanInContext(raw_word, prev_word_buf[0..prev_word_len], text[0..start], text[i..])) |roman| {
                if (roman.regnal) {
                    try appendWordPhonemes(allocator, voice, &out, "the", words_in_phrase == 0, "");
                    try appendUnder1000(allocator, voice, &out, roman.value, false, true);
                } else {
                    try appendUnder1000(allocator, voice, &out, roman.value, words_in_phrase == 0, false);
                }
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            // Prefix "re-" / "reIndex" is R IY1, not the musical note "re" (R EY1).
            if (std.mem.eql(u8, typed_word, "re") and i < text.len and
                ((text[i] == '-' and i + 1 < text.len and std.ascii.isAlphabetic(text[i + 1])) or std.ascii.isUpper(text[i])))
            {
                try appendPronString(allocator, voice, &out, "R IY1", words_in_phrase == 0);
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            // Two-letter filename/domain extensions after a single dot (.sh, .ai, .io, .rs, .py, .js, .ts, .db, .gz)
            if (start > 0 and text[start - 1] == '.' and !(start >= 2 and text[start - 2] == '.') and typed_word.len == 2 and
                (i == text.len or !std.ascii.isAlphanumeric(text[i])) and
                wordAmong(typed_word, &.{ "sh", "ai", "io", "rs", "py", "js", "ts", "db", "gz", "rb", "pl", "md", "so", "xz" }))
            {
                for (typed_word, 0..) |ch, k| {
                    if (letterPronunciation(ch)) |pron|
                        try appendPronString(allocator, voice, &out, pron, words_in_phrase == 0 and k == 0);
                }
                words_in_phrase += 1;
                prev_word_len = 0;
                continue;
            }
            const bible_book = if (voice.reading.abbreviations and reading.startsWithChapterVerse(text[i..]) and
                (!std.mem.eql(u8, raw_word, "Is") or isIsaiahCitationContext(text[0..start], i < text.len and text[i] == '.')))
                reading.bibleBook(raw_word)
            else
                null;
            if (bible_book != null and i < text.len and text[i] == '.') i += 1;
            const struct_abbrev = if (bible_book == null and voice.reading.abbreviations and i < text.len and text[i] == '.')
                reading.structuralAbbrev(raw_word, text[i + 1 ..])
            else
                null;
            if (struct_abbrev != null) i += 1;
            const bare_month = if (bible_book == null and struct_abbrev == null and voice.reading.dates)
                bareMonthOrWeekday(raw_word, typed_word, text[0..start], text[i..])
            else
                null;
            const month_title = if (bible_book == null and struct_abbrev == null and bare_month == null and voice.reading.dates and reading.monthId(typed_word) != null) titleAtPeriod(text, i) else null;
            const title = bible_book orelse struct_abbrev orelse bare_month orelse month_title orelse if (voice.reading.abbreviations) reading.abbreviation(text, i) else null;
            if (bible_book == null and struct_abbrev == null and bare_month == null and title != null and i + 1 < text.len and !std.mem.eql(u8, title.?, "street") and !std.mem.eql(u8, title.?, "drive")) i += 1;
            const w_lower = title orelse keyAlias(typed_word) orelse typed_word;
            const initialism_stem: ?[]const u8 = blk: {
                if (raw_word.len > 7 or title != null) break :blk null;
                if (raw_word.len < 3 or raw_word[raw_word.len - 1] != 's') break :blk null;
                const stem = possessiveStem(typed_word) orelse typed_word[0 .. typed_word.len - 1];
                if (stem.len < 2 or stem.len > 5) break :blk null;
                for (raw_word[0..stem.len]) |ch| {
                    if (!std.ascii.isUpper(ch)) break :blk null;
                }
                if (lookupVoiceDict(voice, typed_word) != null and !isAlwaysInitialism(raw_word[0..stem.len], text[i..])) break :blk null;
                if (isPronounceableAcronym(raw_word[0..stem.len])) break :blk null;
                break :blk stem;
            };
            const spelled = initialism_stem orelse w_lower;
            const consonant_initialism = w_lower.len == len and title == null and
                isConsonantRun(spelled) and lookupVoiceDict(voice, spelled) == null;

            // Some initialisms also have lowercase dictionary pronunciations.
            if (consonant_initialism or (w_lower.len == len and (all_upper or initialism_stem != null) and
                !isPronounceableAcronym(raw_word[0..spelled.len]) and
                (isAlwaysInitialism(raw_word[0..spelled.len], text[i..]) or isLabelInitialism(raw_word[0..spelled.len], text[0..start], text[i..]) or lookupVoiceDict(voice, spelled) == null)))
            {
                var letter_start = out.items.len;
                for (spelled, 0..) |ch, k| {
                    if (letterPronunciation(ch)) |pron| {
                        letter_start = out.items.len;
                        try appendPronString(allocator, voice, &out, pron, words_in_phrase == 0 and k == 0);
                    }
                }
                if (initialism_stem != null)
                    try appendInflectedEnding(allocator, voice, &out, letter_start, "s", "Z", false);
            } else {
                const first_word_phone = out.items.len;
                const previous = prev_word_buf[0..prev_word_len];
                const in_identifier = start > 0 and (text[start - 1] == '_' or std.ascii.isAlphabetic(text[start - 1]));
                const camel_a_pron: ?[]const u8 = if (in_identifier and std.mem.eql(u8, raw_word, "A")) "EY1" else if (raw_word.len == 1 and (raw_word[0] == 'a' or raw_word[0] == 'A') and i < text.len and text[i] == '.' and (i + 1 == text.len or std.ascii.isWhitespace(text[i + 1]))) "EY1" else null;
                const read_pron = if (in_identifier) null else readInContext(w_lower, text[0..start], text[i..]);
                const update_pron = if (in_identifier) null else updateAfterNounCue(w_lower, text[0..start]);
                const job_pron = if (in_identifier) null else jobInContext(raw_word, text[0..start], text[i..]);
                const polish_pron = if (in_identifier) null else polishInContext(raw_word, text[0..start], text[i..]);
                const local_pron = camel_a_pron orelse namedLetter(raw_word, text[0..start], text[i..]) orelse job_pron orelse polish_pron orelse read_pron orelse update_pron orelse
                    finalAuxiliary(w_lower, previous, text[i..]);
                const joins_identifier = i < text.len and (text[i] == '_' or std.ascii.isAlphanumeric(text[i]));
                const pronounced = local_pron orelse if (!in_identifier and !joins_identifier and w_lower.len == len) blk: {
                    const role = homographRole(w_lower, raw_word, text[0..start], text[i..]);
                    break :blk if (!all_upper or role != null)
                        homograph.predict(w_lower, text[0..start], text[i..], role)
                    else
                        null;
                } else null;
                const inflected_pron = if (pronounced == null and !in_identifier and !joins_identifier and w_lower.len == len and !all_upper)
                    homograph.predictInflected(w_lower, text[0..start], text[i..])
                else
                    null;
                const bible_book_enc = if (pronounced == null and inflected_pron == null and bible_book != null)
                    biblical_names.lookup(w_lower)
                else
                    null;
                if (pronounced) |pron| {
                    try appendPronString(allocator, voice, &out, pron, words_in_phrase == 0);
                } else if (inflected_pron) |infl| {
                    try appendPronString(allocator, voice, &out, infl.stem, words_in_phrase == 0);
                    if (out.items.len > first_word_phone)
                        try appendInflectedEnding(allocator, voice, &out, first_word_phone, infl.suffix, "Z", false);
                } else if (bible_book_enc != null and try appendBiblicalEncoded(allocator, voice, &out, bible_book_enc.?, words_in_phrase == 0)) {
                    // Expanded Bible book abbreviation resolved via biblical_names.bin (e.g. Sir -> Sirach)
                } else if (!in_identifier and !joins_identifier and w_lower.len == len and try appendBiblicalProper(allocator, voice, &out, raw_word, w_lower, words_in_phrase == 0)) {
                    // Resolved from capitalized biblical/classical proper-name table
                } else {
                    try appendWordPhonemes(allocator, voice, &out, w_lower, words_in_phrase == 0, prev_word_buf[0..prev_word_len]);
                }
                if (out.items.len > first_word_phone) {
                    if (weak_words != .none and !all_upper and !in_identifier and !joins_identifier and pronounced == null)
                        tagWeakVowel(voice, out.items[first_word_phone..], w_lower, previous, text[i..]);
                    const last = out.items.len - 1;
                    if (all_upper or in_identifier or joins_identifier) {
                        if (options.klatt_context_codas) {
                            for (out.items[first_word_phone..]) |*phone| phone.spelled_context = true;
                        } else if (options.klatt_and_coda_join) {
                            out.items[last].and_coda = false;
                        }
                    }
                    const vowel = voice.phonemeName(out.items[last].phoneme_id);
                    if ((std.mem.eql(u8, w_lower, "the") and std.mem.eql(u8, vowel, "AH")) or
                        (!all_upper and std.mem.eql(u8, w_lower, "to") and std.mem.eql(u8, vowel, "UW")))
                    {
                        weak_vowel = last;
                    }
                }
            }
            words_in_phrase += 1;
            prev_word_len = @min(w_lower.len, prev_word_buf.len);
            @memcpy(prev_word_buf[0..prev_word_len], w_lower[0..prev_word_len]);
            continue;
        }
        i += 1;
    }

    try recordToken(allocator, tokens, edits, first_phone, out.items.len, token_start, i);
    opening.* = if (words_in_phrase > 0) starts_with_wh_word orelse false else null;
    if (out.items.len > 1) {
        const last = &out.items[out.items.len - 1];
        // Standalone UI labels often have no punctuation. Give the final
        // spoken phone a closing cadence. Streaming clears this marker when
        // the end is only an internal planning boundary.
        last.pos_in_phrase = if (voice.acoustic_model != null and !voice.phoneme(last.phoneme_id).isSilence()) 3 else 2;
    }
    if (out.items.len == 0 or out.items[out.items.len - 1].phoneme_id != sil_id) {
        try out.append(allocator, .{ .phoneme_id = sil_id, .stress = 0, .pos_in_word = 0, .pos_in_phrase = 2 });
    }
    return out.toOwnedSlice(allocator);
}

// Use the next spoken onset, including expanded numbers and letter names.
// Keep the original prosodic timing and leave phrase-final forms alone.
fn resolveWeakVowel(voice: *const ovox.Voice, vowel: *PhonemeTarget, following_id: u16) void {
    const following = voice.phoneme(following_id);
    if (following.isSilence()) return;
    const name: []const u8 = if (std.mem.eql(u8, voice.phonemeName(vowel.phoneme_id), "UW"))
        (if (following.isVowel()) "UH" else "AH")
    else if (following.isVowel())
        "IY"
    else
        return;
    if (voice.findPhonemeId(name)) |id| {
        vowel.duration_phone_id = vowel.phoneme_id;
        vowel.phoneme_id = id;
    }
}

fn isConsonantRun(word: []const u8) bool {
    if (word.len < 2) return false;
    // Keep /shh+/ ("shh", "shhh", ...) pronounced as an interjection, not spelled out.
    if (word.len >= 3 and word[0] == 's') {
        var all_h = true;
        for (word[1..]) |ch| {
            if (ch != 'h') {
                all_h = false;
                break;
            }
        }
        if (all_h) return false;
    }
    for (word) |ch| {
        if (!std.ascii.isAlphabetic(ch)) return false;
        if (std.mem.indexOfScalar(u8, "aeiouyAEIOUY", ch) != null) return false;
    }
    return true;
}

fn letterPronunciation(ch: u8) ?[]const u8 {
    if (!std.ascii.isAlphabetic(ch)) return null;
    const names = [_][]const u8{
        "EY1",    "B IY1",               "S IY1",   "D IY1", "IY1",   "EH1 F", "JH IY1",
        "EY1 CH", "AY1",                 "JH EY1",  "K EY1", "EH1 L", "EH1 M", "EH1 N",
        "OW1",    "P IY1",               "K Y UW1", "AA1 R", "EH1 S", "T IY1", "Y UW1",
        "V IY1",  "D AH1 B AH0 L Y UW2", "EH1 K S", "W AY1", "Z IY1",
    };
    return names[std.ascii.toLower(ch) - 'a'];
}

const KeyGlyph = struct { symbol: []const u8, name: []const u8, modifier: bool = false };
const key_glyphs = [_]KeyGlyph{
    .{ .symbol = "⌘", .name = "command", .modifier = true },
    .{ .symbol = "⇧", .name = "shift", .modifier = true },
    .{ .symbol = "⌥", .name = "option", .modifier = true },
    .{ .symbol = "⌃", .name = "control", .modifier = true },
    .{ .symbol = "⌫", .name = "backspace" },
    .{ .symbol = "⎋", .name = "escape" },
    .{ .symbol = "⇥", .name = "tab" },
    .{ .symbol = "←", .name = "left arrow" },
    .{ .symbol = "→", .name = "right arrow" },
    .{ .symbol = "↑", .name = "up arrow" },
    .{ .symbol = "↓", .name = "down arrow" },
    .{ .symbol = "⌦", .name = "delete" },
    .{ .symbol = "↩", .name = "return" },
};

fn keyGlyph(text: []const u8) ?KeyGlyph {
    for (key_glyphs) |glyph| {
        if (std.mem.startsWith(u8, text, glyph.symbol)) return glyph;
    }
    return null;
}

fn keyAlias(word: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, word, "ctrl")) return "control";
    if (std.mem.eql(u8, word, "cmd")) return "command";
    if (std.mem.eql(u8, word, "esc")) return "escape";
    return null;
}

/// A single letter or punctuation key immediately following a modifier.
pub fn isShortcutTerminal(text: []const u8, i: usize) bool {
    const c = text[i];
    if (i == 0 or std.ascii.isWhitespace(c) or c >= 0x80 or std.ascii.isDigit(c)) return false;
    if (std.ascii.isAlphabetic(c) and i + 1 < text.len and std.ascii.isAlphanumeric(text[i + 1])) return false;
    if (text[i - 1] >= 0x80) {
        for (key_glyphs) |glyph| {
            if (glyph.modifier and std.mem.endsWith(u8, text[0..i], glyph.symbol)) return true;
        }
    }
    if (text[i - 1] != '+') return false;
    const end = i - 1;
    var start = end;
    while (start > 0 and std.ascii.isAlphanumeric(text[start - 1])) start -= 1;
    for ([_][]const u8{ "ctrl", "control", "cmd", "command", "alt", "option", "shift", "super", "win" }) |modifier| {
        if (std.ascii.eqlIgnoreCase(text[start..end], modifier)) return true;
    }
    return false;
}

fn isWhOpening(word: []const u8) bool {
    // In "where's" and "who'll" the contracted auxiliary leaves the
    // question type unchanged. The pronunciation still uses the whole word.
    const stem = if (std.mem.indexOfScalar(u8, word, '\'')) |cut| blk: {
        const ending = word[cut + 1 ..];
        for ([_][]const u8{ "s", "d", "ll", "re", "ve" }) |suffix| {
            if (std.mem.eql(u8, ending, suffix)) break :blk word[0..cut];
        }
        return false;
    } else word;
    for ([_][]const u8{ "what", "which", "who", "whom", "whose", "where", "when", "why", "how" }) |wh| {
        if (std.mem.eql(u8, stem, wh)) return true;
    }
    return false;
}

test "contracted wh openings keep the information-question contour" {
    for ([_][]const u8{ "what", "where's", "who'll", "why'd", "what're", "who've" }) |word|
        try std.testing.expect(isWhOpening(word));
    for ([_][]const u8{ "it's", "wouldn't", "whoever", "wholesale" }) |word|
        try std.testing.expect(!isWhOpening(word));
}

fn singleCharName(c: u8) ?[]const u8 {
    return switch (std.ascii.toLower(c)) {
        0x08 => "backspace",
        0x1b => "escape",
        0x7f => "delete",
        ' ' => "space",
        '\t' => "tab",
        '\r', '\n' => "enter",
        '\'' => "apostrophe",
        '"' => "double quote",
        '`' => "backtick",
        '~' => "tilde",
        '^' => "caret",
        '|' => "vertical bar",
        '<' => "less than",
        '>' => "greater than",
        '.' => "period",
        ',' => "comma",
        '!' => "exclamation",
        '?' => "question",
        ':' => "colon",
        ';' => "semicolon",
        '-' => "dash",
        '_' => "underscore",
        '/' => "slash",
        '\\' => "backslash",
        '(' => "left parenthesis",
        ')' => "right parenthesis",
        '[' => "left bracket",
        ']' => "right bracket",
        '{' => "left brace",
        '}' => "right brace",
        '@' => "at",
        '#' => "hash",
        '$' => "dollar",
        '%' => "percent",
        '&' => "and",
        '*' => "star",
        '+' => "plus",
        '=' => "equals",
        else => null,
    };
}

// In a short answer the auxiliary itself can carry the nuclear accent.
fn finalAuxiliary(word: []const u8, previous: []const u8, following: []const u8) ?[]const u8 {
    const pron: []const u8 = if (std.mem.eql(u8, word, "can"))
        "K AE1 N"
    else if (std.mem.eql(u8, word, "has"))
        "HH AE1 Z"
    else if (std.mem.eql(u8, word, "could"))
        "K UH1 D"
    else
        return null;
    const tail = std.mem.trimStart(u8, following, " \t");
    if (tail.len != 0 and std.mem.indexOfScalar(u8, ".!?\r\n", tail[0]) == null) return null;
    const subjects = [_][]const u8{ "i", "you", "he", "she", "it", "we", "they" };
    for (subjects) |subject| {
        if (std.mem.eql(u8, previous, subject)) return pron;
    }
    return null;
}

fn followingWord(following: []const u8) []const u8 {
    const tail = std.mem.trimStart(u8, following, " \t");
    if (tail.len == following.len) return "";
    var end: usize = 0;
    while (end < tail.len and (std.ascii.isAlphanumeric(tail[end]) or tail[end] == 39 or tail[end] == '_')) end += 1;
    return tail[0..end];
}

fn wordAmong(word: []const u8, choices: []const []const u8) bool {
    for (choices) |choice| if (std.ascii.eqlIgnoreCase(word, choice)) return true;
    return false;
}

fn tagWeakVowel(
    voice: *const ovox.Voice,
    phones: []PhonemeTarget,
    word: []const u8,
    previous: []const u8,
    following: []const u8,
) void {
    const role: WeakVowel = if (std.mem.eql(u8, word, "the"))
        .the
    else if (weak_words == .contextual and std.mem.eql(u8, word, "is"))
        .copula_is
    else if (weak_words == .contextual and std.mem.eql(u8, word, "was"))
        .copula_was
    else if (std.mem.eql(u8, word, "to"))
        .to
    else if (std.mem.eql(u8, word, "of"))
        .of
    else if (std.mem.eql(u8, word, "an"))
        .article_an
    else if (std.mem.eql(u8, word, "can") and wordAmong(previous, &.{ "i", "you", "he", "she", "it", "we", "they" }) and
        wordAmong(followingWord(following), &.{
            "also", "be",   "check", "choose", "close", "find", "get",    "go",   "hear", "help",   "keep",  "make", "move", "never",
            "now",  "only", "open",  "play",   "press", "read", "return", "save", "see",  "select", "still", "then", "try",  "use",
        }))
        .modal_can
    else
        return;
    for (phones) |*phone| {
        if (phone.stress == 0 and voice.phoneme(phone.phoneme_id).isVowel()) {
            phone.weak_vowel = role;
            return;
        }
    }
}

// A capital starts a new component after lowercase text or at the end of
// an uppercase run before a lowercase word (URLValue). Keep the s in URLs.
pub fn identifierBoundary(text: []const u8, i: usize) bool {
    if (i == 0 or !std.ascii.isUpper(text[i])) return false;
    if (std.ascii.isLower(text[i - 1])) return true;
    if (!std.ascii.isUpper(text[i - 1]) or i + 1 >= text.len or !std.ascii.isLower(text[i + 1])) return false;
    return text[i + 1] != 's' or (i + 2 < text.len and std.ascii.isLower(text[i + 2]));
}

test "identifier components preserve acronym plurals" {
    try std.testing.expect(identifierBoundary("URLValue", 3));
    try std.testing.expect(identifierBoundary("userID", 4));
    try std.testing.expect(!identifierBoundary("URLs", 2));
    try std.testing.expect(!identifierBoundary("IDsUpdated", 1));
}

// A letter in a key instruction or a labeled option has its spoken name.
// Keep ordinary articles in phrases such as "press a button" and "plan a trip".
fn namedLetter(raw: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    if (raw.len != 1 or !std.ascii.isAlphabetic(raw[0])) return null;
    var prefix = before;
    const previous = takePrecedingWord(&prefix);
    const next = followingWord(after);
    if (std.ascii.eqlIgnoreCase(previous, "letter") or
        (std.ascii.isUpper(raw[0]) and wordAmong(previous, &.{ "option", "column", "row", "plan", "grade", "section" })) or
        (wordAmong(previous, &.{ "press", "type", "tap", "hold" }) and
            (next.len == 0 or wordAmong(next, &.{ "to", "then", "twice", "again" }))) or
        (std.ascii.eqlIgnoreCase(previous, "the") and std.ascii.eqlIgnoreCase(next, "key")))
        return letterPronunciation(raw[0]);
    return null;
}

test "named letters in key instructions and labels" {
    try std.testing.expectEqualStrings("EY1", namedLetter("A", "Press ", " to continue.").?);
    try std.testing.expectEqualStrings("EY1", namedLetter("A", "Choose option ", ".").?);
    try std.testing.expectEqualStrings("EY1", namedLetter("a", "the letter ", ".").?);
    try std.testing.expect(namedLetter("A", "", " brass key") == null);
    try std.testing.expect(namedLetter("a", "press ", " button") == null);
    try std.testing.expect(namedLetter("a", "plan ", " trip") == null);
    try std.testing.expect(namedLetter("A", "Press. ", " to continue") == null);
}

fn isLabelInitialism(raw: []const u8, before: []const u8, after: []const u8) bool {
    if (std.mem.eql(u8, raw, "ID")) return true;
    if (!wordAmong(raw, &.{ "US", "IT", "LED" })) return false;
    if (std.mem.trim(u8, before, " \t\r\n").len == 0 and std.mem.trim(u8, after, " \t\r\n.!?").len == 0) return true;
    const next = followingWord(after);
    var prefix = before;
    const previous = takePrecedingWord(&prefix);
    if (std.mem.eql(u8, raw, "US"))
        return std.ascii.eqlIgnoreCase(previous, "the") or wordAmong(next, &.{ "office", "english", "dollar", "dollars", "keyboard", "layout", "government" });
    if (std.mem.eql(u8, raw, "IT"))
        return wordAmong(next, &.{ "department", "support", "staff", "team", "services", "administrator" });
    return wordAmong(next, &.{ "light", "lights", "lamp", "lamps", "display", "indicator", "screen" }) or std.ascii.eqlIgnoreCase(previous, "an");
}

fn takePrecedingWord(prefix: *[]const u8) []const u8 {
    const tail = std.mem.trimEnd(u8, prefix.*, " \t");
    if (tail.len == prefix.len) return "";
    var start = tail.len;
    while (start > 0 and (std.ascii.isAlphabetic(tail[start - 1]) or tail[start - 1] == 39)) start -= 1;
    prefix.* = tail[0..start];
    return tail[start..];
}

fn takeFollowingWord(suffix: *[]const u8) []const u8 {
    const word = followingWord(suffix.*);
    if (word.len != 0) suffix.* = std.mem.trimStart(u8, suffix.*, " \t")[word.len..];
    return word;
}

fn timeUnit(unit: []const u8) bool {
    return wordAmong(unit, &.{
        "day",    "morning", "afternoon", "evening",  "night",  "week",     "month",  "year", "summer", "winter", "spring", "fall",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    });
}

fn pastTime(modifier: []const u8, unit: []const u8) bool {
    return std.ascii.eqlIgnoreCase(unit, "yesterday") or (std.ascii.eqlIgnoreCase(modifier, "last") and timeUnit(unit));
}

fn isPastYearOrDecade(tok: []const u8) bool {
    const base = if (tok.len == 5 and tok[4] == 's') tok[0..4] else tok;
    if (base.len != 4) return false;
    const yr = std.fmt.parseInt(u16, base, 10) catch return false;
    return yr >= 1000 and yr <= 2019;
}

fn hasPastClauseAnchor(before: []const u8) bool {
    var s = before.len;
    while (s > 0 and std.mem.indexOfScalar(u8, ".!?;\r\n", before[s - 1]) == null) s -= 1;
    const sentence = before[s..];
    const comma = std.mem.lastIndexOfScalar(u8, sentence, ',') orelse return false;
    const clause = sentence[0..comma];
    var toks = std.mem.tokenizeAny(u8, clause, " \t,");
    const first = toks.next() orelse return false;
    if (std.ascii.eqlIgnoreCase(first, "yesterday")) return true;
    var prev_tok = first;
    const has_past_prep = wordAmong(first, &.{ "in", "during", "before", "until" });
    while (toks.next()) |tok| {
        if (pastTime(prev_tok, tok)) return true;
        if (std.ascii.eqlIgnoreCase(tok, "ago")) return true;
        if (has_past_prep and isPastYearOrDecade(tok)) return true;
        prev_tok = tok;
    }
    return false;
}

fn commandOpening(before: []const u8) bool {
    var start = before.len;
    while (start > 0 and std.mem.indexOfScalar(u8, ".!?;\r\n", before[start - 1]) == null)
        start -= 1;
    var tokens = std.mem.tokenizeAny(u8, before[start..], " \t");
    const first = tokens.next() orelse return false;
    return wordAmong(first, &.{
        "open",   "close", "press", "tap", "click", "find", "select", "choose",
        "scroll", "check", "turn",  "go",  "look",  "load", "listen",
    });
}

// Look for a local tense cue. In particular, "she read" can begin a
// statement, while "does she read" keeps the infinitive vowel.
fn readInContext(word: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    if (!std.mem.eql(u8, word, "read")) return null;
    const present = "R IY1 D";
    if (after.len > 1 and after[0] == '-' and std.ascii.isAlphabetic(after[1])) return present;
    var prefix = before;
    var previous = takePrecedingWord(&prefix);
    if (std.ascii.eqlIgnoreCase(previous, "as")) return "R EH1 D";
    if (wordAmong(previous, &.{ "and", "then" }) and commandOpening(before)) return present;
    if (followingWord(after).len == 0 and wordAmong(previous, &.{ "already", "message", "notification", "email", "mail", "item" })) return "R EH1 D";
    var modifier_prefix = prefix;
    if (wordAmong(previous, &.{ "good", "great", "quick", "fun", "easy", "interesting", "short", "long" }) and wordAmong(takePrecedingWord(&modifier_prefix), &.{ "a", "an", "the" })) return present;

    var habitual = false;
    for (0..2) |_| {
        const frequent = wordAmong(previous, &.{ "usually", "often", "daily", "regularly" });
        var adverb_prefix = prefix;
        const adverb = std.ascii.endsWithIgnoreCase(previous, "ly") and wordAmong(takePrecedingWord(&adverb_prefix), &.{ "has", "have", "had", "been", "was", "were", "be", "not", "already", "just" });
        if (!frequent and !adverb and !wordAmong(previous, &.{ "already", "just", "never", "not", "ever", "recently", "yet" })) break;
        habitual = habitual or frequent;
        previous = takePrecedingWord(&prefix);
    }
    const past = "R EH1 D";
    if (wordAmong(previous, &.{ "has", "have", "had", "be", "being", "been", "is", "are", "was", "were", "hasn't", "haven't", "hadn't", "wasn't", "weren't", "i've", "we've", "you've", "they've", "he's", "she's", "it's" })) return past;

    if (previous.len == 0 or wordAmong(previous, &.{
        "to",    "please", "do",       "does",  "did",      "don't", "doesn't", "didn't",
        "can",   "could",  "may",      "might", "must",     "shall", "should",  "will",
        "would", "can't",  "couldn't", "won't", "wouldn't",
    })) return present;
    const subject = wordAmong(previous, &.{ "he", "she", "it", "i", "we", "you", "they" });
    const lead = std.mem.trimEnd(u8, prefix, " \t");
    const prior = takePrecedingWord(&prefix);
    if (subject and wordAmong(prior, &.{ "have", "has", "had", "haven't", "hasn't", "hadn't" })) return past;
    if (previous.len > 0 and !wordAmong(previous, &.{ "a", "an", "the", "be" }) and wordAmong(prior, &.{
        "do",   "does",  "did",    "don't", "doesn't", "didn't", "can",      "could", "may",      "might",
        "must", "shall", "should", "will",  "would",   "can't",  "couldn't", "won't", "wouldn't", "let",
    })) return present;
    if (homograph.invertedSubject(before)) return present;
    if (subject and pastTime(takePrecedingWord(&prefix), prior)) return past;

    var suffix = after;
    var modifier: []const u8 = "";
    for (0..8) |_| {
        const next = takeFollowingWord(&suffix);
        if (next.len == 0 or wordAmong(next, &.{ "and", "or", "but", "who", "which", "while", "when", "as" })) break;
        if (pastTime(modifier, next)) return past;
        if (wordAmong(next, &.{ "daily", "usually", "regularly" }) or
            (wordAmong(next, &.{ "each", "every" }) and timeUnit(followingWord(suffix)))) return present;
        modifier = next;
    }
    if (habitual) return present;
    // A singular antecedent needs "reads" in the present tense.
    if (std.ascii.eqlIgnoreCase(previous, "who") and prior.len > 1 and
        !std.ascii.endsWithIgnoreCase(prior, "s") and !wordAmong(prior, &.{ "people", "children", "they", "we", "you", "those", "men", "women" }) and
        wordAmong(followingWord(after), &.{ "a", "an", "the", "his", "her", "this", "that" })) return past;
    if (subject and (lead.len == 0 or std.mem.indexOfScalar(u8, ".!?\r\n\"", lead[lead.len - 1]) != null) and
        wordAmong(previous, &.{ "he", "she", "it" })) return past;
    if (!wordAmong(previous, &.{
        "a", "an", "the", "this", "that", "these", "those", "my", "our", "your", "his", "her",
        "their", "its", "of", "for", "in", "on", "at", "with", "by", "from", "into", "about",
        "as", "and", "or", "but",
    }) and hasPastClauseAnchor(before)) return past;
    return homograph.predict(word, before, after, null) orelse present;
}

fn updateAfterNounCue(word: []const u8, before: []const u8) ?[]const u8 {
    const plural = std.mem.eql(u8, word, "updates");
    if (!plural and !std.mem.eql(u8, word, "update")) return null;
    var prefix = before;
    const cue = takePrecedingWord(&prefix);
    if (cue.len == 0 or wordAmong(cue, &.{ "please", "then", "to" }) or !homograph.nounContext(before)) return null;
    return if (plural) "AH1 P D EY2 T S" else "AH1 P D EY2 T";
}

test "noun stress for update follows local noun cues" {
    try std.testing.expectEqualStrings("AH1 P D EY2 T", updateAfterNounCue("update", "A new ").?);
    try std.testing.expectEqualStrings("AH1 P D EY2 T S", updateAfterNounCue("updates", "Install the pending ").?);
    for ([_][]const u8{ "Please ", "They will ", "What's new? ", "new_" }) |before| {
        try std.testing.expect(updateAfterNounCue("update", before) == null);
    }
}

// Short software labels often omit the article expected by the general
// classifier. Limit this cue to action-object pairs and clear command contexts.
fn homographRole(word: []const u8, raw_word: []const u8, before: []const u8, after: []const u8) ?homograph.Role {
    const close = std.mem.eql(u8, word, "close");
    const record = std.mem.eql(u8, word, "record");
    const separate = std.mem.eql(u8, word, "separate");
    if (!close and !record and !separate and !wordAmong(word, &.{ "resume", "use", "insert", "duplicate", "increase", "decrease", "present", "permit" })) return null;
    const next = followingWord(after);
    const left = std.mem.trimEnd(u8, before, " \t");
    const quoted = left.len > 0 and (left[left.len - 1] == '"' or left[left.len - 1] == '\'');
    var prefix = if (quoted) left[0 .. left.len - 1] else before;
    const previous = takePrecedingWord(&prefix);
    const selector = wordAmong(previous, &.{ "activate", "choose", "click", "press", "select", "tap" });
    const label = selector and (quoted or std.ascii.isUpper(raw_word[0]));
    if ((close or record) and label) {
        const remainder = std.mem.trimStart(u8, after, " \t");
        if (remainder.len == 0 or std.mem.indexOfScalar(u8, "\"'.,;:!?\r\n", remainder[0]) != null or
            wordAmong(next, &.{ "to", "when", "again" })) return .verb;
    }
    if (separate and !label and wordAmong(previous, &.{ "in", "into", "on", "with" })) return .nonverb;
    const boundary = left.len == 0 or std.mem.indexOfScalar(u8, ".!?;:,\r\n", left[left.len - 1]) != null;
    if (!boundary and !label and !wordAmong(previous, &.{ "please", "then" })) return null;
    if (close and next.len == 0 and !std.mem.startsWith(u8, after, "-")) return .verb;
    if (std.mem.startsWith(u8, after, "-")) return null;
    if (close and wordAmong(next, &.{ "to", "by", "together", "enough", "behind", "near", "friends", "relatives", "family", "call", "range", "quarters", "proximity", "contact", "attention", "look", "race", "match", "finish" })) return null;
    if (wordAmong(next, &.{ "button", "command" })) return .verb;
    if (std.mem.eql(u8, word, "use") and boundary and next.len > 0 and !wordAmong(next, &.{ "of", "is", "was", "by", "for" })) return .verb;
    return if (homograph.commandObject(after)) .verb else null;
}

/// Lightweight deterministic context rules for common English homographs.
fn lookupHomograph(word: []const u8, prev_word: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, word, "read"))
        return if (wordAmong(prev_word, &.{ "as", "was", "were", "has", "have", "had", "been" })) "R EH1 D" else "R IY1 D";
    if (std.mem.eql(u8, word, "live")) {
        if (std.mem.eql(u8, prev_word, "a") or std.mem.eql(u8, prev_word, "the") or std.mem.eql(u8, prev_word, "is")) {
            return "L AY1 V";
        }
        return "L IH1 V";
    }
    if (std.mem.eql(u8, word, "record")) {
        if (std.mem.eql(u8, prev_word, "to") or std.mem.eql(u8, prev_word, "will") or std.mem.eql(u8, prev_word, "can")) {
            return "R IH0 K AO1 R D";
        }
        return "R EH1 K ER0 D";
    }
    if (std.mem.eql(u8, word, "close")) {
        if (std.mem.eql(u8, prev_word, "to") or std.mem.eql(u8, prev_word, "please") or std.mem.eql(u8, prev_word, "will")) {
            return "K L OW1 Z";
        }
    }
    return null;
}

fn isFunctionWord(w: []const u8) bool {
    const fw = [_][]const u8{
        "a",     "an",   "the",   "and",  "or",   "but", "in",  "on",    "at",   "to",
        "for",   "of",   "with",  "by",   "from", "as",  "is",  "am",    "are",  "was",
        "were",  "be",   "been",  "it",   "its",  "i",   "me",  "he",    "him",  "she",
        "they",  "them", "we",    "us",   "you",  "your","my",  "his",   "her",  "our",
        "their", "this", "that",  "into", "onto", "than","then","if",    "so",   "can",
        "could", "would","will",  "shall","have", "has", "had", "do",    "does", "did",
    };
    for (fw) |f| {
        if (std.mem.eql(u8, w, f)) return true;
    }
    return false;
}

fn possessiveStem(word: []const u8) ?[]const u8 {
    if (word.len <= 2 or !std.mem.endsWith(u8, word, "'s")) return null;
    const stem = word[0 .. word.len - 2];
    if (!std.ascii.isAlphabetic(stem[stem.len - 1])) return null;
    return stem;
}

fn appendWordPhonemes(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    word_lower: []const u8,
    is_phrase_start: bool,
    prev_word: []const u8,
) (std.mem.Allocator.Error || error{InvalidPronunciation})!void {
    if (word_lower.len == 0) return;
    const start_before = out.items.len;
    defer {
        // Reserve time for the prefix in status labels that lose their
        // polarity at high rates. Mark both dictionary and composed forms.
        const phones = out.items[start_before..];
        if (options.klatt_and_coda_join and !options.klatt_context_codas and phones.len == 3 and std.mem.eql(u8, word_lower, "and"))
            phones[2].and_coda = true;
        // The two adjacent /s/ sounds can obscure the key name at fast rates.
        if (std.mem.eql(u8, word_lower, "space") and std.mem.eql(u8, prev_word, "press") and
            start_before > 0 and std.mem.eql(u8, voice.phonemeName(out.items[start_before - 1].phoneme_id), "S"))
        {
            for (phones) |*phone| phone.space_after_press = true;
        }
        if (phones.len >= 3 and std.mem.startsWith(u8, word_lower, "un") and
            std.mem.eql(u8, voice.phonemeName(phones[0].phoneme_id), "AH") and
            std.mem.eql(u8, voice.phonemeName(phones[1].phoneme_id), "N"))
        {
            // Keep the vowel of negative participles audible without
            // moving primary stress off the stem. Exclude under- compounds.
            if (options.productive_word_rules and phones[0].stress == 0 and
                word_lower.len > 5 and std.mem.endsWith(u8, word_lower, "ed") and
                !std.mem.startsWith(u8, word_lower, "under"))
            {
                for (phones[2..]) |phone| {
                    if (phone.stress == 1) {
                        phones[0].stress = 2;
                        break;
                    }
                }
            }
            phones[0].status_prefix = if (std.mem.eql(u8, word_lower, "unmute") or std.mem.eql(u8, word_lower, "uncheck"))
                .command
            else if (std.mem.eql(u8, word_lower, "unmuted") or std.mem.eql(u8, word_lower, "unchecked"))
                .state
            else
                .none;
            phones[1].status_prefix = phones[0].status_prefix;
        }
        if (isFunctionWord(word_lower)) {
            for (out.items[start_before..]) |*pt| {
                pt.is_content = false;
                if (pt.stress == 1) pt.stress = 0; // de-accent unstressed function words naturally!
            }
        }
    }

    // Layer 2a: Context homographs and explicit lexical overrides
    if (lookupHomograph(word_lower, prev_word)) |pron| {
        try appendPronString(allocator, voice, out, pron, is_phrase_start);
        return;
    }
    if (std.mem.eql(u8, word_lower, "kokoro")) {
        try appendPronString(allocator, voice, out, "K UH0 K AO1 R OW0", is_phrase_start);
        return;
    }
    if (std.mem.eql(u8, word_lower, "cutoff")) {
        try appendPronString(allocator, voice, out, "K AH1 T", is_phrase_start);
        try appendPronString(allocator, voice, out, "AO1 F", false);
        return;
    }
    if (std.mem.eql(u8, word_lower, "cutoffs")) {
        try appendPronString(allocator, voice, out, "K AH1 T", is_phrase_start);
        try appendPronString(allocator, voice, out, "AO1 F S", false);
        return;
    }
    const dict_fixes = .{
        .{ "meta", "M EH1 T AH0" },
        .{ "faux", "F OW1" },
        .{ "liveable", "L IH1 V AH0 B AH0 L" },
        .{ "beloved", "B IH0 L AH1 V IH0 D" },
        .{ "psalm", "S AA1 M" },
        .{ "psalms", "S AA1 M Z" },
        .{ "thirties", "TH ER1 D IY0 Z" },
        .{ "forty", "F AO1 R D IY0" },
        .{ "forties", "F AO1 R D IY0 Z" },
        .{ "eighty", "EY1 D IY0" },
        .{ "eighties", "EY1 D IY0 Z" },
        .{ "ninety", "N AY1 N D IY0" },
        .{ "nineties", "N AY1 N D IY0 Z" },
        .{ "unary", "Y UW1 N EH2 R IY0" },
        .{ "operand", "AA1 P ER0 AE2 N D" },
        .{ "operands", "AA1 P ER0 AE2 N D Z" },
        .{ "catechesis", "K AE2 T AH0 K IY1 S IH0 S" },
        .{ "beatitude", "B IY0 AE1 T AH0 T UW2 D" },
        .{ "beatitudes", "B IY0 AE1 T AH0 T UW2 D Z" },
        .{ "ecclesial", "IH0 K L IY1 Z IY0 AH0 L" },
        .{ "filioque", "F IH2 L IY0 OW1 K W EY0" },
        .{ "metanoia", "M EH2 T AH0 N OY1 AH0" },
        .{ "kerygma", "K EH0 R IH1 G M AH0" },
        .{ "parousia", "P EH2 R UW0 S IY1 AH0" },
        .{ "theotokos", "TH IY2 AH0 T AA1 K AA0 S" },
    };
    inline for (dict_fixes) |fix| {
        if (std.mem.eql(u8, word_lower, fix[0])) {
            try appendPronString(allocator, voice, out, fix[1], is_phrase_start);
            return;
        }
    }

    // Layer 2b: Exact dictionary lookup
    if (lookupVoiceDict(voice, word_lower)) |pron| {
        try appendDictionaryPron(allocator, voice, out, pron, is_phrase_start);
        return;
    }

    if (homograph.fallback(word_lower)) |pron| {
        try appendPronString(allocator, voice, out, pron, is_phrase_start);
        return;
    }

    // Strip outer apostrophes
    const trimmed = std.mem.trim(u8, word_lower, "'");
    if (trimmed.len > 0 and trimmed.len != word_lower.len) {
        if (lookupVoiceDict(voice, trimmed)) |pron| {
            try appendDictionaryPron(allocator, voice, out, pron, is_phrase_start);
            return;
        }
    }

    // A productive apostrophe-s keeps the stem's pronunciation, including
    // dictionary stress or the ordinary letter-to-sound fallback. Limit the
    // decomposition to one clitic if the input repeats the ending.
    if (possessiveStem(trimmed)) |stem| {
        if (possessiveStem(std.mem.trim(u8, stem, "'")) == null) {
            try appendWordPhonemes(allocator, voice, out, stem, is_phrase_start, prev_word);
            if (out.items.len > start_before) {
                try appendInflectedEnding(allocator, voice, out, start_before, "s", "Z", is_phrase_start);
                return;
            }
        }
    }

    if (try appendKnownInflection(allocator, voice, out, trimmed, is_phrase_start)) return;

    // Transparent re-/de- preserve the stress of an attested verb stem.
    // A regular inflection of that stem can itself be generated.
    if (trimmed.len > 4) {
        const base = trimmed[2..];
        const productive = options.productive_word_rules and
            (std.mem.startsWith(u8, trimmed, "de") or std.mem.startsWith(u8, trimmed, "re"));
        // Negative participles can contain a regular past ending even
        // when the dictionary only stores the bare verb.
        const negative = std.mem.startsWith(u8, trimmed, "un");
        const inflected = (productive and std.mem.endsWith(u8, base, "ing")) or
            ((productive or (options.productive_word_rules and negative)) and std.mem.endsWith(u8, base, "ed"));
        const prefix_pron: ?[]const u8 = if (negative)
            "AH0 N"
        else if (productive and (inflected or hasProductiveVerbBase(voice, base)))
            (if (trimmed[0] == 'd') "D IY2" else "R IY2")
        else if (!options.productive_word_rules and std.mem.startsWith(u8, trimmed, "deselect"))
            "D IY2"
        else if (!options.productive_word_rules and std.mem.startsWith(u8, trimmed, "reselect"))
            "R IY2"
        else
            null;
        if (prefix_pron) |prefix| {
            const stored = lookupVoiceDict(voice, base);
            const attested_verb = productive and hasProductiveVerbBase(voice, base);
            if (stored != null or inflected or (attested_verb and options.learned_spelling)) {
                try appendPronString(allocator, voice, out, prefix, is_phrase_start);
                if (stored) |pron| {
                    try appendDictionaryPron(allocator, voice, out, pron, false);
                } else if (inflected and try appendKnownInflection(allocator, voice, out, base, false)) {
                    // Resolved via known inflection
                } else if (attested_verb and options.learned_spelling and try appendSpelling(allocator, voice, out, base, false)) {
                    // Resolved via spelling model on attested verb base
                } else {
                    out.shrinkRetainingCapacity(start_before);
                }
                if (out.items.len > start_before) {
                    if (options.productive_word_rules) {
                        markJoinedWord(out.items[start_before..]);
                    } else {
                        out.items[start_before + 1].pos_in_word = 2;
                        if (out.items.len - start_before > 3) out.items[start_before + 2].pos_in_word = 2;
                    }
                    return;
                }
            }
        }
    }

    if (try appendTransparentPrefix(allocator, voice, out, trimmed, is_phrase_start)) return;

    if (try appendCompound(allocator, voice, out, trimmed, is_phrase_start)) return;

    if (options.learned_spelling and try appendSpelling(allocator, voice, out, trimmed, is_phrase_start)) return;

    // Layer 4a: Trained deterministic CART Letter-to-Sound (LTS) trees
    if (voice.lts_roots.len == 26 and voice.lts_nodes.len > 0) {
        try appendCartLts(allocator, voice, out, trimmed, is_phrase_start);
        return;
    }

    // Layer 4b: Built-in digraph LTS fallback
    try appendLtsFallback(allocator, voice, out, trimmed, is_phrase_start);
}

fn appendKnownInflection(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    word: []const u8,
    is_phrase_start: bool,
) !bool {
    const start_before = out.items.len;
    const suffixes = [_]struct { suf: []const u8, pron: []const u8 }{
        .{ .suf = "ing", .pron = "IH0 NG" },
        .{ .suf = "ness", .pron = "N AH0 S" },
        .{ .suf = "ment", .pron = "M AH0 N T" },
        .{ .suf = "able", .pron = "AH0 B AH0 L" },
        .{ .suf = "ly", .pron = "L IY0" },
        .{ .suf = "ed", .pron = "D" },
        .{ .suf = "er", .pron = "ER0" },
        .{ .suf = "es", .pron = "IH0 Z" },
        .{ .suf = "s", .pron = "Z" },
    };
    for (suffixes) |s| {
        if (word.len > s.suf.len + 2 and std.mem.endsWith(u8, word, s.suf)) {
            const stem = word[0 .. word.len - s.suf.len];
            // A final e can belong to the stem, as in "paced" and "paces".
            const retained_e = if (std.mem.eql(u8, s.suf, "ed") or std.mem.eql(u8, s.suf, "es"))
                lookupVoiceDict(voice, word[0 .. word.len - 1])
            else
                null;
            if (retained_e orelse lookupVoiceDict(voice, stem) orelse restoredInflectionStem(voice, stem, s.suf)) |stem_pron| {
                try appendDictionaryPron(allocator, voice, out, stem_pron, is_phrase_start);
            } else if (wordAmong(s.suf, &.{ "ing", "ed" }) or (options.learned_spelling and wordAmong(s.suf, &.{ "s", "es" }))) {
                const try_retained_e = std.mem.eql(u8, s.suf, "ed") or std.mem.eql(u8, s.suf, "es");
                if (!(try_retained_e and try appendCompound(allocator, voice, out, word[0 .. word.len - 1], is_phrase_start))) {
                    _ = try appendCompound(allocator, voice, out, stem, is_phrase_start);
                }
            }
            if (out.items.len > start_before) {
                try appendInflectedEnding(allocator, voice, out, start_before, s.suf, s.pron, is_phrase_start);
                return true;
            }
        }
    }
    return false;
}

fn hasProductiveVerbBase(voice: *const ovox.Voice, base: []const u8) bool {
    if (base.len < 4 or base.len > 252 or !std.ascii.isAlphabetic(base[0])) return false;
    var spelling: [255]u8 = undefined;
    @memcpy(spelling[0..base.len], base);
    const ending: []const u8 = if (base[base.len - 1] == 'e') "d" else "ed";
    @memcpy(spelling[base.len..][0..ending.len], ending);
    return lookupVoiceDict(voice, spelling[0 .. base.len + ending.len]) != null;
}

fn restoredInflectionStem(voice: *const ovox.Voice, stem: []const u8, suffix: []const u8) ?[]const u8 {
    if (stem.len < 3 or stem.len >= 255) return null;
    const participle = std.mem.eql(u8, suffix, "ing");
    const past = std.mem.eql(u8, suffix, "ed");
    const plural = std.mem.eql(u8, suffix, "es");
    if (!participle and !past and !plural) return null;

    const last = stem[stem.len - 1];
    const preceding = stem[stem.len - 2];
    if ((participle or past) and preceding == last and
        std.mem.indexOfScalar(u8, "bdfglmnprstz", last) != null and
        std.mem.indexOfScalar(u8, "aeiou", stem[stem.len - 3]) != null)
    {
        if (lookupVoiceDict(voice, stem[0 .. stem.len - 1])) |pron| return pron;
    }
    var spelling: [255]u8 = undefined;
    @memcpy(spelling[0..stem.len], stem);
    if ((past or plural) and last == 'i' and std.ascii.isAlphabetic(preceding) and
        std.mem.indexOfScalar(u8, "aeiou", preceding) == null)
    {
        spelling[stem.len - 1] = 'y';
        return lookupVoiceDict(voice, spelling[0..stem.len]);
    }
    if (participle and last != 'e') {
        spelling[stem.len] = 'e';
        return lookupVoiceDict(voice, spelling[0 .. stem.len + 1]);
    }
    return null;
}

fn appendInflectedEnding(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), start: usize, suffix: []const u8, fallback: []const u8, is_phrase_start: bool) !void {
    const last = voice.phonemeName(out.items[out.items.len - 1].phoneme_id);
    try appendPronString(allocator, voice, out, inflectionPron(suffix, last) orelse fallback, is_phrase_start);
    markJoinedWord(out.items[start..]);
}

fn markJoinedWord(phones: []PhonemeTarget) void {
    for (phones) |*phone| phone.pos_in_word = 2;
    phones[0].pos_in_word = 1;
    phones[phones.len - 1].pos_in_word = 3;
}

fn compoundScore(role: []const []const u8, part: []const u8) u16 {
    if (part.len >= role.len) return 0;
    const row = role[part.len];
    const width = part.len + 1;
    var lower: usize = 0;
    var upper = row.len / width;
    while (lower < upper) {
        const index = lower + (upper - lower) / 2;
        const item = row[index * width ..][0..width];
        switch (std.mem.order(u8, part, item[0..part.len])) {
            .lt => upper = index,
            .eq => return item[part.len],
            .gt => lower = index + 1,
        }
    }
    return 0;
}

fn vowelLetter(c: u8) u8 {
    return @intFromBool(std.mem.indexOfScalar(u8, "aeiouy", c) != null);
}
fn vowelLetters(part: []const u8) u8 {
    var count: u8 = 0;
    for (part) |c| count += vowelLetter(c);
    return count;
}

// Both parts are at least three letters. Fixed-depth boosted trees use the
// same feature order as compiler/training/pronunciation/compound.py.
fn likelyJoin(left: []const u8, right: []const u8, modifier: u16, head: u16) bool {
    const model = @import("join_data.zig");
    const last = left[left.len - 1];
    const prev = left[left.len - 2];
    const features = [_]u8{
        @intCast(left.len),                                       @intCast(right.len),   @intCast(left.len + right.len),
        @intCast(modifier),                                       @intCast(head),        @intCast(compoundScore(&compound_data.heads, left)),
        @intCast(compoundScore(&compound_data.modifiers, right)), vowelLetter(last),     vowelLetter(prev),
        vowelLetter(right[0]),                                    vowelLetter(right[1]), @intFromBool(last == right[0]),
        @intFromBool(last == prev),                               last,                  right[0],
        right[right.len - 1],                                     prev,                  right[1],
        vowelLetters(left),                                       vowelLetters(right),
    };
    var score: i32 = model.bias;
    var start: usize = 0;
    for (model.sizes) |size| {
        var i = start;
        while (true) {
            const feature, const threshold, const jump, const weight = model.nodes[i];
            if (feature == 255) {
                score += weight;
                break;
            }
            i += if (features[feature] <= threshold) @as(usize, 1) else jump;
        }
        start += size;
    }
    return score >= 0;
}

fn appendCompound(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), word: []const u8, is_phrase_start: bool) !bool {
    const min = compound_data.min_part;
    if (word.len < 2 * min or word.len > compound_data.max_word) return false;

    const Split = struct { modifier: []const u8, head: []const u8 };
    var match: ?Split = null;
    var learned: ?Split = null;
    var ambiguous = false;
    for (min..word.len - min + 1) |split| {
        const modifier = word[0..split];
        const head = word[split..];
        const score = compoundScore(&compound_data.modifiers, modifier);
        const head_score = compoundScore(&compound_data.heads, head);
        const confident = score + head_score >= compound_data.min_combined;
        if (!confident and !options.learned_spelling) continue;
        const left = lookupVoiceDict(voice, modifier) orelse continue;
        const right = lookupVoiceDict(voice, head) orelse continue;
        if (!confident) {
            if (match == null and !ambiguous and likelyJoin(modifier, head, score, head_score)) {
                ambiguous = learned != null;
                learned = .{ .modifier = left, .head = right };
            }
            continue;
        }
        if (match != null) return false;
        match = .{ .modifier = left, .head = right };
    }
    const parts = match orelse (if (ambiguous) return false else learned orelse return false);
    const start = out.items.len;
    try appendDictionaryPron(allocator, voice, out, parts.modifier, is_phrase_start);
    const head_start = out.items.len;
    try appendDictionaryPron(allocator, voice, out, parts.head, is_phrase_start);
    if (head_start == start or head_start == out.items.len) {
        out.shrinkRetainingCapacity(start);
        return false;
    }
    for (out.items[start..head_start]) |phone| {
        if (phone.stress != 1) continue;
        for (out.items[head_start..]) |*item| if (item.stress == 1) {
            item.stress = 2;
        };
        break;
    }
    // A probable split alone is weak evidence for giving the second part
    // secondary stress. Preserve the spelling model's stress if phones agree.
    if (options.learned_spelling and match == null) {
        const end = out.items.len;
        if (try appendSpelling(allocator, voice, out, word, is_phrase_start)) {
            const joined = out.items[start..end];
            const spelled = out.items[end..];
            if (joined.len == spelled.len) {
                for (joined, spelled) |a, b| {
                    if (a.phoneme_id != b.phoneme_id) break;
                } else {
                    @memcpy(joined, spelled);
                }
            }
            out.shrinkRetainingCapacity(end);
        }
    }
    markJoinedWord(out.items[start..]);
    return true;
}

fn inflectionPron(suffix: []const u8, last: []const u8) ?[]const u8 {
    const past = std.mem.eql(u8, suffix, "ed");
    if (!past and !std.mem.eql(u8, suffix, "s") and !std.mem.eql(u8, suffix, "es")) return null;
    if (past) {
        if (std.mem.eql(u8, last, "T") or std.mem.eql(u8, last, "D")) return "IH0 D";
    } else {
        for ([_][]const u8{ "S", "Z", "SH", "ZH", "CH", "JH" }) |name| {
            if (std.mem.eql(u8, last, name)) return "IH0 Z";
        }
    }
    for ([_][]const u8{ "P", "T", "K", "F", "TH", "S", "SH", "CH" }) |name| {
        if (std.mem.eql(u8, last, name)) return if (past) "T" else "S";
    }
    return if (past) "D" else "Z";
}

fn encodeChar(c: u8) u16 {
    if (c >= 'a' and c <= 'z') return @as(u16, c - 'a') + 1;
    if (c == '\'') return 27;
    return 0;
}

// Keep the old path for symbols, unsupported voice inventories and
// degenerate predictions (e.g. an abbreviation with no vowel).
pub fn appendSpelling(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), word: []const u8, is_phrase_start: bool) !bool {
    if (word.len < 2 or word.len > 32) return false;
    for (word) |ch| if (!std.ascii.isLower(ch)) return false;
    const start = out.items.len;
    var success = false;
    defer if (!success) out.shrinkRetainingCapacity(start);
    var strongest: f32 = -std.math.inf(f32);
    var primary: ?usize = null;
    for (0..word.len) |i| {
        const prediction = @import("spelling.zig").predict(word, i);
        var it = std.mem.tokenizeScalar(u8, prediction.phones, ' ');
        while (it.next()) |token| {
            const last = token[token.len - 1];
            const vowel = std.ascii.isDigit(last);
            const name = token[0 .. token.len - @as(usize, @intFromBool(vowel))];
            const id = voice.findPhonemeId(name) orelse return false;
            if (vowel and prediction.primary > strongest) {
                strongest = prediction.primary;
                primary = out.items.len;
            }
            try out.append(allocator, .{ .phoneme_id = id, .stress = if (last == '2') 2 else 0, .pos_in_word = 2, .pos_in_phrase = if (is_phrase_start) 0 else 1 });
        }
    }
    const stressed = primary orelse return false;
    out.items[stressed].stress = 1;
    // Productive biblical/classical -iah suffix (e.g. Hezekiah, Azariah, Zechariah,
    // Uriah, Amaziah): rewrite final IY AH to AY1 AH and repair bare initial Y R -> Y UH0 R.
    if (word.len >= 5 and std.mem.endsWith(u8, word, "iah") and word[word.len - 4] != 'i') {
        const n = out.items.len - start;
        if (n >= 3 and
            std.mem.eql(u8, voice.phonemeName(out.items[out.items.len - 2].phoneme_id), "IY") and
            std.mem.eql(u8, voice.phonemeName(out.items[out.items.len - 1].phoneme_id), "AH"))
        {
            if (voice.findPhonemeId("AY")) |ay_id| {
                for (out.items[start .. out.items.len - 2]) |*ph| {
                    if (ph.stress == 1) ph.stress = 2;
                }
                out.items[out.items.len - 2].phoneme_id = ay_id;
                out.items[out.items.len - 2].stress = 1;
                out.items[out.items.len - 1].stress = 0;
            }
        }
        if (word[0] == 'u' and word[1] == 'r' and out.items.len - start >= 2 and
            std.mem.eql(u8, voice.phonemeName(out.items[start].phoneme_id), "Y") and
            std.mem.eql(u8, voice.phonemeName(out.items[start + 1].phoneme_id), "R"))
        {
            if (voice.findPhonemeId("UH")) |uh_id| {
                try out.insert(allocator, start + 1, .{
                    .phoneme_id = uh_id,
                    .stress = 0,
                    .pos_in_word = 2,
                    .pos_in_phrase = if (is_phrase_start) 0 else 1,
                });
            }
        }
    }
    if (out.items.len == start + 1) out.items[start].pos_in_word = 0 else markJoinedWord(out.items[start..]);
    success = true;
    return true;
}

pub fn appendCartLts(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    word: []const u8,
    is_phrase_start: bool,
) !void {
    const start_len = out.items.len;
    var vowel_count: usize = 0;
    var scored = false;

    for (word, 0..) |ch, idx| {
        if (ch < 'a' or ch > 'z') continue;
        const letter_i: usize = ch - 'a';
        var node_idx = voice.lts_roots[letter_i];
        if (node_idx == ovox.EMPTY_NODE) continue;

        var ctx: [6]u16 = .{ 0, 0, 0, 0, 0, 0 };
        const offsets = [6]isize{ -3, -2, -1, 1, 2, 3 };
        for (offsets, 0..) |off, k| {
            const pos = @as(isize, @intCast(idx)) + off;
            if (pos >= 0 and pos < @as(isize, @intCast(word.len))) {
                ctx[k] = encodeChar(word[@intCast(pos)]);
            }
        }

        var depth: usize = 0;
        while (node_idx < voice.lts_nodes.len and depth < 64) : (depth += 1) {
            const node = voice.lts_nodes[node_idx];
            if (node.feature == 0) {
                const p1 = node.left_or_p1;
                const p2 = node.right_or_p2;
                inline for (.{ p1, p2 }, 0..) |pid_u32, slot| {
                    if (pid_u32 != 0xFFFF and pid_u32 < voice.phonemes.len) {
                        const pid: u16 = @intCast(pid_u32);
                        const score: u8 = @truncate(node.threshold >> (8 * slot));
                        if (voice.phoneme(pid).isVowel()) {
                            vowel_count += 1;
                            scored = scored or score != 0;
                        }
                        try out.append(allocator, .{
                            .phoneme_id = pid,
                            .stress = score,
                            .pos_in_word = 2,
                            .pos_in_phrase = if (is_phrase_start) 0 else 1,
                        });
                    }
                }
                break;
            }
            const f_idx = @min(node.feature - 1, 5);
            node_idx = if (ctx[f_idx] <= node.threshold) node.left_or_p1 else node.right_or_p2;
        }
    }

    // Position penalties approximate the log frequencies of primary stress
    // among words with the same vowel count in the English training lexicon.
    const penalties: []const u8 = if (!scored) &.{} else switch (vowel_count) {
        2 => &.{ 0, 125 },
        3 => &.{ 0, 15, 180 },
        4 => &.{ 25, 0, 0, 225 },
        5 => &.{ 100, 25, 0, 25, 255 },
        else => &.{},
    };
    var vowel_index: usize = 0;
    var primary: ?*PhonemeTarget = null;
    var highest: i16 = -256;
    for (out.items[start_len..]) |*target| {
        if (voice.phoneme(target.phoneme_id).isVowel()) {
            const penalty: i16 = if (penalties.len == 0) 0 else penalties[vowel_index];
            const score = @as(i16, target.stress) - penalty;
            if (score > highest) {
                highest = score;
                primary = target;
            }
            vowel_index += 1;
        }
        target.stress = 0;
    }
    // In productive -tion nouns the stressed vowel precedes the reduced
    // ending. Check the emitted sounds as well as the spelling.
    if (scored) primary = tionStress(voice, word, out.items[start_len..]) orelse primary;
    if (primary) |target| target.stress = 1;
    const added = out.items.len - start_len;
    if (added == 1) {
        out.items[start_len].pos_in_word = 0;
    } else if (added > 1) {
        out.items[start_len].pos_in_word = 1;
        out.items[out.items.len - 1].pos_in_word = 3;
    }
}

fn tionStress(voice: *const ovox.Voice, word: []const u8, targets: []PhonemeTarget) ?*PhonemeTarget {
    const plural = std.mem.endsWith(u8, word, "tions");
    if (!plural and !std.mem.endsWith(u8, word, "tion")) return null;
    var end = targets.len;
    if (plural) {
        if (end == 0 or !std.mem.eql(u8, voice.phonemeName(targets[end - 1].phoneme_id), "Z")) return null;
        end -= 1;
    }
    if (end < 4) return null;
    for (targets[end - 3 .. end], [_][]const u8{ "SH", "AH", "N" }) |phone, name| {
        if (!std.mem.eql(u8, voice.phonemeName(phone.phoneme_id), name)) return null;
    }
    var i = end - 3;
    while (i > 0) {
        i -= 1;
        if (voice.phoneme(targets[i].phoneme_id).isVowel()) return &targets[i];
    }
    return null;
}

fn appendDictionaryPron(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    pron: []const u8,
    is_phrase_start: bool,
) !void {
    if (voice.header.version < 5) return appendPronString(allocator, voice, out, pron, is_phrase_start);
    var buffer: [255]u8 = undefined;
    const phones = try expandDictionaryPron(voice, pron, &buffer);
    try out.ensureUnusedCapacity(allocator, phones.len);
    for (phones, 0..) |code, i| {
        if (code < 128 or (code - 128) / 3 >= voice.phonemes.len) return error.InvalidPronunciation;
        out.appendAssumeCapacity(.{
            .phoneme_id = (code - 128) / 3,
            .stress = (code - 128) % 3,
            .pos_in_word = if (phones.len == 1) 0 else if (i == 0) 1 else if (i + 1 == phones.len) 3 else 2,
            .pos_in_phrase = if (is_phrase_start) 0 else 1,
        });
    }
}

fn appendPronString(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    pron: []const u8,
    is_phrase_start: bool,
) !void {
    const start_len = out.items.len;
    const sil_id = voice.findPhonemeId("SIL") orelse 0;
    var it = std.mem.tokenizeScalar(u8, pron, ' ');
    while (it.next()) |tok| {
        if (tok.len == 0) continue;
        var base = tok;
        var stress: u8 = 0;
        const last = tok[tok.len - 1];
        if (last >= '0' and last <= '2') {
            stress = last - '0';
            base = tok[0 .. tok.len - 1];
        }
        const pid = voice.findPhonemeId(base) orelse sil_id;
        try out.append(allocator, .{
            .phoneme_id = pid,
            .stress = stress,
            .pos_in_word = 2,
            .pos_in_phrase = if (is_phrase_start) 0 else 1,
        });
    }
    const added = out.items.len - start_len;
    if (added == 1) {
        out.items[start_len].pos_in_word = 0;
    } else if (added > 1) {
        out.items[start_len].pos_in_word = 1;
        out.items[out.items.len - 1].pos_in_word = 3;
    }
}

fn numberBoundary(text: []const u8, i: usize) bool {
    return i == 0 or std.ascii.isWhitespace(text[i - 1]) or
        std.mem.indexOfScalar(u8, "([{=:,\"'", text[i - 1]) != null or
        std.mem.endsWith(u8, text[0..i], "“") or std.mem.endsWith(u8, text[0..i], "‘");
}

// Capitalization alone cannot distinguish a sentence break from a speaker
// restarting a word or hesitating before a name.
pub fn hesitationEnd(text: []const u8, start: usize) ?usize {
    const tail = text[start..];
    if (!std.mem.startsWith(u8, tail, "...") and !std.mem.startsWith(u8, tail, "…")) return null;
    const rest = std.mem.trimStart(u8, tail[3..], " \t");
    if (rest.len == 0 or !std.ascii.isAlphabetic(rest[0])) return null;
    if (std.ascii.isLower(rest[0])) return start + 3;

    var next_end: usize = 1;
    while (next_end < rest.len and std.ascii.isAlphabetic(rest[next_end])) next_end += 1;
    const next = rest[0..next_end];
    if (std.mem.eql(u8, next, "I")) return start + 3;

    const prefix = std.mem.trimEnd(u8, text[0..start], " \t");
    var previous_start = prefix.len;
    while (previous_start > 0 and std.ascii.isAlphabetic(prefix[previous_start - 1])) previous_start -= 1;
    const previous = prefix[previous_start..];
    if (std.ascii.eqlIgnoreCase(previous, next)) return start + 3;
    for ([_][]const u8{ "from", "to", "with", "and", "but" }) |word| {
        if (std.ascii.eqlIgnoreCase(previous, word)) return start + 3;
    }
    return null;
}

// The caller has identified the first sentence mark. Stop before any
// decimal point that starts the next number.
pub fn sentenceMarksEnd(text: []const u8, start: usize) usize {
    var end = start;
    while (end < text.len) {
        if (std.mem.startsWith(u8, text[end..], "…")) {
            end += "…".len;
            continue;
        }
        switch (text[end]) {
            '!', '?' => {},
            '.' => if (end != start and isDecimalPoint(text, end)) break,
            else => break,
        }
        end += 1;
    }
    return end;
}

// A title followed by a name is part of the same spoken phrase.
// Match the written token on both sides of the dot so filenames, ordinary
// sentence endings and line breaks keep their usual handling.
pub fn titleAtPeriod(text: []const u8, dot: usize) ?[]const u8 {
    if (dot >= text.len or text[dot] != '.') return null;
    var next = dot + 1;
    while (next < text.len and (text[next] == ' ' or text[next] == '\t')) next += 1;
    if (next == dot + 1 or next == text.len) return null;

    var start = dot;
    while (start > 0 and std.ascii.isAlphabetic(text[start - 1])) {
        start -= 1;
        if (dot - start > 4) return null;
    }
    if (start > 0 and (std.ascii.isDigit(text[start - 1]) or text[start - 1] == '_')) return null;
    if (std.ascii.isDigit(text[next])) {
        if (reading.monthId(text[start..dot])) |m| return reading.months[m - 1];
    }
    if (!std.ascii.isUpper(text[next])) return null;
    if (std.ascii.eqlIgnoreCase(text[start..dot], "st")) {
        if (reading.abbreviation(text, dot)) |value| if (std.mem.eql(u8, value, "saint")) return value;
    }
    const names = .{ .{ "mr", "mister" }, .{ "mrs", "missus" }, .{ "ms", "miz" }, .{ "dr", "doctor" }, .{ "prof", "professor" } };
    inline for (names) |name| {
        if (std.ascii.eqlIgnoreCase(text[start..dot], name[0])) return name[1];
    }
    return null;
}

// Recognize a sign after the exponent marker of a decimal number. An E in
// an identifier such as file2e-3 remains part of the ordinary text.
fn isExponentSign(text: []const u8, i: usize) bool {
    if (i < 2 or i + 1 >= text.len or !std.ascii.isDigit(text[i + 1]) or
        std.ascii.toLower(text[i - 1]) != 'e' or !std.ascii.isDigit(text[i - 2])) return false;
    var start = i - 1;
    while (start > 0 and std.ascii.isDigit(text[start - 1])) start -= 1;
    if (start > 0 and text[start - 1] == '.') {
        start -= 1;
        while (start > 0 and std.ascii.isDigit(text[start - 1])) start -= 1;
    }
    if (start > 0 and (text[start - 1] == '+' or text[start - 1] == '-')) start -= 1;
    return numberBoundary(text, start);
}

pub fn isDecimalPoint(text: []const u8, i: usize) bool {
    if (text[i] != '.' or i + 1 >= text.len or !std.ascii.isDigit(text[i + 1])) return false;
    // Streaming finds clause boundaries before the frontend normalizes U+2212.
    if (std.mem.endsWith(u8, text[0..i], "−")) {
        const sign = i - "−".len;
        return numberBoundary(text, sign) or (sign > 0 and text[sign - 1] == '$');
    }
    return numberBoundary(text, i) or text[i - 1] == '$' or std.ascii.isDigit(text[i - 1]) or
        ((text[i - 1] == '-' or text[i - 1] == '+') and (numberBoundary(text, i - 1) or (i >= 2 and text[i - 2] == '$')));
}

fn appendDigits(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), digits: []const u8, is_phrase_start: bool) !void {
    for (digits, 0..) |d, idx| {
        try appendWordPhonemes(allocator, voice, out, digitWord(d - '0'), is_phrase_start and idx == 0, "");
    }
}

fn numberIntegerEnd(text: []const u8, start: usize, first_end: usize, number: NumberContext) usize {
    if (start == 0 and number.leading == .separated) return first_end;
    const scan = scanGroupedInteger(text, start, first_end);
    if (!scan.valid) return first_end;
    // A bounded malformed run keeps its commas as pauses. The last comma
    // belongs to this chunk, even though the following digits do not.
    if (number.trailing == .separated and scan.end + 1 == text.len and text[scan.end] == ',') return first_end;
    return scan.end;
}

const CommaGroups = struct { end: usize, valid: bool = true };

// Validate the entire sequence before treating any comma as a separator
// within a number. On failure, retain the end of the valid prefix for streaming.
pub fn scanGroupedInteger(text: []const u8, start: usize, first_end: usize) CommaGroups {
    if (first_end - start > 3 or text[start] == '0') return .{ .end = first_end };
    if (start >= 2 and text[start - 1] == ',' and std.ascii.isDigit(text[start - 2])) return .{ .end = first_end };
    return scanCommaTriplets(text, first_end);
}

fn scanCommaTriplets(text: []const u8, first_end: usize) CommaGroups {
    var pos = first_end;
    while (pos + 1 < text.len and text[pos] == ',' and std.ascii.isDigit(text[pos + 1])) {
        const digits = pos + 1;
        pos = digits;
        while (pos < text.len and std.ascii.isDigit(text[pos])) pos += 1;
        if (pos - digits != 3) return .{ .end = digits - 1, .valid = false };
    }
    return .{ .end = pos };
}

fn appendGroupedDigits(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), text: []const u8, phrase_start: bool) !void {
    var groups = std.mem.splitScalar(u8, text, ',');
    var first = phrase_start;
    while (groups.next()) |digits| {
        try appendDigits(allocator, voice, out, digits, first);
        first = false;
    }
}

const ClockTime = struct { hour: u8, minute: u8, pm: bool, end: usize };

fn clockWithMeridiem(text: []const u8, start: usize, end: usize) ?ClockTime {
    if (end - start > 2 or text.len - end < 5 or text[end] != ':' or !numberBoundary(text, start)) return null;
    if (start > 0 and text[start - 1] == ':') return null;
    const hour = std.fmt.parseInt(u8, text[start..end], 10) catch return null;
    const digits = text[end + 1 ..][0..2];
    if (hour == 0 or hour > 12 or !std.ascii.isDigit(digits[0]) or !std.ascii.isDigit(digits[1])) return null;
    const minute = (digits[0] - '0') * 10 + (digits[1] - '0');
    if (minute >= 60) return null;
    var pos = end + 3;
    while (pos < text.len and (text[pos] == ' ' or text[pos] == '\t')) pos += 1;
    if (text.len - pos < 2) return null;
    const suffix = text[pos..][0..2];
    const pm = std.ascii.eqlIgnoreCase(suffix, "pm");
    if (!pm and !std.ascii.eqlIgnoreCase(suffix, "am")) return null;
    pos += 2;
    if (pos < text.len and (std.ascii.isAlphanumeric(text[pos]) or text[pos] == '_')) return null;
    return .{ .hour = hour, .minute = minute, .pm = pm, .end = pos };
}

// Keep the AM/PM marker with its time when the stream hits its planning limit.
pub fn clockEndAtColon(text: []const u8, colon: usize) ?usize {
    var start = colon;
    while (start > 0 and colon - start < 2 and std.ascii.isDigit(text[start - 1])) start -= 1;
    if (start == colon) return null;
    const clock = clockWithMeridiem(text, start, colon) orelse return null;
    return clock.end;
}

test "recognize twelve-hour times with explicit AM or PM" {
    const morning = clockWithMeridiem("at 09:05am.", 3, 5).?;
    try std.testing.expect(morning.hour == 9 and morning.minute == 5 and !morning.pm and morning.end == 10);
    try std.testing.expect(clockWithMeridiem("12:00 PM", 0, 2).?.pm);
    for ([_][]const u8{ "9:60 PM", "0:10 PM", "2:03", "2:03 amps", "2:03 PM_1", "2:03:04 PM" }) |input| {
        try std.testing.expect(clockWithMeridiem(input, 0, 1) == null);
    }
}

fn hasOrdinalSuffix(text: []const u8, start: usize, end: usize) bool {
    if (text.len - end < 2 or (end - start > 1 and text[start] == '0')) return false;
    if (start > 0 and (std.ascii.isAlphanumeric(text[start - 1]) or text[start - 1] == '_')) return false;
    if (end + 2 < text.len and (std.ascii.isAlphanumeric(text[end + 2]) or text[end + 2] == '_')) return false;
    const token = text[start..end];
    if (token.len - std.mem.count(u8, token, ",") > 21) return false;
    const teen = token.len >= 2 and token[token.len - 2] == '1';
    const suffix: []const u8 = if (teen) "th" else switch (token[token.len - 1]) {
        '1' => "st",
        '2' => "nd",
        '3' => "rd",
        else => "th",
    };
    return std.ascii.eqlIgnoreCase(text[end..][0..2], suffix);
}

fn appendInteger(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    token: []const u8,
    is_phrase_start: bool,
    ordinal: bool,
) !void {
    const ordinal_scales = [_][]const u8{ "", "thousandth", "millionth", "billionth", "trillionth", "quadrillionth", "quintillionth" };
    const scales = [_][]const u8{ "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion" };
    const digit_count = token.len - std.mem.count(u8, token, ",");
    var scale = (digit_count - 1) / 3;
    if (scale >= scales.len) return appendGroupedDigits(allocator, voice, out, token, is_phrase_start);
    var first = is_phrase_start;
    var pos: usize = 0;
    var width = digit_count - 3 * scale;
    while (pos < token.len) {
        const digits = token[pos..][0..width];
        pos += width;
        if (pos < token.len and token[pos] == ',') pos += 1;
        width = 3;
        const value = try std.fmt.parseInt(u32, digits, 10);
        if (value != 0 or token.len == 1) {
            try appendUnder1000(allocator, voice, out, value, first, ordinal and scale == 0);
            if (scale > 0) try appendWordPhonemes(allocator, voice, out, if (ordinal and std.mem.trim(u8, token[pos..], "0,").len == 0) ordinal_scales[scale] else scales[scale], false, "");
        }
        if (scale == 0) break;
        scale -= 1;
        first = false;
    }
}

const CurrencySpec = struct {
    symbol_len: usize,
    singular: []const u8,
    plural: []const u8,
    minor_singular: ?[]const u8,
    minor_plural: ?[]const u8,
};

fn currencyStart(text: []const u8, pos: usize) ?CurrencySpec {
    const spec: CurrencySpec = if (text[pos] == '$')
        .{ .symbol_len = 1, .singular = "dollar", .plural = "dollars", .minor_singular = "cent", .minor_plural = "cents" }
    else if (std.mem.startsWith(u8, text[pos..], "€"))
        .{ .symbol_len = "€".len, .singular = "euro", .plural = "euros", .minor_singular = "cent", .minor_plural = "cents" }
    else if (std.mem.startsWith(u8, text[pos..], "£"))
        .{ .symbol_len = "£".len, .singular = "pound", .plural = "pounds", .minor_singular = "penny", .minor_plural = "pence" }
    else if (std.mem.startsWith(u8, text[pos..], "¥"))
        .{ .symbol_len = "¥".len, .singular = "yen", .plural = "yen", .minor_singular = null, .minor_plural = null }
    else
        return null;
    if (pos + spec.symbol_len >= text.len) return null;
    const after_sym = pos + spec.symbol_len;
    const first = after_sym + @as(usize, @intFromBool(text[after_sym] == '-' or text[after_sym] == '+'));
    return if (first < text.len and (std.ascii.isDigit(text[first]) or isDecimalPoint(text, first))) spec else null;
}

const CurrencyScale = struct { word: []const u8, consumed: usize };

fn currencyScaleMatch(text: []const u8) ?CurrencyScale {
    if (text.len > 0) {
        const ch = text[0];
        if (text.len == 1 or !std.ascii.isAlphanumeric(text[1])) {
            const compact: ?[]const u8 = switch (ch) {
                'k', 'K' => "thousand",
                'M' => "million",
                'B' => "billion",
                'T' => "trillion",
                else => null,
            };
            if (compact) |word| return .{ .word = word, .consumed = 1 };
        }
    }
    const next = followingWord(text);
    for ([_][]const u8{ "thousand", "million", "billion", "trillion" }) |word| {
        if (std.ascii.eqlIgnoreCase(next, word)) {
            var skip: usize = 0;
            while (skip < text.len and (text[skip] == ' ' or text[skip] == '\t')) skip += 1;
            return .{ .word = word, .consumed = skip + word.len };
        }
    }
    return null;
}

fn dollarAmountStarts(text: []const u8, pos: usize) bool {
    return text[pos] == '$' and currencyStart(text, pos) != null;
}

fn currencyScale(text: []const u8) ?[]const u8 {
    return if (currencyScaleMatch(text)) |m| m.word else null;
}

fn appendCurrencyUnitsSpec(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    start: usize,
    scale: ?CurrencyScale,
    singular: bool,
    cur: CurrencySpec,
) !usize {
    var end = start;
    if (scale) |s| {
        try appendWordPhonemes(allocator, voice, out, s.word, false, "");
        end += s.consumed;
    }
    try appendWordPhonemes(allocator, voice, out, if (singular) cur.singular else cur.plural, false, "");
    return end;
}

fn appendCurrencyUnits(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    text: []const u8,
    start: usize,
    scale: ?[]const u8,
    singular: bool,
) !usize {
    const usd = CurrencySpec{ .symbol_len = 1, .singular = "dollar", .plural = "dollars", .minor_singular = "cent", .minor_plural = "cents" };
    return appendCurrencyUnitsSpec(allocator, voice, out, start, if (scale != null) currencyScaleMatch(text[start..]) else null, singular, usd);
}

fn appendDollarAmount(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), text: []const u8, start: usize, phrase_start: bool, trailing: NumberPart, grouped_remainder: ?usize) !usize {
    const usd = CurrencySpec{ .symbol_len = 1, .singular = "dollar", .plural = "dollars", .minor_singular = "cent", .minor_plural = "cents" };
    return appendCurrencyAmount(allocator, voice, out, text, start, phrase_start, trailing, grouped_remainder, usd);
}

fn appendCurrencyAmount(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), text: []const u8, start: usize, phrase_start: bool, trailing: NumberPart, grouped_remainder: ?usize, cur: CurrencySpec) !usize {
    var end = start;
    const grouped = grouped_remainder orelse blk: {
        while (end < text.len and std.ascii.isDigit(text[end])) end += 1;
        break :blk numberIntegerEnd(text, start, end, .{ .trailing = trailing });
    };
    const integer = std.mem.trimStart(u8, text[start..grouped], "0");
    const fractional = grouped + @intFromBool(grouped < text.len and isDecimalPoint(text, grouped));
    end = fractional;
    while (end < text.len and std.ascii.isDigit(text[end])) end += 1;
    const digits = text[fractional..end];

    // Monetary scales and sub-cent prices retain all written decimal digits.
    const scale = currencyScaleMatch(text[end..]);
    const has_minor = cur.minor_singular != null;
    const decimal = (!has_minor and digits.len > 0) or digits.len > 2 or (scale != null and digits.len > 0);
    const cents: u8 = if (decimal or digits.len == 0) 0 else (digits[0] - '0') * 10 + (if (digits.len == 2) digits[1] - '0' else 0);
    const say_major = grouped_remainder != null or integer.len != 0 or cents == 0;
    if (say_major) {
        if (grouped_remainder != null) {
            try appendGroupedDigits(allocator, voice, out, text[start..grouped], phrase_start);
        } else {
            try appendInteger(allocator, voice, out, if (integer.len == 0) "0" else integer, phrase_start, false);
        }
        if (trailing == .currency_grouped and grouped == text.len) return grouped;
        if (decimal and digits.len > 0) {
            try appendWordPhonemes(allocator, voice, out, "point", false, "");
            try appendDigits(allocator, voice, out, digits, false);
        }
        if (decimal and trailing == .currency and end == text.len) return end;
        const singular = grouped_remainder == null and scale == null and std.mem.eql(u8, integer, "1") and !(decimal and digits.len > 0);
        end = try appendCurrencyUnitsSpec(allocator, voice, out, end, scale, singular, cur);
    }
    if (cents > 0) {
        if (say_major) try appendWordPhonemes(allocator, voice, out, "and", false, "");
        try appendUnder1000(allocator, voice, out, cents, !say_major and phrase_start, false);
        try appendWordPhonemes(allocator, voice, out, if (cents == 1) cur.minor_singular.? else cur.minor_plural.?, false, "");
    }
    return end;
}

fn appendYear(allocator: std.mem.Allocator, voice: *const ovox.Voice, out: *std.ArrayList(PhonemeTarget), year: u16, first: bool) !void {
    if (year < 1000) return appendUnder1000(allocator, voice, out, year, first, false);
    const low = year % 100;
    if (year % 1000 < 10) {
        try appendUnder1000(allocator, voice, out, year / 1000, first, false);
        try appendWordPhonemes(allocator, voice, out, "thousand", false, "");
        if (low != 0) try appendUnder1000(allocator, voice, out, low, false, false);
        return;
    }
    try appendUnder1000(allocator, voice, out, year / 100, first, false);
    if (low == 0) return appendWordPhonemes(allocator, voice, out, "hundred", false, "");
    if (low < 10) try appendWordPhonemes(allocator, voice, out, "oh", false, "");
    try appendUnder1000(allocator, voice, out, low, false, false);
}

fn appendNumberPhonemes(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    digits: []const u8,
    is_phrase_start: bool,
) !void {
    if (digits.len > 21 or (digits.len > 1 and digits[0] == '0')) {
        return appendDigits(allocator, voice, out, digits, is_phrase_start);
    }
    return appendInteger(allocator, voice, out, digits, is_phrase_start, false);
}

fn digitWord(d: u8) []const u8 {
    const words = [_][]const u8{ "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine" };
    return if (d < 10) words[d] else "zero";
}

fn appendUnder1000(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    n: u32,
    is_phrase_start: bool,
    ordinal: bool,
) !void {
    const units_ord = [_][]const u8{ "zeroth", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth" };
    const teens_ord = [_][]const u8{ "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth" };
    const tens_ord = [_][]const u8{ "", "", "twentieth", "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth", "ninetieth" };
    const teens = [_][]const u8{
        "ten",     "eleven",  "twelve",    "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    };
    const tens = [_][]const u8{
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    };
    if (n == 0) {
        try appendWordPhonemes(allocator, voice, out, if (ordinal) units_ord[0] else "zero", is_phrase_start, "");
        return;
    }
    var first = is_phrase_start;
    const h = n / 100;
    const r = n % 100;
    if (h > 0) {
        try appendWordPhonemes(allocator, voice, out, digitWord(@intCast(h)), first, "");
        first = false;
        try appendWordPhonemes(allocator, voice, out, if (ordinal and r == 0) "hundredth" else "hundred", false, "");
    }
    if (r >= 20) {
        try appendWordPhonemes(allocator, voice, out, if (ordinal and r % 10 == 0) tens_ord[r / 10] else tens[r / 10], first, "");
        first = false;
        if (r % 10 > 0) try appendWordPhonemes(allocator, voice, out, if (ordinal) units_ord[r % 10] else digitWord(@intCast(r % 10)), false, "");
    } else if (r >= 10) {
        try appendWordPhonemes(allocator, voice, out, if (ordinal) teens_ord[r - 10] else teens[r - 10], first, "");
    } else if (r > 0) {
        try appendWordPhonemes(allocator, voice, out, if (ordinal) units_ord[r] else digitWord(@intCast(r)), first, "");
    }
}

fn isNumericRangeHyphen(text: []const u8, hyphen: usize) bool {
    var lstart = hyphen;
    while (lstart > 0 and std.ascii.isDigit(text[lstart - 1])) lstart -= 1;
    var rend = hyphen + 1;
    while (rend < text.len and std.ascii.isDigit(text[rend])) rend += 1;
    if (rend < text.len and (text[rend] == '-' or std.ascii.isAlphabetic(text[rend]))) return false;
    if (lstart > 0 and text[lstart - 1] == '-') return false;
    const left = text[lstart..hyphen];
    const right = text[hyphen + 1 .. rend];
    const lval = std.fmt.parseInt(u32, left, 10) catch return false;
    const rval = std.fmt.parseInt(u32, right, 10) catch return false;
    if (rval <= lval) return false;
    // 4-digit year range (e.g. 1922-1992)
    if (left.len == 4 and right.len == 4 and lval >= 1500 and rval <= 2199) return true;
    // Chapter:verse range (e.g. Exodus 20:1-17, Mt 5:3-12)
    if (lstart > 0 and text[lstart - 1] == ':' and left.len <= 3 and right.len <= 3) return true;
    return false;
}

fn appendNumericUnit(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    text: []const u8,
    pos: usize,
    singular: bool,
) !?usize {
    if (pos >= text.len) return null;
    // Attached single-letter multipliers & gram unit (2x, 3.5x, 1920x1080, 225g)
    if (text[pos] == 'x') {
        if (pos + 1 < text.len and std.ascii.isDigit(text[pos + 1])) {
            // Avoid hex literals like 0x10
            if (!(pos >= 1 and text[pos - 1] == '0' and (pos == 1 or !std.ascii.isDigit(text[pos - 2])))) {
                try appendWordPhonemes(allocator, voice, out, "by", false, "");
                return pos + 1;
            }
        } else if (pos + 1 == text.len or !std.ascii.isAlphanumeric(text[pos + 1])) {
            try appendWordPhonemes(allocator, voice, out, "times", false, "");
            return pos + 1;
        }
    }
    if (text[pos] == 'g' and (pos + 1 == text.len or !std.ascii.isAlphanumeric(text[pos + 1]))) {
        try appendWordPhonemes(allocator, voice, out, if (singular) "gram" else "grams", false, "");
        return pos + 1;
    }
    var ustart = pos;
    if (ustart < text.len and text[ustart] == ' ') ustart += 1;
    if (ustart >= text.len) return null;
    // Multi-letter unambiguous metric & computing units (exact case)
    const UnitSpec = struct { sym: []const u8, sg: []const u8, pl: []const u8 };
    const units = [_]UnitSpec{
        .{ .sym = "Mbps", .sg = "megabit per second", .pl = "megabits per second" },
        .{ .sym = "Gbps", .sg = "gigabit per second", .pl = "gigabits per second" },
        .{ .sym = "kbps", .sg = "kilobit per second", .pl = "kilobits per second" },
        .{ .sym = "KiB", .sg = "kibibyte", .pl = "kibibytes" },
        .{ .sym = "MiB", .sg = "mebibyte", .pl = "mebibytes" },
        .{ .sym = "GiB", .sg = "gibibyte", .pl = "gibibytes" },
        .{ .sym = "TiB", .sg = "tebibyte", .pl = "tebibytes" },
        .{ .sym = "kHz", .sg = "kilohertz", .pl = "kilohertz" },
        .{ .sym = "MHz", .sg = "megahertz", .pl = "megahertz" },
        .{ .sym = "GHz", .sg = "gigahertz", .pl = "gigahertz" },
        .{ .sym = "fps", .sg = "frame per second", .pl = "frames per second" },
        .{ .sym = "bps", .sg = "bit per second", .pl = "bits per second" },
        .{ .sym = "KB", .sg = "kilobyte", .pl = "kilobytes" },
        .{ .sym = "MB", .sg = "megabyte", .pl = "megabytes" },
        .{ .sym = "GB", .sg = "gigabyte", .pl = "gigabytes" },
        .{ .sym = "TB", .sg = "terabyte", .pl = "terabytes" },
        .{ .sym = "PB", .sg = "petabyte", .pl = "petabytes" },
        .{ .sym = "Hz", .sg = "hertz", .pl = "hertz" },
        .{ .sym = "ms", .sg = "millisecond", .pl = "milliseconds" },
        .{ .sym = "ns", .sg = "nanosecond", .pl = "nanoseconds" },
        .{ .sym = "µs", .sg = "microsecond", .pl = "microseconds" },
        .{ .sym = "mm", .sg = "millimeter", .pl = "millimeters" },
        .{ .sym = "cm", .sg = "centimeter", .pl = "centimeters" },
        .{ .sym = "km", .sg = "kilometer", .pl = "kilometers" },
        .{ .sym = "mg", .sg = "milligram", .pl = "milligrams" },
        .{ .sym = "kg", .sg = "kilogram", .pl = "kilograms" },
        .{ .sym = "mL", .sg = "milliliter", .pl = "milliliters" },
        .{ .sym = "ml", .sg = "milliliter", .pl = "milliliters" },
        .{ .sym = "px", .sg = "pixel", .pl = "pixels" },
        .{ .sym = "kW", .sg = "kilowatt", .pl = "kilowatts" },
        .{ .sym = "MW", .sg = "megawatt", .pl = "megawatts" },
        .{ .sym = "mW", .sg = "milliwatt", .pl = "milliwatts" },
        .{ .sym = "mA", .sg = "milliamp", .pl = "milliamps" },
        .{ .sym = "mV", .sg = "millivolt", .pl = "millivolts" },
        .{ .sym = "dB", .sg = "decibel", .pl = "decibels" },
    };
    for (units) |u| {
        if (std.mem.startsWith(u8, text[ustart..], u.sym)) {
            const uend = ustart + u.sym.len;
            if (uend == text.len or !std.ascii.isAlphanumeric(text[uend])) {
                var words = std.mem.tokenizeScalar(u8, if (singular) u.sg else u.pl, ' ');
                while (words.next()) |w| try appendWordPhonemes(allocator, voice, out, w, false, "");
                return uend;
            }
        }
    }
    return null;
}

fn appendDottedInitialism(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    text: []const u8,
    start: usize,
    is_phrase_start: bool,
) !?usize {
    if (start > 0 and (std.ascii.isAlphanumeric(text[start - 1]) or text[start - 1] == '.')) return null;
    if (start + 3 >= text.len) return null;
    if (!std.ascii.isAlphabetic(text[start]) or text[start + 1] != '.' or
        !std.ascii.isAlphabetic(text[start + 2]) or text[start + 3] != '.') return null;
    var pos = start;
    var count: usize = 0;
    while (pos + 1 < text.len and std.ascii.isAlphabetic(text[pos]) and text[pos + 1] == '.') {
        pos += 2;
        count += 1;
        if (count > 8) return null;
    }
    if (count < 2) return null;
    // Check optional possessive 's or plural s right after the final period (e.g. U.K.'s)
    var has_s = false;
    var end = pos;
    if (end + 1 < text.len and text[end] == '\'' and (text[end + 1] == 's' or text[end + 1] == 'S') and
        (end + 2 == text.len or !std.ascii.isAlphanumeric(text[end + 2])))
    {
        has_s = true;
        end += 2;
    } else if (end < text.len and text[end] == 's' and (end + 1 == text.len or !std.ascii.isAlphanumeric(text[end + 1]))) {
        has_s = true;
        end += 1;
    } else if (end < text.len and std.ascii.isAlphanumeric(text[end])) {
        return null;
    }
    var letter_start = out.items.len;
    var k: usize = 0;
    while (k < count) : (k += 1) {
        if (letterPronunciation(text[start + k * 2])) |pron| {
            letter_start = out.items.len;
            try appendPronString(allocator, voice, out, pron, is_phrase_start and k == 0);
        }
    }
    if (has_s and out.items.len > letter_start)
        try appendInflectedEnding(allocator, voice, out, letter_start, "s", "Z", false);
    return end;
}

const RomanMatch = struct { value: u32, regnal: bool };

fn parseRomanValue(raw: []const u8) ?u32 {
    if (raw.len == 0 or raw.len > 7) return null;
    for (raw) |ch| {
        if (ch != 'I' and ch != 'V' and ch != 'X') return null;
    }
    const table = [_]struct { sym: []const u8, val: u32 }{
        .{ .sym = "I", .val = 1 },       .{ .sym = "II", .val = 2 },      .{ .sym = "III", .val = 3 },
        .{ .sym = "IV", .val = 4 },      .{ .sym = "V", .val = 5 },       .{ .sym = "VI", .val = 6 },
        .{ .sym = "VII", .val = 7 },     .{ .sym = "VIII", .val = 8 },    .{ .sym = "IX", .val = 9 },
        .{ .sym = "X", .val = 10 },      .{ .sym = "XI", .val = 11 },     .{ .sym = "XII", .val = 12 },
        .{ .sym = "XIII", .val = 13 },   .{ .sym = "XIV", .val = 14 },    .{ .sym = "XV", .val = 15 },
        .{ .sym = "XVI", .val = 16 },    .{ .sym = "XVII", .val = 17 },   .{ .sym = "XVIII", .val = 18 },
        .{ .sym = "XIX", .val = 19 },    .{ .sym = "XX", .val = 20 },     .{ .sym = "XXI", .val = 21 },
        .{ .sym = "XXII", .val = 22 },   .{ .sym = "XXIII", .val = 23 },  .{ .sym = "XXIV", .val = 24 },
        .{ .sym = "XXV", .val = 25 },    .{ .sym = "XXVI", .val = 26 },   .{ .sym = "XXVII", .val = 27 },
        .{ .sym = "XXVIII", .val = 28 }, .{ .sym = "XXIX", .val = 29 },   .{ .sym = "XXX", .val = 30 },
    };
    for (table) |entry| if (std.mem.eql(u8, raw, entry.sym)) return entry.val;
    return null;
}

fn isIsaiahCitationContext(before: []const u8, has_dot: bool) bool {
    if (has_dot) return true;
    const tb = std.mem.trimEnd(u8, before, " \t");
    if (tb.len == 0) return false;
    const last = tb[tb.len - 1];
    if (last == '(' or last == '[' or last == ';' or last == ',' or last == ':') return true;
    if (last == '!' or last == '?' or last == '\n' or last == '\r') return false;
    if (last == '.') {
        const w = immediateRawWordBefore(tb);
        return std.ascii.eqlIgnoreCase(w, "cf");
    }
    return true;
}

fn immediateRawWordBefore(before: []const u8) []const u8 {
    var s = std.mem.trimEnd(u8, before, " \t");
    if (s.len > 0 and s[s.len - 1] == '.') s = s[0 .. s.len - 1];
    if (s.len == 0 or !std.ascii.isAlphabetic(s[s.len - 1])) return "";
    var k = s.len;
    while (k > 0 and std.ascii.isAlphabetic(s[k - 1])) k -= 1;
    return s[k..];
}

fn followedByPronounIContinuation(after: []const u8) bool {
    const next = followingWord(after);
    if (next.len == 0) return false;
    return wordAmong(next, &.{
        "am",       "have",     "had",      "will",     "would",    "could",    "should",   "can",
        "may",      "might",    "must",     "do",       "did",      "don't",    "didn't",   "won't",
        "can't",    "haven't",  "hadn't",   "wouldn't", "couldn't", "shouldn't", "think",   "thought",
        "know",     "knew",     "want",     "wanted",   "need",     "needed",   "read",     "wrote",
        "write",    "took",     "take",     "asked",    "ask",      "saw",      "see",      "went",
        "go",       "got",      "get",      "made",     "make",     "found",    "find",     "used",
        "use",      "like",     "liked",    "love",     "loved",    "hope",     "hoped",    "wish",
        "feel",     "felt",     "believe",  "agree",    "agreed",   "guess",    "suppose",  "remember",
        "forget",   "forgot",   "hear",     "heard",    "mean",     "meant",    "said",     "say",
        "told",     "tell",     "gave",     "give",     "tried",    "try",      "built",    "build",
        "bought",   "buy",      "learned",  "learn",    "met",      "meet",     "left",     "leave",
        "kept",     "keep",     "held",     "hold",     "sent",     "send",     "spent",    "spend",
        "started",  "stopped",  "finished", "worked",   "lived",    "played",   "watched",  "checked",
        "just",     "also",     "never",    "always",   "still",    "really",   "already",  "only",
        "even",     "often",    "usually",  "almost",   "barely",   "actually",
    });
}

fn parseRomanInContext(raw: []const u8, prev_word: []const u8, before: []const u8, after: []const u8) ?RomanMatch {
    const val = parseRomanValue(raw) orelse return null;
    const regnal_names = &.{
        "john", "paul", "leo", "pius", "benedict", "gregory", "innocent", "boniface",
        "clement", "urban", "alexander", "nicholas", "stephen", "sixtus", "julius",
        "adrian", "francis", "henry", "charles", "louis", "edward", "george", "elizabeth",
        "philip", "james", "richard", "william", "pope", "king", "queen", "emperor",
        "tsar", "czar", "duke", "prince", "frederick", "ferdinand", "constantine", "justinian",
    };
    const structural_names = &.{
        "part", "book", "chapter", "section", "article", "session", "volume", "act",
        "scene", "council", "vatican", "war", "question", "treatise", "canon", "supplement",
        "objection", "appendix", "table", "figure", "phase", "stage", "tier", "type",
        "class", "grade", "level", "mark", "apollo", "voyager", "world",
    };
    const imm_prev = immediateRawWordBefore(before);
    const has_imm_prev = imm_prev.len > 0;
    const imm_prev_cap = has_imm_prev and std.ascii.isUpper(imm_prev[0]);
    const trimmed_after = std.mem.trimStart(u8, after, " \t");
    const after_punct_or_end = trimmed_after.len == 0 or
        std.mem.indexOfScalar(u8, ",.;:)]-('\"", trimmed_after[0]) != null;
    const hyphen_roman_after = after.len >= 2 and after[0] == '-' and parseRomanValue(blk: {
        var k: usize = 1;
        while (k < after.len and std.ascii.isUpper(after[k])) k += 1;
        break :blk after[1..k];
    }) != null;
    if (has_imm_prev and wordAmong(prev_word, regnal_names)) {
        if (raw.len >= 2) return .{ .value = val, .regnal = true };
        // Single-letter regnal "I" (e.g. "John Paul I", "Pope Leo I", "Henry I of England"):
        // never rewrite ordinary English pronoun "I" ("Tell John I said hi").
        if (imm_prev_cap and !followedByPronounIContinuation(after)) {
            var before_imm = std.mem.trimEnd(u8, before, " \t");
            if (before_imm.len > 0 and before_imm[before_imm.len - 1] == '.') before_imm = before_imm[0 .. before_imm.len - 1];
            before_imm = before_imm[0 .. before_imm.len - imm_prev.len];
            const prev2 = takePrecedingWord(&before_imm);
            const has_title_prev2 = wordAmong(prev2, &.{ "pope", "king", "queen", "emperor", "tsar", "czar", "duke", "prince", "saint", "st", "john", "paul", "leo", "pius", "benedict", "gregory", "charles", "henry", "louis", "edward", "george", "elizabeth", "william", "richard", "philip", "james", "frederick", "ferdinand", "alexander", "nicholas", "constantine" });
            const next_w = followingWord(after);
            if (has_title_prev2 or after_punct_or_end or std.ascii.eqlIgnoreCase(next_w, "of"))
                return .{ .value = val, .regnal = true };
        }
    }
    if (has_imm_prev and wordAmong(prev_word, structural_names)) {
        if (raw.len >= 2 or hyphen_roman_after) return .{ .value = val, .regnal = false };
        // Single-letter structural "I" (e.g. "Book I of", "Part I, Q. 2", "World War I"):
        // never rewrite relative-clause pronoun "I" ("The book I read", "The class I took").
        if (!followedByPronounIContinuation(after) and (imm_prev_cap or after_punct_or_end))
            return .{ .value = val, .regnal = false };
    }
    // Hyphenated Roman pair (e.g. Part I-II, Part II-II)
    const trimmed_before = std.mem.trimEnd(u8, before, " \t");
    if (trimmed_before.len >= 2 and trimmed_before[trimmed_before.len - 1] == '-') {
        var k = trimmed_before.len - 1;
        while (k > 0 and std.ascii.isUpper(trimmed_before[k - 1])) k -= 1;
        if (parseRomanValue(trimmed_before[k .. trimmed_before.len - 1]) != null)
            return .{ .value = val, .regnal = false };
    }
    if (hyphen_roman_after) return .{ .value = val, .regnal = false };
    // Bare multi-letter Roman numerals without regnal/structural/hyphenated context:
    // conservatively exclude tokens that collide with common acronyms/terms (IV, VI, IX, XI, XV, XX, XXX).
    if (raw.len >= 2) {
        if (after.len > 0 and (std.ascii.isAlphanumeric(after[0]) or after[0] == '_')) return null;
        if (before.len > 0 and (std.ascii.isAlphanumeric(before[before.len - 1]) or before[before.len - 1] == '_')) return null;
        if (wordAmong(raw, &.{ "IV", "VI", "IX", "XI", "XV", "XX", "XXX" })) return null;
        return .{ .value = val, .regnal = false };
    }
    return null;
}

fn bareMonthOrWeekday(raw_word: []const u8, typed_word: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    if (raw_word.len == 0 or !std.ascii.isUpper(raw_word[0])) return null;
    if (after.len > 0 and after[0] == '.') return null;
    if (reading.weekday(typed_word)) |full_day| {
        const rest = std.mem.trimStart(u8, after, " \t");
        if (rest.len >= 2 and rest[0] == ',') {
            const after_comma = std.mem.trimStart(u8, rest[1..], " \t");
            if (after_comma.len > 0 and std.ascii.isDigit(after_comma[0])) return full_day;
            if (after_comma.len > 0 and std.ascii.isUpper(after_comma[0])) {
                var k: usize = 0;
                while (k < after_comma.len and std.ascii.isAlphabetic(after_comma[k])) : (k += 1) {}
                if (reading.monthId(after_comma[0..k]) != null) return full_day;
            }
        }
        return null;
    }
    if (typed_word.len == 3 or std.mem.eql(u8, typed_word, "sept")) {
        if (reading.monthId(typed_word)) |m| {
            const full = reading.months[m - 1];
            if (std.mem.eql(u8, typed_word, full)) return null; // "may"
            // "Dec 21, 2026" or "19 Dec 2026"
            const nw = followingWord(after);
            if (nw.len >= 1 and nw.len <= 2) {
                if (std.fmt.parseInt(u8, nw, 10)) |day| {
                    if (reading.validDay(2000, m, day)) return full;
                } else |_| {}
            }
            if (nw.len == 4) {
                if (std.fmt.parseInt(u16, nw, 10)) |yr| {
                    if (yr >= 1000 and yr <= 2199) {
                        const pw = std.mem.trimEnd(u8, before, " \t");
                        var ds = pw.len;
                        while (ds > 0 and std.ascii.isDigit(pw[ds - 1])) ds -= 1;
                        if (pw.len - ds >= 1 and pw.len - ds <= 2) {
                            if (std.fmt.parseInt(u8, pw[ds..], 10)) |day| {
                                if (reading.validDay(yr, m, day)) return full;
                            } else |_| {}
                        }
                    }
                } else |_| {}
            }
        }
    }
    return null;
}

fn isAlwaysInitialism(raw: []const u8, after: []const u8) bool {
    const exact = [_][]const u8{
        "AI",  "OS",  "EST", "ET",  "IDE", "AST", "AR",  "UN",
        "DOI", "EV",  "NES", "EE",  "ROI", "IMO", "IO",  "UI",
        "ST",  "OOP", "VM",  "VCS", "API", "CPU", "GPU", "LLM",
        "PNG", "GMO", "UAV", "EP",  "PDF", "URL", "SQL",
    };
    for (exact) |tok| if (std.mem.eql(u8, raw, tok)) return true;
    if (std.mem.eql(u8, raw, "CO") and after.len > 0 and std.ascii.isDigit(after[0])) return true;
    return false;
}

fn isPronounceableAcronym(raw: []const u8) bool {
    const words = [_][]const u8{
        "FLOP", "NASA", "RAM", "LAN", "WAN", "BLOB", "CRUD", "BIOS", "MIPS",
        "LISP", "UNIX", "ANSI", "NIST", "CERN", "JSON", "PAC", "DOS", "ELF",
        "RAW",  "LAB",  "PEW", "SAG", "NET", "FUSE", "WOFF", "JPEG",
    };
    for (words) |w| if (std.mem.eql(u8, raw, w)) return true;
    return false;
}

fn secondFollowingWord(after: []const u8) []const u8 {
    var i: usize = 0;
    while (i < after.len and !std.ascii.isAlphabetic(after[i])) : (i += 1) {}
    while (i < after.len and (std.ascii.isAlphabetic(after[i]) or after[i] == '\'')) : (i += 1) {}
    return followingWord(after[i..]);
}

fn jobInContext(raw_word: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    const is_poss = std.mem.eql(u8, raw_word, "Job's");
    if (!is_poss and !std.mem.eql(u8, raw_word, "Job")) return null;
    const pron = if (is_poss) "JH OW1 B Z" else "JH OW1 B";
    if (reading.startsWithChapterVerse(after)) return pron;
    const trimmed_after = std.mem.trimStart(u8, after, " \t");
    // Job IDs ("Job 1", "CI Job 1", "Job #3") are plain employment/CI jobs, not biblical Job.
    if (trimmed_after.len > 0 and (std.ascii.isDigit(trimmed_after[0]) or trimmed_after[0] == '#')) return null;
    const next = followingWord(after);
    const plain_next = &.{
        "search", "market", "posting", "postings", "title", "titles", "description", "descriptions",
        "interview", "interviews", "offer", "offers", "application", "applications", "opening",
        "openings", "growth", "cut", "cuts", "loss", "losses", "security", "training", "board",
        "boards", "site", "sites", "queue", "queues", "runner", "runners", "status", "id", "ids",
        "failed", "completed", "succeeded", "passed", "canceled", "cancelled", "exited", "started",
        "finished", "stopped", "aborted", "killed", "skipped", "queued", "pending", "running",
        "control", "scheduler", "listing", "listings", "hunting", "seeker", "seekers",
        "satisfaction", "performance", "creation", "opportunity", "opportunities",
        "fair", "fairs", "center", "centre", "done", "well", "name", "number", "step", "steps",
        "log", "logs", "output", "summary", "matrix", "timeout", "duration", "state",
    };
    if (wordAmong(next, plain_next)) return null;
    var pref = before;
    const prev = takePrecedingWord(&pref);
    const plain_prev = &.{
        "good", "great", "nice", "bad", "new", "old", "dream", "day", "night", "first", "last",
        "next", "best", "worst", "real", "hard", "easy", "side", "odd", "inside", "paint",
        "hand", "nose", "cron", "batch", "build", "background", "print", "test", "ci", "cd",
        "active", "pending", "queued", "running", "failed", "completed", "finished", "scheduled",
        "remote", "summer", "temp", "temporary", "permanent", "workflow", "pipeline", "worker",
        "daemon", "periodic", "recurring", "manual", "auto", "automated", "create", "start",
        "stop", "run", "cancel", "delete", "kill", "retry", "submit", "trigger", "dispatch",
        "deploy", "release", "lint", "check", "verify", "backup", "sync", "a", "an", "the",
        "my", "your", "his", "her", "our", "their", "this", "that", "every", "any", "no",
    };
    if (wordAmong(prev, plain_prev)) return null;
    if (is_poss) return pron;
    const trimmed_before = std.mem.trimEnd(u8, before, " \t\"'([{");
    const at_start = trimmed_before.len == 0 or std.mem.indexOfScalar(u8, ".!?;:\r\n", trimmed_before[trimmed_before.len - 1]) != null;
    if (!at_start) {
        // Title-case UI/CI headings ("Active Job", "Custom Job") have a capitalized preceding word;
        // in biblical prose the preceding word is lowercase ("Book of Job", "answered Job", "to Job")
        // or a biblical/honorific title ("Saint Job", "Patriarch Job").
        const imm_prev = immediateRawWordBefore(before);
        if (imm_prev.len > 0 and std.ascii.isUpper(imm_prev[0]) and !wordAmong(prev, &.{ "saint", "st", "patriarch", "prophet", "book" }))
            return null;
        return pron;
    }
    // Sentence-initial "Job": conservatively require clear biblical/biographical continuations
    // so terminal/CI messages ("Job is slow", "Job was fast", "Job has 3 steps") stay plain "job".
    if (std.ascii.eqlIgnoreCase(next, "was")) {
        const next2 = secondFollowingWord(after);
        if (wordAmong(next2, &.{
            "a", "an", "the", "blameless", "upright", "righteous", "perfect", "rich", "old",
            "patient", "faithful", "tested", "stricken", "afflicted", "innocent", "born",
            "from", "living", "sitting", "one", "not", "very", "still",
        })) return pron;
        return null;
    }
    if (std.ascii.eqlIgnoreCase(next, "is")) {
        const next2 = secondFollowingWord(after);
        if (wordAmong(next2, &.{
            "a", "an", "the", "remembered", "known", "famous", "called", "described",
            "portrayed", "shown", "seen", "presented", "tested", "one",
        })) return pron;
        return null;
    }
    if (std.ascii.eqlIgnoreCase(next, "had")) {
        const next2 = secondFollowingWord(after);
        if (wordAmong(next2, &.{
            "seven", "three", "ten", "sons", "daughters", "children", "flocks", "herds",
            "many", "great", "no", "been", "not", "spoken", "lost", "suffered",
        })) return pron;
        return null;
    }
    if (wordAmong(next, &.{
        "said", "answered", "replied", "spoke", "prayed", "cried", "cursed", "arose",
        "rose", "fell", "lived", "died", "knew", "went", "offered", "tore",
        "heard", "saw", "stood", "sat",
    })) return pron;
    return null;
}

fn polishInContext(raw_word: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    if (!std.mem.eql(u8, raw_word, "Polish")) return null;
    const trimmed_before = std.mem.trimEnd(u8, before, " \t\"'([{");
    const at_start = trimmed_before.len == 0 or std.mem.indexOfScalar(u8, ".!?;:\r\n", trimmed_before[trimmed_before.len - 1]) != null;
    if (!at_start) return "P OW1 L IH0 SH";
    const next = followingWord(after);
    if (wordAmong(next, &.{ "the", "a", "an", "your", "my", "this", "that", "it", "them", "up", "off" })) return null;
    return "P OW1 L IH0 SH";
}

fn appendBiblicalEncoded(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    encoded: []const u8,
    is_phrase_start: bool,
) !bool {
    const start = out.items.len;
    for (encoded) |code| {
        const dec = biblical_names.decodePhone(code) orelse {
            out.shrinkRetainingCapacity(start);
            return false;
        };
        const pid = voice.findPhonemeId(dec.name) orelse {
            out.shrinkRetainingCapacity(start);
            return false;
        };
        try out.append(allocator, .{
            .phoneme_id = pid,
            .stress = dec.stress,
            .pos_in_word = 2,
            .pos_in_phrase = if (is_phrase_start) 0 else 1,
        });
    }
    if (out.items.len == start) return false;
    if (out.items.len == start + 1) out.items[start].pos_in_word = 0 else markJoinedWord(out.items[start..]);
    return true;
}

fn appendBiblicalProper(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    raw_word: []const u8,
    word_lower: []const u8,
    is_phrase_start: bool,
) !bool {
    if (raw_word.len < 3 or !std.ascii.isUpper(raw_word[0])) return false;
    // Skip ALL-CAPS tokens so acronyms are never mistaken for proper names.
    var all_caps = true;
    for (raw_word) |ch| if (std.ascii.isLower(ch)) {
        all_caps = false;
        break;
    };
    if (all_caps) return false;
    const start = out.items.len;
    if (biblical_names.lookup(word_lower)) |enc| {
        if (try appendBiblicalEncoded(allocator, voice, out, enc, is_phrase_start)) return true;
    }
    // Possessive 's (e.g. Hezekiah's, Nebuchadnezzar's)
    if (possessiveStem(word_lower)) |stem| {
        if (biblical_names.lookup(stem)) |enc| {
            if (try appendBiblicalEncoded(allocator, voice, out, enc, is_phrase_start)) {
                try appendInflectedEnding(allocator, voice, out, start, "s", "Z", false);
                return true;
            }
        }
    }
    // Plural -s (e.g. Moabites, Amalekites, Gileadites)
    if (word_lower.len > 4 and word_lower[word_lower.len - 1] == 's') {
        const stem = word_lower[0 .. word_lower.len - 1];
        if (biblical_names.lookup(stem)) |enc| {
            if (try appendBiblicalEncoded(allocator, voice, out, enc, is_phrase_start)) {
                try appendInflectedEnding(allocator, voice, out, start, "s", "Z", false);
                return true;
            }
        }
    }
    // Productive demonym -ite / -ites (e.g. Gileadite, Gileadites, Moabite, Midianite)
    const is_ites = word_lower.len > 7 and std.mem.endsWith(u8, word_lower, "ites");
    const is_ite = !is_ites and word_lower.len > 6 and std.mem.endsWith(u8, word_lower, "ite");
    if (is_ite or is_ites) {
        const stem = word_lower[0 .. word_lower.len - @as(usize, if (is_ites) 4 else 3)];
        if (biblical_names.lookup(stem)) |enc| {
            if (try appendBiblicalEncoded(allocator, voice, out, enc, is_phrase_start)) {
                try appendPronString(allocator, voice, out, if (is_ites) "AY2 T S" else "AY2 T", false);
                markJoinedWord(out.items[start..]);
                return true;
            }
        }
    }
    return false;
}

fn appendTransparentPrefix(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    word: []const u8,
    is_phrase_start: bool,
) !bool {
    const PrefixSpec = struct { text: []const u8, pron: []const u8, primary_prefix: bool, min_tail: usize, allow_spelling: bool };
    const prefixes = [_]PrefixSpec{
        .{ .text = "counter", .pron = "K AW2 N T ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "pseudo", .pron = "S UW2 D OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "crypto", .pron = "K R IH2 P T OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "micro", .pron = "M AY1 K R OW0", .primary_prefix = true, .min_tail = 4, .allow_spelling = true },
        .{ .text = "macro", .pron = "M AE1 K R OW0", .primary_prefix = true, .min_tail = 4, .allow_spelling = true },
        .{ .text = "multi", .pron = "M AH1 L T IY0", .primary_prefix = true, .min_tail = 4, .allow_spelling = true },
        .{ .text = "proto", .pron = "P R OW2 T OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "cyber", .pron = "S AY2 B ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "hyper", .pron = "HH AY2 P ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "super", .pron = "S UW2 P ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "inter", .pron = "IH2 N T ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "intra", .pron = "IH2 N T R AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "infra", .pron = "IH2 N F R AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "ultra", .pron = "AH2 L T R AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "neuro", .pron = "N UH2 R OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "under", .pron = "AH2 N D ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "local", .pron = "L OW1 K AH0 L", .primary_prefix = true, .min_tail = 4, .allow_spelling = false },
        .{ .text = "meta", .pron = "M EH1 T AH0", .primary_prefix = true, .min_tail = 4, .allow_spelling = true },
        .{ .text = "mono", .pron = "M AA1 N OW0", .primary_prefix = true, .min_tail = 4, .allow_spelling = true },
        .{ .text = "auto", .pron = "AO1 T OW0", .primary_prefix = true, .min_tail = 4, .allow_spelling = true },
        .{ .text = "anti", .pron = "AE2 N T IY0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "post", .pron = "P OW2 S T", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "over", .pron = "OW2 V ER0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "tele", .pron = "T EH2 L AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "mega", .pron = "M EH2 G AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "giga", .pron = "G IH2 G AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "tera", .pron = "T EH2 R AH0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "nano", .pron = "N AE2 N OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "pico", .pron = "P IY2 K OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = true },
        .{ .text = "semi", .pron = "S EH2 M IY0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "omni", .pron = "AA2 M N IY0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "poly", .pron = "P AA2 L IY0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "pre", .pron = "P R IY2", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "non", .pron = "N AA2 N", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "sub", .pron = "S AH2 B", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "bio", .pron = "B AY2 OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "geo", .pron = "JH IY2 OW0", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "mis", .pron = "M IH2 S", .primary_prefix = false, .min_tail = 4, .allow_spelling = false },
        .{ .text = "up", .pron = "AH1 P", .primary_prefix = true, .min_tail = 5, .allow_spelling = false },
    };
    for (prefixes) |pref| {
        if (word.len < pref.text.len + pref.min_tail) continue;
        if (!std.mem.startsWith(u8, word, pref.text)) continue;
        const tail = word[pref.text.len..];
        const start = out.items.len;
        const stored = lookupVoiceDict(voice, tail);
        // For productive pre-/sub-/de- verbs/nouns whose root is regular enough to be pruned from compact.ovox
        // (e.g. precompile, submodule, deserialize), check whether a regular inflection of tail is in dict!
        const attested_tail = stored != null or hasProductiveVerbBase(voice, tail) or blk: {
            if (tail.len < 5 or tail.len > 252) break :blk false;
            var buf: [255]u8 = undefined;
            @memcpy(buf[0..tail.len], tail);
            buf[tail.len] = 's';
            if (lookupVoiceDict(voice, buf[0 .. tail.len + 1]) != null) break :blk true;
            break :blk false;
        };
        try appendPronString(allocator, voice, out, pref.pron, is_phrase_start);
        const tail_start = out.items.len;
        if (stored) |pron| {
            try appendDictionaryPron(allocator, voice, out, pron, false);
        } else if (try appendKnownInflection(allocator, voice, out, tail, false)) {
            // Resolved via regular inflection of dictionary stem
        } else if ((pref.allow_spelling or attested_tail) and options.learned_spelling and try appendSpelling(allocator, voice, out, tail, false)) {
            // Resolved via neural spelling model on attested or combining-form tail
        } else {
            out.shrinkRetainingCapacity(start);
            continue;
        }
        if (out.items.len == tail_start) {
            out.shrinkRetainingCapacity(start);
            continue;
        }
        if (pref.primary_prefix) {
            for (out.items[tail_start..]) |*ph| {
                if (ph.stress == 1) ph.stress = 2;
            }
        }
        markJoinedWord(out.items[start..]);
        return true;
    }
    return false;
}

fn appendLtsFallback(
    allocator: std.mem.Allocator,
    voice: *const ovox.Voice,
    out: *std.ArrayList(PhonemeTarget),
    word: []const u8,
    is_phrase_start: bool,
) !void {
    const start_len = out.items.len;
    const sil_id = voice.findPhonemeId("SIL") orelse 0;
    var i: usize = 0;
    var stressed_first_vowel = false;

    while (i < word.len) {
        const rem = word[i..];
        var ph: []const u8 = "AH";
        var step: usize = 1;
        var is_vowel = false;

        if (rem.len >= 2) {
            if (std.mem.eql(u8, rem[0..2], "sh")) {
                ph = "SH";
                step = 2;
            } else if (std.mem.eql(u8, rem[0..2], "ch")) {
                ph = "CH";
                step = 2;
            } else if (std.mem.eql(u8, rem[0..2], "th")) {
                ph = "TH";
                step = 2;
            } else if (std.mem.eql(u8, rem[0..2], "ph")) {
                ph = "F";
                step = 2;
            } else if (std.mem.eql(u8, rem[0..2], "ng")) {
                ph = "NG";
                step = 2;
            } else if (std.mem.eql(u8, rem[0..2], "ee") or std.mem.eql(u8, rem[0..2], "ea")) {
                ph = "IY";
                step = 2;
                is_vowel = true;
            } else if (std.mem.eql(u8, rem[0..2], "oo")) {
                ph = "UW";
                step = 2;
                is_vowel = true;
            } else if (std.mem.eql(u8, rem[0..2], "ai") or std.mem.eql(u8, rem[0..2], "ay")) {
                ph = "EY";
                step = 2;
                is_vowel = true;
            } else if (std.mem.eql(u8, rem[0..2], "ou") or std.mem.eql(u8, rem[0..2], "ow")) {
                ph = "AW";
                step = 2;
                is_vowel = true;
            } else if (std.mem.eql(u8, rem[0..2], "er") or std.mem.eql(u8, rem[0..2], "ir") or std.mem.eql(u8, rem[0..2], "ur")) {
                ph = "ER";
                step = 2;
                is_vowel = true;
            } else if (std.mem.eql(u8, rem[0..2], "ck")) {
                ph = "K";
                step = 2;
            } else if (rem[0] == rem[1]) {
                i += 1;
                continue;
            }
        }
        if (step == 1) {
            switch (rem[0]) {
                'a' => {
                    ph = "AE";
                    is_vowel = true;
                },
                'b' => ph = "B",
                'c' => ph = if (rem.len > 1 and (rem[1] == 'e' or rem[1] == 'i' or rem[1] == 'y')) "S" else "K",
                'd' => ph = "D",
                'e' => {
                    if (i + 1 == word.len and word.len > 2) {
                        i += 1;
                        continue;
                    }
                    ph = "EH";
                    is_vowel = true;
                },
                'f' => ph = "F",
                'g' => ph = "G",
                'h' => ph = "HH",
                'i' => {
                    ph = "IH";
                    is_vowel = true;
                },
                'j' => ph = "JH",
                'k' => ph = "K",
                'l' => ph = "L",
                'm' => ph = "M",
                'n' => ph = "N",
                'o' => {
                    ph = "AA";
                    is_vowel = true;
                },
                'p' => ph = "P",
                'q' => ph = "K",
                'r' => ph = "R",
                's' => ph = "S",
                't' => ph = "T",
                'u' => {
                    ph = "AH";
                    is_vowel = true;
                },
                'v' => ph = "V",
                'w' => ph = "W",
                'x' => ph = "S",
                'y' => {
                    ph = if (i == 0) "Y" else "IY";
                    is_vowel = (i > 0);
                },
                'z' => ph = "Z",
                else => {
                    i += 1;
                    continue;
                },
            }
        }
        var stress: u8 = 0;
        if (is_vowel and !stressed_first_vowel) {
            stress = 1;
            stressed_first_vowel = true;
        }
        const pid = voice.findPhonemeId(ph) orelse sil_id;
        try out.append(allocator, .{
            .phoneme_id = pid,
            .stress = stress,
            .pos_in_word = 2,
            .pos_in_phrase = if (is_phrase_start) 0 else 1,
        });
        i += step;
    }

    const added = out.items.len - start_len;
    if (added == 1) {
        out.items[start_len].pos_in_word = 0;
    } else if (added > 1) {
        out.items[start_len].pos_in_word = 1;
        out.items[out.items.len - 1].pos_in_word = 3;
    }
}

test "CART stress uses the second emitted phone and retains legacy first-vowel stress" {
    var phones = std.mem.zeroes([2]ovox.PhonemeParams);
    @memcpy(phones[0].name[0..2], "AH");
    phones[0].flags = ovox.FLAG_VOWEL;
    phones[1].name[0] = 'K';
    var roots: [26]u32 = @splat(ovox.EMPTY_NODE);
    roots[0] = 0;
    roots[1] = 1;
    var nodes = [_]ovox.LtsNode{
        .{ .feature = 0, .threshold = 10, .left_or_p1 = 0, .right_or_p2 = 0xFFFF },
        .{ .feature = 0, .threshold = 240 << 8, .left_or_p1 = 1, .right_or_p2 = 0 },
    };
    const voice = ovox.Voice{
        .allocator = std.testing.allocator,
        .raw = &.{},
        .header = std.mem.zeroes(ovox.Header),
        .phonemes = &phones,
        .lts_nodes = &nodes,
        .lts_roots = &roots,
        .dict_blob = &.{},
    };
    var out: std.ArrayList(PhonemeTarget) = .empty;
    defer out.deinit(std.testing.allocator);
    for ([_]usize{ 2, 0 }) |expected| {
        out.clearRetainingCapacity();
        try appendCartLts(std.testing.allocator, &voice, &out, "ab", true);
        for (out.items, 0..) |phone, index| try std.testing.expectEqual(@as(u8, @intFromBool(index == expected)), phone.stress);
        for (&nodes) |*node| node.threshold = 0;
    }
}

test "dictionary stems and their inflections form one phonological word" {
    const names = [_][]const u8{ "SIL", "P", "AE", "K", "T", "IH", "D", "S", "Z", "EY", "IY", "AH", "L", "EH", "R", "NG", "UW", "N" };
    var phones = std.mem.zeroes([names.len]ovox.PhonemeParams);
    for (&phones, names) |*phone, name| @memcpy(phone.name[0..name.len], name);
    const index = "\x01\x00\x00\x00\x00\x00\x00\x00";
    const selection = "\x02\x00\x00\x00\x00\x00\x00\x00\x17\x00\x00\x00" ++
        "select\tS AH0 L EH1 K T\nselected\tS AH0 L EH1 K T IH0 D\n";
    const parts = "\x02\x00\x00\x00\x00\x00\x00\x00\x0a\x00\x00\x00" ++
        "key\tK IY1\npass\tP AE1 S\n";
    for ([_][3][]const u8{
        .{ index ++ "pack\tP AE1 K\n", "packed", "P AE K T" },
        .{ index ++ "test\tT AE1 S T\n", "tested", "T AE S T IH D" },
        .{ index ++ "pace\tP EY1 S\n", "paces", "P EY S IH Z" },
        .{ index ++ "pack\tP AE1 K\n", "packs", "P AE K S" },
        .{ index ++ "tap\tT AE1 P\n", "tapping", "T AE P IH NG" },
        .{ index ++ "carry\tK AE1 R IY0\n", "carried", "K AE R IY D" },
        .{ index ++ "carry\tK AE1 R IY0\n", "carries", "K AE R IY Z" },
        .{ index ++ "pace\tP EY1 S\n", "pacing", "P EY S IH NG" },
        .{ parts, "passkey", "P AE S K IY" },
        .{ parts, "passkeys", "P AE S K IY Z" },
        .{ selection, "deselect", "D IY S AH L EH K T" },
        .{ index ++ "selected\tS AH0 L EH1 K T IH0 D\n", "reselected", "R IY S AH L EH K T IH D" },
        .{ index ++ "tune\tT UW1 N\n", "detuned", "D IY T UW N D" },
        .{ index ++ "test\tT EH1 S T\n", "untested", "AH N T EH S T IH D" },
    }) |entry| {
        if (!options.learned_spelling and std.mem.eql(u8, entry[0], parts)) continue;
        if (!options.productive_word_rules and wordAmong(entry[1], &.{ "detuned", "untested" })) continue;
        const voice = ovox.Voice{
            .allocator = std.testing.allocator,
            .raw = &.{},
            .header = std.mem.zeroes(ovox.Header),
            .phonemes = &phones,
            .lts_nodes = &.{},
            .lts_roots = &.{},
            .dict_blob = entry[0],
        };
        var targets: std.ArrayList(PhonemeTarget) = .empty;
        defer targets.deinit(std.testing.allocator);
        try appendWordPhonemes(std.testing.allocator, &voice, &targets, entry[1], true, "");
        if (std.mem.eql(u8, entry[1], "untested")) {
            try std.testing.expectEqual(2, targets.items[0].stress);
            try std.testing.expectEqual(1, targets.items[3].stress);
        }
        var expected = std.mem.tokenizeScalar(u8, entry[2], ' ');
        for (targets.items, 0..) |phone, i| {
            try std.testing.expectEqualStrings(expected.next() orelse return error.ExtraPhone, voice.phonemeName(phone.phoneme_id));
            const position: u8 = if (i == 0) 1 else if (i + 1 == targets.items.len) 3 else 2;
            try std.testing.expectEqual(position, phone.pos_in_word);
        }
        try std.testing.expect(expected.next() == null);
    }
}

test "weak function words use the next spoken onset" {
    const names = [_][]const u8{ "SIL", "DH", "AH", "IY", "AE", "K", "T", "UW", "UH" };
    var phones = std.mem.zeroes([names.len]ovox.PhonemeParams);
    for (&phones, names, 0..) |*phone, name, id| {
        @memcpy(phone.name[0..name.len], name);
        phone.flags = switch (id) {
            0 => ovox.FLAG_SILENCE,
            2, 3, 4, 7, 8 => ovox.FLAG_VOWEL | ovox.FLAG_VOICED,
            else => 0,
        };
    }
    const voice = ovox.Voice{
        .allocator = std.testing.allocator,
        .raw = &.{},
        .header = std.mem.zeroes(ovox.Header),
        .phonemes = &phones,
        .lts_nodes = &.{},
        .lts_roots = &.{},
        .dict_blob = "\x02\x00\x00\x00\x00\x00\x00\x00\x0b\x00\x00\x00the\tDH AH0\nto\tT UW1\n",
    };
    for ([_][2][]const u8{ .{ "the apple", "IY" }, .{ "the cat", "AH" }, .{ "the, apple", "AH" }, .{ "to cat", "AH" }, .{ "to apple", "UH" }, .{ "to, apple", "UW" }, .{ "TO cat", "UW" }, .{ "to the apple", "AH" } }) |pair| {
        const targets = try textToPhonemes(std.testing.allocator, &voice, pair[0]);
        defer std.testing.allocator.free(targets);
        try std.testing.expectEqualStrings(pair[1], voice.phonemeName(targets[2].phoneme_id));
        try std.testing.expectEqual(@as(u8, 0), targets[2].stress);
    }
}

test "bare command labels supply a pronunciation role without changing ordinary phrases" {
    try std.testing.expectEqual(homograph.Role.verb, homographRole("close", "Close", "", " Search").?);
    try std.testing.expectEqual(homograph.Role.verb, homographRole("record", "Record", "Choose \"", " audio\" to start.").?);
    try std.testing.expectEqual(homograph.Role.verb, homographRole("close", "Close", "Click ", " to exit.").?);
    try std.testing.expectEqual(homograph.Role.nonverb, homographRole("separate", "separate", "Keep them in ", " bags.").?);
    try std.testing.expect(homographRole("close", "Close", "", " friends came over.") == null);
    try std.testing.expect(homographRole("record", "Record", "Select ", " Number from the list.") == null);
    try std.testing.expect(homographRole("close", "close", "They live ", " to the river.") == null);
    try std.testing.expect(homographRole("close", "close", "The browser may ", ". Search again.") == null);
}

test "screen reader status labels and commands distinguish read and live" {
    try std.testing.expectEqualStrings("R EH1 D", readInContext("read", "Mark as ", "").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "Please ", " it").?);
}

test "read tense stays within its clause and respects inverted questions" {
    for ([_][]const u8{ "She ", "I've already ", "He has not yet ", "Yesterday I " }) |prefix| {
        try std.testing.expectEqualStrings("R EH1 D", readInContext("read", prefix, " the letter.").?);
    }
    for ([_][]const u8{ "Does she ", "Can she just ", "If available, please ", "He has. ", "He can never " }) |prefix| {
        try std.testing.expectEqualStrings("R IY1 D", readInContext("read", prefix, " the letter.").?);
    }
    try std.testing.expectEqualStrings("R EH1 D", readInContext("read", "I ", " it yesterday.").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "I ", " yesterday's news each morning.").?);
    try std.testing.expectEqualStrings("R EH1 D", readInContext("read", "Have they ever ", " the report?").?);
    try std.testing.expectEqualStrings("R EH1 D", readInContext("read", "The neighbor ", " the letter last week.").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "Open the note and ", " it aloud.").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "The file is treated as ", "-only.").?);
}

test "decimal exponent signs belong to numeric tokens" {
    for ([_][]const u8{ "1e-3", "2.50E+04", "-.5e-2", "(+7e-09)" }) |text| {
        const sign = std.mem.indexOfAnyPos(u8, text, std.mem.indexOfAny(u8, text, "eE").? + 1, "+-").?;
        try std.testing.expect(isExponentSign(text, sign));
    }
    for ([_][]const u8{ "file2e-3", "E-12", "1e-x", "1.2.3e-4" }) |text|
        try std.testing.expect(!isExponentSign(text, std.mem.indexOfScalar(u8, text, '-').?));
    try std.testing.expect(isDecimalPoint("−.75", "−".len));
    try std.testing.expect(isDecimalPoint("“−.75”", "“−".len));
    try std.testing.expect(!isDecimalPoint("end−.75", "end−".len));
}

test "read distinguishes status, adverbs, passive and inverted commands" {
    for ([_][]const u8{ "Message ", "They had completely ", "This must be ", "I've just " }) |prefix| {
        try std.testing.expectEqualStrings("R EH1 D", readInContext("read", prefix, ".").?);
    }
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "Would Alex ", " us a story?").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "That was an easy ", " last week.").?);
    try std.testing.expectEqualStrings("R EH1 D", readInContext("read", "In the 1990s, people ", " Deuteronomy.").?);
    try std.testing.expectEqualStrings("R EH1 D", readInContext("read", "Yesterday, Alex ", " the report.").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "In 1995, the ", " latency dropped.").?);
    try std.testing.expectEqualStrings("R IY1 D", readInContext("read", "People ", " books.").?);
    try std.testing.expectEqual(homograph.Role.verb, homographRole("close", "Close", "", " button").?);
    try std.testing.expect(homographRole("close", "Close", "", "-up image") == null);
    try std.testing.expect(homographRole("close", "close", ", ", " by the edge") == null);
}

test "context-sensitive Job and Polish preserve plain-word readings" {
    try std.testing.expectEqualStrings("JH OW1 B", jobInContext("Job", "", " was an upright man.").?);
    try std.testing.expectEqualStrings("JH OW1 B", jobInContext("Job", "In the Book of ", ", we read.").?);
    try std.testing.expectEqualStrings("JH OW1 B", jobInContext("Job", "", " 19:25").?);
    try std.testing.expect(jobInContext("job", "He needs to find a ", ".") == null);
    try std.testing.expect(jobInContext("Job", "Good ", " on the project.") == null);
    try std.testing.expect(jobInContext("Job", "", " postings increased.") == null);
    // Terminal/CI job messages must stay plain "job", not biblical Job.
    try std.testing.expect(jobInContext("Job", "", " is running.") == null);
    try std.testing.expect(jobInContext("Job", "", " is slow.") == null);
    try std.testing.expect(jobInContext("Job", "", " was canceled.") == null);
    try std.testing.expect(jobInContext("Job", "", " was fast.") == null);
    try std.testing.expect(jobInContext("Job", "", " has exited.") == null);
    try std.testing.expect(jobInContext("Job", "", " has 3 steps.") == null);
    try std.testing.expect(jobInContext("Job", "CI ", " 1") == null);
    try std.testing.expect(jobInContext("Job", "Active ", "") == null);
    try std.testing.expectEqualStrings("P OW1 L IH0 SH", polishInContext("Polish", "French, German, and ", ".").?);
    try std.testing.expect(polishInContext("polish", "To ", " the steel.") == null);
    try std.testing.expect(polishInContext("Polish", "", " the silver.") == null);
}

test "Roman numerals distinguish regnal ordinals, structural cardinals, and pronoun I" {
    const papal = parseRomanInContext("II", "paul", "John Paul ", ".").?;
    try std.testing.expectEqual(@as(u32, 2), papal.value);
    try std.testing.expect(papal.regnal);
    const papal_one = parseRomanInContext("I", "paul", "John Paul ", " was pope.").?;
    try std.testing.expectEqual(@as(u32, 1), papal_one.value);
    try std.testing.expect(papal_one.regnal);
    const vatican = parseRomanInContext("II", "vatican", "Vatican ", ".").?;
    try std.testing.expectEqual(@as(u32, 2), vatican.value);
    try std.testing.expect(!vatican.regnal);
    const part = parseRomanInContext("I", "part", "Part ", "-II").?;
    try std.testing.expectEqual(@as(u32, 1), part.value);
    try std.testing.expect(!part.regnal);
    // Pronoun "I" and medical "IV" must never be misclassified as Roman numerals.
    try std.testing.expect(parseRomanInContext("I", "when", "When ", " arrived.") == null);
    try std.testing.expect(parseRomanInContext("I", "book", "The book ", " read.") == null);
    try std.testing.expect(parseRomanInContext("I", "class", "The class ", " took.") == null);
    try std.testing.expect(parseRomanInContext("I", "question", "The question ", " asked.") == null);
    try std.testing.expect(parseRomanInContext("I", "john", "Ask John, ", " think he knows.") == null);
    try std.testing.expect(parseRomanInContext("I", "john", "Tell John ", " said hi.") == null);
    try std.testing.expect(parseRomanInContext("I", "part", "For my part, ", " agree.") == null);
    try std.testing.expect(parseRomanInContext("IV", "an", "an ", " drip") == null);
    try std.testing.expect(parseRomanInContext("IV", "random", "random ", " bytes") == null);
    try std.testing.expect(parseRomanInContext("VI", "in", "in ", " mode") == null);
    try std.testing.expect(parseRomanInContext("XX", "two", "two ", " chromosomes") == null);
    try std.testing.expectEqual(@as(u32, 4), parseRomanInContext("IV", "chapter", "Chapter ", ".").?.value);
    try std.testing.expectEqual(@as(u32, 6), parseRomanInContext("VI", "session", "Session ", ".").?.value);
    // Bare weekday/month expansion requires capitalized tokens.
    try std.testing.expectEqualStrings("saturday", bareMonthOrWeekday("Sat", "sat", "", ", 19 Dec 2026").?);
    try std.testing.expectEqualStrings("saturday", bareMonthOrWeekday("Sat", "sat", "", ", Dec 19").?);
    try std.testing.expect(bareMonthOrWeekday("sat", "sat", "He ", ", 5 minutes later") == null);
    try std.testing.expect(bareMonthOrWeekday("sun", "sun", "In the ", ", 20 degrees") == null);
    try std.testing.expect(bareMonthOrWeekday("Sat", "sat", "", ", may I ask") == null);
    // Isaiah "Is" requires citation context, never ordinary sentence-initial "Is 3:30 okay?".
    try std.testing.expect(!isIsaiahCitationContext("", false));
    try std.testing.expect(!isIsaiahCitationContext("Hello. ", false));
    try std.testing.expect(isIsaiahCitationContext("(", false));
    try std.testing.expect(isIsaiahCitationContext("Cf. ", false));
    try std.testing.expect(isIsaiahCitationContext("", true));
    try std.testing.expect(!isPronounceableAcronym("UUID"));
    try std.testing.expect(isPronounceableAcronym("CRUD"));
}

test "numeric ranges, currency symbols, and scales match cleanly" {
    try std.testing.expect(isNumericRangeHyphen("1922-1992", 4));
    try std.testing.expect(isNumericRangeHyphen("20:1-17", 4));
    try std.testing.expect(!isNumericRangeHyphen("2026-12-14", 4));
    try std.testing.expect(!isNumericRangeHyphen("555-1234", 3));
    try std.testing.expectEqualStrings("euro", currencyStart("€12.99", 0).?.singular);
    try std.testing.expectEqualStrings("pound", currencyStart("£4.50", 0).?.singular);
    try std.testing.expectEqualStrings("yen", currencyStart("¥500", 0).?.singular);
    try std.testing.expectEqualStrings("thousand", currencyScaleMatch("k").?.word);
    try std.testing.expectEqualStrings("million", currencyScaleMatch("M").?.word);
}
