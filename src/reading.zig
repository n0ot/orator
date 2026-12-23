//! Per-voice English text preferences. Never serialized to OVOX.
const std = @import("std");
pub const Settings = struct {
    digits: bool = false,
    years: bool = true,
    dates: bool = true,
    currency: bool = true,
    ordinals: bool = true,
    abbreviations: bool = true,
    clocks: bool = true,
    short_keys: bool = true,
    key_echo: bool = true,
};

pub fn fromFlags(flags: u32) Settings {
    return .{
        .digits = flags & 1 != 0,
        .years = flags & 2 == 0,
        .dates = flags & 4 == 0,
        .currency = flags & 8 == 0,
        .ordinals = flags & 16 == 0,
        .abbreviations = flags & 32 == 0,
        .clocks = flags & 64 == 0,
        .short_keys = flags & 128 == 0,
        .key_echo = flags & 256 == 0,
    };
}

pub const months = [_][]const u8{ "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december" };
pub fn monthId(s: []const u8) ?u8 {
    if (std.ascii.eqlIgnoreCase(s, "sept")) return 9;
    for (months, 1..) |m, i| if (std.ascii.eqlIgnoreCase(m, s) or std.ascii.eqlIgnoreCase(m[0..3], s)) return @intCast(i);
    return null;
}
pub fn weekday(s: []const u8) ?[]const u8 {
    const pairs = .{
        .{ "mon", "monday" },     .{ "tue", "tuesday" },  .{ "tues", "tuesday" },
        .{ "wed", "wednesday" },  .{ "thu", "thursday" }, .{ "thur", "thursday" },
        .{ "thurs", "thursday" }, .{ "fri", "friday" },   .{ "sat", "saturday" },
        .{ "sun", "sunday" },
    };
    inline for (pairs) |pair| if (std.ascii.eqlIgnoreCase(s, pair[0])) return pair[1];
    return null;
}
fn isFourDigitYear(s: []const u8) bool {
    if (s.len != 4) return false;
    const val = std.fmt.parseInt(u16, s, 10) catch return false;
    return val >= 1000 and val <= 2199;
}
pub fn validDay(y: u16, m: u8, d: u8) bool {
    if (y > 9999 or m == 0 or m > 12 or d == 0) return false;
    const leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0);
    return d <= @as(u8, switch (m) {
        2 => if (leap) @as(u8, 29) else 28,
        4, 6, 9, 11 => 30,
        else => 31,
    });
}
pub const Date = struct { year: u16, month: u8, day: u8, end: usize };
pub fn date(s: []const u8) ?Date {
    var values: [3]u16 = undefined;
    var lens: [3]usize = undefined;
    var i: usize = 0;
    var sep: u8 = 0;
    for (0..3) |j| {
        const start = i;
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) {}
        lens[j] = i - start;
        if (i == start or i - start > 4) return null;
        values[j] = std.fmt.parseInt(u16, s[start..i], 10) catch return null;
        if (j == 2) break;
        if (i == s.len or (s[i] != '-' and s[i] != '/') or (j == 1 and sep != s[i])) return null;
        sep = s[i];
        i += 1;
    }
    if (i < s.len and (std.ascii.isAlphanumeric(s[i]) or s[i] == '/' or s[i] == '-')) return null;
    const iso = lens[0] == 4;
    if (!iso and lens[2] != 4) return null;
    const y = if (iso) values[0] else values[2];
    const j: usize = @intFromBool(iso);
    if (y == 0 or lens[j] > 2 or lens[j + 1] > 2) return null;
    const m: u8 = @intCast(values[j]);
    const d: u8 = @intCast(values[j + 1]);
    return if (validDay(y, m, d)) .{ .year = y, .month = m, .day = d, .end = i } else null;
}
fn among(w: []const u8, set: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, set, ' ');
    while (it.next()) |word| if (std.ascii.eqlIgnoreCase(w, word)) return true;
    return false;
}
fn previous(s: *[]const u8) []const u8 {
    const trimmed = std.mem.trimEnd(u8, s.*, " \t\n\r,.");
    var i = trimmed.len;
    while (i > 0 and std.ascii.isAlphanumeric(trimmed[i - 1])) i -= 1;
    s.* = trimmed[0..i];
    return trimmed[i..];
}
pub fn yearContext(before: []const u8, after: []const u8) bool {
    var prev = before;
    const p = previous(&prev);
    var next = std.mem.tokenizeAny(u8, after, " \t\n\r,.;:!?()[]");
    const n = next.next() orelse "";
    if (among(n, "was is will began ended marked saw marks brought bc ad bce ce gmt utc est edt pst pdt cst cdt")) return true;
    if (std.ascii.eqlIgnoreCase(n, "to")) {
        if (next.next()) |n2| if (isFourDigitYear(n2)) return true;
    }
    if (after.len >= 5 and after[0] == '-' and isFourDigitYear(after[1..5]) and (after.len == 5 or !std.ascii.isAlphanumeric(after[5]))) return true;
    if (among(p, "in since until during from by year circa between through around after before copyright early mid late spring summer fall autumn winter")) return true;
    if (std.ascii.eqlIgnoreCase(p, "of")) {
        const before_of = previous(&prev);
        if (among(before_of, "as end start beginning middle rest first second third fourth quarter half spring summer fall autumn winter class election edition version act treaty war revolution crisis crash census olympics council synod constitution decree encyclical letter catechesis catechism code law statute year years month months day days week weeks january february march april may june july august september october november december")) return true;
    }
    if (std.ascii.eqlIgnoreCase(p, "to") and isFourDigitYear(previous(&prev))) return true;
    if (before.len >= 5 and before[before.len - 1] == '-' and isFourDigitYear(before[before.len - 5 .. before.len - 1])) return true;
    const trimmed_before = std.mem.trimEnd(u8, before, " \t");
    const trimmed_after = std.mem.trimStart(u8, after, " \t");
    if (trimmed_before.len > 0 and trimmed_before[trimmed_before.len - 1] == '(' and
        trimmed_after.len > 0 and trimmed_after[0] == ')')
    {
        var before_paren = trimmed_before[0 .. trimmed_before.len - 1];
        const bp = previous(&before_paren);
        if (!among(bp, "port line error code id pid uid gid http status exit errno size len length count offset index address addr base hex tcp udp"))
            return true;
    }
    if (monthId(p) != null) return true;
    if (p.len > 2 and among(p[p.len - 2 ..], "st nd rd th") and std.ascii.isDigit(p[0])) return monthId(previous(&prev)) != null;
    if (std.fmt.parseInt(u8, p, 10)) |_| {
        if (monthId(previous(&prev)) != null) return true;
    } else |_| {}
    return false;
}
pub fn bibleBook(word: []const u8) ?[]const u8 {
    if (word.len < 2 or !std.ascii.isUpper(word[0])) return null;
    const pairs = .{
        .{ "gen", "genesis" },             .{ "ex", "exodus" },              .{ "exod", "exodus" },
        .{ "lev", "leviticus" },           .{ "num", "numbers" },            .{ "deut", "deuteronomy" },
        .{ "dt", "deuteronomy" },          .{ "josh", "joshua" },            .{ "judg", "judges" },
        .{ "jgs", "judges" },              .{ "sam", "samuel" },             .{ "kgs", "kings" },
        .{ "chr", "chronicles" },          .{ "neh", "nehemiah" },           .{ "esth", "esther" },
        .{ "ps", "psalm" },                .{ "pss", "psalms" },             .{ "prov", "proverbs" },
        .{ "prv", "proverbs" },            .{ "eccl", "ecclesiastes" },      .{ "eccles", "ecclesiastes" },
        .{ "isa", "isaiah" },              .{ "is", "isaiah" },              .{ "jer", "jeremiah" },
        .{ "lam", "lamentations" },        .{ "ezek", "ezekiel" },           .{ "ezech", "ezekiel" },
        .{ "dan", "daniel" },              .{ "hos", "hosea" },              .{ "obad", "obadiah" },
        .{ "mic", "micah" },               .{ "nah", "nahum" },              .{ "hab", "habakkuk" },
        .{ "zeph", "zephaniah" },          .{ "hag", "haggai" },             .{ "zech", "zechariah" },
        .{ "mal", "malachi" },             .{ "wis", "wisdom" },             .{ "sir", "sirach" },
        .{ "ecclus", "sirach" },           .{ "tob", "tobit" },              .{ "jdt", "judith" },
        .{ "macc", "maccabees" },          .{ "bar", "baruch" },             .{ "mt", "matthew" },
        .{ "matt", "matthew" },            .{ "mk", "mark" },                .{ "lk", "luke" },
        .{ "jn", "john" },                 .{ "rom", "romans" },             .{ "cor", "corinthians" },
        .{ "gal", "galatians" },           .{ "eph", "ephesians" },          .{ "phil", "philippians" },
        .{ "col", "colossians" },          .{ "thess", "thessalonians" },    .{ "tim", "timothy" },
        .{ "phlm", "philemon" },           .{ "heb", "hebrews" },            .{ "jas", "james" },
        .{ "pet", "peter" },               .{ "rev", "revelation" },         .{ "apoc", "revelation" },
    };
    inline for (pairs) |pair| if (std.ascii.eqlIgnoreCase(word, pair[0])) return pair[1];
    return null;
}

pub fn startsWithChapterVerse(after: []const u8) bool {
    var rest = std.mem.trimStart(u8, after, " \t");
    if (rest.len > 0 and rest[0] == '.') rest = std.mem.trimStart(u8, rest[1..], " \t");
    var i: usize = 0;
    while (i < rest.len and std.ascii.isDigit(rest[i])) : (i += 1) {}
    if (i == 0 or i > 3 or i + 1 >= rest.len or rest[i] != ':') return false;
    return std.ascii.isDigit(rest[i + 1]);
}

fn isBoundedRomanToken(tok: []const u8) bool {
    const valid = [_][]const u8{
        "I",     "II",     "III",    "IV",     "V",      "VI",     "VII",    "VIII",   "IX",     "X",
        "XI",    "XII",    "XIII",   "XIV",    "XV",     "XVI",    "XVII",   "XVIII",  "XIX",    "XX",
        "XXI",   "XXII",   "XXIII",  "XXIV",   "XXV",    "XXVI",   "XXVII",  "XXVIII", "XXIX",   "XXX",
    };
    for (valid) |v| if (std.mem.eql(u8, tok, v)) return true;
    return false;
}

pub fn structuralAbbrev(word: []const u8, after_dot: []const u8) ?[]const u8 {
    if (word.len == 0) return null;
    const rest = std.mem.trimStart(u8, after_dot, " \t");
    if (rest.len == 0) return null;
    var followed_by_num = std.ascii.isDigit(rest[0]) or
        (std.ascii.eqlIgnoreCase(word, "suppl") and (rest[0] == 'Q' or rest[0] == 'q') and (rest.len == 1 or rest[1] == '.' or rest[1] == ' '));
    if (!followed_by_num and (rest[0] == 'I' or rest[0] == 'V' or rest[0] == 'X')) {
        var k: usize = 0;
        while (k < rest.len and (std.ascii.isAlphanumeric(rest[k]) or rest[k] == '\'')) : (k += 1) {}
        const tok = rest[0..k];
        if (isBoundedRomanToken(tok)) {
            if (tok.len >= 2) {
                followed_by_num = true;
            } else {
                // Single-letter Roman numeral (I, V, X): reject plain lowercase sentence endings
                // like "She said no. I agreed." or "Do what you can. I will help."
                const ambiguous_plain = !std.ascii.isUpper(word[0]) and among(word, "no can art par fig");
                const tail = std.mem.trimStart(u8, rest[k..], " \t");
                const starts_clause = tail.len > 0 and std.ascii.isLower(tail[0]);
                if (!ambiguous_plain and !starts_clause) followed_by_num = true;
            }
        }
    }
    if (!followed_by_num) return null;
    // Plain English words ("no", "can", "art", "par", "fig") require capitalization
    // so ordinary lowercase sentence endings ("She said no. 5 minutes later") never expand.
    if (!std.ascii.isUpper(word[0]) and among(word, "no can art par fig")) return null;
    const pairs = .{
        .{ "q", "question" },      .{ "qq", "questions" },   .{ "art", "article" },
        .{ "obj", "objection" },   .{ "suppl", "supplement" }, .{ "can", "canon" },
        .{ "ch", "chapter" },      .{ "chap", "chapter" },   .{ "vol", "volume" },
        .{ "sec", "section" },     .{ "sect", "section" },   .{ "no", "number" },
        .{ "fig", "figure" },      .{ "par", "paragraph" },
    };
    inline for (pairs) |pair| if (std.ascii.eqlIgnoreCase(word, pair[0])) return pair[1];
    return null;
}

pub fn abbreviation(s: []const u8, dot: usize) ?[]const u8 {
    if (dot >= s.len or s[dot] != '.') return null;
    var start = dot;
    while (start > 0 and std.ascii.isAlphabetic(s[start - 1])) {
        start -= 1;
        if (dot - start > 5) return null;
    }
    if (start > 0 and (std.ascii.isDigit(s[start - 1]) or s[start - 1] == '_')) return null;
    if (dot + 1 < s.len and std.ascii.isAlphanumeric(s[dot + 1])) return null;
    const key = s[start..dot];
    const next = std.mem.trimStart(u8, s[dot + 1 ..], " \t");
    const title = next.len > 0 and std.ascii.isUpper(next[0]);
    if (among(key, "st dr")) {
        var prefix = s[0..start];
        const prev = previous(&prefix);
        const street = prev.len != 0 and std.ascii.isUpper(prev[0]) and !among(prev, "the on at to from near by meet see ask call visit dear and or of is was with");
        if (among(key, "st")) return if (title and !street) "saint" else "street";
        return if (street or next.len == 0 and prev.len != 0) "drive" else "doctor";
    }
    const pairs = .{ .{ "mr", "mister" }, .{ "mrs", "missus" }, .{ "ms", "miz" }, .{ "prof", "professor" }, .{ "sr", "senior" }, .{ "jr", "junior" }, .{ "ave", "avenue" }, .{ "blvd", "boulevard" }, .{ "rd", "road" }, .{ "ln", "lane" }, .{ "apt", "apartment" }, .{ "dept", "department" }, .{ "vs", "versus" }, .{ "inc", "incorporated" } };
    inline for (pairs) |pair| if (std.ascii.eqlIgnoreCase(key, pair[0])) return pair[1];
    return null;
}

pub fn keyName(c: u8) ?[]const u8 {
    const controls = [_][]const u8{ "null", "start of heading", "start of text", "end of text", "end of transmission", "enquiry", "acknowledge", "bell", "backspace", "tab", "enter", "vertical tab", "form feed", "enter", "shift out", "shift in", "data link escape", "device control one", "device control two", "device control three", "device control four", "negative acknowledge", "synchronous idle", "end of block", "cancel", "end of medium", "substitute", "escape", "file separator", "group separator", "record separator", "unit separator" };
    if (c < 32) return controls[c];
    return switch (c) {
        '.' => "dot",
        '!' => "bang",
        '?' => "question",
        '-' => "dash",
        ':' => "colon",
        '<' => "less",
        '>' => "greater",
        '@' => "at",
        '#' => "number",
        '$' => "dollar",
        '%' => "percent",
        '^' => "carat",
        '&' => "and",
        '*' => "star",
        '(' => "left paren",
        ')' => "right paren",
        '_' => "line",
        '+' => "plus",
        '=' => "equal",
        '~' => "tilde",
        '`' => "graav",
        '/' => "slash",
        '\\' => "backslash",
        '|' => "bar",
        '\'' => "tick",
        '"' => "quote",
        ';' => "semi",
        '[' => "left bracket",
        ']' => "right bracket",
        '{' => "left brace",
        '}' => "right brace",
        ',' => "comma",
        ' ' => "space",
        127 => "delete",
        else => null,
    };
}

// Header: either legacy (block count + pairs) or tokenized "UTK1" (128-entry
// lossless word/phrase table in bytes 0x80..0xFF + prefix-compressed blocks).
const names = @embedFile("unicode_names.bin");
fn readOffset(at: usize) usize {
    return std.mem.readInt(u32, names[at..][0..4], .little);
}
pub fn unicodeName(cp: u21, buf: *[128]u8) []const u8 {
    if (@import("orator_options").unicode_names and names.len >= 8) {
        const tokenized = std.mem.eql(u8, names[0..4], "UTK1");
        const n_tok: usize = if (tokenized) std.mem.readInt(u16, names[4..6], .little) else 0;
        const dict_len: usize = if (tokenized) std.mem.readInt(u16, names[6..8], .little) else 0;
        const idx_base: usize = 8;
        const dict_base: usize = idx_base + n_tok * 3;
        const hdr_base: usize = if (tokenized) dict_base + dict_len else 0;
        const total: usize = readOffset(hdr_base);
        var lo: usize = 0;
        var hi = total;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (readOffset(hdr_base + 4 + mid * 8) <= cp) lo = mid + 1 else hi = mid;
        }
        if (lo > 0) {
            var value = readOffset(hdr_base + 4 + (lo - 1) * 8);
            const pay_base = hdr_base + 4 + 8 * total;
            var at = pay_base + readOffset(hdr_base + 8 + (lo - 1) * 8);
            const stop = if (lo == total) names.len else pay_base + readOffset(hdr_base + 8 + lo * 8);
            var enc_buf: [128]u8 = undefined;
            while (at < stop) {
                value += names[at];
                if (value > cp) break;
                const start = names[at + 1];
                const size = names[at + 2];
                at += 3;
                if (!tokenized) {
                    @memcpy(buf[start..][0..size], names[at..][0..size]);
                    at += size;
                    if (value == cp) return buf[0 .. start + size];
                } else {
                    @memcpy(enc_buf[start..][0..size], names[at..][0..size]);
                    at += size;
                    if (value == cp) {
                        var out_n: usize = 0;
                        for (enc_buf[0 .. start + size]) |b| {
                            if (b >= 128) {
                                const ti: usize = b - 128;
                                const toff = std.mem.readInt(u16, names[idx_base + ti * 3 ..][0..2], .little);
                                const tlen = names[idx_base + ti * 3 + 2];
                                @memcpy(buf[out_n..][0..tlen], names[dict_base + toff ..][0..tlen]);
                                out_n += tlen;
                            } else {
                                buf[out_n] = b;
                                out_n += 1;
                            }
                        }
                        return buf[0..out_n];
                    }
                }
            }
        }
    }
    const hex = std.fmt.bufPrint(buf[64..], " {x}", .{cp}) catch unreachable;
    @memcpy(buf[0..6], "u plus");
    var n: usize = 6;
    for (hex[1..]) |c| {
        buf[n] = ' ';
        buf[n + 1] = c;
        n += 2;
    }
    return buf[0..n];
}

test "American and ISO dates reject impossible dates and preserve the next token" {
    const expect = std.testing.expect;
    try expect(date("2000-02-29.").?.end == 10);
    try expect(date("2/29/1900") == null);
    try expect(date("12/31/9999").?.month == 12);
    try expect(date("0001-01-01").?.year == 1);
    try expect(date("3/4/2026/9") == null);
    try expect(date("2026-04-31") == null);
    try expect(yearContext("December 14th, ", "."));
    try expect(yearContext("", " was a great year."));
    try expect(!yearContext("I have ", " pens."));
    try expect(yearContext("(", ")"));
    try expect(!yearContext("port (", ")"));
    try expect(!yearContext("a total of ", " bytes."));
    try expect(yearContext("as of ", "."));
    try expect(yearContext("spring of ", "."));
    try expect(yearContext("", "-1992"));
    try expect(yearContext("1922-", "."));
    try expect(startsWithChapterVerse(" 5:3-12"));
    try expect(!startsWithChapterVerse(" Everest"));
    try std.testing.expectEqualStrings("matthew", bibleBook("Mt").?);
    try expect(bibleBook("is") == null);
    try expect(bibleBook("bar") == null);
    try std.testing.expectEqualStrings("question", structuralAbbrev("Q", " 1").?);
    try std.testing.expectEqualStrings("article", structuralAbbrev("Art", " 2").?);
    try std.testing.expectEqualStrings("objection", structuralAbbrev("Obj", " 1").?);
    try std.testing.expectEqualStrings("volume", structuralAbbrev("Vol", " II").?);
    try std.testing.expectEqualStrings("question", structuralAbbrev("Q", " I, Art. 2").?);
    // Plain sentence endings before "I", "It", "Very", or digits must not trigger structuralAbbrev.
    try expect(structuralAbbrev("no", " I agreed.") == null);
    try expect(structuralAbbrev("No", " I'm fine.") == null);
    try expect(structuralAbbrev("No", " I'll go.") == null);
    try expect(structuralAbbrev("no", " 5 minutes later.") == null);
    try expect(structuralAbbrev("can", " I will help.") == null);
    try expect(structuralAbbrev("art", " It inspires me.") == null);
    try expect(structuralAbbrev("art", " 200 years ago.") == null);
    try expect(structuralAbbrev("no", " Very few abstained.") == null);
}

test "short names and fallback support the whole scalar range" {
    var buf: [128]u8 = undefined;
    if (@import("orator_options").unicode_names) {
        try std.testing.expectEqualStrings("e acute", unicodeName('é', &buf));
        try std.testing.expectEqualStrings("alpha", unicodeName('α', &buf));
        try std.testing.expectEqualStrings("grinning face", unicodeName('😀', &buf));
    }
    try std.testing.expectEqualStrings("u plus 1 0 f f f f", unicodeName(0x10ffff, &buf));
    for (0..128) |i| {
        const c: u8 = @intCast(i);
        if (!std.ascii.isAlphanumeric(c)) try std.testing.expect(keyName(c) != null);
    }
}

test "reading flags do not change unrelated preferences" {
    try std.testing.expectEqual(Settings{}, fromFlags(0));
    try std.testing.expectEqual(Settings{ .digits = true, .years = false }, fromFlags(3));
    try std.testing.expectEqual(Settings{ .key_echo = false }, fromFlags(256));
}

/// Short-form neural preview. Interpolate over voiced frames only. Centering
/// at the median voiced frame leaves the caller's requested pitch unchanged.
pub fn shortPitch(text: []const u8, phase: f32) f32 {
    const end = if (text.len == 0) 0 else text[text.len - 1];
    const knots: [3]f32 = switch (end) {
        '?' => .{ -1.6, -1.2, 2.9 },
        '!' => .{ 1.7, 1, -1.6 },
        '.' => .{ 0.9, 0.45, -1.45 },
        else => .{ 0.55, 0.35, -0.8 },
    };
    const x = std.math.clamp(phase, 0, 1);
    return if (x < 0.42)
        knots[0] + (knots[1] - knots[0]) * x / 0.42
    else
        knots[1] + (knots[2] - knots[1]) * (x - 0.42) / 0.58;
}

test "punctuation echo and punctuated labels have matching contours" {
    for ([_][]const u8{ "dot.", "bang!", "question?" }) |label| {
        for ([_]f32{ 0, 0.42, 1 }) |phase|
            try std.testing.expectEqual(shortPitch(label, phase), shortPitch(label[label.len - 1 ..], phase));
    }
    try std.testing.expect(shortPitch("?", 1) > shortPitch("?", 0));
    try std.testing.expect(shortPitch("!", 0) > shortPitch(".", 0));
}

/// Optional command delivery in the neural preview. The caller supplies the
/// role, so a status label with identical spelling can stay neutral.
pub fn commandPitch(phase: f32) f32 {
    const x = std.math.clamp(phase, 0, 1);
    // A brief accent followed by a smooth fall. Hold the ending through release.
    const u = std.math.clamp((x - 0.17) / 0.76, 0, 1);
    return 1.7 - 0.7 * @max(0, 1 - x / 0.17) - 3.4 * u * u * (3 - 2 * u);
}

test "command accent settles before the final release" {
    try std.testing.expect(commandPitch(0.17) > commandPitch(0));
    try std.testing.expect(commandPitch(0.17) - commandPitch(1) > 3);
    try std.testing.expectEqual(commandPitch(1), commandPitch(1.5));
}
