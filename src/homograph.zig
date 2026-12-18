//! Small, offline-trained classifiers for ambiguous American-English pronunciations.
const std = @import("std");
const data = @import("homograph_data.zig");
const compare = std.mem.order;

fn isWordByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '\'';
}

fn take(text: *[]const u8, comptime backwards: bool) []const u8 {
    if (backwards) {
        const tail = std.mem.trimEnd(u8, text.*, " \t");
        var start = tail.len;
        while (start > 0 and isWordByte(tail[start - 1])) start -= 1;
        text.* = tail[0..start];
        return tail[start..];
    }
    const tail = std.mem.trimStart(u8, text.*, " \t");
    var end: usize = 0;
    while (end < tail.len and isWordByte(tail[end])) end += 1;
    text.* = tail[end..];
    return tail[0..end];
}

fn category(word: []const u8) ?u8 {
    var lo: usize = 0;
    var hi: usize = data.classes.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const candidate = data.classes[mid];
        switch (compare(u8, word, candidate.word)) {
            .lt => hi = mid,
            .gt => lo = mid + 1,
            .eq => return candidate.class,
        }
    }
    return null;
}

const Features = struct {
    // Five distinct feature keys per token, five tokens on either side, plus four suffix keys.
    keys: [54]u32 = undefined,
    len: usize = 0,
    classes: u32 = 0,

    fn add(self: *Features, slot: u32, token: []const u8) void {
        var key: u32 = 2166136261 ^ slot;
        for (token) |c| key = (key ^ c) *% 16777619;
        for (self.keys[0..self.len]) |seen| {
            if (key == seen) return;
        }
        self.keys[self.len] = key;
        self.len += 1;
    }

    fn collect(self: *Features, text: []const u8, comptime backwards: bool) void {
        const offset: u32 = if (backwards) 0 else 12;
        var remaining = text;
        for (0..5) |count| {
            const token = take(&remaining, backwards);
            if (token.len == 0) {
                if (count == 0) self.add(offset + 1, "");
                return;
            }
            if (token.len > 64) continue;
            var lower: [64]u8 = undefined;
            const word = std.ascii.lowerString(&lower, token);
            const slot = offset + 1 + @as(u32, @intCast(@min(count, 2)));
            if (count == 0) {
                const side: u32 = if (backwards) 0 else 1;
                if (word.len >= 3) self.add(30 + side, word[word.len - 1 ..]);
                if (word.len >= 5) self.add(32 + side, word[word.len - 3 ..]);
            }
            self.add(slot, word);
            self.add(offset + 7, word);
            if (category(word)) |id| {
                self.classes |= @as(u32, 1) << @intCast(id);
                const digits = [2]u8{ '0' + id / 10, '0' + id % 10 };
                self.add(slot + 4, digits[@intFromBool(id < 10)..]);
                self.add(offset + 11, digits[@intFromBool(id < 10)..]);
            }
            if (word.len >= 4)
                self.add(offset + 8 + @as(u32, @intCast(@min(count, 2))), word[word.len - 2 ..]);
        }
    }
};

fn hasClass(features: Features, id: comptime_int) bool {
    return features.classes & (@as(u32, 1) << id) != 0;
}

fn domainEvidence(word: []const u8, features: Features, before: []const u8) bool {
    // In general prose the corpus is reliable, but these lexical senses
    // shift sharply between encyclopedic and everyday text.
    if (std.mem.eql(u8, word, "bass")) return hasClass(features, data.music) and !hasClass(features, data.fishing);
    if (std.mem.eql(u8, word, "lead")) return !hasClass(features, data.materials);
    if (std.mem.eql(u8, word, "wind")) {
        var left = before;
        return hasClass(features, data.weather) or among(take(&left, true), &.{ "a", "the", "this", "that" });
    }
    return true;
}

fn among(word: []const u8, choices: []const []const u8) bool {
    for (choices) |choice| if (std.ascii.eqlIgnoreCase(word, choice)) return true;
    return false;
}

fn auxiliary(word: []const u8) bool {
    return among(word, &.{ "do", "does", "did", "can", "could", "will", "would", "must", "should", "may", "might", "shall", "can't", "won't", "don't", "doesn't", "didn't", "shouldn't", "wouldn't", "couldn't" });
}

fn determiner(word: []const u8) bool {
    return among(word, &.{ "a", "an", "the", "this", "that", "these", "those", "my", "our", "your", "his", "her", "their", "its", "each", "every", "no" });
}

// A modal question may have a determiner and noun between the
// auxiliary and the verb. Limit this to clause openings so a preceding
// imperative like "Do the record ..." cannot look arbitrarily far back.
pub fn invertedSubject(before: []const u8) bool {
    var left = before;
    const noun = take(&left, true);
    if (noun.len == 0 or determiner(noun) or !determiner(take(&left, true))) return false;
    if (!auxiliary(take(&left, true))) return false;
    const opening = take(&left, true);
    return opening.len == 0 or among(opening, &.{ "when", "where", "why", "how", "what" });
}

fn verbContext(before: []const u8, after: []const u8) bool {
    var left = before;
    var previous = take(&left, true);
    for (0..2) |_| {
        if (std.ascii.eqlIgnoreCase(previous, "please")) return true;
        if (!among(previous, &.{ "not", "never", "also", "still", "always", "just" })) break;
        previous = take(&left, true);
    }
    if (auxiliary(previous) or among(previous, &.{ "i", "you", "we", "they" })) return true;
    const preceding = take(&left, true);
    var right = after;
    const next = take(&right, false);
    const object = determiner(next) or among(next, &.{ "all", "it", "them", "both", "us", "me", "him" });
    if (object and determiner(preceding) and invertedSubject(before)) return true;
    // Inversion can place a subject between a modal and its verb.
    if (auxiliary(preceding) and !determiner(previous) and
        (object or among(previous, &.{ "he", "she", "it", "anyone", "someone", "everyone", "who" }) or std.ascii.endsWithIgnoreCase(previous, "s"))) return true;
    if (previous.len > 2 and std.ascii.endsWithIgnoreCase(previous, "s") and
        !among(previous, &.{ "is", "was", "his", "this", "as", "its" }) and among(next, &.{ "their", "our", "your", "his", "her" })) return true;
    return (previous.len == 0 or among(previous, &.{ "to", "then" })) and object;
}

// These readings have strong grammatical or topic cues that the general
// classifier misses in short text. Never cross punctuation to find evidence.
fn contextSense(word: []const u8, before: []const u8, after: []const u8) ?u1 {
    var left = before;
    const prev = take(&left, true);
    var right = after;
    const next = take(&right, false);
    if (std.mem.eql(u8, word, "permit") and prev.len > 2 and std.ascii.endsWithIgnoreCase(prev, "s") and !determiner(prev) and !among(prev, &.{ "is", "was", "as" })) return 1;
    if (std.mem.eql(u8, word, "wind")) {
        if (among(next, &.{ "up", "down", "through", "around", "along", "back", "into" })) return null;
        if (among(next, &.{ "power", "energy", "farm", "farms", "turbine", "turbines", "fields", "speed", "chill", "direction", "conditions", "gusts", "advisory", "warning" }) or std.ascii.startsWithIgnoreCase(after, "-powered")) return 0;
        if (determiner(prev) or (prev.len > 0 and determiner(take(&left, true))) or among(prev, &.{ "any", "high", "strong", "cold", "heavy", "light", "gusty", "solar", "north", "south", "east", "west" })) return 0;
    } else if (std.mem.eql(u8, word, "wound")) {
        if (among(next, &.{ "around", "up", "down", "through", "tightly", "loosely" })) return 1;
        if (determiner(next) and among(prev, &.{ "i", "he", "she", "we", "you", "they" })) return 1;
        if (determiner(prev) or among(next, &.{ "care", "healing", "treatment" })) return 0;
    } else if (std.mem.eql(u8, word, "lead")) {
        if (among(prev, &.{ "contains", "contained", "containing", "molten", "smelted" })) return 1;
        if (among(next, &.{ "developer", "engineer", "designer", "singer", "guitar", "actor", "role", "author", "investigator", "researcher" })) return 0;
    } else if (std.mem.eql(u8, word, "bass")) {
        if (among(next, &.{ "line", "singer", "guitar", "guitarist", "player", "drum", "clef", "notes", "solo", "vocals" }) or among(prev, &.{ "upright", "double", "plays", "playing" })) return 0;
    } else if (std.mem.eql(u8, word, "tear")) {
        if (among(next, &.{ "fell", "rolled", "ran", "slid", "trickled" })) return 1;
    }
    return null;
}

// A shared grammatical decision for stress-shifting pairs. No classifier
// weights are needed when the neighboring function words settle the role.
const role_pairs = [_]struct { word: []const u8, nonverb: []const u8, verb: []const u8 }{
    .{ .word = "object", .nonverb = "AA1 B JH EH0 K T", .verb = "AH0 B JH EH1 K T" },
    .{ .word = "project", .nonverb = "P R AA1 JH EH0 K T", .verb = "P R AH0 JH EH1 K T" },
    .{ .word = "contract", .nonverb = "K AA1 N T R AE2 K T", .verb = "K AH0 N T R AE1 K T" },
    .{ .word = "contrast", .nonverb = "K AA1 N T R AE0 S T", .verb = "K AH0 N T R AE1 S T" },
    .{ .word = "contest", .nonverb = "K AA1 N T EH0 S T", .verb = "K AH0 N T EH1 S T" },
    .{ .word = "extract", .nonverb = "EH1 K S T R AE2 K T", .verb = "IH0 K S T R AE1 K T" },
    .{ .word = "import", .nonverb = "IH1 M P AO2 R T", .verb = "IH2 M P AO1 R T" },
    .{ .word = "transfer", .nonverb = "T R AE1 N S F ER0", .verb = "T R AE0 N S F ER1" },
    .{ .word = "subject", .nonverb = "S AH1 B JH IH0 K T", .verb = "S AH0 B JH EH1 K T" },
    .{ .word = "reject", .nonverb = "R IY1 JH EH0 K T", .verb = "R IH0 JH EH1 K T" },
    .{ .word = "delegate", .nonverb = "D EH1 L AH0 G AH0 T", .verb = "D EH1 L AH0 G EY2 T" },
    .{ .word = "subordinate", .nonverb = "S AH0 B AO1 R D AH0 N AH0 T", .verb = "S AH0 B AO1 R D AH0 N EY2 T" },
    .{ .word = "alternate", .nonverb = "AO1 L T ER0 N AH0 T", .verb = "AO1 L T ER0 N EY2 T" },
    .{ .word = "associate", .nonverb = "AH0 S OW1 S IY0 AH0 T", .verb = "AH0 S OW1 S IY0 EY2 T" },
    .{ .word = "deliberate", .nonverb = "D IH0 L IH1 B ER0 AH0 T", .verb = "D IH0 L IH1 B ER0 EY2 T" },
};
fn extraReading(word: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    for (role_pairs) |pair| {
        if (!std.mem.eql(u8, word, pair.word)) continue;
        if (verbContext(before, after)) return pair.verb;
        const score = grammar(&collect(before, after));
        return if (score > 0) pair.verb else pair.nonverb;
    }
    if (std.mem.eql(u8, word, "bow")) {
        if (verbContext(before, after)) return null;
        var left = before;
        var right = after;
        for (0..5) |_| {
            const a = take(&left, true);
            const b = take(&right, false);
            const cues = &.{ "ribbon", "gift", "hair", "knot", "tie", "tied", "package", "violin", "violinist", "cello", "strings", "archer", "archery", "arrow", "arrows", "wood", "rainbow" };
            if (a.len == 0 and b.len == 0) break;
            if (among(a, cues) or among(b, cues)) return "B OW1";
        }
    }
    return null;
}

fn weight(weights: []const data.Weight, key: u32) i32 {
    var lo: usize = 0;
    var hi: usize = weights.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const entry = weights[mid];
        const feature_key = data.feature_keys[entry.feature];
        if (key < feature_key) {
            hi = mid;
        } else if (key > feature_key) {
            lo = mid + 1;
        } else return entry.value;
    }
    return 0;
}

const pooled = @import("role_data.zig");

// Positive scores favor a verb. The target spelling is deliberately absent.
fn grammar(f: *const Features) i32 {
    var score = pooled.bias;
    for (f.keys[0..f.len]) |k| {
        var lo: usize = 0;
        var hi: usize = pooled.keys.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (pooled.keys[mid] < k) lo = mid + 1 else hi = mid;
        }
        if (lo < pooled.keys.len and pooled.keys[lo] == k) score += pooled.weights[lo];
    }
    return score;
}
fn collect(before: []const u8, after: []const u8) Features {
    var f = Features{};
    f.collect(before, true);
    f.collect(after, false);
    return f;
}
pub fn commandObject(after: []const u8) bool {
    var right = after;
    const obj = take(&right, false);
    if (obj.len == 0 or among(obj, &.{ "name", "number", "type", "date", "time", "size" })) return false;
    return grammar(&collect("", after)) > 0;
}
pub fn nounContext(before: []const u8) bool {
    return grammar(&collect(before, "")) < 0;
}

pub const Role = enum { verb, nonverb };

fn findModel(word: []const u8) ?*const data.Model {
    var lo: usize = 0;
    var hi: usize = data.models.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        const model = &data.models[mid];
        switch (compare(u8, word, model.word)) {
            .lt => hi = mid,
            .gt => lo = mid + 1,
            .eq => return model,
        }
    }
    return null;
}

// A compact pack may omit a word handled by the contextual classifier.
// If it abstains and the dictionary misses, a known reading is safer than
// feeding an irregular word back through letter-to-sound rules.
pub fn fallback(word: []const u8) ?[]const u8 {
    const model = findModel(word) orelse return null;
    return model.pron[0];
}

pub fn predict(word: []const u8, before: []const u8, after: []const u8, role: ?Role) ?[]const u8 {
    const model = findModel(word) orelse return extraReading(word, before, after);
    if (model.verb) |sense| {
        if (role) |known| return model.pron[if (known == .verb) sense else 1 - sense];
        if (verbContext(before, after)) return model.pron[sense];
    }
    if (contextSense(word, before, after)) |index| return model.pron[index];
    const features = collect(before, after);
    if (model.verb) |verb| {
        if (!among(word, &.{ "wind", "tear", "lead", "uses", "close" })) {
            const g = grammar(&features);
            if (model.start == model.end or @abs(g) >= 350) return model.pron[if (g > 0) verb else 1 - verb];
        }
    }
    if (model.start == model.end) return null;
    if (!domainEvidence(word, features, before)) return null;
    var score: i32 = model.bias;
    const weights = data.weights[model.start..model.end];
    for (features.keys[0..features.len]) |key|
        score += weight(weights, key);
    if (@abs(score) < 480) return null;
    return model.pron[@intFromBool(score > 0)];
}

test "inverted questions and intervening negation preserve verb stress" {
    try std.testing.expectEqualStrings("K L OW1 Z", predict("close", "Could Jordan ", " this document?", null).?);
    try std.testing.expectEqualStrings("K L OW1 Z", predict("close", "They should not ", " it.", null).?);
    try std.testing.expectEqualStrings("AH0 B JH EH1 K T", predict("object", "I would never ", " to that.", null).?);
    try std.testing.expectEqualStrings("AA1 B JH EH0 K T", predict("object", "Move this ", " to the bin.", null).?);
    try std.testing.expectEqualStrings("P ER1 M IH2 T", predict("permit", "Our building ", " expired.", null).?);
    try std.testing.expectEqualStrings("P ER0 M IH1 T", predict("permit", "The guards ", " entry.", null).?);
}

test "voice and topic cues respect local boundaries" {
    try std.testing.expectEqualStrings("L AY1 V", predict("live", "The stream is ", " now.", null).?);
    try std.testing.expectEqualStrings("L IH1 V", predict("live", "We still ", " there.", null).?);
    try std.testing.expectEqualStrings("B OW1", predict("bow", "The archer held a ", ".", null).?);
    try std.testing.expect(predict("bow", "She played the violin. Take a ", ".", null) == null);
    try std.testing.expectEqualStrings("W AW1 N D", predict("wound", "It was ", " tightly.", null).?);
    try std.testing.expectEqualStrings("W UW1 N D", fallback("wound").?);
    try std.testing.expect(fallback("other") == null);
}

test "context feature capacity includes both five-token windows" {
    var f = Features{};
    f.collect("already before strong every daily ", true);
    f.collect(" while their music weather never", false);
    try std.testing.expect(f.len <= f.keys.len);
}

test "modal questions accept a compact subject and stay inside a clause" {
    try std.testing.expect(invertedSubject("Could your laptop "));
    try std.testing.expect(!invertedSubject("Could. Your laptop "));
    try std.testing.expectEqualStrings("R IH0 K AO1 R D", predict("record", "Can their phone ", " a conversation?", null).?);
}

test "shared role model distinguishes actions from names in context" {
    try std.testing.expectEqualStrings("Y UW1 S", predict("use", "Battery ", " has increased.", null).?);
    try std.testing.expectEqualStrings("D UW1 P L AH0 K EY2 T", predict("duplicate", "You can view and ", " these files.", null).?);
    try std.testing.expectEqualStrings("R IH0 K AO1 R D", predict("record", "Then ", " it.", null).?);
    try std.testing.expectEqualStrings("L AY1 V", predict("live", "", " CAPTIONS", null).?);
    try std.testing.expectEqualStrings("L IH1 V", predict("live", "We ", " here.", null).?);
    try std.testing.expectEqualStrings("K L OW1 Z", predict("close", "", " the window", null).?);
}
