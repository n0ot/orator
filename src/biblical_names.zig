//! Compact front-coded pronunciation table for biblical and classical proper names.
//! Compiled from public-domain sources (Moby Pronunciator II, John Walker's 1822
//! Key to the Classical Pronunciation of Scripture Proper Names) and BSD CMUdict.
//! Queried only for capitalized proper nouns so plain English words are unaffected.
const std = @import("std");
const front_dict = @import("front_dictionary.zig");

const blob = @embedFile("biblical_names.bin");

const phone_names = [_][]const u8{
    "AA", "AE", "AH", "AO", "AW", "AY", "B",  "CH", "D",  "DH",
    "EH", "ER", "EY", "F",  "G",  "HH", "IH", "IY", "JH", "K",
    "L",  "M",  "N",  "NG", "OW", "OY", "P",  "R",  "S",  "SH",
    "T",  "TH", "UH", "UW", "V",  "W",  "Y",  "Z",  "ZH",
};

const dict: front_dict.Dictionary = blk: {
    @setEvalBranchQuota(100_000);
    break :blk front_dict.Dictionary.init(blob) catch @compileError("invalid biblical_names.bin");
};

pub fn lookup(word_lower: []const u8) ?[]const u8 {
    return dict.lookup(word_lower);
}

pub fn decodePhone(code: u8) ?struct { name: []const u8, stress: u8 } {
    const idx = code / 3;
    const stress = code % 3;
    if (idx >= phone_names.len) return null;
    return .{ .name = phone_names[idx], .stress = stress };
}

test "biblical proper-name table loads and resolves key entries without plain-word collisions" {
    try std.testing.expect(lookup("hezekiah") != null);
    try std.testing.expect(lookup("nebuchadnezzar") != null);
    try std.testing.expect(lookup("jehoshaphat") != null);
    try std.testing.expect(lookup("mephibosheth") != null);
    try std.testing.expect(lookup("shechem") != null);
    try std.testing.expect(lookup("levites") != null);
    try std.testing.expect(lookup("melchizedek") != null);
    try std.testing.expect(lookup("deuteronomy") != null);
    try std.testing.expect(lookup("sirach") != null);
    try std.testing.expect(lookup("ecclesiastes") != null);
    try std.testing.expect(lookup("ezekiel") != null);
    try std.testing.expect(lookup("ephesians") != null);
    try std.testing.expect(lookup("philemon") != null);
    try std.testing.expect(lookup("nahum") != null);
    try std.testing.expect(lookup("hosea") != null);
    // Plain English words must never appear in the unconditional proper-name table.
    for ([_][]const u8{ "job", "mark", "ruth", "lot", "sin", "on", "house", "king", "son", "data", "code" }) |plain| {
        try std.testing.expect(lookup(plain) == null);
    }
}
