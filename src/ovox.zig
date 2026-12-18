//! Binary loader for compact OVOX pronunciation dictionaries and LTS tables.

const FrontDictionary = @import("front_dictionary.zig").Dictionary;
const std = @import("std");

pub const MAGIC = [4]u8{ 'O', 'V', 'O', 'X' };
pub const VERSION: u32 = 2;
pub const MAX_VERSION: u32 = 10;
pub const EMPTY_NODE: u32 = 0xFFFF_FFFF;

pub const FLAG_VOWEL: u32 = 1 << 0;
pub const FLAG_VOICED: u32 = 1 << 1;
pub const FLAG_PLOSIVE: u32 = 1 << 2;
pub const FLAG_FRICATIVE: u32 = 1 << 3;
pub const FLAG_NASAL: u32 = 1 << 4;
pub const FLAG_DIPHTHONG: u32 = 1 << 5;
pub const FLAG_LIQUID: u32 = 1 << 6;
pub const FLAG_SILENCE: u32 = 1 << 7;
pub const FLAG_AFFRICATE: u32 = 1 << 8;

pub const Header = extern struct {
    magic: [4]u8,
    version: u32,
    sample_rate: u32,
    num_phonemes: u32,
    base_f0: f32,
    f0_range: f32,
    glottal_oq: f32,
    glottal_tl: f32,
    phoneme_table_off: u32,
    lts_roots_off: u32,
    lts_nodes_off: u32,
    num_lts_nodes: u32,
    dict_off: u32,
    dict_bytes: u32,
    reserved: [2]u32,
};

pub const PhonemeParams = extern struct {
    name: [8]u8,
    flags: u32,
    duration_ms: f32,
    transition_ms: f32,
    closure_frac: f32,
    burst_frac: f32,
    f: [5]f32,
    b: [5]f32,
    f_end: [3]f32,
    av: f32,
    ah: f32,
    af: f32,
    fnz: f32,
    fnp: f32,
    fric_f: f32,
    fric_bw: f32,
    fric_f2: f32,
    fric_bw2: f32,
    tilt: f32,
    coart_weight: f32,
    pad: f32,

    pub fn isVowel(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_VOWEL) != 0;
    }
    pub fn isVoiced(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_VOICED) != 0;
    }
    pub fn isPlosive(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_PLOSIVE) != 0;
    }
    pub fn isFricative(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_FRICATIVE) != 0;
    }
    pub fn isNasal(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_NASAL) != 0;
    }
    pub fn isDiphthong(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_DIPHTHONG) != 0;
    }
    pub fn isLiquid(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_LIQUID) != 0;
    }
    pub fn isSilence(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_SILENCE) != 0;
    }
    pub fn isAffricate(self: *const PhonemeParams) bool {
        return (self.flags & FLAG_AFFRICATE) != 0;
    }
    pub fn nameSlice(self: *const PhonemeParams) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
};

/// Compact decision-tree node for deterministic Letter-to-Sound (LTS) OOV pronunciation.
/// Each letter a..z has a tree examining context window [-3..+3] chars (encoded 0..27: 0=pad, 1..26=a..z, 27=apostrophe).
pub const LtsNode = extern struct {
    /// 0 = leaf (left_or_p1 = phoneme_id_1, right_or_p2 = phoneme_id_2 or 0xFFFF for single/epsilon)
    /// 1..6 = context offset (-3, -2, -1, +1, +2, +3)
    feature: u16,
    /// Branch split, or two one-byte primary stress scores at a leaf (low byte first).
    threshold: u16,
    left_or_p1: u32,
    right_or_p2: u32,
};

comptime {
    if (@sizeOf(Header) != 64) @compileError("Header must be 64 bytes");
    if (@sizeOf(PhonemeParams) != 128) @compileError("PhonemeParams must be 128 bytes");
    if (@sizeOf(LtsNode) != 12) @compileError("LtsNode must be 12 bytes");
}

pub const Voice = struct {
    pub const pronunciation_pair_bytes = 256;

    reading: @import("reading.zig").Settings = .{},
    acoustic_model: ?*const anyopaque = null,
    allocator: std.mem.Allocator,
    raw: []align(8) u8,
    header: Header,
    phonemes: []const PhonemeParams,
    lts_roots: []const u32,
    lts_nodes: []const LtsNode,
    dict_blob: []const u8,
    front_dictionary: ?FrontDictionary = null,
    pronunciation_pairs: ?*const [pronunciation_pair_bytes]u8 = null,

    pub const Error = error{
        BadMagic,
        UnsupportedVersion,
        TruncatedFile,
        OutOfBounds,
        OutOfMemory,
    };

    pub fn initFromBytes(allocator: std.mem.Allocator, bytes: []const u8) Error!Voice {
        if (bytes.len < @sizeOf(Header)) return error.TruncatedFile;

        const raw = try allocator.alignedAlloc(u8, .@"8", bytes.len);
        @memcpy(raw, bytes);
        return initOwnedBytes(allocator, raw);
    }

    /// Takes ownership of raw, including when validation fails.
    pub fn initOwnedBytes(allocator: std.mem.Allocator, raw: []align(8) u8) Error!Voice {
        errdefer allocator.free(raw);
        if (raw.len < @sizeOf(Header)) return error.TruncatedFile;

        const header = std.mem.bytesToValue(Header, raw[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &header.magic, &MAGIC)) return error.BadMagic;
        if (header.version < VERSION or header.version > MAX_VERSION) return error.UnsupportedVersion;

        const phonemes = try sliceSection(PhonemeParams, raw, header.phoneme_table_off, header.num_phonemes);
        const lts_roots = if (header.lts_roots_off != 0)
            try sliceSection(u32, raw, header.lts_roots_off, 26)
        else
            &.{};
        const lts_nodes = if (header.lts_nodes_off != 0 and header.num_lts_nodes != 0)
            try sliceSection(LtsNode, raw, header.lts_nodes_off, header.num_lts_nodes)
        else
            &.{};
        const dict_blob = if (header.dict_off != 0 and header.dict_bytes != 0)
            try sliceBytes(raw, header.dict_off, header.dict_bytes)
        else
            &.{};

        const pronunciation_pairs = if (header.version >= 8) blk: {
            if (dict_blob.len < pronunciation_pair_bytes) return error.OutOfBounds;
            const pairs = dict_blob[0..pronunciation_pair_bytes];
            for (0..128) |i| {
                const pair = pairs[i * 2 ..][0..2];
                if (pair[0] == 0 and pair[1] == 0) continue;
                for (pair) |code| {
                    if (code < 128 or (code - 128) / 3 >= phonemes.len) return error.OutOfBounds;
                }
            }
            break :blk pairs;
        } else null;
        const front_dictionary = switch (header.version) {
            6 => try FrontDictionary.init(dict_blob),
            7 => try FrontDictionary.initCoded(dict_blob),
            8, 9, 10 => try FrontDictionary.initCoded(dict_blob[pronunciation_pair_bytes..]),
            else => null,
        };

        return .{
            .allocator = allocator,
            .raw = raw,
            .header = header,
            .phonemes = phonemes,
            .lts_roots = lts_roots,
            .lts_nodes = lts_nodes,
            .dict_blob = dict_blob,
            .front_dictionary = front_dictionary,
            .pronunciation_pairs = pronunciation_pairs,
        };
    }

    pub fn deinit(self: *Voice) void {
        self.allocator.free(self.raw);
        self.* = undefined;
    }

    pub fn phoneme(self: *const Voice, id: u16) *const PhonemeParams {
        if (id < self.phonemes.len) return &self.phonemes[id];
        return &self.phonemes[0];
    }

    pub fn phonemeName(self: *const Voice, id: u16) []const u8 {
        return self.phoneme(id).nameSlice();
    }

    pub fn findPhonemeId(self: *const Voice, name: []const u8) ?u16 {
        for (self.phonemes, 0..) |*p, idx| {
            if (std.ascii.eqlIgnoreCase(p.nameSlice(), name)) {
                return @intCast(idx);
            }
        }
        return null;
    }
};

fn sliceBytes(raw: []const u8, off: u32, len: u32) Voice.Error![]const u8 {
    const start: usize = off;
    if (start > raw.len or len > raw.len - start) return error.OutOfBounds;
    const end: usize = start + len;
    return raw[start..end];
}

fn sliceSection(comptime T: type, raw: []align(8) const u8, off: u32, count: u32) Voice.Error![]const T {
    const start: usize = off;
    if (start > raw.len or count > (raw.len - start) / @sizeOf(T)) return error.OutOfBounds;
    if (start % @alignOf(T) != 0) return error.OutOfBounds;
    const ptr: [*]const T = @ptrCast(@alignCast(raw.ptr + start));
    return ptr[0..count];
}
