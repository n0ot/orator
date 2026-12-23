//! Small, offline-trained classifiers for ambiguous American-English pronunciations.
const std = @import("std");
const data = @import("homograph_data.zig");
const compare = std.mem.order;

fn isWordByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '\'';
}

fn take(text: *[]const u8, comptime backwards: bool) []const u8 {
    if (backwards) {
        const tail = std.mem.trimEnd(u8, text.*, " \t-");
        var start = tail.len;
        while (start > 0 and isWordByte(tail[start - 1])) start -= 1;
        text.* = tail[0..start];
        return tail[start..];
    }
    const tail = std.mem.trimStart(u8, text.*, " \t-");
    var end: usize = 0;
    while (end < tail.len and isWordByte(tail[end])) end += 1;
    text.* = tail[end..];
    return tail[0..end];
}

// Scan across commas within a single sentence for topical cues (e.g. lists of
// metals or instruments) without crossing sentence-ending punctuation.
fn takeInSentence(text: *[]const u8, comptime backwards: bool) []const u8 {
    if (backwards) {
        const tail = std.mem.trimEnd(u8, text.*, " \t-,\"'");
        var start = tail.len;
        while (start > 0 and isWordByte(tail[start - 1])) start -= 1;
        text.* = tail[0..start];
        return tail[start..];
    }
    const tail = std.mem.trimStart(u8, text.*, " \t-,\"'");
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

fn isVerbAdverb(word: []const u8) bool {
    return among(word, &.{ "not", "never", "also", "still", "always", "just", "only", "often", "even", "ever", "already", "soon", "further" }) or
        (word.len > 4 and std.ascii.endsWithIgnoreCase(word, "ly") and !among(word, &.{ "early", "daily", "weekly", "monthly", "yearly", "hourly", "holy", "only", "ugly", "likely", "lonely", "friendly", "elderly", "lovely", "lively", "deadly", "costly", "timely", "orderly", "belly", "rally", "folly", "ally", "apply", "reply", "supply", "rely", "fly", "sly", "family", "assembly", "monopoly" }));
}

fn clauseStart(before: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, before, " \t\"'([{");
    return trimmed.len == 0 or std.mem.indexOfScalar(u8, ".!?;:\r\n", trimmed[trimmed.len - 1]) != null;
}

fn verbContext(before: []const u8, after: []const u8) bool {
    var left = before;
    var previous = take(&left, true);
    for (0..2) |_| {
        if (std.ascii.eqlIgnoreCase(previous, "please")) return true;
        if (!isVerbAdverb(previous)) break;
        previous = take(&left, true);
    }
    if (auxiliary(previous) or among(previous, &.{ "i", "you", "we", "they", "let's", "cannot" })) return true;
    // Coordinated verbs: "to pause or resume", "come and abuse me", "will not listen ..., but rebel".
    if (among(previous, &.{ "and", "or", "but" })) {
        var coord = left;
        const prev_verb = take(&coord, true);
        if (prev_verb.len > 0 and !determiner(prev_verb)) {
            var before_verb = take(&coord, true);
            if (isVerbAdverb(before_verb)) before_verb = take(&coord, true);
            if (std.ascii.eqlIgnoreCase(before_verb, "to") or auxiliary(before_verb) or
                among(before_verb, &.{ "please", "let", "i", "you", "we", "they", "come", "go" }) or
                (std.ascii.eqlIgnoreCase(previous, "and") and among(prev_verb, &.{ "come", "go", "try", "help", "pause", "stop", "start", "view", "read", "write", "open", "save", "play" })))
                return true;
        }
        // "... and <verb> <object pronoun>" (e.g. "come and abuse me", "but rebel against")
        var r2 = after;
        const n2 = take(&r2, false);
        if (among(n2, &.{ "me", "him", "her", "us", "them", "it", "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves" })) return true;
    }
    const preceding = take(&left, true);
    var right = after;
    const next = take(&right, false);
    const object = determiner(next) or among(next, &.{
        "all", "it", "them", "both", "us", "me", "him", "her",
        "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves",
    });
    if (object and determiner(preceding) and invertedSubject(before)) return true;
    // Inversion can place a subject between a modal and its verb.
    if (auxiliary(preceding) and !determiner(previous) and
        (object or among(previous, &.{ "he", "she", "it", "anyone", "someone", "everyone", "who" }) or std.ascii.endsWithIgnoreCase(previous, "s"))) return true;
    if (previous.len > 2 and std.ascii.endsWithIgnoreCase(previous, "s") and
        !among(previous, &.{ "is", "was", "his", "this", "as", "its" }) and among(next, &.{ "their", "our", "your", "his", "her" })) return true;
    // Quantifier or relative-pronoun subject taking an object ("Some use it daily", "Systems which use the API").
    if (object and among(previous, &.{ "some", "many", "most", "few", "others", "several", "who", "which" }) and
        (preceding.len == 0 or !among(preceding, &.{ "of", "for", "in", "on", "at", "with", "by", "from", "to", "as", "into", "about", "without" }))) return true;
    // Plural antecedent + non-complementizer relative pronoun ("Systems which use Python", "Users who record audio").
    if (among(previous, &.{ "which", "who" }) and preceding.len > 2 and std.ascii.endsWithIgnoreCase(preceding, "s") and
        !among(preceding, &.{ "is", "was", "has", "as", "his", "this", "its", "thus", "plus", "across", "less", "unless" }) and
        !among(next, &.{ "is", "was", "are", "were", "has", "had", "will", "would", "can", "could", "of", "in", "on", "for", "to" })) return true;
    if (clauseStart(before) and (object or
        (among(next, &.{ "and", "or" }) and take(&right, false).len > 0) or
        (next.len > 4 and std.ascii.endsWithIgnoreCase(next, "ly")))) return true;
    if (among(previous, &.{ "to", "then" }) and (object or among(next, &.{ "with", "against", "from", "into", "over", "away", "out", "up", "down", "on", "off" }) or next.len == 0)) return true;
    return false;
}

fn hasTopicCue(before: []const u8, after: []const u8, cues: []const []const u8) bool {
    var left = before;
    var right = after;
    for (0..7) |_| {
        const a = takeInSentence(&left, true);
        const b = takeInSentence(&right, false);
        if (a.len == 0 and b.len == 0) break;
        if (among(a, cues) or among(b, cues)) return true;
    }
    return false;
}

// These readings have strong grammatical or topic cues that the general
// classifier misses in short text. Never cross sentence punctuation to find evidence.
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
        if (among(next, &.{ "developer", "engineer", "designer", "singer", "guitar", "actor", "role", "author", "investigator", "researcher", "scientist", "time", "story", "article", "vocalist" })) return 0;
        if (among(prev, &.{ "science", "tech", "team", "project", "engineering", "design", "product", "creative", "research" })) return 0;
        const metal_cues = &.{
            "contains", "contained", "containing", "molten", "smelted", "melted", "sank", "sink", "sunk",
            "heavy", "gold", "silver", "bronze", "iron", "tin", "brass", "pewter", "copper", "zinc", "steel",
            "metal", "alloy", "ore", "pipe", "pipes", "paint", "solder", "bullet", "bullets", "poison", "poisoning", "toxic", "weights", "pencil",
        };
        if (hasTopicCue(before, after, metal_cues) and !verbContext(before, after)) return 1;
    } else if (std.mem.eql(u8, word, "bass")) {
        if (among(next, &.{ "line", "singer", "guitar", "guitarist", "player", "drum", "clef", "notes", "solo", "vocals" }) or among(prev, &.{ "upright", "double", "plays", "playing", "electric", "acoustic" })) return 0;
    } else if (std.mem.eql(u8, word, "tear")) {
        if (among(next, &.{ "fell", "rolled", "ran", "slid", "trickled", "drop", "drops", "gas" })) return 1;
    } else if (std.mem.eql(u8, word, "close")) {
        if (among(next, &.{ "to", "by", "together", "enough", "behind", "near", "friends", "relatives", "family", "call", "range", "quarters", "proximity", "contact", "attention", "look", "race", "match", "finish" })) return 0;
    } else if (std.mem.eql(u8, word, "use")) {
        if (among(prev, &.{ "whatever", "what", "whose", "such", "any", "much", "little", "more", "less", "good", "great", "no", "practical", "common", "daily", "fair", "oil", "drug", "land", "water", "energy", "power", "memory", "cpu", "disk", "battery", "heavy", "light", "full", "wide", "own", "personal", "commercial", "public", "private", "general", "frequent", "regular", "repeated", "single", "dual", "multi" })) return 0;
    } else if (std.mem.eql(u8, word, "live")) {
        if (std.ascii.eqlIgnoreCase(prev, "to") and std.mem.endsWith(u8, std.mem.trimEnd(u8, before, " \t"), "-")) return 0;
    }
    return null;
}

// A shared grammatical decision for stress-shifting pairs. No classifier
// weights are needed when the neighboring function words settle the role.
const RolePair = struct { word: []const u8, nonverb: []const u8, verb: []const u8 };
const role_pairs = [_]RolePair{
    .{ .word = "object", .nonverb = "AA1 B JH EH0 K T", .verb = "AH0 B JH EH1 K T" },
    .{ .word = "project", .nonverb = "P R AA1 JH EH0 K T", .verb = "P R AH0 JH EH1 K T" },
    .{ .word = "contract", .nonverb = "K AA1 N T R AE2 K T", .verb = "K AH0 N T R AE1 K T" },
    .{ .word = "contrast", .nonverb = "K AA1 N T R AE0 S T", .verb = "K AH0 N T R AE1 S T" },
    .{ .word = "contest", .nonverb = "K AA1 N T EH0 S T", .verb = "K AH0 N T EH1 S T" },
    .{ .word = "extract", .nonverb = "EH1 K S T R AE2 K T", .verb = "IH0 K S T R AE1 K T" },
    .{ .word = "import", .nonverb = "IH1 M P AO2 R T", .verb = "IH2 M P AO1 R T" },
    .{ .word = "export", .nonverb = "EH1 K S P AO2 R T", .verb = "IH0 K S P AO1 R T" },
    .{ .word = "transfer", .nonverb = "T R AE1 N S F ER0", .verb = "T R AE0 N S F ER1" },
    .{ .word = "transport", .nonverb = "T R AE1 N S P AO2 R T", .verb = "T R AE0 N S P AO1 R T" },
    .{ .word = "subject", .nonverb = "S AH1 B JH IH0 K T", .verb = "S AH0 B JH EH1 K T" },
    .{ .word = "reject", .nonverb = "R IY1 JH EH0 K T", .verb = "R IH0 JH EH1 K T" },
    .{ .word = "rebel", .nonverb = "R EH1 B AH0 L", .verb = "R IH0 B EH1 L" },
    .{ .word = "incense", .nonverb = "IH1 N S EH2 N S", .verb = "IH0 N S EH1 N S" },
    .{ .word = "console", .nonverb = "K AA1 N S OW2 L", .verb = "K AH0 N S OW1 L" },
    .{ .word = "desert", .nonverb = "D EH1 Z ER0 T", .verb = "D IH0 Z ER1 T" },
    .{ .word = "compress", .nonverb = "K AA1 M P R EH2 S", .verb = "K AH0 M P R EH1 S" },
    .{ .word = "address", .nonverb = "AE1 D R EH2 S", .verb = "AH0 D R EH1 S" },
    .{ .word = "conflict", .nonverb = "K AA1 N F L IH0 K T", .verb = "K AH0 N F L IH1 K T" },
    .{ .word = "survey", .nonverb = "S ER1 V EY2", .verb = "S ER0 V EY1" },
    .{ .word = "segment", .nonverb = "S EH1 G M AH0 N T", .verb = "S EH0 G M EH1 N T" },
    .{ .word = "digest", .nonverb = "D AY1 JH EH2 S T", .verb = "D AH0 JH EH1 S T" },
    .{ .word = "exploit", .nonverb = "EH1 K S P L OY2 T", .verb = "IH0 K S P L OY1 T" },
    .{ .word = "compound", .nonverb = "K AA1 M P AW2 N D", .verb = "K AH0 M P AW1 N D" },
    .{ .word = "defect", .nonverb = "D IY1 F EH2 K T", .verb = "D IH0 F EH1 K T" },
    .{ .word = "impact", .nonverb = "IH1 M P AE2 K T", .verb = "IH0 M P AE1 K T" },
    .{ .word = "excuse", .nonverb = "IH0 K S K Y UW1 S", .verb = "IH0 K S K Y UW1 Z" },
    .{ .word = "house", .nonverb = "HH AW1 S", .verb = "HH AW1 Z" },
    .{ .word = "delegate", .nonverb = "D EH1 L AH0 G AH0 T", .verb = "D EH1 L AH0 G EY2 T" },
    .{ .word = "subordinate", .nonverb = "S AH0 B AO1 R D AH0 N AH0 T", .verb = "S AH0 B AO1 R D AH0 N EY2 T" },
    .{ .word = "alternate", .nonverb = "AO1 L T ER0 N AH0 T", .verb = "AO1 L T ER0 N EY2 T" },
    .{ .word = "associate", .nonverb = "AH0 S OW1 S IY0 AH0 T", .verb = "AH0 S OW1 S IY0 EY2 T" },
    .{ .word = "deliberate", .nonverb = "D IH0 L IH1 B ER0 AH0 T", .verb = "D IH0 L IH1 B ER0 EY2 T" },
    .{ .word = "moderate", .nonverb = "M AA1 D ER0 AH0 T", .verb = "M AA1 D ER0 EY2 T" },
    .{ .word = "intimate", .nonverb = "IH1 N T AH0 M AH0 T", .verb = "IH1 N T AH0 M EY2 T" },
    .{ .word = "graduate", .nonverb = "G R AE1 JH AH0 W AH0 T", .verb = "G R AE1 JH AH0 W EY2 T" },
};

fn findRolePair(word: []const u8) ?RolePair {
    for (role_pairs) |pair| {
        if (std.mem.eql(u8, word, pair.word)) return pair;
    }
    return null;
}

fn extraReading(word: []const u8, before: []const u8, after: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, word, "content")) {
        var left = before;
        var prev = take(&left, true);
        if (among(prev, &.{ "very", "quite", "well", "perfectly", "fully", "truly", "more", "most", "not", "never", "so", "too", "still", "always", "completely", "entirely", "fairly", "reasonably", "simply", "just" }))
            prev = take(&left, true);
        if (among(prev, &.{ "am", "is", "are", "was", "were", "be", "been", "being", "seem", "seems", "seemed", "feel", "feels", "felt", "remain", "remains", "remained", "rest", "rests", "stay", "stayed", "grow", "grew", "become", "became" }))
            return "K AH0 N T EH1 N T";
        var right = after;
        const next = take(&right, false);
        if (among(next, &.{ "with", "to" }) and !determiner(prev) and !among(prev, &.{ "of", "the", "a", "an" }))
            return "K AH0 N T EH1 N T";
        if (verbContext(before, after) and among(next, &.{ "myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves", "themselves" }))
            return "K AH0 N T EH1 N T";
        return "K AA1 N T EH0 N T";
    }
    if (std.mem.eql(u8, word, "aged")) {
        var left = before;
        const prev = take(&left, true);
        var right = after;
        const next = take(&right, false);
        if (next.len > 0 and std.ascii.isDigit(next[0])) return "EY1 JH D";
        if (among(prev, &.{ "has", "have", "had", "he", "she", "it", "they", "we", "you", "i", "well", "slowly", "quickly", "badly", "gracefully", "oak", "barrel", "dry" })) return "EY1 JH D";
        if (determiner(prev) or among(prev, &.{ "very", "most", "with", "of", "for", "to", "from", "some", "many", "few", "more" })) {
            if (!among(next, &.{ "by", "over", "since", "into", "out", "well", "badly" }))
                return "EY1 JH IH0 D";
        }
        return null;
    }
    if (std.mem.eql(u8, word, "blessed")) {
        var left = before;
        const prev = take(&left, true);
        var right = after;
        const next = take(&right, false);
        if ((prev.len == 0 or clauseStart(before)) and among(next, &.{ "be", "are", "is" })) return "B L EH1 S IH0 D";
        if (among(prev, &.{ "the", "a", "an", "most", "truly", "our", "his", "her", "this", "that" }) and !among(next, &.{ "by", "with", "through", "in", "them", "him", "her", "us", "me", "you", "it" }))
            return "B L EH1 S IH0 D";
        return null;
    }
    if (std.mem.eql(u8, word, "learned")) {
        var left = before;
        const prev = take(&left, true);
        var right = after;
        const next = take(&right, false);
        if (among(prev, &.{ "a", "an", "the", "very", "most" }) and
            among(next, &.{ "man", "men", "woman", "women", "scholar", "scholars", "professor", "doctor", "judge", "counsel", "friend", "people", "person", "author", "scribe", "scribes", "teacher", "teachers", "elder", "elders", "society", "treatise", "article", "discourse" }))
            return "L ER1 N IH0 D";
        return null;
    }
    if (findRolePair(word)) |pair| {
        var left = before;
        const prev = take(&left, true);
        var right = after;
        const next = take(&right, false);
        if (std.mem.eql(u8, word, "compress")) {
            if (among(prev, &.{ "cold", "hot", "warm", "wet", "dry", "sterile", "gauze", "ice", "damp", "clean" })) return pair.nonverb;
            if (determiner(prev) and !verbContext(before, after)) return pair.nonverb;
            return pair.verb;
        }
        if (std.mem.eql(u8, word, "object")) {
            if (std.ascii.eqlIgnoreCase(next, "to") and !determiner(prev)) return pair.verb;
            if (among(prev, &.{ "and", "or" }) and next.len > 0 and !among(next, &.{ "to", "that", "if", "when" })) return pair.nonverb;
        }
        if ((std.mem.eql(u8, word, "import") or std.mem.eql(u8, word, "export")) and
            clauseStart(before) and next.len > 0 and !among(next, &.{ "of", "is", "was", "are", "were", "for", "from", "to", "in" }))
            return pair.verb;
        if (verbContext(before, after)) return pair.verb;
        if (determiner(prev) and (!std.ascii.eqlIgnoreCase(prev, "that") or
            !among(next, &.{ "to", "a", "an", "the", "it", "them", "us", "me", "him", "her", "this", "that", "these", "those" })))
            return pair.nonverb;
        if (std.mem.eql(u8, word, "incense") or std.mem.eql(u8, word, "house") or std.mem.eql(u8, word, "desert") or std.mem.eql(u8, word, "console") or std.mem.eql(u8, word, "excuse") or std.mem.eql(u8, word, "address") or std.mem.eql(u8, word, "conflict") or std.mem.eql(u8, word, "defect") or std.mem.eql(u8, word, "segment") or std.mem.eql(u8, word, "digest") or std.mem.eql(u8, word, "compound") or std.mem.eql(u8, word, "impact")) {
            if (among(prev, &.{ "of", "in", "on", "for", "with", "without", "into", "sweet", "strange", "perpetual", "burn", "offer", "burning", "fantasy", "game", "video", "home", "email", "ip", "mac", "street", "web", "severe", "armed", "small", "elf" }))
                return pair.nonverb;
        }
        const score = grammar(&collect(before, after));
        return if (score > 0) pair.verb else pair.nonverb;
    }
    if (std.mem.eql(u8, word, "bow")) {
        var left = before;
        const prev = take(&left, true);
        var right = after;
        const next = take(&right, false);
        if (among(next, &.{ "down", "before", "low", "deeply", "respectfully", "humbly" })) return "B AW1";
        if (among(prev, &.{ "a" }) and among(take(&left, true), &.{ "take", "took", "taking", "make", "made", "making" })) return null;
        if (std.ascii.eqlIgnoreCase(next, "of") and std.ascii.eqlIgnoreCase(take(&right, false), "the") and among(take(&right, false), &.{ "ship", "boat", "vessel", "yacht" })) return "B AW1";
        if (verbContext(before, after)) return null;
        const cues = &.{
            "ribbon", "gift", "hair", "knot", "tie", "tied", "package", "violin", "viola", "violinist",
            "cello", "string", "strings", "instrument", "archer", "archery", "arrow", "arrows", "quiver",
            "weapon", "weapons", "shot", "shoot", "shooter", "wood", "rainbow", "crossbow", "speed",
            "movement", "stroke", "draw", "drawn", "bend", "bent", "bronze", "silver", "steel",
        };
        if (hasTopicCue(before, after, cues)) return "B OW1";
        if (determiner(prev)) return "B OW1";
    }
    return null;
}

pub const Inflected = struct { stem: []const u8, suffix: []const u8 };

fn thirdPersonVerbContext(before: []const u8, after: []const u8) ?bool {
    var left = before;
    var prev = take(&left, true);
    if (isVerbAdverb(prev)) prev = take(&left, true);
    var right = after;
    const next = take(&right, false);
    if (among(prev, &.{ "he", "she", "it", "who", "that", "which", "someone", "everyone", "nobody", "nothing", "something", "everything", "one", "this" })) return true;
    if (among(prev, &.{ "the", "these", "those", "many", "few", "some", "several", "all", "no", "both", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "my", "our", "your", "his", "her", "their", "its", "of", "in", "with", "for", "from", "without" })) return false;
    if (among(next, &.{ "are", "were", "have", "do", "of", "in", "on", "for", "with", "and", "or" }) and !among(prev, &.{ "he", "she", "it" })) return false;
    if (determiner(next) or among(next, &.{ "it", "them", "him", "her", "me", "us", "up", "down", "apart", "away", "through", "into", "out", "off", "against", "to" })) return true;
    return null;
}

pub fn predictInflected(word: []const u8, before: []const u8, after: []const u8) ?Inflected {
    if (word.len < 4 or word[word.len - 1] != 's') return null;
    if (findModel(word) != null) return null; // "uses", "lives", "confines" have dedicated models
    if (std.mem.eql(u8, word, "tears")) {
        const is_verb = thirdPersonVerbContext(before, after) orelse false;
        return .{ .stem = if (is_verb) "T EH1 R" else "T IH1 R", .suffix = "s" };
    }
    if (std.mem.eql(u8, word, "winds")) {
        var right = after;
        const next = take(&right, false);
        const is_verb = among(next, &.{ "up", "down", "through", "around", "along", "back", "into" });
        return .{ .stem = if (is_verb) "W AY1 N D" else "W IH1 N D", .suffix = "s" };
    }
    if (std.mem.eql(u8, word, "bows")) {
        var right = after;
        const next = take(&right, false);
        const is_verb = among(next, &.{ "down", "before", "low", "deeply", "to" }) or (thirdPersonVerbContext(before, after) orelse false);
        return .{ .stem = if (is_verb) "B AW1" else "B OW1", .suffix = "s" };
    }
    const stem = if (word.len > 4 and std.mem.endsWith(u8, word, "es") and (findRolePair(word[0 .. word.len - 2]) != null or findModel(word[0 .. word.len - 2]) != null))
        word[0 .. word.len - 2]
    else
        word[0 .. word.len - 1];
    const suffix = word[stem.len..];
    if (among(stem, &.{ "house", "close", "live", "use", "lead", "wind", "tear", "read", "bass", "wound", "sow", "minute", "invalid", "resume" })) return null;
    const is_verb = thirdPersonVerbContext(before, after) orelse return null;
    if (findRolePair(stem)) |pair| {
        return .{ .stem = if (is_verb) pair.verb else pair.nonverb, .suffix = suffix };
    }
    if (findModel(stem)) |model| {
        const verb_idx: u1 = model.verb orelse if (among(stem, &.{ "advocate", "animate", "attribute", "consummate", "converse", "convert", "insult", "pervert", "postulate" })) 1 else return null;
        return .{ .stem = model.pron[if (is_verb) verb_idx else 1 - verb_idx], .suffix = suffix };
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
    const inferred_verb: ?u1 = model.verb orelse if (among(word, &.{ "advocate", "animate", "attribute", "consummate", "converse", "convert", "insult", "pervert", "postulate" })) 1 else null;
    if (inferred_verb) |sense| {
        if (role) |known| return model.pron[if (known == .verb) sense else 1 - sense];
        if (contextSense(word, before, after)) |index| return model.pron[index];
        if (verbContext(before, after)) return model.pron[sense];
    } else {
        if (contextSense(word, before, after)) |index| return model.pron[index];
    }
    const features = collect(before, after);
    if (inferred_verb) |verb| {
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

test "extended homograph rules cover content, rebel, incense, bow, lead, and inflected forms" {
    try std.testing.expectEqualStrings("K AH0 N T EH1 N T", predict("content", "She was ", " to stay.", null).?);
    try std.testing.expectEqualStrings("K AA1 N T EH0 N T", predict("content", "Promote ", " you like.", null).?);
    try std.testing.expectEqualStrings("R IH0 B EH1 L", predict("rebel", "Do not ", " against them.", null).?);
    try std.testing.expectEqualStrings("IH1 N S EH2 N S", predict("incense", "Offer sweet ", " on the altar.", null).?);
    try std.testing.expectEqualStrings("K AH0 N S OW1 L", predict("console", "They came to ", " her.", null).?);
    try std.testing.expectEqualStrings("D IH0 Z ER1 T", predict("desert", "Do not ", " me.", null).?);
    try std.testing.expectEqualStrings("B OW1", predict("bow", "Strings, body, ", " and fingers.", null).?);
    try std.testing.expectEqualStrings("B AW1", predict("bow", "Nations ", " down.", null).?);
    try std.testing.expectEqualStrings("L EH1 D", predict("lead", "They sank like ", " in the water.", null).?);
    try std.testing.expectEqualStrings("L EH1 D", predict("lead", "Gold, bronze, iron, tin, and the ", ".", null).?);
    try std.testing.expectEqualStrings("B EY1 S", predict("bass", "Viola, cello, and double-", ".", null).?);
    try std.testing.expectEqualStrings("R IH0 Z UW1 M", predict("resume", "Press Space to pause or ", ".", null).?);
    try std.testing.expectEqualStrings("AH0 D R EH1 S", predict("address", "Do not meaningfully ", " the issue.", null).?);
    try std.testing.expectEqualStrings("K AH0 M P R EH1 S", predict("compress", "Models can also ", " the distance.", null).?);
    try std.testing.expectEqualStrings("AA1 B JH EH0 K T", predict("object", "Queues and ", " storage.", null).?);
    try std.testing.expectEqualStrings("T IH1 R", predictInflected("tears", "Her ", " fell slowly.").?.stem);
    try std.testing.expectEqualStrings("T EH1 R", predictInflected("tears", "He ", " the paper.").?.stem);
    try std.testing.expectEqualStrings("R IH0 K AO1 R D", predictInflected("records", "He ", " the meeting.").?.stem);
    try std.testing.expectEqualStrings("R EH1 K ER0 D", predictInflected("records", "The ", " are complete.").?.stem);
    // Relative "which" and pronoun "some" take verb "use" (Y UW1 Z), not noun "use" (Y UW1 S).
    try std.testing.expectEqualStrings("Y UW1 Z", predict("use", "Systems which ", " standard input.", null).?);
    try std.testing.expectEqualStrings("Y UW1 Z", predict("use", "Some ", " it daily.", null).?);
    // Complementizer "that" after 3rd-person -s verbs must not force verb stress on subject nouns.
    try std.testing.expectEqualStrings("P R AA1 JH EH0 K T", predict("project", "This means that ", " failed.", null).?);
    try std.testing.expectEqualStrings("AA1 B JH EH0 K T", predict("object", "This ensures that ", " stays valid.", null).?);
}
