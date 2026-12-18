//! Quantized character-context model. Used only after dictionary and
//! productive morphology miss. No heap allocation or phoneme IDs on disk.
const std = @import("std");
const data = @import("spelling_data.zig");
const blob = @embedFile("spelling_data.bin");
const width = data.width;
const radius = data.radius;
const embedding = 12;
const inputs = (2 * radius + 1) * embedding;
const first = 27 * embedding * 4;
const second = first + (inputs + 8) * width;
const third = second + (width + 8) * width;
comptime {
    if (blob.len != third + (width + 8) * data.chunks.len) @compileError("spelling model dimensions disagree");
}
fn scalar(offset: usize) f32 {
    return @bitCast(std.mem.readInt(u32, blob[offset..][0..4], .little));
}
fn dense(comptime offset: usize, x: []const f32, comptime n: usize, comptime relu: bool) [n]f32 {
    var y: [n]f32 = @splat(0);
    @setFloatMode(.optimized);
    for (x, 0..) |v, i| {
        if (v == 0) continue;
        const weights = blob[offset + 8 * n + i * n ..][0..n];
        const F = @Vector(16, f32);
        const B = @Vector(16, i8);
        const value: F = @splat(v);
        var j: usize = 0;
        while (j + 16 <= n) : (j += 16) {
            const acc: F = y[j..][0..16].*;
            const pack: B = @bitCast(weights[j..][0..16].*);
            y[j..][0..16].* = @mulAdd(F, value, @as(F, @floatFromInt(pack)), acc);
        }
        while (j < n) : (j += 1) y[j] += v * @as(f32, @floatFromInt(@as(i8, @bitCast(weights[j]))));
    }
    for (&y, 0..) |*sum, j| {
        const value = sum.* * scalar(offset + 4 * j) + scalar(offset + 4 * n + 4 * j);
        sum.* = if (relu) @max(0, value) else value;
    }
    return y;
}
const has_stress = blk: {
    var flags: [data.chunks.len]bool = undefined;
    @setEvalBranchQuota(8000);
    for (data.chunks, 0..) |chunk, i| flags[i] = std.mem.indexOfScalar(u8, chunk, '1') != null;
    break :blk flags;
};
pub const Prediction = struct { phones: []const u8, primary: f32 };
pub fn predict(word: []const u8, i: usize) Prediction {
    var x: [inputs]f32 = undefined;
    for (0..2 * radius + 1) |j| {
        const pos = i + j;
        const id: usize = if (pos >= radius and pos - radius < word.len) word[pos - radius] - 'a' + 1 else 0;
        for (0..embedding) |k| x[j * embedding + k] = scalar(4 * (id * embedding + k));
    }
    const a = dense(first, &x, width, true);
    const b = dense(second, &a, width, true);
    const scores = dense(third, &b, data.chunks.len, false);
    var best: usize = 0;
    var primary: f32 = -std.math.inf(f32);
    var other: f32 = -std.math.inf(f32);
    for (scores, 0..) |score, j| {
        if (score > scores[best]) best = j;
        if (has_stress[j]) primary = @max(primary, score) else other = @max(other, score);
    }
    return .{ .phones = data.chunks[best], .primary = primary - other };
}

test "spelling distinguishes adjacent stops and predicts stress" {
    const word = "haptics";
    const expected = [_][]const u8{ "HH", "AE1", "P", "T", "IH0", "K", "S" };
    for (expected, 0..) |chunk, i| try std.testing.expectEqualStrings(chunk, predict(word, i).phones);
}
