//! Orator: Ultra-compact, self-contained, zero-libc pure-Zig speech synthesizer.

pub const engine = @import("engine.zig");
pub const g2p = @import("g2p.zig");
pub const reading = @import("reading.zig");
pub const ovox = @import("ovox.zig");
pub const student_index = @import("student_index.zig");

pub const Engine = engine.Engine;
pub const Stream = engine.Stream;
pub const Params = engine.OratorParams;
pub const VoiceInfo = engine.OratorVoiceInfo;
pub const PlaybackMark = engine.OratorPlaybackMark;
pub const encodeWav = engine.encodeWav;

comptime {
    // Force C ABI symbols in engine.zig to be exported when building liborator / orator.wasm
    _ = engine;
}

test {
    _ = student_index;
    _ = g2p;
    _ = reading;
}

test "end-to-end deterministic 24kHz synthesis, voices, streaming, word marks, and cancel" {
    const std = @import("std");
    const e = try engine.openZig();
    defer engine.closeZig(e);

    // 1. Voice metadata & selection
    try std.testing.expectEqual(@as(u32, 24000), engine.orator_sample_rate(e));
    try std.testing.expectEqual(@as(usize, 1), engine.orator_voice_count(e));
    var vi: VoiceInfo = undefined;
    try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_voice_info(e, 0, &vi));
    try std.testing.expectEqualStrings("cedar", std.mem.span(vi.id));
    try std.testing.expectEqualStrings("en-US", std.mem.span(vi.language));
    try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_set_voice(e, "cedar"));
    try std.testing.expectEqual(engine.ORATOR_ERR_VOICE_NOT_FOUND, engine.orator_set_voice(e, "missing"));

    // 2. Deterministic one-shot synthesis
    const p1 = engine.orator_default_params();
    const pcm1 = try engine.synthesizeZig(e, "The rain finally stopped.", p1);
    defer engine.freePcmZig(pcm1);
    const pcm2 = try engine.synthesizeZig(e, "The rain finally stopped.", p1);
    defer engine.freePcmZig(pcm2);
    try std.testing.expect(pcm1.len > 12000);
    try std.testing.expectEqualSlices(i16, pcm1, pcm2);

    // 3. Fast WSOLA speech (3.0x) is significantly shorter and clean
    const fast = try engine.synthesizeZig(e, "The rain finally stopped.", .{ .rate = 3.0, .pitch = 1.0, .volume = 1.0 });
    defer engine.freePcmZig(fast);
    try std.testing.expect(fast.len > 4000 and fast.len < pcm1.len / 2);

    // 4. Incremental streaming with exact UTF-8 word marks + atomic cancel
    const text = "The rain finally stopped, so I walked outside.";
    var st: ?*Stream = null;
    try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start_indexed(e, text.ptr, &p1, &st));
    defer engine.orator_stream_close(st);

    var buf: [1024]i16 = undefined;
    var got: usize = 0;
    var total_marks: usize = 0;
    var last_sample: usize = 0;
    while (true) {
        const rc = engine.orator_stream_next(st, &buf, buf.len, &got);
        if (rc == engine.ORATOR_EOF) break;
        try std.testing.expectEqual(engine.ORATOR_OK, rc);
        var mc: usize = 0;
        const mp = engine.orator_stream_marks(st, &mc);
        if (mc > 0) {
            for (mp.?[0..mc]) |m| {
                try std.testing.expect(m.start_byte < m.end_byte and m.end_byte <= text.len);
                try std.testing.expect(m.sample_offset >= last_sample);
                last_sample = m.sample_offset;
                total_marks += 1;
            }
        }
    }
    try std.testing.expect(total_marks >= 8);

    // Cancel check
    var st2: ?*Stream = null;
    try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start_indexed(e, text.ptr, &p1, &st2));
    defer engine.orator_stream_close(st2);
    engine.orator_stream_cancel(st2);
    try std.testing.expectEqual(engine.ORATOR_ERR_CANCELLED, engine.orator_stream_next(st2, &buf, buf.len, &got));
    try std.testing.expectEqual(@as(usize, 0), got);

    // 5. Streamed fast WSOLA (2.0x & 3.0x) matches one-shot duration and has zero hard zero-drop clicks
    for ([_]f32{ 2.0, 3.0 }) |fast_rate| {
        const fp = Params{ .rate = fast_rate, .pitch = 1.0, .volume = 1.0 };
        const ref_pcm = try engine.synthesizeZig(e, text, fp);
        defer engine.freePcmZig(ref_pcm);

        var fst: ?*Stream = null;
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start_indexed(e, text.ptr, &fp, &fst));
        defer engine.orator_stream_close(fst);

        var streamed: std.ArrayList(i16) = .empty;
        defer streamed.deinit(std.testing.allocator);
        while (true) {
            const rc = engine.orator_stream_next(fst, &buf, buf.len, &got);
            if (rc == engine.ORATOR_EOF) break;
            try std.testing.expectEqual(engine.ORATOR_OK, rc);
            try streamed.appendSlice(std.testing.allocator, buf[0..got]);
        }

        // Streamed preserves trailing silence (unlike one-shot trim_r) while staying close in length
        try std.testing.expect(streamed.items.len >= ref_pcm.len * 9 / 10);
        try std.testing.expect(streamed.items.len <= ref_pcm.len + 12000);

        // No hard drop straight to exact zero from large amplitude (hop-boundary Hann-0 click)
        var hard_zero_drops: usize = 0;
        var max_jump: i32 = 0;
        for (1..streamed.items.len) |i| {
            const prev: i32 = streamed.items[i - 1];
            const cur: i32 = streamed.items[i];
            const diff = @as(i32, @intCast(@abs(cur - prev)));
            if (diff > max_jump) max_jump = diff;
            if (cur == 0 and @abs(prev) > 6000) hard_zero_drops += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), hard_zero_drops);
        try std.testing.expect(max_jump < 18000);
    }
}
