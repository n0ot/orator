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
    _ = @import("biblical_names.zig");
    _ = @import("homograph.zig");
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

        // Streamed trims trailing silence just like one-shot and stays tightly aligned in length
        try std.testing.expect(streamed.items.len >= ref_pcm.len * 85 / 100);
        try std.testing.expect(streamed.items.len <= ref_pcm.len + 3600);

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

    // 6. Frontend lexical & stress regressions ("I" unstressed, "Kokoro", "cutoff")
    var entries: [256]student_index.Entry = undefined;
    var spans: [64]student_index.Span = undefined;
    var sc: usize = 0;
    const sample = "The first thing I noticed about Kokoro cutoff.";
    const n_ent = student_index.index(e.front, sample.ptr, sample.len, &entries, entries.len, &spans, spans.len, &sc);
    try std.testing.expect(n_ent > 10 and sc >= 8);
    // "I" is span index 3 -> AY0 (phone 7, stress 0)
    try std.testing.expectEqual(@as(u8, 7), entries[spans[3].row].phone);
    try std.testing.expectEqual(@as(u8, 0), entries[spans[3].row].stress);
    // "Kokoro" is span index 6 -> K0 UH0 K0 AO1 R0 OW0 (phone 34 = UH, stress 0)
    try std.testing.expectEqual(@as(u8, 34), entries[spans[6].row + 1].phone);
    try std.testing.expectEqual(@as(u8, 0), entries[spans[6].row + 1].stress);
    // "cutoff" is span index 7 -> K0 AH1 T0 |0 AO1 F0 (word boundary phone 41 between T and AO)
    try std.testing.expectEqual(@as(u8, 41), entries[spans[7].row + 3].phone);

    // 7. Streamed 1.0x matches one-shot 1.0x across hop boundaries (zero mirrored-tail crackles)
    {
        const one = try engine.synthesizeZig(e, text, p1);
        defer engine.freePcmZig(one);
        var st3: ?*Stream = null;
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, text.ptr, &p1, &st3));
        defer engine.orator_stream_close(st3);
        var str_pcm: std.ArrayList(i16) = .empty;
        defer str_pcm.deinit(std.testing.allocator);
        while (true) {
            const rc = engine.orator_stream_next(st3, &buf, buf.len, &got);
            if (rc == engine.ORATOR_EOF) break;
            try std.testing.expectEqual(engine.ORATOR_OK, rc);
            try str_pcm.appendSlice(std.testing.allocator, buf[0..got]);
        }
        // Compare inside sentence body (away from trailing silence trim) — exact OLA + 5 ms cross-hop limiter!
        const check_len = @min(one.len -| 2400, str_pcm.items.len -| 2400);
        var max_diff: i32 = 0;
        for (0..check_len) |i| {
            const d = @as(i32, @intCast(@abs(@as(i32, one[i]) - @as(i32, str_pcm.items[i]))));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff < 50); // < 0.0015 amplitude (old mirrored-tail bug was ~12,900; off-by-120 OLA was ~720!)
    }
}

fn estimateTailF0(pcm: []const i16) f32 {
    const win: usize = 240;
    const nf = pcm.len / win;
    var best_tail: [8]f32 = undefined;
    var count: usize = 0;
    if (nf < 3) return 0.0;
    for (0 .. nf - 2) |f| {
        var mean: f64 = 0.0;
        var pwr: f64 = 0.0;
        for (0..480) |k| {
            const v = @as(f64, @floatFromInt(pcm[f * win + k])) / 32768.0;
            mean += v;
            pwr += v * v;
        }
        mean /= 480.0;
        if (@sqrt(pwr / 480.0) < 0.025) continue;
        var ac0: f64 = 0.0;
        for (0..480) |k| {
            const d = @as(f64, @floatFromInt(pcm[f * win + k])) / 32768.0 - mean;
            ac0 += d * d;
        }
        if (ac0 < 1e-6) continue;
        var best_lag: usize = 75;
        var best_val: f64 = -1e9;
        for (75..320) |lag| {
            var acc: f64 = 0.0;
            for (0 .. 480 - lag) |k| {
                const a = @as(f64, @floatFromInt(pcm[f * win + k])) / 32768.0 - mean;
                const b = @as(f64, @floatFromInt(pcm[f * win + k + lag])) / 32768.0 - mean;
                acc += a * b;
            }
            if (acc > best_val) {
                best_val = acc;
                best_lag = lag;
            }
        }
        if (best_val / ac0 > 0.55) {
            const hz: f32 = 24000.0 / @as(f32, @floatFromInt(best_lag));
            if (count < best_tail.len) {
                best_tail[count] = hz;
                count += 1;
            } else {
                for (0 .. best_tail.len - 1) |k| best_tail[k] = best_tail[k + 1];
                best_tail[best_tail.len - 1] = hz;
            }
        }
    }
    if (count == 0) return 0.0;
    var sum: f32 = 0.0;
    for (best_tail[0..count]) |v| sum += v;
    return sum / @as(f32, @floatFromInt(count));
}

test "streaming trims trailing silence, flows across single line wraps, and inflects questions upward" {
    const std = @import("std");
    const e = try engine.openZig();
    defer engine.closeZig(e);
    const p1 = engine.orator_default_params();

    // 1. Streaming single-clause utterance trims trailing dead air to match one-shot length
    {
        const text = "left brace";
        const one = try engine.synthesizeZig(e, text, p1);
        defer engine.freePcmZig(one);
        var st: ?*Stream = null;
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, text.ptr, &p1, &st));
        defer engine.orator_stream_close(st);
        var buf: [1024]i16 = undefined;
        var got: usize = 0;
        var total: usize = 0;
        while (true) {
            const rc = engine.orator_stream_next(st, &buf, buf.len, &got);
            if (rc == engine.ORATOR_EOF) break;
            try std.testing.expectEqual(engine.ORATOR_OK, rc);
            total += got;
        }
        try std.testing.expect(total <= one.len + 2400);
        try std.testing.expect(total + 2400 >= one.len);
    }

    // 2. Single line wraps flow continuously without sentence-pause bloat; blank lines still separate
    {
        const inline_text = "foo left brace bar right brace baz";
        const wrapped_text = "foo\nleft brace\nbar\nright brace\nbaz";
        const single_nl_pair = "foo\nbar";
        const para_text = "foo\n\nbar";
        var st_in: ?*Stream = null;
        var st_wr: ?*Stream = null;
        var st_sn: ?*Stream = null;
        var st_pa: ?*Stream = null;
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, inline_text.ptr, &p1, &st_in));
        defer engine.orator_stream_close(st_in);
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, wrapped_text.ptr, &p1, &st_wr));
        defer engine.orator_stream_close(st_wr);
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, single_nl_pair.ptr, &p1, &st_sn));
        defer engine.orator_stream_close(st_sn);
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, para_text.ptr, &p1, &st_pa));
        defer engine.orator_stream_close(st_pa);
        var buf: [1024]i16 = undefined;
        var got: usize = 0;
        var len_in: usize = 0;
        while (engine.orator_stream_next(st_in, &buf, buf.len, &got) == engine.ORATOR_OK) len_in += got;
        var len_wr: usize = 0;
        while (engine.orator_stream_next(st_wr, &buf, buf.len, &got) == engine.ORATOR_OK) len_wr += got;
        var len_sn: usize = 0;
        while (engine.orator_stream_next(st_sn, &buf, buf.len, &got) == engine.ORATOR_OK) len_sn += got;
        var len_pa: usize = 0;
        while (engine.orator_stream_next(st_pa, &buf, buf.len, &got) == engine.ORATOR_OK) len_pa += got;
        // Single-newline wrapped text should match inline text within 100 ms (2400 samples)
        const diff = if (len_wr > len_in) len_wr - len_in else len_in - len_wr;
        try std.testing.expect(diff < 2400);
        // Blank-line paragraph break inserts a real pause compared to single newline
        try std.testing.expect(len_pa > len_sn + 1800);
    }

    // 3. Questions inflect upward compared to matching statements (both one-shot and streaming)
    const pairs = [_][2][:0]const u8{
        .{ "Are you sure.", "Are you sure?" },
        .{ "What is that.", "What is that?" },
        .{ "Are you sure dot. ", "Are you sure question? " },
    };
    for (pairs) |pair| {
        const stmt = try engine.synthesizeZig(e, pair[0], p1);
        defer engine.freePcmZig(stmt);
        const ques = try engine.synthesizeZig(e, pair[1], p1);
        defer engine.freePcmZig(ques);
        try std.testing.expect(estimateTailF0(ques) > estimateTailF0(stmt) + 20.0);

        var st_q: ?*Stream = null;
        try std.testing.expectEqual(engine.ORATOR_OK, engine.orator_stream_start(e, pair[1].ptr, &p1, &st_q));
        defer engine.orator_stream_close(st_q);
        var buf: [1024]i16 = undefined;
        var got: usize = 0;
        var streamed_q: std.ArrayList(i16) = .empty;
        defer streamed_q.deinit(std.testing.allocator);
        while (engine.orator_stream_next(st_q, &buf, buf.len, &got) == engine.ORATOR_OK) {
            try streamed_q.appendSlice(std.testing.allocator, buf[0..got]);
        }
        try std.testing.expect(estimateTailF0(streamed_q.items) > estimateTailF0(stmt) + 20.0);
    }
}
