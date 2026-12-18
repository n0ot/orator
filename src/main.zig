//! Orator CLI: self-contained 24 kHz text-to-WAV synthesizer.

const std = @import("std");
const orator = @import("orator");

fn usage() void {
    std.debug.print(
        \\Usage: orator [options] <text>
        \\
        \\Options:
        \\  -o, --output <path>   Output WAV file (default: orator.wav)
        \\  --rate <0.5..6.0>     Speaking rate multiplier (default: 1.0)
        \\  --pitch <0.5..2.0>    Pitch multiplier (default: 1.0)
        \\  --volume <0.0..2.0>   Output gain multiplier (default: 1.0)
        \\  --voice <id>          Voice ID (default: cedar)
        \\  --list-voices         List built-in voices and exit
        \\  -h, --help            Show this help message
        \\
    , .{});
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var out_path: []const u8 = "orator.wav";
    var rate: f32 = 1.0;
    var pitch: f32 = 1.0;
    var volume: f32 = 1.0;
    var voice_id: [:0]const u8 = "cedar";
    var list_voices = false;
    var text_parts: std.ArrayList([]const u8) = .empty;
    defer text_parts.deinit(alloc);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            usage();
            return;
        } else if (std.mem.eql(u8, arg, "--list-voices")) {
            list_voices = true;
        } else if ((std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
        } else if (std.mem.eql(u8, arg, "--rate") and i + 1 < args.len) {
            i += 1;
            rate = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--pitch") and i + 1 < args.len) {
            i += 1;
            pitch = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--volume") and i + 1 < args.len) {
            i += 1;
            volume = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, arg, "--voice") and i + 1 < args.len) {
            i += 1;
            voice_id = args[i];
        } else {
            try text_parts.append(alloc, arg);
        }
    }

    const e = try orator.engine.openZig();
    defer orator.engine.closeZig(e);

    if (list_voices) {
        const n = orator.engine.orator_voice_count(e);
        for (0..n) |vi| {
            var info: orator.VoiceInfo = undefined;
            if (orator.engine.orator_voice_info(e, vi, &info) == orator.engine.ORATOR_OK) {
                std.debug.print("{s}\t{s}\t{s}\t{s}\t{d}Hz\n", .{
                    std.mem.span(info.id),
                    std.mem.span(info.name),
                    std.mem.span(info.language),
                    std.mem.span(info.gender),
                    info.sample_rate,
                });
            }
        }
        return;
    }

    if (orator.engine.orator_set_voice(e, voice_id.ptr) != orator.engine.ORATOR_OK) {
        std.debug.print("Error: unknown voice '{s}'\n", .{voice_id});
        std.process.exit(1);
    }

    if (text_parts.items.len == 0) {
        usage();
        return;
    }

    const joined = try std.mem.joinZ(alloc, " ", text_parts.items);
    defer alloc.free(joined);

    const pcm = try orator.engine.synthesizeZig(e, joined, .{
        .rate = rate,
        .pitch = pitch,
        .volume = volume,
    });
    defer orator.engine.freePcmZig(pcm);

    const wav = try orator.encodeWav(alloc, pcm, orator.engine.orator_sample_rate(e));
    defer alloc.free(wav);

    const file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, wav);
    std.debug.print("Wrote {s} ({d} samples, {d:.2}s @ 24 kHz)\n", .{
        out_path,
        pcm.len,
        @as(f64, @floatFromInt(pcm.len)) / 24000.0,
    });
}
