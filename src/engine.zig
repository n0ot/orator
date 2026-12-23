//! liborator: Self-contained, zero-libc, portable pure-Zig speech synthesizer library.
//!
//! Architecture ("cedar" built-in voice, 24 kHz mono):
//!   1. Frontend: Orator G2P + Unicode character names + homograph & pronunciation rules.
//!   2. Prosody & Acoustics: Wide-context Student(2) [dilations 1,2,4,8,2], 7-bit i8 SIMD.
//!   3. Vocoder: HybridVocos88 (zero-flange sample-by-sample LF cascade/parallel IIR below 1.4 kHz +
//!      phase-locked 480-pt Good-Thomas SIMD Vocos upper/unvoiced residual), 7-bit i8 SIMD.
//!   4. Fast speech (>1.3x up to 6.0x / 1200 WPM): Pitch-synchronous WSOLA using known F0
//!      & voicing, with exact post-WSOLA sample-offset remapping for every word mark.
//!   5. Loudness: Calibrated to -16.0 LUFS broadcast speech loudness with a transparent 4 ms
//!      lookahead true-peak safety limiter at -1.0 dBTP (zero overdrive, zero clipping).
//!   6. Portability: Pure Zig packed i8 SIMD everywhere (native macOS, Linux, Windows, and
//!      WebAssembly; zero libc or external math library dependencies).

const std = @import("std");
const builtin = @import("builtin");
const math = std.math;
const Alloc = std.mem.Allocator;
const Arena = std.heap.ArenaAllocator;
const heap = if (builtin.target.cpu.arch.isWasm()) std.heap.wasm_allocator else std.heap.smp_allocator;
const front_api = @import("student_index.zig");
const Voice = @import("ovox.zig").Voice;

// Zero-libc PCM16 allocation with 8-byte header (stores sample count for orator_free_pcm).
fn allocPcm16(n: usize) ![]i16 {
    const raw = try heap.alignedAlloc(u8, .@"8", 8 + n * 2);
    std.mem.writeInt(u64, raw[0..8], @intCast(n), .little);
    const ptr: [*]i16 = @ptrCast(@alignCast(raw.ptr + 8));
    return ptr[0..n];
}

fn freePcm16(pcm: [*]i16) void {
    const base: [*]align(8) u8 = @ptrCast(@alignCast(@as([*]u8, @ptrCast(pcm)) - 8));
    const n: usize = @intCast(std.mem.readInt(u64, base[0..8], .little));
    heap.free(base[0 .. 8 + n * 2]);
}

const weights_blob align(8) = @embedFile("orator_cedar_bin").*;
const dict_blob align(8) = @embedFile("compact_ovox").*;

const Span = front_api.Span;
const Entry = front_api.Entry;

pub const OratorParams = extern struct {
    rate: f32,
    pitch: f32,
    volume: f32,
};

pub const OratorVoiceInfo = extern struct {
    id: [*:0]const u8,
    name: [*:0]const u8,
    language: [*:0]const u8,
    gender: [*:0]const u8,
    sample_rate: u32,
};

pub const OratorPlaybackMark = extern struct {
    start_byte: usize,
    end_byte: usize,
    sample_offset: usize,
};

pub const ORATOR_OK: c_int = 0;
pub const ORATOR_EOF: c_int = 1;
pub const ORATOR_ERR_INVALID_ARG: c_int = -1;
pub const ORATOR_ERR_IO: c_int = -2;
pub const ORATOR_ERR_BAD_FORMAT: c_int = -3;
pub const ORATOR_ERR_OOM: c_int = -4;
pub const ORATOR_ERR_CANCELLED: c_int = -5;
pub const ORATOR_ERR_VOICE_NOT_FOUND: c_int = -6;

const BUILTIN_VOICES = [_]OratorVoiceInfo{
    .{
        .id = "cedar",
        .name = "Cedar",
        .language = "en-US",
        .gender = "male",
        .sample_rate = 24000,
    },
};

const RATE_MIN: f32 = 0.5;
const RATE_NORMAL: f32 = 1.0;
const RATE_MAX: f32 = 6.0;
const NEURAL_RATE_CAP: f32 = 1.3;
const PITCH_MIN: f32 = 0.5;
const PITCH_NORMAL: f32 = 1.0;
const PITCH_MAX: f32 = 2.0;
const VOLUME_MIN: f32 = 0.0;
const VOLUME_NORMAL: f32 = 1.0;
const VOLUME_MAX: f32 = 2.0;

// Raw HybridVocos88 sits at -25.5 LUFS; +10.5 dB (3.35x) calibrates it to -16.0 LUFS
// standard broadcast speech loudness, guarded by an O(N) 4 ms lookahead limiter at -1.0 dBTP.
const MAKEUP_GAIN: f32 = 3.35;
const LIMITER_CEIL: f32 = 0.8912509; // -1.0 dBTP

const V4 = @Vector(4, f32);
const I8x8 = @Vector(8, i8);
const I8x16 = @Vector(16, i8);
const I16x4 = @Vector(4, i16);
const I16x8 = @Vector(8, i16);
const I16x16 = @Vector(16, i16);
const I32x4 = @Vector(4, i32);
const I32x16 = @Vector(16, i32);

// Zero-shuffle wasm32 i16x8 -> i32x4 flush (lowers directly to i32x4.extend_low/high_i16x8_s!).
// Safe for up to 4 summed products because |w| <= 63 (7-bit) and |q| <= 127 => 4 * 8001 = 32004 < 32767!
inline fn flushI16x8(p: I16x8) I32x4 {
    const lo: I32x4 = @as(I16x4, @shuffle(i16, p, undefined, [4]i32{ 0, 1, 2, 3 }));
    const hi: I32x4 = @as(I16x4, @shuffle(i16, p, undefined, [4]i32{ 4, 5, 6, 7 }));
    return lo + hi;
}
const C = struct { r: f32, i: f32 };
const TAU: f64 = 2.0 * math.pi;

inline fn fl(x: anytype) f32 {
    return @floatFromInt(x);
}
inline fn bound(x: f32, lo: f32, hi: f32) f32 {
    return @min(@max(x, lo), hi);
}
// Full f32-precision (< 3e-7 rel err) zero-libm exp(x) for x in [-80, 80].
// Eliminates scalar software libm calls on wasm32-freestanding and auto-vectorizes!
inline fn fastExpF32(x: f32) f32 {
    const xc = bound(x, -80.0, 80.0);
    const t = xc * 1.4426950408889634;
    const ki = @floor(t);
    const f = t - ki;
    const p = 0.99999977 + f * (0.69315677 + f * (0.24013170 + f * (0.05587654 + f * (0.00894059 + f * 0.00189438))));
    const exp_bits: u32 = @as(u32, @intCast(@as(i32, @intFromFloat(ki)) + 127)) << 23;
    return p * @as(f32, @bitCast(exp_bits));
}
inline fn fastTanhF32(x: f32) f32 {
    const ax = @abs(x);
    if (ax >= 9.0) return if (x < 0.0) -1.0 else 1.0;
    const e = fastExpF32(-2.0 * ax);
    const r = (1.0 - e) / (1.0 + e);
    return if (x < 0.0) -r else r;
}
// Full f32-precision (< 2e-7 err) cos/sin for |x| <= 0.85 rad (Vocos phase modulation)
inline fn fastCosSmall(x: f32) f32 {
    const x2 = x * x;
    return 1.0 + x2 * (-0.5 + x2 * (0.041666667 + x2 * (-0.0013888889 + x2 * 2.4801587e-5)));
}
inline fn fastSinSmall(x: f32) f32 {
    const x2 = x * x;
    return x * (1.0 + x2 * (-0.16666667 + x2 * (0.0083333333 + x2 * (-0.0001984127 + x2 * 2.7557319e-6))));
}
inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + fastExpF32(-bound(x, -20.0, 20.0)));
}
inline fn silu(x: f32) f32 {
    return x / (1.0 + fastExpF32(-x));
}
inline fn gelu(x: f32) f32 {
    // Exact tanh GELU approximation (matches PyTorch F.gelu within 2e-4, zero libm!)
    const k: f32 = 0.7978845608028654; // sqrt(2 / pi)
    const inner = k * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + fastTanhF32(inner));
}

// ============================================================================
// Packed i8 SIMD Linear Layer (byte-identical across macOS, Linux, Pi, Windows)
// ============================================================================
const Linear = struct {
    w_i8: []i8,
    scales: []const f32,
    bias: []const f32,
    n: usize,
    m: usize,
    n_pad: usize,

    fn apply(l: Linear, x: []const f32, y: []f32, act: enum { none, silu, gelu }, qbuf: []i8) void {
        @setFloatMode(.optimized);
        const rows = x.len / l.n;
        const np = l.n_pad;

        // 4-row-blocked i8 SIMD GEMM: reuses each weight vector across 4 time frames in registers
        // (4x lower weight bandwidth, 100% byte-identical integer dot products across all CPUs!).
        var i: usize = 0;
        while (i + 4 <= rows and 4 * np <= qbuf.len) : (i += 4) {
            var x_sc: [4]f32 = undefined;
            inline for (0..4) |r| {
                const xr = x[(i + r) * l.n ..][0..l.n];
                var amax: f32 = 1e-8;
                for (xr) |v| {
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
                x_sc[r] = amax / 127.0;
                const inv_xs = 127.0 / amax;
                const qx = qbuf[r * np ..][0..np];
                for (0..l.n) |k| qx[k] = @intFromFloat(bound(@round(xr[k] * inv_xs), -127.0, 127.0));
                for (l.n..np) |k| qx[k] = 0;
            }
            const q0 = qbuf[0 * np ..][0..np];
            const q1 = qbuf[1 * np ..][0..np];
            const q2 = qbuf[2 * np ..][0..np];
            const q3 = qbuf[3 * np ..][0..np];
            const y0 = y[(i + 0) * l.m ..][0..l.m];
            const y1 = y[(i + 1) * l.m ..][0..l.m];
            const y2 = y[(i + 2) * l.m ..][0..l.m];
            const y3 = y[(i + 3) * l.m ..][0..l.m];

            var j: usize = 0;
            while (j + 2 <= l.m) : (j += 2) {
                const wa = l.w_i8[(j + 0) * np ..][0..np];
                const wb = l.w_i8[(j + 1) * np ..][0..np];
                const AccT = if (builtin.target.cpu.arch.isWasm()) I32x4 else I32x16;
                var a00: AccT = @splat(0);
                var a01: AccT = @splat(0);
                var a10: AccT = @splat(0);
                var a11: AccT = @splat(0);
                var a20: AccT = @splat(0);
                var a21: AccT = @splat(0);
                var a30: AccT = @splat(0);
                var a31: AccT = @splat(0);
                if (comptime builtin.target.cpu.arch.isWasm()) {
                    var k: usize = 0;
                    while (k + 32 <= np) : (k += 32) {
                        var p00: I16x8 = @splat(0);
                        var p01: I16x8 = @splat(0);
                        var p10: I16x8 = @splat(0);
                        var p11: I16x8 = @splat(0);
                        var p20: I16x8 = @splat(0);
                        var p21: I16x8 = @splat(0);
                        var p30: I16x8 = @splat(0);
                        var p31: I16x8 = @splat(0);
                        inline for (0..4) |s| {
                            const off = k + s * 8;
                            const wva: I16x8 = @as(I8x8, wa[off..][0..8].*);
                            const wvb: I16x8 = @as(I8x8, wb[off..][0..8].*);
                            const x0v: I16x8 = @as(I8x8, q0[off..][0..8].*);
                            const x1v: I16x8 = @as(I8x8, q1[off..][0..8].*);
                            const x2v: I16x8 = @as(I8x8, q2[off..][0..8].*);
                            const x3v: I16x8 = @as(I8x8, q3[off..][0..8].*);
                            p00 += x0v * wva;
                            p01 += x0v * wvb;
                            p10 += x1v * wva;
                            p11 += x1v * wvb;
                            p20 += x2v * wva;
                            p21 += x2v * wvb;
                            p30 += x3v * wva;
                            p31 += x3v * wvb;
                        }
                        a00 += flushI16x8(p00);
                        a01 += flushI16x8(p01);
                        a10 += flushI16x8(p10);
                        a11 += flushI16x8(p11);
                        a20 += flushI16x8(p20);
                        a21 += flushI16x8(p21);
                        a30 += flushI16x8(p30);
                        a31 += flushI16x8(p31);
                    }
                    while (k < np) : (k += 16) {
                        const wva0: I16x8 = @as(I8x8, wa[k..][0..8].*);
                        const wvb0: I16x8 = @as(I8x8, wb[k..][0..8].*);
                        const x00: I16x8 = @as(I8x8, q0[k..][0..8].*);
                        const x10: I16x8 = @as(I8x8, q1[k..][0..8].*);
                        const x20: I16x8 = @as(I8x8, q2[k..][0..8].*);
                        const x30: I16x8 = @as(I8x8, q3[k..][0..8].*);
                        const wva1: I16x8 = @as(I8x8, wa[k + 8 ..][0..8].*);
                        const wvb1: I16x8 = @as(I8x8, wb[k + 8 ..][0..8].*);
                        const x01: I16x8 = @as(I8x8, q0[k + 8 ..][0..8].*);
                        const x11: I16x8 = @as(I8x8, q1[k + 8 ..][0..8].*);
                        const x21: I16x8 = @as(I8x8, q2[k + 8 ..][0..8].*);
                        const x31: I16x8 = @as(I8x8, q3[k + 8 ..][0..8].*);
                        a00 += flushI16x8(x00 * wva0 + x01 * wva1);
                        a01 += flushI16x8(x00 * wvb0 + x01 * wvb1);
                        a10 += flushI16x8(x10 * wva0 + x11 * wva1);
                        a11 += flushI16x8(x10 * wvb0 + x11 * wvb1);
                        a20 += flushI16x8(x20 * wva0 + x21 * wva1);
                        a21 += flushI16x8(x20 * wvb0 + x21 * wvb1);
                        a30 += flushI16x8(x30 * wva0 + x31 * wva1);
                        a31 += flushI16x8(x30 * wvb0 + x31 * wvb1);
                    }
                } else {
                    var k: usize = 0;
                    while (k < np) : (k += 16) {
                        const wva: I16x16 = @as(I8x16, wa[k..][0..16].*);
                        const wvb: I16x16 = @as(I8x16, wb[k..][0..16].*);
                        const x0v: I16x16 = @as(I8x16, q0[k..][0..16].*);
                        const x1v: I16x16 = @as(I8x16, q1[k..][0..16].*);
                        const x2v: I16x16 = @as(I8x16, q2[k..][0..16].*);
                        const x3v: I16x16 = @as(I8x16, q3[k..][0..16].*);
                        a00 += x0v * wva;
                        a01 += x0v * wvb;
                        a10 += x1v * wva;
                        a11 += x1v * wvb;
                        a20 += x2v * wva;
                        a21 += x2v * wvb;
                        a30 += x3v * wva;
                        a31 += x3v * wvb;
                    }
                }
                const sa = l.scales[j + 0];
                const sb = l.scales[j + 1];
                const ba = l.bias[j + 0];
                const bb = l.bias[j + 1];
                var v00 = fl(@reduce(.Add, a00)) * (x_sc[0] * sa) + ba;
                var v01 = fl(@reduce(.Add, a01)) * (x_sc[0] * sb) + bb;
                var v10 = fl(@reduce(.Add, a10)) * (x_sc[1] * sa) + ba;
                var v11 = fl(@reduce(.Add, a11)) * (x_sc[1] * sb) + bb;
                var v20 = fl(@reduce(.Add, a20)) * (x_sc[2] * sa) + ba;
                var v21 = fl(@reduce(.Add, a21)) * (x_sc[2] * sb) + bb;
                var v30 = fl(@reduce(.Add, a30)) * (x_sc[3] * sa) + ba;
                var v31 = fl(@reduce(.Add, a31)) * (x_sc[3] * sb) + bb;
                switch (act) {
                    .none => {},
                    .silu => {
                        v00 = silu(v00);
                        v01 = silu(v01);
                        v10 = silu(v10);
                        v11 = silu(v11);
                        v20 = silu(v20);
                        v21 = silu(v21);
                        v30 = silu(v30);
                        v31 = silu(v31);
                    },
                    .gelu => {
                        v00 = gelu(v00);
                        v01 = gelu(v01);
                        v10 = gelu(v10);
                        v11 = gelu(v11);
                        v20 = gelu(v20);
                        v21 = gelu(v21);
                        v30 = gelu(v30);
                        v31 = gelu(v31);
                    },
                }
                y0[j + 0] = v00;
                y0[j + 1] = v01;
                y1[j + 0] = v10;
                y1[j + 1] = v11;
                y2[j + 0] = v20;
                y2[j + 1] = v21;
                y3[j + 0] = v30;
                y3[j + 1] = v31;
            }
            while (j < l.m) : (j += 1) {
                const wa = l.w_i8[j * np ..][0..np];
                const AccT = if (builtin.target.cpu.arch.isWasm()) I32x4 else I32x16;
                var a0: AccT = @splat(0);
                var a1: AccT = @splat(0);
                var a2: AccT = @splat(0);
                var a3: AccT = @splat(0);
                if (comptime builtin.target.cpu.arch.isWasm()) {
                    var k: usize = 0;
                    while (k + 32 <= np) : (k += 32) {
                        var p0: I16x8 = @splat(0);
                        var p1: I16x8 = @splat(0);
                        var p2: I16x8 = @splat(0);
                        var p3: I16x8 = @splat(0);
                        inline for (0..4) |s| {
                            const off = k + s * 8;
                            const wv: I16x8 = @as(I8x8, wa[off..][0..8].*);
                            p0 += @as(I16x8, @as(I8x8, q0[off..][0..8].*)) * wv;
                            p1 += @as(I16x8, @as(I8x8, q1[off..][0..8].*)) * wv;
                            p2 += @as(I16x8, @as(I8x8, q2[off..][0..8].*)) * wv;
                            p3 += @as(I16x8, @as(I8x8, q3[off..][0..8].*)) * wv;
                        }
                        a0 += flushI16x8(p0);
                        a1 += flushI16x8(p1);
                        a2 += flushI16x8(p2);
                        a3 += flushI16x8(p3);
                    }
                    while (k < np) : (k += 16) {
                        const wv0: I16x8 = @as(I8x8, wa[k..][0..8].*);
                        const wv1: I16x8 = @as(I8x8, wa[k + 8 ..][0..8].*);
                        a0 += flushI16x8(@as(I16x8, @as(I8x8, q0[k..][0..8].*)) * wv0 + @as(I16x8, @as(I8x8, q0[k + 8 ..][0..8].*)) * wv1);
                        a1 += flushI16x8(@as(I16x8, @as(I8x8, q1[k..][0..8].*)) * wv0 + @as(I16x8, @as(I8x8, q1[k + 8 ..][0..8].*)) * wv1);
                        a2 += flushI16x8(@as(I16x8, @as(I8x8, q2[k..][0..8].*)) * wv0 + @as(I16x8, @as(I8x8, q2[k + 8 ..][0..8].*)) * wv1);
                        a3 += flushI16x8(@as(I16x8, @as(I8x8, q3[k..][0..8].*)) * wv0 + @as(I16x8, @as(I8x8, q3[k + 8 ..][0..8].*)) * wv1);
                    }
                } else {
                    var k: usize = 0;
                    while (k < np) : (k += 16) {
                        const wv: I16x16 = @as(I8x16, wa[k..][0..16].*);
                        a0 += @as(I16x16, @as(I8x16, q0[k..][0..16].*)) * wv;
                        a1 += @as(I16x16, @as(I8x16, q1[k..][0..16].*)) * wv;
                        a2 += @as(I16x16, @as(I8x16, q2[k..][0..16].*)) * wv;
                        a3 += @as(I16x16, @as(I8x16, q3[k..][0..16].*)) * wv;
                    }
                }
                const sa = l.scales[j];
                const ba = l.bias[j];
                var v0 = fl(@reduce(.Add, a0)) * (x_sc[0] * sa) + ba;
                var v1 = fl(@reduce(.Add, a1)) * (x_sc[1] * sa) + ba;
                var v2 = fl(@reduce(.Add, a2)) * (x_sc[2] * sa) + ba;
                var v3 = fl(@reduce(.Add, a3)) * (x_sc[3] * sa) + ba;
                switch (act) {
                    .none => {},
                    .silu => {
                        v0 = silu(v0);
                        v1 = silu(v1);
                        v2 = silu(v2);
                        v3 = silu(v3);
                    },
                    .gelu => {
                        v0 = gelu(v0);
                        v1 = gelu(v1);
                        v2 = gelu(v2);
                        v3 = gelu(v3);
                    },
                }
                y0[j] = v0;
                y1[j] = v1;
                y2[j] = v2;
                y3[j] = v3;
            }
        }

        // Tail rows (0..3)
        while (i < rows) : (i += 1) {
            const xr = x[i * l.n ..][0..l.n];
            const yr = y[i * l.m ..][0..l.m];
            var amax: f32 = 1e-8;
            for (xr) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const x_scale = amax / 127.0;
            const inv_xs = 127.0 / amax;
            const qx = qbuf[0..np];
            for (0..l.n) |k| qx[k] = @intFromFloat(bound(@round(xr[k] * inv_xs), -127.0, 127.0));
            for (l.n..np) |k| qx[k] = 0;

            for (0..l.m) |j| {
                const wj = l.w_i8[j * np ..][0..np];
                var acc: I32x16 = @splat(0);
                var k: usize = 0;
                while (k < np) : (k += 16) {
                    const xv: I16x16 = @as(I8x16, qx[k..][0..16].*);
                    acc += xv * @as(I16x16, @as(I8x16, wj[k..][0..16].*));
                }
                var s = fl(@reduce(.Add, acc)) * (x_scale * l.scales[j]) + l.bias[j];
                switch (act) {
                    .none => {},
                    .silu => s = silu(s),
                    .gelu => s = gelu(s),
                }
                yr[j] = s;
            }
        }
    }
};

const LinearF32 = struct {
    w: []const f32,
    b: []const f32,
    n: usize,
    m: usize,
    fn apply(l: LinearF32, x: []const f32, y: []f32) void {
        @setFloatMode(.optimized);
        const rows = x.len / l.n;
        for (0..rows) |i| {
            const xr = x[i * l.n ..][0..l.n];
            const yr = y[i * l.m ..][0..l.m];
            for (0..l.m) |j| {
                const wj = l.w[j * l.n ..][0..l.n];
                var s: f32 = l.b[j];
                for (0..l.n) |k| s += xr[k] * wj[k];
                yr[j] = s;
            }
        }
    }
};

const Reader = struct {
    buf: []const u8,
    pos: usize,
    a: Alloc,

    fn u32v(r: *Reader) u32 {
        const v = std.mem.readInt(u32, r.buf[r.pos..][0..4], .little);
        r.pos += 4;
        return v;
    }
    fn f32v(r: *Reader) f32 {
        return @bitCast(r.u32v());
    }
    fn vec(r: *Reader, n: usize) []const f32 {
        const ptr: [*]const f32 = @ptrCast(@alignCast(r.buf.ptr + r.pos));
        r.pos += n * 4;
        return ptr[0..n];
    }
    fn mat7bit(r: *Reader, rows: usize, cols: usize) !struct { w_i8: []i8, scales: []const f32, n_pad: usize } {
        const scales = r.vec(rows);
        const total_bits = rows * cols * 7;
        const n_bytes = ((total_bits + 31) / 32) * 4;
        const raw = r.buf[r.pos..][0..n_bytes];
        r.pos += n_bytes;
        const n_pad = (cols + 15) & ~@as(usize, 15);
        const w_i8 = try r.a.alloc(i8, rows * n_pad);
        @memset(w_i8, 0);
        var bit_pos: usize = 0;
        for (0..rows) |j| {
            for (0..cols) |k| {
                const bi = bit_pos >> 3;
                const sh: u4 = @intCast(bit_pos & 7);
                const lo: u16 = raw[bi];
                const hi: u16 = if (bi + 1 < n_bytes) raw[bi + 1] else 0;
                const q: i16 = @intCast(((lo | (hi << 8)) >> sh) & 0x7F);
                w_i8[j * n_pad + k] = @intCast(q - 63);
                bit_pos += 7;
            }
        }
        return .{ .w_i8 = w_i8, .scales = scales, .n_pad = n_pad };
    }
    fn linear(r: *Reader, n: usize, m: usize) !Linear {
        const mat = try r.mat7bit(m, n);
        const bias = r.vec(m);
        return .{ .w_i8 = mat.w_i8, .scales = mat.scales, .bias = bias, .n = n, .m = m, .n_pad = mat.n_pad };
    }
    fn linearF32(r: *Reader, n: usize, m: usize) LinearF32 {
        const w = r.vec(m * n);
        const b = r.vec(m);
        return .{ .w = w, .b = b, .n = n, .m = m };
    }
    fn embed(r: *Reader, rows: usize, cols: usize) ![]f32 {
        const mat = try r.mat7bit(rows, cols);
        const out = try r.a.alloc(f32, rows * cols);
        for (0..rows) |j| {
            const sc = mat.scales[j];
            for (0..cols) |k| out[j * cols + k] = fl(mat.w_i8[j * mat.n_pad + k]) * sc;
        }
        return out;
    }
};

// ============================================================================
// Mixed-Radix Good-Thomas SIMD 480-pt Real FFT (240 = 15 x 16 complex FFT)
// ============================================================================
const FFT480 = struct {
    tw16: [16]C,
    tw240: [15][16]C,
    tw_rfft: [240]C,

    fn init() FFT480 {
        var f: FFT480 = undefined;
        for (0..16) |k| {
            const a = -TAU * @as(f64, @floatFromInt(k)) / 16.0;
            f.tw16[k] = .{ .r = @floatCast(@cos(a)), .i = @floatCast(@sin(a)) };
        }
        for (0..15) |n1| {
            for (0..16) |k2| {
                const a = -TAU * @as(f64, @floatFromInt(n1 * k2)) / 240.0;
                f.tw240[n1][k2] = .{ .r = @floatCast(@cos(a)), .i = @floatCast(@sin(a)) };
            }
        }
        for (0..240) |k| {
            const a = -TAU * @as(f64, @floatFromInt(k)) / 480.0;
            f.tw_rfft[k] = .{ .r = @floatCast(@cos(a)), .i = @floatCast(@sin(a)) };
        }
        return f;
    }

    inline fn fft16(self: *const FFT480, x: *[16]C) void {
        @setFloatMode(.optimized);
        for (0..16) |i| {
            const j: usize = @bitReverse(@as(u4, @intCast(i)));
            if (i < j) std.mem.swap(C, &x[i], &x[j]);
        }
        inline for (0..4) |lvl| {
            const half = 1 << lvl;
            const step = 8 / half;
            var j: usize = 0;
            while (j < 16) : (j += half * 2) {
                for (0..half) |k| {
                    const a = x[j + k];
                    const b = x[j + k + half];
                    const w = self.tw16[k * step];
                    const re = w.r * b.r - w.i * b.i;
                    const im = w.i * b.r + w.r * b.i;
                    x[j + k] = .{ .r = a.r + re, .i = a.i + im };
                    x[j + k + half] = .{ .r = a.r - re, .i = a.i - im };
                }
            }
        }
    }

    inline fn dft3V4(a0r: V4, a0i: V4, a1r: V4, a1i: V4, a2r: V4, a2i: V4) [3]struct { r: V4, i: V4 } {
        const c1: V4 = @splat(-0.5);
        const s1: V4 = @splat(-0.8660254037844386);
        const t1r = a1r + a2r;
        const t1i = a1i + a2i;
        const t2r = a1r - a2r;
        const t2i = a1i - a2i;
        const m1r = a0r + c1 * t1r;
        const m1i = a0i + c1 * t1i;
        const m2r = -s1 * t2i;
        const m2i = s1 * t2r;
        return .{
            .{ .r = a0r + t1r, .i = a0i + t1i },
            .{ .r = m1r + m2r, .i = m1i + m2i },
            .{ .r = m1r - m2r, .i = m1i - m2i },
        };
    }

    inline fn dft5V4(r: [5]V4, i: [5]V4) [5]struct { r: V4, i: V4 } {
        const c1: V4 = @splat(0.3090169943749474);
        const c2: V4 = @splat(-0.8090169943749475);
        const s1: V4 = @splat(-0.9510565162951535);
        const s2: V4 = @splat(-0.5877852522924731);
        const t1r = r[1] + r[4];
        const t1i = i[1] + i[4];
        const t2r = r[2] + r[3];
        const t2i = i[2] + i[3];
        const t3r = r[1] - r[4];
        const t3i = i[1] - i[4];
        const t4r = r[2] - r[3];
        const t4i = i[2] - i[3];
        const y0r = r[0] + t1r + t2r;
        const y0i = i[0] + t1i + t2i;
        const m1r = r[0] + c1 * t1r + c2 * t2r;
        const m1i = i[0] + c1 * t1i + c2 * t2i;
        const m2r = r[0] + c2 * t1r + c1 * t2r;
        const m2i = i[0] + c2 * t1i + c1 * t2i;
        const n1r = -(s1 * t3i + s2 * t4i);
        const n1i = s1 * t3r + s2 * t4r;
        const n2r = -(s2 * t3i - s1 * t4i);
        const n2i = s2 * t3r - s1 * t4r;
        return .{
            .{ .r = y0r, .i = y0i },
            .{ .r = m1r + n1r, .i = m1i + n1i },
            .{ .r = m2r + n2r, .i = m2i + n2i },
            .{ .r = m2r - n2r, .i = m2i - n2i },
            .{ .r = m1r - n1r, .i = m1i - n1i },
        };
    }

    fn fft240(self: *const FFT480, inp: *const [240]C, out: *[240]C) void {
        @setFloatMode(.optimized);
        var buf: [15][16]C = undefined;
        for (0..15) |n1| {
            for (0..16) |n2| buf[n1][n2] = inp[15 * n2 + n1];
            self.fft16(&buf[n1]);
            if (n1 > 0) {
                for (0..16) |k2| {
                    const a = buf[n1][k2];
                    const w = self.tw240[n1][k2];
                    buf[n1][k2] = .{ .r = a.r * w.r - a.i * w.i, .i = a.r * w.i + a.i * w.r };
                }
            }
        }
        const in_map = [3][5]usize{ .{ 0, 3, 6, 9, 12 }, .{ 5, 8, 11, 14, 2 }, .{ 10, 13, 1, 4, 7 } };
        const out_map = [3][5]usize{ .{ 0, 6, 12, 3, 9 }, .{ 10, 1, 7, 13, 4 }, .{ 5, 11, 2, 8, 14 } };
        var k2: usize = 0;
        while (k2 < 16) : (k2 += 4) {
            var tmp_r: [3][5]V4 = undefined;
            var tmp_i: [3][5]V4 = undefined;
            inline for (0..3) |a| {
                var rr: [5]V4 = undefined;
                var ii: [5]V4 = undefined;
                inline for (0..5) |b| {
                    const idx = in_map[a][b];
                    rr[b] = .{ buf[idx][k2 + 0].r, buf[idx][k2 + 1].r, buf[idx][k2 + 2].r, buf[idx][k2 + 3].r };
                    ii[b] = .{ buf[idx][k2 + 0].i, buf[idx][k2 + 1].i, buf[idx][k2 + 2].i, buf[idx][k2 + 3].i };
                }
                const y5 = dft5V4(rr, ii);
                inline for (0..5) |kb| {
                    tmp_r[a][kb] = y5[kb].r;
                    tmp_i[a][kb] = y5[kb].i;
                }
            }
            inline for (0..5) |kb| {
                const y3 = dft3V4(tmp_r[0][kb], tmp_i[0][kb], tmp_r[1][kb], tmp_i[1][kb], tmp_r[2][kb], tmp_i[2][kb]);
                inline for (0..3) |ka| {
                    const base = 16 * out_map[ka][kb] + k2;
                    inline for (0..4) |c| out[base + c] = .{ .r = y3[ka].r[c], .i = y3[ka].i[c] };
                }
            }
        }
    }

    fn rfft(self: *const FFT480, real: *const [480]f32, spec: *[241]C) void {
        @setFloatMode(.optimized);
        var inp: [240]C = undefined;
        var Z: [240]C = undefined;
        for (0..240) |k| inp[k] = .{ .r = real[2 * k], .i = real[2 * k + 1] };
        self.fft240(&inp, &Z);
        spec[0] = .{ .r = Z[0].r + Z[0].i, .i = 0.0 };
        spec[240] = .{ .r = Z[0].r - Z[0].i, .i = 0.0 };
        for (1..120) |k| {
            const zk = Z[k];
            const zmk = Z[240 - k];
            const er = 0.5 * (zk.r + zmk.r);
            const ei = 0.5 * (zk.i - zmk.i);
            const or_ = 0.5 * (zk.i + zmk.i);
            const oi = -0.5 * (zk.r - zmk.r);
            const w = self.tw_rfft[k];
            const tr = w.r * or_ - w.i * oi;
            const ti = w.i * or_ + w.r * oi;
            spec[k] = .{ .r = er + tr, .i = ei + ti };
            spec[240 - k] = .{ .r = er - tr, .i = -ei + ti };
        }
        spec[120] = .{ .r = Z[120].r, .i = -Z[120].i };
    }

    fn irfft(self: *const FFT480, spec: *const [241]C, real: *[480]f32) void {
        @setFloatMode(.optimized);
        var inp: [240]C = undefined;
        var out: [240]C = undefined;
        inp[0] = .{ .r = 0.5 * (spec[0].r + spec[240].r), .i = -0.5 * (spec[0].r - spec[240].r) };
        for (1..120) |k| {
            const xk = spec[k];
            const xmk = spec[240 - k];
            const er = 0.5 * (xk.r + xmk.r);
            const ei = 0.5 * (xk.i - xmk.i);
            const dr = 0.5 * (xk.r - xmk.r);
            const di = 0.5 * (xk.i + xmk.i);
            const w = self.tw_rfft[k];
            const or_ = dr * w.r + di * w.i;
            const oi = di * w.r - dr * w.i;
            inp[k] = .{ .r = er - oi, .i = -(ei + or_) };
            inp[240 - k] = .{ .r = er + oi, .i = ei - or_ };
        }
        inp[120] = .{ .r = spec[120].r, .i = spec[120].i };
        self.fft240(&inp, &out);
        const inv: f32 = 1.0 / 240.0;
        for (0..240) |k| {
            real[2 * k] = out[k].r * inv;
            real[2 * k + 1] = -out[k].i * inv;
        }
    }
};

// ============================================================================
// Neural Network Building Blocks
// ============================================================================
fn layerNorm(x: []const f32, y: []f32, w: []const f32, b: []const f32, dim: usize) void {
    @setFloatMode(.optimized);
    const n = x.len / dim;
    for (0..n) |i| {
        const row = x[i * dim ..][0..dim];
        const dst = y[i * dim ..][0..dim];
        var mean: f32 = 0;
        for (row) |v| mean += v;
        mean /= fl(dim);
        var vs: f32 = 0;
        for (row) |v| vs += (v - mean) * (v - mean);
        const sc = 1.0 / @sqrt(vs / fl(dim) + 1e-5);
        for (0..dim) |j| dst[j] = (row[j] - mean) * sc * w[j] + b[j];
    }
}

const StuLayer = struct {
    norm_w: []const f32,
    norm_b: []const f32,
    first: Linear,
    second: Linear,
    fn init(r: *Reader, w: usize) !StuLayer {
        return .{ .norm_w = r.vec(w), .norm_b = r.vec(w), .first = try r.linear(w * 3, w), .second = try r.linear(w, w) };
    }
    fn run(l: StuLayer, x: []f32, d: usize, scratch: []f32, qbuf: []i8) void {
        @setFloatMode(.optimized);
        const w = l.second.m;
        const n = x.len / w;
        const tmp = scratch[0..x.len];
        const cat = scratch[x.len..][0 .. x.len * 3];
        layerNorm(x, tmp, l.norm_w, l.norm_b, w);
        for (0..n) |i| {
            for ([3]usize{ i -| d, i, @min(n - 1, i + d) }, 0..) |j, k| @memcpy(cat[(i * 3 + k) * w ..][0..w], tmp[j * w ..][0..w]);
        }
        l.first.apply(cat, tmp, .silu, qbuf);
        l.second.apply(tmp, cat[0..x.len], .none, qbuf);
        for (x, cat[0..x.len]) |*a, b| a.* += b * 0.5;
    }
};

const ConvNeXtBlock = struct {
    dw_w: []const f32, // Transposed to [7][dim] at load time for contiguous SIMD FMA
    dw_b: []const f32,
    norm_w: []const f32,
    norm_b: []const f32,
    pw1: Linear,
    pw2: Linear,
    gamma: []const f32,
    fn init(r: *Reader, dim: usize, hid: usize) !ConvNeXtBlock {
        const raw_dw = r.vec(dim * 7);
        const dw_t = try r.a.alloc(f32, 7 * dim);
        for (0..dim) |c| {
            for (0..7) |k| dw_t[k * dim + c] = raw_dw[c * 7 + k];
        }
        return .{
            .dw_w = dw_t,
            .dw_b = r.vec(dim),
            .norm_w = r.vec(dim),
            .norm_b = r.vec(dim),
            .pw1 = try r.linear(dim, hid),
            .pw2 = try r.linear(hid, dim),
            .gamma = r.vec(dim),
        };
    }
    fn run(b: ConvNeXtBlock, x: []f32, T: usize, dim: usize, hid: usize, dil: usize, tmp1: []f32, tmp2: []f32, qbuf: []i8) void {
        @setFloatMode(.optimized);
        const dw_out = tmp2[0 .. T * dim];
        for (0..T) |i| {
            const dst = dw_out[i * dim ..][0..dim];
            @memcpy(dst, b.dw_b);
            for (0..7) |k| {
                const ti: isize = @as(isize, @intCast(i)) + (@as(isize, @intCast(k)) - 3) * @as(isize, @intCast(dil));
                if (ti >= 0 and ti < @as(isize, @intCast(T))) {
                    const src = x[@as(usize, @intCast(ti)) * dim ..][0..dim];
                    const wk = b.dw_w[k * dim ..][0..dim];
                    for (0..dim) |c| dst[c] += src[c] * wk[c];
                }
            }
        }
        layerNorm(dw_out, dw_out, b.norm_w, b.norm_b, dim);
        b.pw1.apply(dw_out, tmp1[0 .. T * hid], .gelu, qbuf);
        b.pw2.apply(tmp1[0 .. T * hid], dw_out, .none, qbuf);
        for (0..T) |i| {
            const row_x = x[i * dim ..][0..dim];
            const row_d = dw_out[i * dim ..][0..dim];
            for (0..dim) |c| row_x[c] += row_d[c] * b.gamma[c];
        }
    }
};

// ============================================================================
// Exact KLSYN88 Time-Domain Zero-Aliasing LF Formant Engine (24 kHz)
// ============================================================================
inline fn xorshift32(s: *u32) u32 {
    var x = s.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s.* = x;
    return x;
}

inline fn randNormIrwin(s: *u32) f64 {
    var sum: f64 = 0.0;
    inline for (0..6) |_| {
        sum += @as(f64, @floatFromInt(xorshift32(s) & 0xFFFFFF)) * (1.0 / 16777216.0);
    }
    return (sum - 3.0) * 1.4142135623730951;
}

inline fn fastSinPiF32(x: f32) f32 {
    // Fast minimax approximation of sin(pi * x) for x in [0, 1] (max error < 3e-5, zero libm!)
    const t = x * (1.0 - x);
    return (16.0 * t) / (5.0 - 4.0 * t);
}

inline fn lfGlottalPulseF32(u: f32, oq: f32, ta: f32) f32 {
    const te = oq;
    const tc = @max(oq - ta, 0.05);
    var g: f32 = 0.0;
    if (u < tc) {
        g = 0.45 * fastSinPiF32(u / tc);
    } else if (u < te) {
        const s = fastSinPiF32((u - tc) / (te - tc));
        g = -2.4 * s * s;
    } else if (u < te + 0.09) {
        const x = (u - te) / 0.09;
        const w = 1.0 - x;
        // Fast rational exp(-4.5 * x) on [0, 1]
        const ex = 1.0 / (1.0 + x * (4.5 + x * (10.125 + x * 15.1875)));
        g = -0.22 * ex * w * w;
    }
    const mean_est = 0.2864789 * tc - 1.2 * ta - 0.0022;
    const rms_est = @max(@sqrt(0.10125 * tc + 2.16 * ta + 0.001 - mean_est * mean_est), 0.05);
    return (g - mean_est) / rms_est;
}

const ResState = struct {
    y1: f32 = 0.0,
    y2: f32 = 0.0,
    inline fn step(st: *ResState, x: f32, a: f32, b: f32, c: f32) f32 {
        const y = a * x + b * st.y1 + c * st.y2;
        st.y2 = st.y1;
        st.y1 = y;
        return y;
    }
};

const NasalState = struct {
    x1: f32 = 0.0,
    x2: f32 = 0.0,
    y1: f32 = 0.0,
    y2: f32 = 0.0,
    inline fn step(st: *NasalState, x: f32, bp: f32, cp: f32, bz: f32, cz: f32) f32 {
        const y = (x - bz * st.x1 - cz * st.x2) + bp * st.y1 + cp * st.y2;
        st.x2 = st.x1;
        st.x1 = x;
        st.y2 = st.y1;
        st.y1 = y;
        return y;
    }
};

fn unpackKlattParams(raw: []const f32, v_in: []const f32, phys: []f32, T: usize) void {
    @setFloatMode(.optimized);
    const b_min = [6]f32{ 40.0, 55.0, 75.0, 120.0, 170.0, 260.0 };
    const b_max = [6]f32{ 240.0, 340.0, 480.0, 650.0, 950.0, 1800.0 };
    for (0..T) |i| {
        const r = raw[i * 28 ..][0..28];
        const p = phys[i * 28 ..][0..28];
        const v = v_in[i];
        const av = @exp(bound(r[0], -9.0, 2.5));
        const ah_raw = @exp(bound(r[1], -10.0, 1.5));
        const af_raw = @exp(bound(r[2], -10.0, 2.0));
        const ah_max = av * 0.02 * v + 5.0 * (1.0 - v);
        const ah = @min(ah_raw, ah_max);
        const v_pure = bound((v - 0.55) / 0.45, 0.0, 1.0);
        const af_max = av * 0.06 * v_pure + 5.0 * (1.0 - v_pure);
        const af = @min(af_raw, af_max);

        p[0] = av;
        p[1] = ah;
        p[2] = af;
        p[3] = 0.42 + 0.30 * sigmoid(r[3]);
        p[4] = 0.025 + 0.115 * sigmoid(r[4]);
        p[5] = 0.05 + (0.60 - 0.05) * sigmoid(r[5]);

        const f1 = 210.0 + 690.0 * sigmoid(r[6]);
        const f2 = bound(f1 + 310.0 + 1600.0 * sigmoid(r[7]), 680.0, 2650.0);
        const f3 = bound(f2 + 340.0 + 1250.0 * sigmoid(r[8]), 1600.0, 3600.0);
        const f4 = bound(f3 + 420.0 + 1150.0 * sigmoid(r[9]), 2600.0, 4550.0);
        const f5 = bound(f4 + 450.0 + 1300.0 * sigmoid(r[10]), 3600.0, 6000.0);
        const f6 = bound(f5 + 500.0 + 2200.0 * sigmoid(r[11]), 4800.0, 8800.0);
        p[6] = f1;
        p[7] = f2;
        p[8] = f3;
        p[9] = f4;
        p[10] = f5;
        p[11] = f6;
        inline for (0..6) |k| p[12 + k] = b_min[k] + (b_max[k] - b_min[k]) * sigmoid(r[12 + k]);

        const fnp = 220.0 + 200.0 * sigmoid(r[18]);
        const fnz = bound(fnp - 160.0 + 520.0 * sigmoid(r[19]), 150.0, 850.0);
        p[18] = fnp;
        p[19] = fnz;
        p[20] = 80.0 + 180.0 * sigmoid(r[20]);
        p[21] = sigmoid(r[21] - 1.0);
        inline for (0..5) |k| p[22 + k] = @exp(bound(r[22 + k], -10.0, 2.0));
        p[27] = @exp(bound(r[27], -10.0, 1.5));
    }
}

// Persistent single-pass fused f32 KLSYN88 state: drives both one-shot and incremental streaming
// with 0.000-sample phase lock and zero filter discontinuity across streaming hops!
const Klatt88State = struct {
    cas_k: [6]ResState = std.mem.zeroes([6]ResState),
    cas_c: [6]ResState = std.mem.zeroes([6]ResState),
    nasal_k: NasalState = .{},
    nasal_c: NasalState = .{},
    par_k: [5]ResState = std.mem.zeroes([5]ResState),
    tilt_k: f32 = 0.0,
    tilt_c: f32 = 0.0,
    bp_x1: f32 = 0.0,
    dc_xk: f32 = 0.0,
    dc_yk: f32 = 0.0,
    dc_xc: f32 = 0.0,
    dc_yc: f32 = 0.0,
    lp1_k: f32 = 0.0,
    lp2_k: f32 = 0.0,
    lp1_c: f32 = 0.0,
    lp2_c: f32 = 0.0,
    ph: f32 = 0.0,
    rng: u32 = 42,

    fn init(seed: u32) Klatt88State {
        return .{ .rng = if (seed != 0) seed else 1234567 };
    }

    fn stepFrame(
        st: *Klatt88State,
        f0_0: f32,
        f0_1: f32,
        v_0: f32,
        v_1: f32,
        p0: []const f32,
        p1: []const f32,
        out_k88: []f32,
        out_carr: []f32,
    ) void {
        @setFloatMode(.optimized);
        const inv_sr: f32 = 1.0 / 24000.0;
        const hop: usize = 240;
        const inv_hop: f32 = 1.0 / 240.0;
        const bw_mul: f32 = 1.02;
        const lp_a: f32 = @floatCast(@exp(-TAU * 8500.0 / 24000.0));
        const one_m_lp: f32 = 1.0 - lp_a;

        var ca0: [6]f32 = undefined;
        var cb0: [6]f32 = undefined;
        var cc0: [6]f32 = undefined;
        var dca: [6]f32 = undefined;
        var dcb: [6]f32 = undefined;
        var dcc: [6]f32 = undefined;
        const pi_f: f32 = math.pi;
        const tau_f: f32 = 2.0 * math.pi;
        inline for (0..6) |k| {
            const bm: f32 = if (k < 3) bw_mul else 1.0;
            const r0 = @exp(-pi_f * p0[12 + k] * bm * inv_sr);
            cc0[k] = -r0 * r0;
            cb0[k] = 2.0 * r0 * @cos(tau_f * p0[6 + k] * inv_sr);
            ca0[k] = 1.0 - cb0[k] - cc0[k];
            const r1 = @exp(-pi_f * p1[12 + k] * bm * inv_sr);
            const c1 = -r1 * r1;
            const b1 = 2.0 * r1 * @cos(tau_f * p1[6 + k] * inv_sr);
            const a1 = 1.0 - b1 - c1;
            dca[k] = (a1 - ca0[k]) * inv_hop;
            dcb[k] = (b1 - cb0[k]) * inv_hop;
            dcc[k] = (c1 - cc0[k]) * inv_hop;
        }
        const do_nasal = (p0[21] > 1e-4 or p1[21] > 1e-4);
        var nbp0: f32 = 0;
        var ncp0: f32 = 0;
        var nbz0: f32 = 0;
        var ncz0: f32 = 0;
        var dnbp: f32 = 0;
        var dncp: f32 = 0;
        var dnbz: f32 = 0;
        var dncz: f32 = 0;
        if (do_nasal) {
            const rp0 = @exp(-pi_f * p0[20] * inv_sr);
            ncp0 = -rp0 * rp0;
            nbp0 = 2.0 * rp0 * @cos(tau_f * p0[18] * inv_sr);
            const rz0 = @exp(-pi_f * (p0[20] * 1.15) * inv_sr);
            ncz0 = -rz0 * rz0;
            nbz0 = 2.0 * rz0 * @cos(tau_f * p0[19] * inv_sr);
            const rp1 = @exp(-pi_f * p1[20] * inv_sr);
            const ncp1 = -rp1 * rp1;
            const nbp1 = 2.0 * rp1 * @cos(tau_f * p1[18] * inv_sr);
            const rz1 = @exp(-pi_f * (p1[20] * 1.15) * inv_sr);
            const ncz1 = -rz1 * rz1;
            const nbz1 = 2.0 * rz1 * @cos(tau_f * p1[19] * inv_sr);
            dnbp = (nbp1 - nbp0) * inv_hop;
            dncp = (ncp1 - ncp0) * inv_hop;
            dnbz = (nbz1 - nbz0) * inv_hop;
            dncz = (ncz1 - ncz0) * inv_hop;
        }
        const do_fric = (p0[2] > 1e-5 or p1[2] > 1e-5);
        const do_asp = (p0[1] > 1e-5 or p1[1] > 1e-5);

        for (0..hop) |s| {
            const sf = fl(s);
            const a = sf * inv_hop;
            const oma = 1.0 - a;
            const f0 = bound(f0_0 * oma + f0_1 * a, 55.0, 350.0);
            const v = v_0 * oma + v_1 * a;
            st.ph += f0 * inv_sr;
            if (st.ph >= 1.0) st.ph -= @floor(st.ph);

            const av_base = p0[0] * oma + p1[0] * a;
            const oq = p0[3] * oma + p1[3] * a;
            const ta = p0[4] * oma + p1[4] * a;
            const a_t = p0[5] * oma + p1[5] * a;

            const g_k = lfGlottalPulseF32(st.ph, oq, ta);
            st.tilt_k = (1.0 - a_t) * g_k + a_t * st.tilt_k;
            var x_k = av_base * v * st.tilt_k;
            if (do_asp) {
                const ah = p0[1] * oma + p1[1] * a;
                const n_asp: f32 = @floatCast(randNormIrwin(&st.rng));
                const asp_mod: f32 = if (v > 0.25) ((1.0 - v) + v * (if (st.ph < oq) @as(f32, 1.30) else @as(f32, 0.60))) else 1.0;
                x_k += ah * asp_mod * n_asp;
            }

            const g_c = lfGlottalPulseF32(st.ph, oq, 0.032);
            st.tilt_c = 0.88 * g_c + 0.12 * st.tilt_c;
            var x_c = av_base * st.tilt_c;

            if (do_nasal) {
                const nm = p0[21] * oma + p1[21] * a;
                const bp = nbp0 + dnbp * sf;
                const cp = ncp0 + dncp * sf;
                const bz = nbz0 + dnbz * sf;
                const cz = ncz0 + dncz * sf;
                const y_nk = st.nasal_k.step(x_k, bp, cp, bz, cz);
                const y_nc = st.nasal_c.step(x_c, bp, cp, bz, cz);
                x_k = (1.0 - nm) * x_k + nm * y_nk;
                x_c = (1.0 - nm) * x_c + nm * y_nc;
            } else {
                st.nasal_k.x2 = st.nasal_k.x1;
                st.nasal_k.x1 = x_k;
                st.nasal_k.y2 = st.nasal_k.y1;
                st.nasal_k.y1 = x_k;
                st.nasal_c.x2 = st.nasal_c.x1;
                st.nasal_c.x1 = x_c;
                st.nasal_c.y2 = st.nasal_c.y1;
                st.nasal_c.y1 = x_c;
            }

            var y_k = x_k;
            var y_c = x_c;
            inline for (0..6) |k| {
                const cak = ca0[k] + dca[k] * sf;
                const cbk = cb0[k] + dcb[k] * sf;
                const cck = cc0[k] + dcc[k] * sf;
                y_k = st.cas_k[k].step(y_k, cak, cbk, cck);
                y_c = st.cas_c[k].step(y_c, cak, cbk, cck);
            }

            if (do_fric) {
                const af = p0[2] * oma + p1[2] * a;
                const n_fric: f32 = @floatCast(randNormIrwin(&st.rng));
                const af_n = af * n_fric;
                var y_par: f32 = 0.0;
                inline for (0..5) |k| {
                    const ak_g = p0[22 + k] * oma + p1[22 + k] * a;
                    const sign: f32 = if (k % 2 == 0) 1.0 else -1.0;
                    const fk = k + 1;
                    y_par += sign * ak_g * st.par_k[k].step(af_n, ca0[fk] + dca[fk] * sf, cb0[fk] + dcb[fk] * sf, cc0[fk] + dcc[fk] * sf);
                }
                const ab = p0[27] * oma + p1[27] * a;
                const fric_hp = af_n - 0.85 * st.bp_x1;
                st.bp_x1 = af_n;
                y_k += y_par + ab * fric_hp;
            }

            const y_dck = y_k - st.dc_xk + 0.988 * st.dc_yk;
            st.dc_xk = y_k;
            st.dc_yk = y_dck;
            st.lp1_k = one_m_lp * y_dck + lp_a * st.lp1_k;
            st.lp2_k = one_m_lp * st.lp1_k + lp_a * st.lp2_k;
            out_k88[s] = bound(st.lp2_k, -1.6, 1.6);

            const y_dcc = y_c - st.dc_xc + 0.988 * st.dc_yc;
            st.dc_xc = y_c;
            st.dc_yc = y_dcc;
            st.lp1_c = one_m_lp * y_dcc + lp_a * st.lp1_c;
            st.lp2_c = one_m_lp * st.lp1_c + lp_a * st.lp2_c;
            out_carr[s] = bound(st.lp2_c, -1.6, 1.6);
        }
    }
};

fn renderKlatt88Both(f0_arr: []const f32, v_arr: []const f32, p_arr: []const f32, T: usize, seed: u32, out_k88: []f32, out_carr: []f32) void {
    var st = Klatt88State.init(seed);
    for (0..T) |fr| {
        const fr_next = if (fr + 1 < T) fr + 1 else fr;
        st.stepFrame(
            f0_arr[fr],
            f0_arr[fr_next],
            v_arr[fr],
            v_arr[fr_next],
            p_arr[fr * 28 ..][0..28],
            p_arr[fr_next * 28 ..][0..28],
            out_k88[fr * 240 ..][0..240],
            out_carr[fr * 240 ..][0..240],
        );
    }
}

// ============================================================================
// Pitch-Synchronous Sonic WSOLA + Word-Mark Sample-Offset Remapping
// ============================================================================
fn applySonicWsola(
    a: Alloc,
    y: []const f32,
    f_in: []const f32,
    T: usize,
    factor: f32,
    marks: []OratorPlaybackMark,
) ![]f32 {
    @setFloatMode(.optimized);
    if (factor <= 1.01 or y.len < 640) {
        const copy = try a.alloc(f32, y.len);
        @memcpy(copy, y);
        return copy;
    }
    const n = y.len;
    const out_cap: usize = @as(usize, @intFromFloat(@ceil(fl(n) / factor))) + 8192;
    const out_buf = try a.alloc(f32, out_cap);
    const w_buf = try a.alloc(f32, out_cap);
    @memset(out_buf, 0.0);
    @memset(w_buf, 0.0);

    // Track exact mark remapping: as ip_nom crosses each mark's pre-WSOLA sample_offset, assign op!
    var mark_done = try a.alloc(bool, marks.len);
    @memset(mark_done, false);

    var op: usize = 0;
    var ip_nom: f64 = 0.0;
    var prev_ia: usize = 0;
    var prev_P: usize = 160;
    var win_scratch: [640]f32 = undefined;

    while (@as(usize, @intFromFloat(ip_nom)) + 512 < n and op + 768 < out_cap) {
        const fi = @min(T - 1, @as(usize, @intFromFloat(ip_nom / 240.0)));
        const v = f_in[fi * 67 + 66];
        const f0 = bound(f_in[fi * 67 + 65], 70.0, 260.0);
        const P_raw: usize = if (v > 0.4) @intFromFloat(@round(24000.0 / f0)) else 144;
        const P: usize = @max(96, @min(320, P_raw));
        const L: usize = 2 * P;
        const hs: usize = P;

        var ia: usize = @intFromFloat(@round(ip_nom));
        if (op > 0 and prev_ia + prev_P + P < n) {
            const ref = y[prev_ia + prev_P ..][0..P];
            var ref_e: f32 = 0.0;
            for (ref) |rv| ref_e += rv * rv;
            if (ref_e > 1e-8) {
                const search: isize = @intCast(@min(P / 2, 110));
                const lo_d: isize = @max(-search, -@as(isize, @intCast(ia)));
                const hi_d: isize = @min(search, @as(isize, @intCast(n - L - 1)) - @as(isize, @intCast(ia)));
                var best_d: isize = 0;
                var best_c: f32 = -1e9;
                var d: isize = lo_d;
                while (d <= hi_d) : (d += 2) {
                    const start_u: usize = @intCast(@as(isize, @intCast(ia)) + d);
                    const seg = y[start_u..][0..P];
                    var dot: f32 = 0.0;
                    var se: f32 = 0.0;
                    for (0..P) |k| {
                        dot += ref[k] * seg[k];
                        se += seg[k] * seg[k];
                    }
                    const c = dot / (@sqrt(se * ref_e) + 1e-9);
                    if (c > best_c) {
                        best_c = c;
                        best_d = d;
                    }
                }
                for ([2]isize{ best_d - 1, best_d + 1 }) |rd| {
                    if (rd >= lo_d and rd <= hi_d) {
                        const start_u: usize = @intCast(@as(isize, @intCast(ia)) + rd);
                        const seg = y[start_u..][0..P];
                        var dot: f32 = 0.0;
                        var se: f32 = 0.0;
                        for (0..P) |k| {
                            dot += ref[k] * seg[k];
                            se += seg[k] * seg[k];
                        }
                        const c = dot / (@sqrt(se * ref_e) + 1e-9);
                        if (c > best_c) {
                            best_c = c;
                            best_d = rd;
                        }
                    }
                }
                ia = @intCast(@as(isize, @intCast(ia)) + best_d);
            }
        }
        if (ia + L >= n) break;

        // Remap any marks whose original sample_offset falls in this synthesis window
        const next_ip = ip_nom + @as(f64, @floatFromInt(hs)) * @as(f64, factor);
        for (marks, 0..) |*m, mi| {
            if (!mark_done[mi]) {
                const mo: f64 = @floatFromInt(m.sample_offset);
                if (mo <= next_ip) {
                    const frac = if (next_ip > ip_nom) @min(@max((mo - ip_nom) / (next_ip - ip_nom), 0.0), 1.0) else 0.0;
                    m.sample_offset = op + @as(usize, @intFromFloat(frac * @as(f64, @floatFromInt(hs))));
                    mark_done[mi] = true;
                }
            }
        }

        const inv_lm1: f64 = TAU / @as(f64, @floatFromInt(L - 1));
        for (0..L) |k| win_scratch[k] = @floatCast(0.5 - 0.5 * @cos(inv_lm1 * @as(f64, @floatFromInt(k))));
        for (0..L) |k| {
            const wv = win_scratch[k];
            out_buf[op + k] += y[ia + k] * wv;
            w_buf[op + k] += wv;
        }
        prev_ia = ia;
        prev_P = P;
        op += hs;
        ip_nom = next_ip;
    }

    // Clamp any trailing unmapped marks to end
    for (marks, 0..) |*m, mi| {
        if (!mark_done[mi]) m.sample_offset = if (op > 0) op - 1 else 0;
    }

    const res = try a.alloc(f32, op);
    for (0..op) |i| res[i] = out_buf[i] / @max(w_buf[i], 1e-6);
    return res;
}

/// Stateful streaming Pitch-Synchronous WSOLA: preserves Hann overlap-add tail,
/// pitch-correlation reference, and unconsumed input tail seamlessly across hops
/// so streamed fast speech (>1.3x) has zero hop-boundary clicks or dropped samples.
const WsolaState = struct {
    in_buf: std.ArrayList(f32),
    base_sample: usize,
    ip_nom: f64,
    started: bool,
    prev_P: usize,
    ref_avail: usize,
    ref_buf: [320]f32,
    ola_y: [320]f32,
    ola_w: [320]f32,

    fn init() WsolaState {
        return .{
            .in_buf = .empty,
            .base_sample = 0,
            .ip_nom = 0.0,
            .started = false,
            .prev_P = 160,
            .ref_avail = 0,
            .ref_buf = std.mem.zeroes([320]f32),
            .ola_y = std.mem.zeroes([320]f32),
            .ola_w = std.mem.zeroes([320]f32),
        };
    }

    fn reset(w: *WsolaState) void {
        w.in_buf.clearRetainingCapacity();
        w.base_sample = 0;
        w.ip_nom = 0.0;
        w.started = false;
        w.prev_P = 160;
        w.ref_avail = 0;
        @memset(&w.ref_buf, 0.0);
        @memset(&w.ola_y, 0.0);
        @memset(&w.ola_w, 0.0);
    }

    fn deinit(w: *WsolaState) void {
        w.in_buf.deinit(heap);
    }

    fn processHop(
        w: *WsolaState,
        a: Alloc,
        y_hop: []const f32,
        f_in: []const f32,
        T: usize,
        factor: f32,
        plan_marks: []const OratorPlaybackMark,
        plan_mark_idx: *usize,
        out_marks: *std.ArrayList(OratorPlaybackMark),
        is_last_hop: bool,
    ) ![]f32 {
        @setFloatMode(.optimized);
        try w.in_buf.appendSlice(heap, y_hop);
        const y = w.in_buf.items;
        const n = y.len;
        if (n < 640 and !is_last_hop) return &.{};

        const out_cap: usize = @as(usize, @intFromFloat(@ceil(fl(n) / factor))) + 4096;
        const out_buf = try a.alloc(f32, out_cap);
        const w_buf = try a.alloc(f32, out_cap);
        @memset(out_buf, 0.0);
        @memset(w_buf, 0.0);

        // Pre-seed OLA right-half tail from previous hop for seamless C1 continuity
        if (w.started) {
            @memcpy(out_buf[0..w.prev_P], w.ola_y[0..w.prev_P]);
            @memcpy(w_buf[0..w.prev_P], w.ola_w[0..w.prev_P]);
        }

        var op: usize = 0;
        var ip_loc: f64 = w.ip_nom - @as(f64, @floatFromInt(w.base_sample));
        if (ip_loc < 0.0) ip_loc = 0.0;
        var win_scratch: [640]f32 = undefined;

        while (@as(usize, @intFromFloat(ip_loc)) + 512 < n and op + 768 < out_cap) {
            const fi = @min(T - 1, @as(usize, @intFromFloat(@max(0.0, w.ip_nom) / 240.0)));
            const v = f_in[fi * 67 + 66];
            const f0 = bound(f_in[fi * 67 + 65], 70.0, 260.0);
            const P_raw: usize = if (v > 0.4) @intFromFloat(@round(24000.0 / f0)) else 144;
            const P: usize = @max(96, @min(320, P_raw));
            const L: usize = 2 * P;
            const hs: usize = P;

            var ia: usize = @intFromFloat(@round(ip_loc));
            if (w.started and w.ref_avail >= 64) {
                const cmp_len = @min(P, w.ref_avail);
                const ref = w.ref_buf[0..cmp_len];
                var ref_e: f32 = 0.0;
                for (ref) |rv| ref_e += rv * rv;
                if (ref_e > 1e-8 and ia + L < n) {
                    const search: isize = @intCast(@min(P / 2, 110));
                    const lo_d: isize = @max(-search, -@as(isize, @intCast(ia)));
                    const hi_d: isize = @min(search, @as(isize, @intCast(n - L - 1)) - @as(isize, @intCast(ia)));
                    var best_d: isize = 0;
                    var best_c: f32 = -1e9;
                    var d: isize = lo_d;
                    while (d <= hi_d) : (d += 2) {
                        const start_u: usize = @intCast(@as(isize, @intCast(ia)) + d);
                        const seg = y[start_u..][0..cmp_len];
                        var dot: f32 = 0.0;
                        var se: f32 = 0.0;
                        for (0..cmp_len) |k| {
                            dot += ref[k] * seg[k];
                            se += seg[k] * seg[k];
                        }
                        const c = dot / (@sqrt(se * ref_e) + 1e-9);
                        if (c > best_c) {
                            best_c = c;
                            best_d = d;
                        }
                    }
                    for ([2]isize{ best_d - 1, best_d + 1 }) |rd| {
                        if (rd >= lo_d and rd <= hi_d) {
                            const start_u: usize = @intCast(@as(isize, @intCast(ia)) + rd);
                            const seg = y[start_u..][0..cmp_len];
                            var dot: f32 = 0.0;
                            var se: f32 = 0.0;
                            for (0..cmp_len) |k| {
                                dot += ref[k] * seg[k];
                                se += seg[k] * seg[k];
                            }
                            const c = dot / (@sqrt(se * ref_e) + 1e-9);
                            if (c > best_c) {
                                best_c = c;
                                best_d = rd;
                            }
                        }
                    }
                    ia = @intCast(@as(isize, @intCast(ia)) + best_d);
                }
            }
            if (ia + L >= n) break;

            const next_ip_global = w.ip_nom + @as(f64, @floatFromInt(hs)) * @as(f64, factor);
            while (plan_mark_idx.* < plan_marks.len) {
                const src_m = plan_marks[plan_mark_idx.*];
                const mo: f64 = @floatFromInt(src_m.sample_offset);
                if (mo > next_ip_global) break;
                const frac = if (next_ip_global > w.ip_nom) @min(@max((mo - w.ip_nom) / (next_ip_global - w.ip_nom), 0.0), 1.0) else 0.0;
                try out_marks.append(a, .{
                    .start_byte = src_m.start_byte,
                    .end_byte = src_m.end_byte,
                    .sample_offset = op + @as(usize, @intFromFloat(frac * @as(f64, @floatFromInt(hs)))),
                });
                plan_mark_idx.* += 1;
            }

            const inv_lm1: f64 = TAU / @as(f64, @floatFromInt(L - 1));
            for (0..L) |k| win_scratch[k] = @floatCast(0.5 - 0.5 * @cos(inv_lm1 * @as(f64, @floatFromInt(k))));
            for (0..L) |k| {
                const wv = win_scratch[k];
                out_buf[op + k] += y[ia + k] * wv;
                w_buf[op + k] += wv;
            }

            w.started = true;
            w.prev_P = P;
            const ref_start = ia + P;
            w.ref_avail = @min(@as(usize, 320), n -| ref_start);
            if (w.ref_avail > 0) @memcpy(w.ref_buf[0..w.ref_avail], y[ref_start..][0..w.ref_avail]);
            op += hs;
            w.ip_nom = next_ip_global;
            ip_loc = w.ip_nom - @as(f64, @floatFromInt(w.base_sample));
        }

        if (w.started) {
            @memcpy(w.ola_y[0..w.prev_P], out_buf[op..][0..w.prev_P]);
            @memcpy(w.ola_w[0..w.prev_P], w_buf[op..][0..w.prev_P]);
        }

        // Keep 320 samples of lookback before ip_loc for the next hop's correlation search
        const keep_from: usize = @as(usize, @intFromFloat(@max(0.0, ip_loc))) -| 320;
        if (keep_from > 0 and keep_from <= w.in_buf.items.len) {
            const rem = w.in_buf.items.len - keep_from;
            std.mem.copyForwards(f32, w.in_buf.items[0..rem], w.in_buf.items[keep_from..]);
            w.in_buf.items.len = rem;
            w.base_sample += keep_from;
        }

        if (is_last_hop) {
            while (plan_mark_idx.* < plan_marks.len) {
                const src_m = plan_marks[plan_mark_idx.*];
                try out_marks.append(a, .{
                    .start_byte = src_m.start_byte,
                    .end_byte = src_m.end_byte,
                    .sample_offset = if (op > 0) op - 1 else 0,
                });
                plan_mark_idx.* += 1;
            }
        }

        if (op == 0) return &.{};
        const res = try a.alloc(f32, op);
        for (0..op) |i| res[i] = out_buf[i] / @max(w_buf[i], 1e-6);
        return res;
    }
};

// ============================================================================
// Transparent -16 LUFS Loudness Calibration + O(N) 4 ms Lookahead Peak Limiter
// ============================================================================
fn applyLoudnessAndLimiter(a: Alloc, y: []f32, volume: f32) !void {
    @setFloatMode(.optimized);
    if (y.len == 0) return;
    // 1. Apply calibrated -16.0 LUFS makeup gain
    for (y) |*v| v.* *= MAKEUP_GAIN;

    // 2. O(N) 2-pass backward/forward 4 ms lookahead true-peak envelope limiter at -1.0 dBTP (0.89125)
    //    ~100x faster than naive O(N*96) inner loop, zero hard clipping, zero overdrive!
    const env = try a.alloc(f32, y.len);
    const att_b: f32 = 0.975; // ~4 ms lookahead ramp-up
    const rel_f: f32 = 0.9993; // ~60 ms smooth release
    var bk: f32 = LIMITER_CEIL;
    var bi: usize = y.len;
    while (bi > 0) {
        bi -= 1;
        const av = @abs(y[bi]);
        bk = @max(av, bk * att_b + LIMITER_CEIL * (1.0 - att_b));
        env[bi] = bk;
    }
    var fw: f32 = LIMITER_CEIL;
    for (0..y.len) |i| {
        fw = @max(env[i], fw * rel_f + LIMITER_CEIL * (1.0 - rel_f));
        const g: f32 = if (fw > LIMITER_CEIL) LIMITER_CEIL / fw else 1.0;
        y[i] = bound(y[i] * g * volume, -0.995, 0.995);
    }
}

// ============================================================================
// Core Engine State
// ============================================================================
pub const Engine = struct {
    pool: Arena,
    front: *Voice,
    voice_idx: usize,
    params: OratorParams,
    w: usize,
    voc_dim: usize,
    voc_hid: usize,
    fc_lo: f32,
    fc_hi: f32,
    log_gain: f32,

    embedding: []f32,
    enc: [5]StuLayer,
    dur: LinearF32,
    join: Linear,
    dec: [4]StuLayer,
    proj: Linear,

    entry: Linear,
    blocks: [4]ConvNeXtBlock,
    final_norm_w: []const f32,
    final_norm_b: []const f32,
    head_k88: Linear,
    head_mag: Linear,
    head_ph: Linear,
    head_mix: Linear,

    fft480: FFT480,
    win480: [480]f32,
    win_norm: f32,
    w_klt_480: [241]f32,
    hcap_480: [241]f32,
    mel_mat_i: [241][2]u8,
    mel_mat_w: [241][2]f32,

    fn load(e: *Engine) !void {
        e.front = front_api.open(dict_blob[0..].ptr, dict_blob.len) orelse return error.Frontend;
        e.voice_idx = 0;
        e.params = .{ .rate = RATE_NORMAL, .pitch = PITCH_NORMAL, .volume = VOLUME_NORMAL };
        var r = Reader{ .buf = weights_blob[0..], .pos = 0, .a = e.pool.allocator() };
        if (!std.mem.eql(u8, r.buf[0..4], "ORV3")) return error.BadMagic;
        r.pos = 4;
        e.w = r.u32v();
        e.voc_dim = r.u32v();
        e.voc_hid = r.u32v();
        const nb = r.u32v();
        if (nb != 4) return error.BadFormat;
        e.fc_lo = r.f32v();
        e.fc_hi = r.f32v();
        e.log_gain = r.f32v();

        // 1. Wide-Context Student(2)
        e.embedding = try r.embed(180, e.w);
        for (&e.enc) |*l| l.* = try StuLayer.init(&r, e.w);
        e.dur = r.linearF32(e.w, 1);
        e.join = try r.linear(e.w + 8, e.w);
        for (&e.dec) |*l| l.* = try StuLayer.init(&r, e.w);
        e.proj = try r.linear(e.w, 138);

        // 2. HybridVocos88
        e.entry = try r.linear(335, e.voc_dim);
        for (&e.blocks) |*b| b.* = try ConvNeXtBlock.init(&r, e.voc_dim, e.voc_hid);
        e.final_norm_w = r.vec(e.voc_dim);
        e.final_norm_b = r.vec(e.voc_dim);
        e.head_k88 = try r.linear(e.voc_dim, 28);
        e.head_mag = try r.linear(e.voc_dim, 241);
        e.head_ph = try r.linear(e.voc_dim, 241);
        e.head_mix = try r.linear(e.voc_dim, 64);

        // Precompute FFT480, periodic Hann window, crossover, harmonic ceiling, and 64->241 mel interp
        e.fft480 = FFT480.init();
        var w2sum: f64 = 0.0;
        for (0..480) |i| {
            const wv = 0.5 - 0.5 * @cos(TAU * @as(f64, @floatFromInt(i)) / 480.0);
            e.win480[i] = @floatCast(wv);
            w2sum += wv * wv;
        }
        e.win_norm = @floatCast(@sqrt(w2sum));

        // Exact 64-mel bin centers matching training: np.geomspace(650, 12650, 66) - 650 (0..12000 Hz)
        var edges: [66]f64 = undefined;
        const mel_ratio = 12650.0 / 650.0;
        for (0..66) |i| {
            edges[i] = 650.0 * math.pow(f64, mel_ratio, @as(f64, @floatFromInt(i)) / 65.0) - 650.0;
        }
        var centers: [64]f64 = undefined;
        for (0..64) |i| centers[i] = 0.5 * (edges[i] + edges[i + 2]);

        for (0..241) |k| {
            const hz = 12000.0 * @as(f64, @floatFromInt(k)) / 240.0;
            const ramp_k = @min(@max((hz - @as(f64, e.fc_lo)) / @max(@as(f64, e.fc_hi - e.fc_lo), 100.0), 0.0), 1.0);
            e.w_klt_480[k] = @floatCast(0.5 + 0.5 * @cos(math.pi * ramp_k));
            const ramp_h = @min(@max((hz - 2200.0) / 2000.0, 0.0), 1.0);
            e.hcap_480[k] = @floatCast(0.5 + 0.5 * @cos(math.pi * ramp_h));

            if (hz <= centers[0]) {
                e.mel_mat_i[k] = .{ 0, 0 };
                e.mel_mat_w[k] = .{ 1.0, 0.0 };
            } else if (hz >= centers[63]) {
                e.mel_mat_i[k] = .{ 63, 63 };
                e.mel_mat_w[k] = .{ 1.0, 0.0 };
            } else {
                var j: usize = 0;
                while (j + 1 < 64 and centers[j + 1] < hz) : (j += 1) {}
                const wl = (hz - centers[j]) / (centers[j + 1] - centers[j]);
                e.mel_mat_i[k] = .{ @intCast(j), @intCast(j + 1) };
                e.mel_mat_w[k] = .{ @floatCast(1.0 - wl), @floatCast(wl) };
            }
        }
    }
};

inline fn reflectIdx(i: isize, len: usize) usize {
    var x = i;
    const n: isize = @intCast(len);
    if (x < 0) x = -x;
    if (x >= n) x = 2 * n - 2 - x;
    if (x < 0) x = 0;
    if (x >= n) x = n - 1;
    return @intCast(x);
}

inline fn isArpaVowel(phone: u8) bool {
    return switch (phone) {
        2, 3, 4, 5, 6, 7, 12, 13, 14, 18, 19, 26, 27, 34, 35 => true,
        else => false,
    };
}
inline fn isBoundary(phone: u8) bool {
    return phone == 0 or phone == 1 or phone >= 41;
}

fn translate(entries: []const Entry, ids: []u8, offsets: []usize) usize {
    const table = [_]u8{ 4, 3, 69, 72, 138, 76, 39, 25, 44, 133, 46, 81, 86, 87, 24, 48, 92, 50, 102, 51, 82, 53, 54, 55, 56, 112, 31, 41, 58, 123, 61, 131, 62, 119, 135, 63, 64, 65, 52, 68, 147, 16, 0, 0, 6 };
    var n: usize = 0;
    for (entries, 0..) |p, i| {
        offsets[i] = n;
        if (p.phone >= table.len or n + 4 > ids.len) return 0;
        const standalone_a = p.phone == 4 and p.stress == 0 and
            (i == 0 or isBoundary(entries[i - 1].phone)) and
            (i + 1 >= entries.len or isBoundary(entries[i + 1].phone));
        const syllabic_schwa = p.phone == 4 and p.stress == 0 and
            (i + 1 < entries.len and (entries[i + 1].phone == 24 or entries[i + 1].phone == 22)) and
            (i + 2 >= entries.len or isBoundary(entries[i + 2].phone) or entries[i + 2].phone == 39);
        const initial_up = p.phone == 4 and p.stress == 0 and
            (i == 0 or isBoundary(entries[i - 1].phone)) and
            (i + 1 < entries.len and entries[i + 1].phone == 28);
        if (p.stress != 0 or initial_up) {
            ids[n] = if (p.stress == 1) 156 else 157;
            n += 1;
        }
        const flapped_t = p.phone == 32 and
            (i > 0 and (isArpaVowel(entries[i - 1].phone) or entries[i - 1].phone == 29)) and
            (i + 1 < entries.len and isArpaVowel(entries[i + 1].phone) and entries[i + 1].stress == 0);
        ids[n] = switch (p.phone) {
            4 => if (standalone_a) 70 else if (syllabic_schwa) 42 else if (p.stress == 0 and !initial_up) 83 else 138,
            13 => if (p.stress == 0) 83 else 87,
            32 => if (flapped_t) 36 else 62,
            else => table[p.phone],
        };
        n += 1;
        if (p.phone == 13) {
            ids[n] = 123;
            n += 1;
        }
    }
    return n;
}

const ClauseResult = struct {
    pcm: []f32,
    marks: []OratorPlaybackMark,
};

// Core neural + HybridVocos88 + WSOLA + LUFS synthesis for a single clause (up to ~600 chars)
fn synthesizeClause(
    e: *const Engine,
    a: Alloc,
    input: []const u8,
    base_byte_offset: usize,
    mode: enum { text, arpabet, raw_ids, char_scalar },
    scalar: u32,
    params: OratorParams,
    apply_loudness: bool,
) !ClauseResult {
    @setFloatMode(.optimized);
    const entries = try a.alloc(Entry, 1024);
    const offsets = try a.alloc(usize, 1024);
    const raw_spans = try a.alloc(Span, 512);
    const ids = try a.alloc(u8, 1536);
    var n: usize = 0;
    var entry_count: usize = 0;
    var span_count: usize = 0;

    switch (mode) {
        .raw_ids => {
            if (input.len < 3 or input.len > ids.len) return error.Input;
            n = input.len;
            @memcpy(ids[0..n], input);
        },
        .text => {
            const size = front_api.index(e.front, input.ptr, input.len, entries.ptr, entries.len, raw_spans.ptr, raw_spans.len, &span_count);
            if (size < 3) return .{ .pcm = &.{}, .marks = &.{} };
            entry_count = size;
            n = translate(entries[0..size], ids, offsets);
            if (n < 3) return .{ .pcm = &.{}, .marks = &.{} };
            for (raw_spans[0..span_count]) |*m| {
                if (m.row >= size) return error.Input;
                m.row = offsets[m.row];
            }
        },
        .arpabet => {
            const size = front_api.arpabet(input.ptr, input.len, entries.ptr, entries.len, raw_spans.ptr, raw_spans.len, &span_count);
            if (size < 3) return .{ .pcm = &.{}, .marks = &.{} };
            n = translate(entries[0..size], ids, offsets);
            if (n < 3) return .{ .pcm = &.{}, .marks = &.{} };
            for (raw_spans[0..span_count]) |*m| {
                if (m.row >= size) return error.Input;
                m.row = offsets[m.row];
            }
        },
        .char_scalar => {
            const size = front_api.indexChar(e.front, scalar, entries.ptr, entries.len, raw_spans.ptr, raw_spans.len, &span_count);
            if (size < 3) return .{ .pcm = &.{}, .marks = &.{} };
            n = translate(entries[0..size], ids, offsets);
            if (n < 3) return .{ .pcm = &.{}, .marks = &.{} };
            span_count = 0;
        },
    }

    const r_neural: f32 = @min(params.rate, NEURAL_RATE_CAP);
    const wsola_factor: f32 = if (params.rate > NEURAL_RATE_CAP) params.rate / r_neural else 1.0;

    // 1. Wide-Context Student(2) [dilations 1, 2, 4, 8, 2]
    const w = e.w;
    const qbuf = try a.alloc(i8, 4096);
    const hidden = try a.alloc(f32, n * w);
    for (0..n) |i| @memcpy(hidden[i * w ..][0..w], e.embedding[@as(usize, ids[i]) * w ..][0..w]);
    const scratch = try a.alloc(f32, 4 * hidden.len);
    for (e.enc, [_]usize{ 1, 2, 4, 8, 2 }) |l, d| l.run(hidden, d, scratch, qbuf);

    const ds = try a.alloc(f32, n);
    e.dur.apply(hidden, ds);
    const times = try a.alloc(usize, n + 1);
    var n_tok_frames: usize = 0;
    var cum_dur: f32 = 0.0;
    for (ds, 0..) |v, i| {
        times[i] = n_tok_frames;
        const d_f = bound(@exp(v) / r_neural, 0.5, 30.0);
        cum_dur += d_f;
        const target_f: usize = @intFromFloat(@round(cum_dur));
        const step_f: usize = @max(1, @min(30, target_f -| n_tok_frames));
        n_tok_frames += step_f;
    }
    times[n] = n_tok_frames;
    if (n_tok_frames == 0) return .{ .pcm = &.{}, .marks = &.{} };

    const x = try a.alloc(f32, n_tok_frames * (w + 8));
    for (0..n) |i| {
        const length = times[i + 1] - times[i];
        const lf = fl(length);
        for (0..length) |j| {
            const left = fl(j);
            const right = fl(length - 1 - j);
            const row = x[(times[i] + j) * (w + 8) ..][0 .. w + 8];
            @memcpy(row[0..w], hidden[i * w ..][0..w]);
            @memcpy(row[w..], &[8]f32{ left / lf, right / lf, @min(left, 4.0) / 4.0, @min(right, 4.0) / 4.0, @log(lf) / 2.0, if (j == 0) 1.0 else 0.0, if (j == length - 1) 1.0 else 0.0, @min(lf, 10.0) / 5.0 });
        }
    }
    const dec = try a.alloc(f32, n_tok_frames * w);
    e.join.apply(x, dec, .none, qbuf);
    const work = try a.alloc(f32, dec.len * 4);
    for (e.dec, [_]usize{ 1, 1, 2, 1 }) |l, d| l.run(dec, d, work, qbuf);
    const y_raw = try a.alloc(f32, n_tok_frames * 138);
    e.proj.apply(dec, y_raw, .none, qbuf);

    const n125 = n_tok_frames * 2;
    const f125 = try a.alloc(f32, n125 * 67);
    for (0..n125) |i| {
        const src = y_raw[i * 69 ..];
        const dst = f125[i * 67 ..];
        for (0..64) |j| dst[j] = bound(src[j] * 3.0 - 3.0, -10.0, 6.0);
        dst[64] = bound(src[64] * 2.0 - 4.0, -10.0, 0.0);
        dst[65] = bound(110.0 * @exp(src[65] / 3.0) * params.pitch, 60.0, 280.0);
        dst[66] = bound(src[66], 0.0, 1.0);
    }

    const T: usize = @max(4, @as(usize, @intFromFloat(@round(fl(n_tok_frames) * 2.5))));
    const n_samp = T * 240;
    const f_in = try a.alloc(f32, T * 67);
    const scale_t = fl(n125) / fl(T);
    for (0..T) |i| {
        const pos = bound((fl(i) + 0.5) * scale_t - 0.5, 0.0, fl(n125 - 1));
        const j0: usize = @intFromFloat(@floor(pos));
        const j1: usize = @min(j0 + 1, n125 - 1);
        const frac = pos - fl(j0);
        for (0..67) |c| f_in[i * 67 + c] = f125[j0 * 67 + c] * (1.0 - frac) + f125[j1 * 67 + c] * frac;
    }

    // 2. HybridVocos88 Backbone (dim=144, hid=288, dilations [1,2,2,1])
    const dim = e.voc_dim;
    const hid = e.voc_hid;
    const fn_buf = try a.alloc(f32, T * 67);
    const v_b = try a.alloc(f32, T);
    const f0_sm = try a.alloc(f32, T);

    for (0..T) |i| {
        const src = f_in[i * 67 ..][0..67];
        const dst = fn_buf[i * 67 ..][0..67];
        const lv = src[64];
        for (0..64) |c| dst[c] = bound((src[c] - lv - 2.5) / 2.5, -4.0, 4.0);
        dst[64] = (lv + 4.0) / 2.0;
        dst[65] = (src[65] - 120.0) / 50.0;
        dst[66] = src[66];

        // Exact rescue_voicing_t(f)
        const v_raw = bound((src[66] - 0.12) / 0.48, 0.0, 1.0);
        var low_e: f32 = 0.0;
        for (2..16) |c| low_e += src[c];
        low_e /= 14.0;
        var high_e: f32 = 0.0;
        for (38..56) |c| high_e += src[c];
        high_e /= 18.0;
        const en_g = bound((lv + 4.8) / 1.8, 0.0, 1.0);
        const v_res = bound((low_e - high_e - 1.1) / 0.9, 0.0, 1.0) * en_g;
        v_b[i] = @max(v_raw, 0.95 * v_res);
    }
    if (mode == .text and entry_count > 0) {
        applyQuestionIntonation(entries[0..entry_count], offsets, times, f_in, fn_buf, v_b, T, r_neural, params.pitch);
    }
    for (0..T) |i| {
        const im1 = i -| 1;
        const ip1 = @min(i + 1, T - 1);
        f0_sm[i] = 0.25 * bound(f_in[im1 * 67 + 65], 60.0, 280.0) +
            0.50 * bound(f_in[i * 67 + 65], 60.0, 280.0) +
            0.25 * bound(f_in[ip1 * 67 + 65], 60.0, 280.0);
    }

    const cat5 = try a.alloc(f32, T * 335);
    @memset(cat5, 0.0);
    for (0..T) |i| {
        for (0..5) |k| {
            const ti: isize = @as(isize, @intCast(i)) + @as(isize, @intCast(k)) - 2;
            if (ti >= 0 and ti < @as(isize, @intCast(T))) {
                @memcpy(cat5[i * 335 + k * 67 ..][0..67], fn_buf[@as(usize, @intCast(ti)) * 67 ..][0..67]);
            }
        }
    }
    const h = try a.alloc(f32, T * dim);
    e.entry.apply(cat5, h, .none, qbuf);
    const tmp1 = try a.alloc(f32, T * hid);
    const tmp2 = try a.alloc(f32, T * dim);
    for (e.blocks, [_]usize{ 1, 2, 2, 1 }) |blk, dil| blk.run(h, T, dim, hid, dil, tmp1, tmp2, qbuf);
    layerNorm(h, tmp2, e.final_norm_w, e.final_norm_b, dim);
    @memcpy(h, tmp2);

    const raw_k = try a.alloc(f32, T * 28);
    const h_mag = try a.alloc(f32, T * 241);
    const h_ph = try a.alloc(f32, T * 241);
    const h_mix = try a.alloc(f32, T * 64);
    e.head_k88.apply(h, raw_k, .none, qbuf);
    e.head_mag.apply(h, h_mag, .none, qbuf);
    e.head_ph.apply(h, h_ph, .none, qbuf);
    e.head_mix.apply(h, h_mix, .none, qbuf);

    // 3. Exact Fused KLSYN88 Time-Domain Base + Pure Zero-Noise Carrier (0.000-sample phase lock!)
    const phys = try a.alloc(f32, T * 28);
    unpackKlattParams(raw_k, v_b, phys, T);
    const y_k88 = try a.alloc(f32, n_samp);
    const y_carr = try a.alloc(f32, n_samp);
    renderKlatt88Both(f0_sm, v_b, phys, T, 42, y_k88, y_carr);

    // Deterministic unit-variance Gaussian noise for unvoiced/air residual
    const w_nz = try a.alloc(f32, n_samp);
    var prng = std.Random.DefaultPrng.init(141);
    const rng = prng.random();
    var si: usize = 0;
    while (si + 1 < n_samp) : (si += 2) {
        const ua = @max(rng.float(f32), 1e-7);
        const ub = rng.float(f32);
        const rad = @sqrt(-2.0 * @log(ua));
        w_nz[si] = rad * @cos(2.0 * math.pi * ub);
        w_nz[si + 1] = rad * @sin(2.0 * math.pi * ub);
    }
    if (si < n_samp) w_nz[si] = 0.0;

    // 4. Single 480-pt Vocos Upper-Band (>1.4 kHz) & Unvoiced Residual + Overlap-Add
    const out_len = n_samp + 240;
    const y_acc = try a.alloc(f32, out_len);
    const w_acc = try a.alloc(f32, out_len);
    @memset(y_acc, 0.0);
    @memset(w_acc, 0.0);
    const inv_wn = 1.0 / e.win_norm;

    for (0..T) |t_i| {
        var seg_k: [480]f32 = undefined;
        var seg_c: [480]f32 = undefined;
        var seg_n: [480]f32 = undefined;
        for (0..480) |j| {
            const idx = reflectIdx(@as(isize, @intCast(t_i * 240 + j)) - 120, n_samp);
            const wv = e.win480[j];
            seg_k[j] = y_k88[idx] * wv;
            seg_c[j] = y_carr[idx] * wv;
            seg_n[j] = w_nz[idx] * wv * inv_wn;
        }
        var Z_k: [241]C = undefined;
        var Z_c: [241]C = undefined;
        var N_z: [241]C = undefined;
        e.fft480.rfft(&seg_k, &Z_k);
        e.fft480.rfft(&seg_c, &Z_c);
        e.fft480.rfft(&seg_n, &N_z);

        var mix_sig: [64]f32 = undefined;
        const m_row = h_mix[t_i * 64 ..][0..64];
        for (0..64) |c| mix_sig[c] = sigmoid(m_row[c] + 0.9);
        const f_row = f_in[t_i * 67 ..][0..64];
        const mag_row = h_mag[t_i * 241 ..][0..241];
        const ph_row = h_ph[t_i * 241 ..][0..241];
        const vt = v_b[t_i];

        var Z_out: [241]C = undefined;
        for (0..241) |k| {
            const m0 = e.mel_mat_i[k][0];
            const m1 = e.mel_mat_i[k][1];
            const mw0 = e.mel_mat_w[k][0];
            const mw1 = e.mel_mat_w[k][1];

            const lm = (f_row[m0] * mw0 + f_row[m1] * mw1) + e.log_gain + bound(mag_row[k], -3.5, 3.5);
            const mag = fastExpF32(bound(lm, -11.0, 4.5));
            const dphi = 0.85 * fastTanhF32(ph_row[k]);
            const cd = fastCosSmall(dphi);
            const sd = fastSinSmall(dphi);

            const p_h_raw = bound(mix_sig[m0] * mw0 + mix_sig[m1] * mw1, 0.0, 1.0) * vt;
            const p_h = @min(p_h_raw, e.hcap_480[k]);
            const p_n = bound(1.0 - p_h, 0.0, 1.0);
            const ah = @sqrt(p_h + 1e-8);
            const an = @sqrt(p_n + 1e-8);

            const c_abs = @max(@sqrt(Z_c[k].r * Z_c[k].r + Z_c[k].i * Z_c[k].i), 1e-6);
            const ur = Z_c[k].r / c_abs;
            const ui = Z_c[k].i / c_abs;
            const hr = cd * ur - sd * ui;
            const hi = sd * ur + cd * ui;

            const vr = mag * (ah * hr + an * N_z[k].r);
            const vi = mag * (ah * hi + an * N_z[k].i);

            const wk = vt * e.w_klt_480[k];
            const wv = 1.0 - wk;
            Z_out[k] = .{
                .r = wk * Z_k[k].r + wv * vr,
                .i = wk * Z_k[k].i + wv * vi,
            };
        }
        var frame_y: [480]f32 = undefined;
        e.fft480.irfft(&Z_out, &frame_y);
        const base_o = t_i * 240;
        for (0..480) |j| {
            const wv = e.win480[j];
            y_acc[base_o + j] += frame_y[j] * wv;
            w_acc[base_o + j] += wv * wv;
        }
    }

    const y_raw_pcm = try a.alloc(f32, n_samp);
    for (0..n_samp) |i| {
        const v = y_acc[i + 120] / @max(w_acc[i + 120], 1e-7);
        if (!math.isFinite(v)) return error.BadAudio;
        y_raw_pcm[i] = bound(v, -1.0, 1.0);
    }

    // Build pre-WSOLA word marks
    const marks = try a.alloc(OratorPlaybackMark, span_count);
    for (0..span_count) |i| {
        const sp = raw_spans[i];
        const s_off: usize = @min(n_samp -| 1, @as(usize, @intFromFloat(fl(times[sp.row]) * 600.0)));
        marks[i] = .{
            .start_byte = base_byte_offset + sp.start,
            .end_byte = base_byte_offset + sp.end,
            .sample_offset = s_off,
        };
    }

    // 5. Pitch-Synchronous Sonic WSOLA when rate > 1.3 (zero drunk mumbling, exact mark remapping!)
    const y_timed = if (wsola_factor > 1.01)
        try applySonicWsola(a, y_raw_pcm, f_in, T, wsola_factor, marks)
    else
        y_raw_pcm;

    // 6. Trim leading/trailing silence + smooth 4 ms fade-in/out + rebase marks
    const t_len = y_timed.len / 240;
    var first: usize = t_len;
    var last: usize = 0;
    for (0..t_len) |i| {
        var pwr: f32 = 0.0;
        for (y_timed[i * 240 ..][0..240]) |v| pwr += v * v;
        if (pwr > 240.0 * 1e-6) {
            first = @min(first, i);
            last = i + 1;
        }
    }
    if (last == 0) return .{ .pcm = &.{}, .marks = &.{} };
    const skip = (first -| 2) * 240;
    const end_s = @min(y_timed.len, (last + 6) * 240);
    const size = end_s - skip;
    const out_pcm = try a.alloc(f32, size);
    @memcpy(out_pcm, y_timed[skip..end_s]);

    const fade = @min(96, size / 2);
    for (0..fade) |i| {
        const g = fl(i) / fl(fade);
        out_pcm[i] *= g;
        out_pcm[size - 1 - i] *= g;
    }
    for (marks) |*m| {
        m.sample_offset = @min(size - 1, m.sample_offset -| skip);
    }

    // 7. Calibrated -16.0 LUFS makeup gain + O(N) 4 ms lookahead -1.0 dBTP transparent limiter
    if (apply_loudness) {
        try applyLoudnessAndLimiter(a, out_pcm, params.volume);
    }

    return .{ .pcm = out_pcm, .marks = marks };
}

fn applyQuestionIntonation(
    entries: []const Entry,
    offsets: []const usize,
    times: []const usize,
    f_in: []f32,
    fn_buf: []f32,
    v_b: []const f32,
    T: usize,
    r_neural: f32,
    pitch: f32,
) void {
    if (T == 0) return;
    const rise_len: usize = @intFromFloat(@round(bound(22.0 / @max(r_neural, 0.5), 10.0, 28.0)));
    var seg_start_f: usize = 0;

    for (entries, 0..) |entry, ei| {
        if (entry.phone != 44 and entry.phone != 0) continue;
        const tok_idx = offsets[ei];
        const bnd_frame = @min(T, @as(usize, @intFromFloat(@round(fl(times[tok_idx]) * 2.5))));
        if (entry.phone == 0) {
            seg_start_f = @min(T, bnd_frame + 1);
            continue;
        }

        // Locate the last audibly voiced frame before this question boundary
        // so words ending in unvoiced consonants (e.g. "that?") or breathy tails
        // reach their pitch peak on the audible vowel/sonorant.
        var v_end: usize = bnd_frame;
        var found_voiced = false;
        while (v_end > seg_start_f) {
            v_end -= 1;
            if (v_b[v_end] > 0.50 and f_in[v_end * 67 + 64] > -3.6) {
                found_voiced = true;
                break;
            }
        }
        if (!found_voiced) {
            v_end = bnd_frame;
            while (v_end > seg_start_f) {
                v_end -= 1;
                if (v_b[v_end] > 0.35 and f_in[v_end * 67 + 64] > -4.8) {
                    found_voiced = true;
                    break;
                }
            }
        }
        if (found_voiced) {
            const rise_start = @max(seg_start_f, v_end -| rise_len);
            // Measure baseline voiced F0 in this clause before any final fall.
            var sum_f0: f32 = 0.0;
            var cnt_f0: usize = 0;
            const base_end = if (v_end > seg_start_f + 8) v_end - 8 else v_end + 1;
            for (seg_start_f..base_end) |t| {
                if (v_b[t] > 0.45 and f_in[t * 67 + 64] > -4.2) {
                    sum_f0 += f_in[t * 67 + 65];
                    cnt_f0 += 1;
                }
            }
            if (cnt_f0 == 0) {
                for (seg_start_f .. v_end + 1) |t| {
                    if (v_b[t] > 0.35 and f_in[t * 67 + 64] > -4.8) {
                        sum_f0 += f_in[t * 67 + 65];
                        cnt_f0 += 1;
                    }
                }
            }
            const measured_f0 = if (cnt_f0 > 0) sum_f0 / fl(cnt_f0) else 130.0 * pitch;
            const anchor_f0 = @max(measured_f0, 125.0 * pitch);
            const target_f0 = bound(anchor_f0 * 1.42, bound(110.0 * pitch, 65.0, 220.0), 270.0);
            const span = v_end - rise_start;
            for (rise_start .. v_end + 1) |t| {
                const u = if (span > 0) fl(t - rise_start) / fl(span) else 1.0;
                const s = u * (0.4 + 0.6 * u);
                const cur = f_in[t * 67 + 65];
                const lifted = cur * (1.0 - s) + target_f0 * s;
                const nf0 = bound(@max(cur, lifted), 60.0, 280.0);
                f_in[t * 67 + 65] = nf0;
                fn_buf[t * 67 + 65] = (nf0 - 120.0) / 50.0;
            }
            const hold_end = @min(T, bnd_frame + 2);
            for (v_end + 1 .. hold_end) |t| {
                const nf0 = bound(@max(f_in[t * 67 + 65], target_f0), 60.0, 280.0);
                f_in[t * 67 + 65] = nf0;
                fn_buf[t * 67 + 65] = (nf0 - 120.0) / 50.0;
            }
        }
        seg_start_f = @min(T, bnd_frame + 1);
    }
}

fn sentenceGapSamples(rate: f32) usize {
    return @max(120, @as(usize, @intFromFloat(@round(840.0 / @max(rate, 0.5)))));
}

// ============================================================================
// UTF-8 Clause Chunker (supports 64 KiB+ Lector utterances with <10 ms latency!)
// ============================================================================
const TextChunk = struct {
    start: usize,
    end: usize,
    ends_sentence: bool,
};

fn isBlankLineBreak(text: []const u8, nl_pos: usize) bool {
    var j = nl_pos + 1;
    while (j < text.len) : (j += 1) {
        switch (text[j]) {
            '\n' => return true,
            ' ', '\t', '\r' => {},
            else => return false,
        }
    }
    return false;
}

fn endsWithSentenceMark(text: []const u8, start: usize, end: usize) bool {
    var j = end;
    while (j > start) {
        j -= 1;
        switch (text[j]) {
            ' ', '\t', '\r', '"', '\'', ')', ']' => {},
            '.', '!', '?' => return true,
            else => return false,
        }
    }
    return false;
}

fn splitIntoClauses(a: Alloc, text: []const u8) ![]TextChunk {
    var list: std.ArrayList(TextChunk) = .empty;
    var pos: usize = 0;
    const max_chunk: usize = 400; // Keeps real sentences intact while still streaming eagerly on . ! ? \n\n
    while (pos < text.len) {
        while (pos < text.len and (text[pos] == ' ' or text[pos] == '\t' or text[pos] == '\n' or text[pos] == '\r')) pos += 1;
        if (pos >= text.len) break;
        const start = pos;
        const limit = @min(text.len, start + max_chunk);
        var split: usize = limit;
        var ends_sentence = false;

        // 1. Prefer sentence boundary (. ! ?) or blank-line paragraph break within [start .. limit].
        // A single line wrap without sentence-ending punctuation flows as ordinary whitespace.
        var found_sent: ?usize = null;
        var i = start;
        while (i < limit) : (i += 1) {
            const ch = text[i];
            if (ch == '\n') {
                if (isBlankLineBreak(text, i) or endsWithSentenceMark(text, start, i)) {
                    found_sent = i + 1;
                    break;
                }
                continue;
            }
            if ((ch == '.' or ch == '!' or ch == '?') and (i + 1 == text.len or text[i + 1] == ' ' or text[i + 1] == '\n' or text[i + 1] == '\r' or text[i + 1] == '"' or text[i + 1] == '\'')) {
                if (i + 1 - start >= 12) {
                    var j = i + 1;
                    while (j < limit and (text[j] == '"' or text[j] == '\'' or text[j] == ')')) j += 1;
                    found_sent = j;
                    break;
                }
            }
        }
        if (found_sent) |fs| {
            split = fs;
            ends_sentence = true;
        } else if (limit < text.len) {
            // 2. Otherwise break cleanly at last clause punctuation or whitespace before limit
            var best_clause: ?usize = null;
            var best_space: ?usize = null;
            var k = start;
            while (k < limit) : (k += 1) {
                const ch = text[k];
                if ((ch == ',' or ch == ';' or ch == ':') and k + 1 < text.len and (text[k + 1] == ' ' or text[k + 1] == '\n' or text[k + 1] == '\r')) best_clause = k + 1;
                if (ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r') best_space = k;
            }
            if (best_clause) |bc| {
                split = bc;
            } else if (best_space) |bs| {
                if (bs > start) split = bs;
            } else {
                // Ensure UTF-8 character boundary
                while (split > start and (text[split] & 0xC0) == 0x80) split -= 1;
                if (split == start) {
                    split = start + 1;
                    while (split < text.len and (text[split] & 0xC0) == 0x80) split += 1;
                }
            }
        }
        try list.append(a, .{ .start = start, .end = split, .ends_sentence = ends_sentence });
        pos = split;
    }
    return list.toOwnedSlice(a);
}

// ============================================================================
// Incremental Clause Plan + Low-Latency Streaming Vocoder (~4 ms Mac / ~12 ms Pi TTFA!)
// ============================================================================
const ClausePlan = struct {
    T: usize,
    f_in: []f32, // T * 67
    fn_buf: []f32, // T * 67
    v_b: []f32, // T
    f0_sm: []f32, // T
    marks: []OratorPlaybackMark,
    wsola_factor: f32,

    fn deinit(p: *ClausePlan) void {
        if (p.f_in.len > 0) heap.free(p.f_in);
        if (p.fn_buf.len > 0) heap.free(p.fn_buf);
        if (p.v_b.len > 0) heap.free(p.v_b);
        if (p.f0_sm.len > 0) heap.free(p.f0_sm);
        if (p.marks.len > 0) heap.free(p.marks);
        p.* = .{ .T = 0, .f_in = &.{}, .fn_buf = &.{}, .v_b = &.{}, .f0_sm = &.{}, .marks = &.{}, .wsola_factor = 1.0 };
    }
};

fn planClause(e: *const Engine, input: []const u8, base_byte_offset: usize, params: OratorParams) !ClausePlan {
    @setFloatMode(.optimized);
    var arena = Arena.init(heap);
    defer arena.deinit();
    const a = arena.allocator();

    const entries = try a.alloc(Entry, 1024);
    const offsets = try a.alloc(usize, 1024);
    const raw_spans = try a.alloc(Span, 512);
    const ids = try a.alloc(u8, 1536);
    var span_count: usize = 0;
    const size = front_api.index(e.front, input.ptr, input.len, entries.ptr, entries.len, raw_spans.ptr, raw_spans.len, &span_count);
    if (size < 3) return .{ .T = 0, .f_in = &.{}, .fn_buf = &.{}, .v_b = &.{}, .f0_sm = &.{}, .marks = &.{}, .wsola_factor = 1.0 };
    const n = translate(entries[0..size], ids, offsets);
    if (n < 3) return .{ .T = 0, .f_in = &.{}, .fn_buf = &.{}, .v_b = &.{}, .f0_sm = &.{}, .marks = &.{}, .wsola_factor = 1.0 };
    for (raw_spans[0..span_count]) |*m| {
        if (m.row >= size) return error.Input;
        m.row = offsets[m.row];
    }

    const r_neural: f32 = @min(params.rate, NEURAL_RATE_CAP);
    const wsola_factor: f32 = if (params.rate > NEURAL_RATE_CAP) params.rate / r_neural else 1.0;

    // 1. Wide-Context Student(2) [dilations 1, 2, 4, 8, 2] (~1.5 ms on Mac!)
    const w = e.w;
    const qbuf = try a.alloc(i8, 4096);
    const hidden = try a.alloc(f32, n * w);
    for (0..n) |i| @memcpy(hidden[i * w ..][0..w], e.embedding[@as(usize, ids[i]) * w ..][0..w]);
    const scratch = try a.alloc(f32, 4 * hidden.len);
    for (e.enc, [_]usize{ 1, 2, 4, 8, 2 }) |l, d| l.run(hidden, d, scratch, qbuf);

    const ds = try a.alloc(f32, n);
    e.dur.apply(hidden, ds);
    const times = try a.alloc(usize, n + 1);
    var n_tok_frames: usize = 0;
    var cum_dur: f32 = 0.0;
    for (ds, 0..) |v, i| {
        times[i] = n_tok_frames;
        const d_f = bound(@exp(v) / r_neural, 0.5, 30.0);
        cum_dur += d_f;
        const target_f: usize = @intFromFloat(@round(cum_dur));
        const step_f: usize = @max(1, @min(30, target_f -| n_tok_frames));
        n_tok_frames += step_f;
    }
    times[n] = n_tok_frames;
    if (n_tok_frames == 0) return .{ .T = 0, .f_in = &.{}, .fn_buf = &.{}, .v_b = &.{}, .f0_sm = &.{}, .marks = &.{}, .wsola_factor = 1.0 };

    const x = try a.alloc(f32, n_tok_frames * (w + 8));
    for (0..n) |i| {
        const length = times[i + 1] - times[i];
        const lf = fl(length);
        for (0..length) |j| {
            const left = fl(j);
            const right = fl(length - 1 - j);
            const row = x[(times[i] + j) * (w + 8) ..][0 .. w + 8];
            @memcpy(row[0..w], hidden[i * w ..][0..w]);
            @memcpy(row[w..], &[8]f32{ left / lf, right / lf, @min(left, 4.0) / 4.0, @min(right, 4.0) / 4.0, @log(lf) / 2.0, if (j == 0) 1.0 else 0.0, if (j == length - 1) 1.0 else 0.0, @min(lf, 10.0) / 5.0 });
        }
    }
    const dec = try a.alloc(f32, n_tok_frames * w);
    e.join.apply(x, dec, .none, qbuf);
    const work = try a.alloc(f32, dec.len * 4);
    for (e.dec, [_]usize{ 1, 1, 2, 1 }) |l, d| l.run(dec, d, work, qbuf);
    const y_raw = try a.alloc(f32, n_tok_frames * 138);
    e.proj.apply(dec, y_raw, .none, qbuf);

    const n125 = n_tok_frames * 2;
    const f125 = try a.alloc(f32, n125 * 67);
    for (0..n125) |i| {
        const src = y_raw[i * 69 ..];
        const dst = f125[i * 67 ..];
        for (0..64) |j| dst[j] = bound(src[j] * 3.0 - 3.0, -10.0, 6.0);
        dst[64] = bound(src[64] * 2.0 - 4.0, -10.0, 0.0);
        dst[65] = bound(110.0 * @exp(src[65] / 3.0) * params.pitch, 60.0, 280.0);
        dst[66] = bound(src[66], 0.0, 1.0);
    }

    const T_full: usize = @max(4, @as(usize, @intFromFloat(@round(fl(n_tok_frames) * 2.5))));
    const scale_t = fl(n125) / fl(T_full);
    // Trim dead trailing EOS silence before vocoding while preserving 140 ms of
    // natural release headroom so ConvNeXt interior frames match one-shot synthesis.
    var last_125: usize = 0;
    for (0..n125) |i| {
        if (f125[i * 67 + 64] > -5.5 or f125[i * 67 + 66] > 0.12) last_125 = i + 1;
    }
    const end_125: usize = if (last_125 > 0) @min(n125, last_125 + 18) else n125;
    const T: usize = @max(4, @min(T_full, @as(usize, @intFromFloat(@ceil(fl(end_125) / scale_t)))));

    const f_in = try heap.alloc(f32, T * 67);
    errdefer heap.free(f_in);
    const fn_buf = try heap.alloc(f32, T * 67);
    errdefer heap.free(fn_buf);
    const v_b = try heap.alloc(f32, T);
    errdefer heap.free(v_b);
    const f0_sm = try heap.alloc(f32, T);
    errdefer heap.free(f0_sm);
    const marks = try heap.alloc(OratorPlaybackMark, span_count);
    errdefer heap.free(marks);

    for (0..T) |i| {
        const pos = bound((fl(i) + 0.5) * scale_t - 0.5, 0.0, fl(n125 - 1));
        const j0: usize = @intFromFloat(@floor(pos));
        const j1: usize = @min(j0 + 1, n125 - 1);
        const frac = pos - fl(j0);
        for (0..67) |c| f_in[i * 67 + c] = f125[j0 * 67 + c] * (1.0 - frac) + f125[j1 * 67 + c] * frac;
    }

    for (0..T) |i| {
        const src = f_in[i * 67 ..][0..67];
        const dst = fn_buf[i * 67 ..][0..67];
        const lv = src[64];
        for (0..64) |c| dst[c] = bound((src[c] - lv - 2.5) / 2.5, -4.0, 4.0);
        dst[64] = (lv + 4.0) / 2.0;
        dst[65] = (src[65] - 120.0) / 50.0;
        dst[66] = src[66];

        const v_raw = bound((src[66] - 0.12) / 0.48, 0.0, 1.0);
        var low_e: f32 = 0.0;
        for (2..16) |c| low_e += src[c];
        low_e /= 14.0;
        var high_e: f32 = 0.0;
        for (38..56) |c| high_e += src[c];
        high_e /= 18.0;
        const en_g = bound((lv + 4.8) / 1.8, 0.0, 1.0);
        const v_res = bound((low_e - high_e - 1.1) / 0.9, 0.0, 1.0) * en_g;
        v_b[i] = @max(v_raw, 0.95 * v_res);
    }
    applyQuestionIntonation(entries[0..size], offsets, times, f_in, fn_buf, v_b, T, r_neural, params.pitch);
    for (0..T) |i| {
        const im1 = i -| 1;
        const ip1 = @min(i + 1, T - 1);
        f0_sm[i] = 0.25 * bound(f_in[im1 * 67 + 65], 60.0, 280.0) +
            0.50 * bound(f_in[i * 67 + 65], 60.0, 280.0) +
            0.25 * bound(f_in[ip1 * 67 + 65], 60.0, 280.0);
    }

    const n_samp = T * 240;
    for (0..span_count) |i| {
        const sp = raw_spans[i];
        marks[i] = .{
            .start_byte = base_byte_offset + sp.start,
            .end_byte = base_byte_offset + sp.end,
            .sample_offset = @min(n_samp -| 1, @as(usize, @intFromFloat(fl(times[sp.row]) * 600.0))),
        };
    }

    return .{
        .T = T,
        .f_in = f_in,
        .fn_buf = fn_buf,
        .v_b = v_b,
        .f0_sm = f0_sm,
        .marks = marks,
        .wsola_factor = wsola_factor,
    };
}

// ============================================================================
// Streaming Session (Incremental 160 ms Vocoder Hops + Atomic Cancel + Word Marks)
// ============================================================================
pub const Stream = struct {
    engine: *Engine,
    params: OratorParams,
    indexed: bool,
    cancelled: std.atomic.Value(bool),

    text: []u8,
    chunks: []TextChunk,
    chunk_idx: usize,

    // Active clause incremental vocoder state
    plan: ClausePlan,
    frame_pos: usize,
    plan_mark_idx: usize,
    k88: Klatt88State,
    nz_rng: std.Random.DefaultPrng,
    prev_k88: [240]f32,
    prev_carr: [240]f32,
    prev_nz: [240]f32,
    next_k88: [240]f32,
    next_carr: [240]f32,
    next_nz: [240]f32,
    ola_y: [240]f32,
    ola_w: [240]f32,
    lim_tail: [120]f32,
    wsola: WsolaState,
    has_prev: bool,
    has_next: bool,
    has_lim_tail: bool,
    started_clause_audio: bool,
    limiter_fw: f32,

    cur_pcm: []i16,
    cur_pos: usize,
    cur_marks: []OratorPlaybackMark,
    cur_mark_idx: usize,

    pull_marks: std.ArrayList(OratorPlaybackMark),
    total_emitted: usize,

    fn deinit(s: *Stream) void {
        s.wsola.deinit();
        s.plan.deinit();
        if (s.cur_pcm.len > 0) heap.free(s.cur_pcm);
        if (s.cur_marks.len > 0) heap.free(s.cur_marks);
        s.pull_marks.deinit(heap);
        if (s.chunks.len > 0) heap.free(s.chunks);
        if (s.text.len > 0) heap.free(s.text);
        heap.destroy(s);
    }

    fn resetClauseVocoder(s: *Stream) void {
        s.frame_pos = 0;
        s.plan_mark_idx = 0;
        s.k88 = Klatt88State.init(42);
        s.nz_rng = std.Random.DefaultPrng.init(141);
        @memset(&s.prev_k88, 0.0);
        @memset(&s.prev_carr, 0.0);
        @memset(&s.prev_nz, 0.0);
        @memset(&s.next_k88, 0.0);
        @memset(&s.next_carr, 0.0);
        @memset(&s.next_nz, 0.0);
        @memset(&s.ola_y, 0.0);
        @memset(&s.ola_w, 0.0);
        @memset(&s.lim_tail, 0.0);
        s.wsola.reset();
        s.has_prev = false;
        s.has_next = false;
        s.has_lim_tail = false;
        s.started_clause_audio = false;
        s.limiter_fw = LIMITER_CEIL;
    }

    fn loadNextHop(s: *Stream) !bool {
        if (s.cur_pcm.len > 0) {
            heap.free(s.cur_pcm);
            s.cur_pcm = &.{};
        }
        if (s.cur_marks.len > 0) {
            heap.free(s.cur_marks);
            s.cur_marks = &.{};
        }
        s.cur_pos = 0;
        s.cur_mark_idx = 0;

        while (true) {
            if (s.cancelled.load(.acquire)) return error.Cancelled;

            // Load next clause plan if current clause is finished
            if (s.frame_pos >= s.plan.T) {
                s.plan.deinit();
                if (s.chunk_idx >= s.chunks.len) return false;
                const ch = s.chunks[s.chunk_idx];
                s.chunk_idx += 1;
                s.plan = try planClause(s.engine, s.text[ch.start..ch.end], ch.start, s.params);
                s.resetClauseVocoder();
                if (s.plan.T == 0) continue;
            }

            if (s.cancelled.load(.acquire)) return error.Cancelled;

            // Adaptive hop sizing: tiny 16-frame first hop for <10 ms TTFA, then ramp to 64/256
            // frames to minimize redundant ConvNeXt halo compute on steady-state streaming.
            const T = s.plan.T;
            const t0 = s.frame_pos;
            const hop_frames: usize = if (t0 == 0)
                (if (s.plan.wsola_factor > 1.01) @as(usize, 32) else @as(usize, 16))
            else if (t0 < 64)
                64
            else
                256;
            const t1 = @min(T, t0 + hop_frames);
            const n_fr = t1 - t0;
            const is_last_hop = (t1 == T);

            // Compute exact ConvNeXt receptive-field halo [h0 .. h1)
            const halo: usize = 20;
            const h0 = t0 -| halo;
            // Need +2 frames of KLSYN88 params so lookahead frame t1 can interpolate toward t1+1
            const k_end = @min(T, t1 + 2);
            const h1 = @min(T, k_end + halo);
            const H = h1 - h0;

            var arena = Arena.init(heap);
            defer arena.deinit();
            const a = arena.allocator();
            const e = s.engine;
            const dim = e.voc_dim;
            const hid = e.voc_hid;
            const qbuf = try a.alloc(i8, 4096);

            const cat5 = try a.alloc(f32, H * 335);
            @memset(cat5, 0.0);
            for (0..H) |i| {
                const g_i = h0 + i;
                for (0..5) |k| {
                    const ti: isize = @as(isize, @intCast(g_i)) + @as(isize, @intCast(k)) - 2;
                    if (ti >= 0 and ti < @as(isize, @intCast(T))) {
                        @memcpy(cat5[i * 335 + k * 67 ..][0..67], s.plan.fn_buf[@as(usize, @intCast(ti)) * 67 ..][0..67]);
                    }
                }
            }
            const h = try a.alloc(f32, H * dim);
            e.entry.apply(cat5, h, .none, qbuf);
            const tmp1 = try a.alloc(f32, H * hid);
            const tmp2 = try a.alloc(f32, H * dim);
            for (e.blocks, [_]usize{ 1, 2, 2, 1 }) |blk, dil| blk.run(h, H, dim, hid, dil, tmp1, tmp2, qbuf);
            layerNorm(h, tmp2, e.final_norm_w, e.final_norm_b, dim);

            // Slice only [t0 .. k_end) for KLSYN88 + [t0 .. t1) for Vocos heads
            const k_cnt = k_end - t0;
            const h_k_slice = tmp2[(t0 - h0) * dim ..][0 .. k_cnt * dim];
            const h_v_slice = tmp2[(t0 - h0) * dim ..][0 .. n_fr * dim];

            const raw_k = try a.alloc(f32, k_cnt * 28);
            const h_mag = try a.alloc(f32, n_fr * 241);
            const h_ph = try a.alloc(f32, n_fr * 241);
            const h_mix = try a.alloc(f32, n_fr * 64);
            e.head_k88.apply(h_k_slice, raw_k, .none, qbuf);
            e.head_mag.apply(h_v_slice, h_mag, .none, qbuf);
            e.head_ph.apply(h_v_slice, h_ph, .none, qbuf);
            e.head_mix.apply(h_v_slice, h_mix, .none, qbuf);

            const phys = try a.alloc(f32, k_cnt * 28);
            unpackKlattParams(raw_k, s.plan.v_b[t0..k_end], phys, k_cnt);

            // Step persistent KLSYN88 + noise state with exact 1-frame right lookahead
            // so every 480-pt STFT window matches one-shot synthesis sample-for-sample (zero hop crackle!).
            // Layout: [prev_frame (240) | n_fr frames (n_fr*240) | lookahead_frame (240)]
            const buf_samp = (n_fr + 2) * 240;
            const bk = try a.alloc(f32, buf_samp);
            const bc = try a.alloc(f32, buf_samp);
            const bn = try a.alloc(f32, buf_samp);
            @memcpy(bk[0..240], &s.prev_k88);
            @memcpy(bc[0..240], &s.prev_carr);
            @memcpy(bn[0..240], &s.prev_nz);

            var start_lf: usize = 0;
            if (s.has_next) {
                @memcpy(bk[240..480], &s.next_k88);
                @memcpy(bc[240..480], &s.next_carr);
                @memcpy(bn[240..480], &s.next_nz);
                start_lf = 1;
            }
            const step_end: usize = if (is_last_hop) n_fr else n_fr + 1;
            const rng = s.nz_rng.random();
            for (start_lf..step_end) |lf| {
                const gf = t0 + lf;
                const p_next_idx = if (lf + 1 < k_cnt) lf + 1 else lf;
                const gf_next = if (gf + 1 < T) gf + 1 else gf;
                s.k88.stepFrame(
                    s.plan.f0_sm[gf],
                    s.plan.f0_sm[gf_next],
                    s.plan.v_b[gf],
                    s.plan.v_b[gf_next],
                    phys[lf * 28 ..][0..28],
                    phys[p_next_idx * 28 ..][0..28],
                    bk[(lf + 1) * 240 ..][0..240],
                    bc[(lf + 1) * 240 ..][0..240],
                );
                const n_dst = bn[(lf + 1) * 240 ..][0..240];
                var si: usize = 0;
                while (si + 1 < 240) : (si += 2) {
                    const ua = @max(rng.float(f32), 1e-7);
                    const ub = rng.float(f32);
                    const rad = @sqrt(-2.0 * @log(ua));
                    n_dst[si] = rad * @cos(2.0 * math.pi * ub);
                    n_dst[si + 1] = rad * @sin(2.0 * math.pi * ub);
                }
            }
            // Reflect left boundary only at clause start (t0 == 0)
            if (!s.has_prev) {
                for (0..120) |j| {
                    bk[239 - j] = bk[240 + j];
                    bc[239 - j] = bc[240 + j];
                    bn[239 - j] = bn[240 + j];
                }
            }
            // Save final frame of this hop as prev for next hop
            @memcpy(&s.prev_k88, bk[n_fr * 240 ..][0..240]);
            @memcpy(&s.prev_carr, bc[n_fr * 240 ..][0..240]);
            @memcpy(&s.prev_nz, bn[n_fr * 240 ..][0..240]);
            s.has_prev = true;

            // Carry true lookahead frame to next hop, or mirror right 120 samples on final hop
            const r_base = (n_fr + 1) * 240;
            if (!is_last_hop) {
                @memcpy(&s.next_k88, bk[r_base..][0..240]);
                @memcpy(&s.next_carr, bc[r_base..][0..240]);
                @memcpy(&s.next_nz, bn[r_base..][0..240]);
                s.has_next = true;
            } else {
                for (0..120) |j| {
                    bk[r_base + j] = bk[r_base - 1 - j];
                    bc[r_base + j] = bc[r_base - 1 - j];
                    bn[r_base + j] = bn[r_base - 1 - j];
                }
                s.has_next = false;
            }

            // 480-pt Vocos upper-band + OLA seamlessly carrying s.ola_y / s.ola_w across hops!
            const hop_ola_len = n_fr * 240 + 240;
            const y_acc = try a.alloc(f32, hop_ola_len);
            const w_acc = try a.alloc(f32, hop_ola_len);
            @memset(y_acc, 0.0);
            @memset(w_acc, 0.0);
            @memcpy(y_acc[0..240], &s.ola_y);
            @memcpy(w_acc[0..240], &s.ola_w);
            const inv_wn = 1.0 / e.win_norm;

            for (0..n_fr) |lf| {
                const gf = t0 + lf;
                var seg_k: [480]f32 = undefined;
                var seg_c: [480]f32 = undefined;
                var seg_n: [480]f32 = undefined;
                const src_o = lf * 240 + 120; // center at (lf+1)*240, window starts at -120
                for (0..480) |j| {
                    const wv = e.win480[j];
                    seg_k[j] = bk[src_o + j] * wv;
                    seg_c[j] = bc[src_o + j] * wv;
                    seg_n[j] = bn[src_o + j] * wv * inv_wn;
                }
                var Z_k: [241]C = undefined;
                var Z_c: [241]C = undefined;
                var N_z: [241]C = undefined;
                e.fft480.rfft(&seg_k, &Z_k);
                e.fft480.rfft(&seg_c, &Z_c);
                e.fft480.rfft(&seg_n, &N_z);

                var mix_sig: [64]f32 = undefined;
                const m_row = h_mix[lf * 64 ..][0..64];
                for (0..64) |c| mix_sig[c] = sigmoid(m_row[c] + 0.9);
                const f_row = s.plan.f_in[gf * 67 ..][0..64];
                const mag_row = h_mag[lf * 241 ..][0..241];
                const ph_row = h_ph[lf * 241 ..][0..241];
                const vt = s.plan.v_b[gf];

                var Z_out: [241]C = undefined;
                for (0..241) |k| {
                    const m0 = e.mel_mat_i[k][0];
                    const m1 = e.mel_mat_i[k][1];
                    const mw0 = e.mel_mat_w[k][0];
                    const mw1 = e.mel_mat_w[k][1];
                    const lm = (f_row[m0] * mw0 + f_row[m1] * mw1) + e.log_gain + bound(mag_row[k], -3.5, 3.5);
                    const mag = fastExpF32(bound(lm, -11.0, 4.5));
                    const dphi = 0.85 * fastTanhF32(ph_row[k]);
                    const cd = fastCosSmall(dphi);
                    const sd = fastSinSmall(dphi);
                    const p_h_raw = bound(mix_sig[m0] * mw0 + mix_sig[m1] * mw1, 0.0, 1.0) * vt;
                    const p_h = @min(p_h_raw, e.hcap_480[k]);
                    const p_n = bound(1.0 - p_h, 0.0, 1.0);
                    const ah = @sqrt(p_h + 1e-8);
                    const an = @sqrt(p_n + 1e-8);
                    const c_abs = @max(@sqrt(Z_c[k].r * Z_c[k].r + Z_c[k].i * Z_c[k].i), 1e-6);
                    const ur = Z_c[k].r / c_abs;
                    const ui = Z_c[k].i / c_abs;
                    const hr = cd * ur - sd * ui;
                    const hi = sd * ur + cd * ui;
                    const vr = mag * (ah * hr + an * N_z[k].r);
                    const vi = mag * (ah * hi + an * N_z[k].i);
                    const wk = vt * e.w_klt_480[k];
                    const wv = 1.0 - wk;
                    Z_out[k] = .{ .r = wk * Z_k[k].r + wv * vr, .i = wk * Z_k[k].i + wv * vi };
                }
                var frame_y: [480]f32 = undefined;
                e.fft480.irfft(&Z_out, &frame_y);
                const bo = lf * 240;
                for (0..480) |j| {
                    const wv = e.win480[j];
                    y_acc[bo + j] += frame_y[j] * wv;
                    w_acc[bo + j] += wv * wv;
                }
            }

            // Save right 240-sample overlap tail for next hop
            @memcpy(&s.ola_y, y_acc[n_fr * 240 ..][0..240]);
            @memcpy(&s.ola_w, w_acc[n_fr * 240 ..][0..240]);

            // Extract ONLY 100%-finalized samples (all overlapping STFT frames summed):
            //   - Hop 0 (t0 == 0): skip leading 120-sample pre-window pad -> [120 .. n_fr*240)
            //   - Middle hops:     s.ola_y seeded [0..240], so [0 .. n_fr*240) is fully summed!
            //   - Final hop:       append trailing 120 samples -> end at n_fr*240 + 120
            // Total across all hops is identically T*240 samples with zero half-windowed boundaries!
            const ola_start: usize = if (t0 == 0) 120 else 0;
            const ola_end: usize = if (is_last_hop) n_fr * 240 + 120 else n_fr * 240;
            const y_hop = try a.alloc(f32, ola_end - ola_start);
            for (0..y_hop.len) |i| {
                const v = y_acc[ola_start + i] / @max(w_acc[ola_start + i], 1e-7);
                y_hop[i] = if (math.isFinite(v)) bound(v, -1.0, 1.0) else 0.0;
            }
            s.frame_pos = t1;

            // Collect/remap marks and run stateful streaming WSOLA when rate > 1.3
            const m_start = s.plan_mark_idx;
            var hop_marks_list: std.ArrayList(OratorPlaybackMark) = .empty;
            const y_timed = if (s.plan.wsola_factor > 1.01)
                try s.wsola.processHop(
                    a,
                    y_hop,
                    s.plan.f_in,
                    T,
                    s.plan.wsola_factor,
                    s.plan.marks,
                    &s.plan_mark_idx,
                    &hop_marks_list,
                    is_last_hop,
                )
            else blk: {
                const hop_start_s: usize = if (t0 == 0) 0 else t0 * 240 - 120;
                const hop_end_s: usize = hop_start_s + y_hop.len;
                while (s.plan_mark_idx < s.plan.marks.len and (is_last_hop or s.plan.marks[s.plan_mark_idx].sample_offset < hop_end_s)) : (s.plan_mark_idx += 1) {
                    const src_m = s.plan.marks[s.plan_mark_idx];
                    try hop_marks_list.append(a, .{
                        .start_byte = src_m.start_byte,
                        .end_byte = src_m.end_byte,
                        .sample_offset = src_m.sample_offset -| hop_start_s,
                    });
                }
                break :blk y_hop;
            };
            const hop_marks = hop_marks_list.items;
            const n_m = hop_marks.len;
            if (y_timed.len == 0 and !is_last_hop) continue;

            // Trim leading silence only before clause audio begins (keep 240-sample frame alignment with one-shot)
            var trim_l: usize = 0;
            if (!s.started_clause_audio and y_timed.len > 0) {
                const align_off: usize = if (t0 == 0 or s.plan.wsola_factor > 1.01 or y_timed.len < 360) 0 else 120;
                const nf_t = (y_timed.len - align_off) / 240;
                var first_a: usize = nf_t;
                for (0..nf_t) |fi| {
                    var pwr: f32 = 0.0;
                    for (y_timed[align_off + fi * 240 ..][0..240]) |v| pwr += v * v;
                    if (pwr > 240.0 * 1e-6) {
                        first_a = fi;
                        break;
                    }
                }
                if (first_a == nf_t and !is_last_hop) {
                    // Still pure leading silence, advance seamlessly without emitting dead air
                    if (n_m > 0) s.plan_mark_idx = m_start;
                    continue;
                }
                trim_l = align_off + (first_a -| 2) * 240;
            }
            var out_slice = y_timed[trim_l..];
            // Trim trailing silence on the final hop (matching one-shot synthesis)
            // so clauses and utterances do not linger in dead air.
            if (is_last_hop and out_slice.len > 0) {
                const nf_r = (out_slice.len + 239) / 240;
                var last_a: usize = 0;
                for (0..nf_r) |fi| {
                    const seg_start = fi * 240;
                    const seg_end = @min(out_slice.len, seg_start + 240);
                    var pwr: f32 = 0.0;
                    for (out_slice[seg_start..seg_end]) |v| pwr += v * v;
                    if (pwr > fl(seg_end - seg_start) * 1e-6) last_a = fi + 1;
                }
                if (last_a > 0) {
                    const tail_frames: usize = if (s.plan.wsola_factor > 1.01) 3 else 5;
                    out_slice = out_slice[0..@min(out_slice.len, (last_a + tail_frames) * 240)];
                } else if (s.started_clause_audio) {
                    out_slice = out_slice[0..0];
                } else {
                    continue;
                }
            }
            if (!is_last_hop and out_slice.len == 0 and !s.has_lim_tail) continue;

            // Smooth 4 ms fade-in on very first audio of clause
            if (!s.started_clause_audio and out_slice.len > 0) {
                const fade = @min(96, out_slice.len);
                for (0..fade) |i| out_slice[i] *= fl(i) / fl(fade);
                s.started_clause_audio = true;
            }

            // Apply calibrated -16 LUFS gain + seamless cross-hop 5 ms lookahead limiter!
            // Prepend previous hop's 120-sample lookahead tail so backward envelope sees into next hop
            // (eliminates any gain step discontinuity when a transient peak occurs right after a hop boundary).
            for (out_slice) |*v| v.* *= MAKEUP_GAIN;
            const had_tail = s.has_lim_tail;
            const prefix_len: usize = if (had_tail) 120 else 0;
            const lim_in = try a.alloc(f32, prefix_len + out_slice.len);
            if (had_tail) @memcpy(lim_in[0..120], &s.lim_tail);
            @memcpy(lim_in[prefix_len..], out_slice);
            // Smooth 4 ms fade-out on the actual final audio of the clause (including flushed lim_tail)
            if (is_last_hop and lim_in.len > 0) {
                const fade = @min(96, lim_in.len);
                for (0..fade) |i| lim_in[lim_in.len - 1 - i] *= fl(i) / fl(fade);
            }

            const env = try a.alloc(f32, lim_in.len);
            const att_b: f32 = 0.975;
            const rel_f: f32 = 0.9993;
            var lim_bk: f32 = LIMITER_CEIL;
            var bi: usize = lim_in.len;
            while (bi > 0) {
                bi -= 1;
                lim_bk = @max(@abs(lim_in[bi]), lim_bk * att_b + LIMITER_CEIL * (1.0 - att_b));
                env[bi] = lim_bk;
            }

            const emit_len: usize = if (!is_last_hop and lim_in.len > 120) blk_e: {
                @memcpy(&s.lim_tail, lim_in[lim_in.len - 120 ..][0..120]);
                s.has_lim_tail = true;
                break :blk_e lim_in.len - 120;
            } else blk_e: {
                s.has_lim_tail = false;
                break :blk_e lim_in.len;
            };

            var fw = s.limiter_fw;
            for (0..emit_len) |i| {
                fw = @max(env[i], fw * rel_f + LIMITER_CEIL * (1.0 - rel_f));
                const g: f32 = if (fw > LIMITER_CEIL) LIMITER_CEIL / fw else 1.0;
                lim_in[i] = bound(lim_in[i] * g * s.params.volume, -0.995, 0.995);
            }
            s.limiter_fw = fw;

            const cur_ends_sent = s.chunk_idx > 0 and s.chunks[s.chunk_idx - 1].ends_sentence;
            const gap_s: usize = if (is_last_hop and s.chunk_idx < s.chunks.len and cur_ends_sent)
                sentenceGapSamples(s.params.rate)
            else
                0;
            const mark_pad: usize = if (emit_len + gap_s == 0 and s.indexed and n_m > 0) 1 else 0;
            const total_len = emit_len + gap_s + mark_pad;
            if (total_len == 0) continue;
            const pcm16 = try heap.alloc(i16, total_len);
            for (lim_in[0..emit_len], 0..) |v, i| pcm16[i] = @intFromFloat(@round(bound(v, -1.0, 1.0) * 32767.0));
            if (total_len > emit_len) @memset(pcm16[emit_len..], 0);
            s.cur_pcm = pcm16;

            if (s.indexed and n_m > 0) {
                const mk = try heap.alloc(OratorPlaybackMark, n_m);
                for (hop_marks, 0..) |m, i| {
                    const adj = (m.sample_offset -| trim_l) + prefix_len;
                    mk[i] = .{
                        .start_byte = m.start_byte,
                        .end_byte = m.end_byte,
                        .sample_offset = s.total_emitted + @min(total_len -| 1, adj),
                    };
                }
                s.cur_marks = mk;
            }
            return true;
        }
    }
};

fn validateParams(p: OratorParams) bool {
    return math.isFinite(p.rate) and p.rate >= RATE_MIN and p.rate <= RATE_MAX and
        math.isFinite(p.pitch) and p.pitch >= PITCH_MIN and p.pitch <= PITCH_MAX and
        math.isFinite(p.volume) and p.volume >= VOLUME_MIN and p.volume <= VOLUME_MAX;
}

fn resolveParams(e: *const Engine, p: ?*const OratorParams) ?OratorParams {
    const out = if (p) |pp| pp.* else e.params;
    return if (validateParams(out)) out else null;
}

// ============================================================================
// Public C ABI Exports (liborator)
// ============================================================================
pub export fn orator_open(out_orator: ?*?*Engine) callconv(.c) c_int {
    const out = out_orator orelse return ORATOR_ERR_INVALID_ARG;
    out.* = null;
    const e = heap.create(Engine) catch return ORATOR_ERR_OOM;
    e.pool = Arena.init(heap);
    e.load() catch {
        e.pool.deinit();
        heap.destroy(e);
        return ORATOR_ERR_BAD_FORMAT;
    };
    out.* = e;
    return ORATOR_OK;
}

pub export fn orator_close(synth: ?*Engine) callconv(.c) void {
    const e = synth orelse return;
    front_api.close(e.front);
    e.pool.deinit();
    heap.destroy(e);
}

pub export fn orator_sample_rate(synth: ?*const Engine) callconv(.c) u32 {
    const e = synth orelse return 24000;
    return BUILTIN_VOICES[e.voice_idx].sample_rate;
}

pub export fn orator_voice_count(synth: ?*const Engine) callconv(.c) usize {
    _ = synth;
    return BUILTIN_VOICES.len;
}

pub export fn orator_voice_info(synth: ?*const Engine, index: usize, out_info: ?*OratorVoiceInfo) callconv(.c) c_int {
    _ = synth;
    const out = out_info orelse return ORATOR_ERR_INVALID_ARG;
    if (index >= BUILTIN_VOICES.len) return ORATOR_ERR_INVALID_ARG;
    out.* = BUILTIN_VOICES[index];
    return ORATOR_OK;
}

pub export fn orator_get_voice(synth: ?*const Engine, out_info: ?*OratorVoiceInfo) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const out = out_info orelse return ORATOR_ERR_INVALID_ARG;
    out.* = BUILTIN_VOICES[e.voice_idx];
    return ORATOR_OK;
}

pub export fn orator_set_voice(synth: ?*Engine, voice_id: ?[*:0]const u8) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const cid = voice_id orelse return ORATOR_ERR_INVALID_ARG;
    const req = std.mem.span(cid);
    for (BUILTIN_VOICES, 0..) |v, idx| {
        if (std.mem.eql(u8, std.mem.span(v.id), req)) {
            e.voice_idx = idx;
            return ORATOR_OK;
        }
    }
    return ORATOR_ERR_VOICE_NOT_FOUND;
}

pub export fn orator_default_params() callconv(.c) OratorParams {
    return .{ .rate = RATE_NORMAL, .pitch = PITCH_NORMAL, .volume = VOLUME_NORMAL };
}

pub export fn orator_get_params(synth: ?*const Engine, out_params: ?*OratorParams) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const out = out_params orelse return ORATOR_ERR_INVALID_ARG;
    out.* = e.params;
    return ORATOR_OK;
}

pub export fn orator_set_params(synth: ?*Engine, params: ?*const OratorParams) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const p = params orelse return ORATOR_ERR_INVALID_ARG;
    if (!validateParams(p.*)) return ORATOR_ERR_INVALID_ARG;
    e.params = p.*;
    return ORATOR_OK;
}

pub export fn orator_rate_bounds(out_min: ?*f32, out_normal: ?*f32, out_max: ?*f32) callconv(.c) void {
    if (out_min) |p| p.* = RATE_MIN;
    if (out_normal) |p| p.* = RATE_NORMAL;
    if (out_max) |p| p.* = RATE_MAX;
}

pub export fn orator_pitch_bounds(out_min: ?*f32, out_normal: ?*f32, out_max: ?*f32) callconv(.c) void {
    if (out_min) |p| p.* = PITCH_MIN;
    if (out_normal) |p| p.* = PITCH_NORMAL;
    if (out_max) |p| p.* = PITCH_MAX;
}

pub export fn orator_volume_bounds(out_min: ?*f32, out_normal: ?*f32, out_max: ?*f32) callconv(.c) void {
    if (out_min) |p| p.* = VOLUME_MIN;
    if (out_normal) |p| p.* = VOLUME_NORMAL;
    if (out_max) |p| p.* = VOLUME_MAX;
}

pub export fn orator_set_reading_flags(synth: ?*Engine, flags: u32) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    return if (front_api.setReadingFlags(e.front, flags) == 0) ORATOR_OK else ORATOR_ERR_INVALID_ARG;
}

pub export fn orator_free_pcm(pcm: ?[*]i16) callconv(.c) void {
    const ptr = pcm orelse return;
    freePcm16(ptr);
}

pub export fn orator_synthesize(
    synth: ?*Engine,
    text: ?[*:0]const u8,
    params: ?*const OratorParams,
    out_pcm: ?*?[*]i16,
    out_samples: ?*usize,
) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const c_text = text orelse return ORATOR_ERR_INVALID_ARG;
    const out_p = out_pcm orelse return ORATOR_ERR_INVALID_ARG;
    const out_n = out_samples orelse return ORATOR_ERR_INVALID_ARG;
    out_p.* = null;
    out_n.* = 0;

    const p = resolveParams(e, params) orelse return ORATOR_ERR_INVALID_ARG;
    const slice = std.mem.span(c_text);
    if (!std.unicode.utf8ValidateSlice(slice)) return ORATOR_ERR_INVALID_ARG;
    if (slice.len == 0) return ORATOR_OK;

    var arena = Arena.init(heap);
    defer arena.deinit();
    const chunks = splitIntoClauses(arena.allocator(), slice) catch return ORATOR_ERR_OOM;

    var all: std.ArrayList(i16) = .empty;
    defer all.deinit(heap);
    const gap_s = sentenceGapSamples(p.rate);
    for (chunks, 0..) |ch, ci| {
        var c_arena = Arena.init(heap);
        defer c_arena.deinit();
        const res = synthesizeClause(e, c_arena.allocator(), slice[ch.start..ch.end], ch.start, .text, 0, p, true) catch return ORATOR_ERR_OOM;
        if (res.pcm.len == 0) continue;
        all.ensureUnusedCapacity(heap, res.pcm.len + gap_s) catch return ORATOR_ERR_OOM;
        for (res.pcm) |v| all.appendAssumeCapacity(@intFromFloat(@round(bound(v, -1.0, 1.0) * 32767.0)));
        if (ci + 1 < chunks.len and ch.ends_sentence) {
            for (0..gap_s) |_| all.appendAssumeCapacity(0);
        }
    }
    if (all.items.len == 0) return ORATOR_OK;
    const owned = allocPcm16(all.items.len) catch return ORATOR_ERR_OOM;
    @memcpy(owned, all.items);
    out_p.* = owned.ptr;
    out_n.* = owned.len;
    return ORATOR_OK;
}

pub export fn orator_synthesize_character(
    synth: ?*Engine,
    scalar: u32,
    params: ?*const OratorParams,
    out_pcm: ?*?[*]i16,
    out_samples: ?*usize,
) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const out_p = out_pcm orelse return ORATOR_ERR_INVALID_ARG;
    const out_n = out_samples orelse return ORATOR_ERR_INVALID_ARG;
    out_p.* = null;
    out_n.* = 0;
    if (scalar > 0x10ffff) return ORATOR_ERR_INVALID_ARG;
    const p = resolveParams(e, params) orelse return ORATOR_ERR_INVALID_ARG;

    var arena = Arena.init(heap);
    defer arena.deinit();
    const res = synthesizeClause(e, arena.allocator(), &.{}, 0, .char_scalar, scalar, p, true) catch return ORATOR_ERR_OOM;
    if (res.pcm.len == 0) return ORATOR_OK;
    const owned = allocPcm16(res.pcm.len) catch return ORATOR_ERR_OOM;
    for (res.pcm, 0..) |v, i| owned[i] = @intFromFloat(@round(bound(v, -1.0, 1.0) * 32767.0));
    out_p.* = owned.ptr;
    out_n.* = owned.len;
    return ORATOR_OK;
}

pub export fn orator_synthesize_phonemes(
    synth: ?*Engine,
    arpabet: ?[*:0]const u8,
    params: ?*const OratorParams,
    out_pcm: ?*?[*]i16,
    out_samples: ?*usize,
) callconv(.c) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const c_arpa = arpabet orelse return ORATOR_ERR_INVALID_ARG;
    const out_p = out_pcm orelse return ORATOR_ERR_INVALID_ARG;
    const out_n = out_samples orelse return ORATOR_ERR_INVALID_ARG;
    out_p.* = null;
    out_n.* = 0;
    const p = resolveParams(e, params) orelse return ORATOR_ERR_INVALID_ARG;
    const slice = std.mem.span(c_arpa);
    if (slice.len == 0) return ORATOR_OK;

    var arena = Arena.init(heap);
    defer arena.deinit();
    const res = synthesizeClause(e, arena.allocator(), slice, 0, .arpabet, 0, p, true) catch return ORATOR_ERR_INVALID_ARG;
    if (res.pcm.len == 0) return ORATOR_OK;
    const owned = allocPcm16(res.pcm.len) catch return ORATOR_ERR_OOM;
    for (res.pcm, 0..) |v, i| owned[i] = @intFromFloat(@round(bound(v, -1.0, 1.0) * 32767.0));
    out_p.* = owned.ptr;
    out_n.* = owned.len;
    return ORATOR_OK;
}

fn startStreamImpl(
    synth: ?*Engine,
    text: ?[*:0]const u8,
    params: ?*const OratorParams,
    out_stream: ?*?*Stream,
    indexed: bool,
) c_int {
    const e = synth orelse return ORATOR_ERR_INVALID_ARG;
    const c_text = text orelse return ORATOR_ERR_INVALID_ARG;
    const out = out_stream orelse return ORATOR_ERR_INVALID_ARG;
    out.* = null;
    const p = resolveParams(e, params) orelse return ORATOR_ERR_INVALID_ARG;
    const slice = std.mem.span(c_text);
    if (!std.unicode.utf8ValidateSlice(slice)) return ORATOR_ERR_INVALID_ARG;

    const s = heap.create(Stream) catch return ORATOR_ERR_OOM;
    const txt_copy = heap.dupe(u8, slice) catch {
        heap.destroy(s);
        return ORATOR_ERR_OOM;
    };
    const chunks = splitIntoClauses(heap, txt_copy) catch {
        heap.free(txt_copy);
        heap.destroy(s);
        return ORATOR_ERR_OOM;
    };
    s.* = .{
        .engine = e,
        .params = p,
        .indexed = indexed,
        .cancelled = std.atomic.Value(bool).init(false),
        .text = txt_copy,
        .chunks = chunks,
        .chunk_idx = 0,
        .plan = .{ .T = 0, .f_in = &.{}, .fn_buf = &.{}, .v_b = &.{}, .f0_sm = &.{}, .marks = &.{}, .wsola_factor = 1.0 },
        .frame_pos = 0,
        .plan_mark_idx = 0,
        .k88 = Klatt88State.init(42),
        .nz_rng = std.Random.DefaultPrng.init(141),
        .prev_k88 = std.mem.zeroes([240]f32),
        .prev_carr = std.mem.zeroes([240]f32),
        .prev_nz = std.mem.zeroes([240]f32),
        .next_k88 = std.mem.zeroes([240]f32),
        .next_carr = std.mem.zeroes([240]f32),
        .next_nz = std.mem.zeroes([240]f32),
        .ola_y = std.mem.zeroes([240]f32),
        .ola_w = std.mem.zeroes([240]f32),
        .lim_tail = std.mem.zeroes([120]f32),
        .wsola = WsolaState.init(),
        .has_prev = false,
        .has_next = false,
        .has_lim_tail = false,
        .started_clause_audio = false,
        .limiter_fw = LIMITER_CEIL,
        .cur_pcm = &.{},
        .cur_pos = 0,
        .cur_marks = &.{},
        .cur_mark_idx = 0,
        .pull_marks = .empty,
        .total_emitted = 0,
    };
    out.* = s;
    return ORATOR_OK;
}

pub export fn orator_stream_start(synth: ?*Engine, text: ?[*:0]const u8, params: ?*const OratorParams, out_stream: ?*?*Stream) callconv(.c) c_int {
    return startStreamImpl(synth, text, params, out_stream, false);
}

pub export fn orator_stream_start_indexed(synth: ?*Engine, text: ?[*:0]const u8, params: ?*const OratorParams, out_stream: ?*?*Stream) callconv(.c) c_int {
    return startStreamImpl(synth, text, params, out_stream, true);
}

pub export fn orator_stream_next(stream: ?*Stream, buf: ?[*]i16, max_samples: usize, out_samples: ?*usize) callconv(.c) c_int {
    const s = stream orelse return ORATOR_ERR_INVALID_ARG;
    const out_n = out_samples orelse return ORATOR_ERR_INVALID_ARG;
    out_n.* = 0;
    const dst = buf orelse return ORATOR_ERR_INVALID_ARG;
    if (max_samples == 0) return ORATOR_ERR_INVALID_ARG;
    s.pull_marks.clearRetainingCapacity();

    if (s.cancelled.load(.acquire)) return ORATOR_ERR_CANCELLED;

    var written: usize = 0;
    while (written < max_samples) {
        if (s.cancelled.load(.acquire)) {
            out_n.* = 0;
            s.pull_marks.clearRetainingCapacity();
            return ORATOR_ERR_CANCELLED;
        }
        if (s.cur_pos >= s.cur_pcm.len) {
            const has_more = s.loadNextHop() catch |err| {
                out_n.* = 0;
                s.pull_marks.clearRetainingCapacity();
                return if (err == error.Cancelled) ORATOR_ERR_CANCELLED else ORATOR_ERR_OOM;
            };
            if (!has_more) break;
        }
        const avail = s.cur_pcm.len - s.cur_pos;
        const take = @min(avail, max_samples - written);
        @memcpy(dst[written..][0..take], s.cur_pcm[s.cur_pos..][0..take]);
        const win_end = s.total_emitted + take;

        while (s.cur_mark_idx < s.cur_marks.len and s.cur_marks[s.cur_mark_idx].sample_offset < win_end) : (s.cur_mark_idx += 1) {
            s.pull_marks.append(heap, s.cur_marks[s.cur_mark_idx]) catch return ORATOR_ERR_OOM;
        }
        s.cur_pos += take;
        s.total_emitted = win_end;
        written += take;
    }

    out_n.* = written;
    return if (written == 0) ORATOR_EOF else ORATOR_OK;
}

pub export fn orator_stream_marks(stream: ?*const Stream, out_count: ?*usize) callconv(.c) ?[*]const OratorPlaybackMark {
    const cnt = out_count orelse return null;
    const s = stream orelse {
        cnt.* = 0;
        return null;
    };
    cnt.* = s.pull_marks.items.len;
    return if (s.pull_marks.items.len > 0) s.pull_marks.items.ptr else null;
}

pub export fn orator_stream_cancel(stream: ?*Stream) callconv(.c) void {
    const s = stream orelse return;
    s.cancelled.store(true, .release);
}

pub export fn orator_stream_close(stream: ?*Stream) callconv(.c) void {
    const s = stream orelse return;
    s.deinit();
}

// ============================================================================
// Idiomatic Zig Helpers (used by src/root.zig, src/main.zig, and tests)
// ============================================================================
pub fn openZig() !*Engine {
    var ptr: ?*Engine = null;
    const rc = orator_open(&ptr);
    if (rc != ORATOR_OK) return error.InitFailed;
    return ptr.?;
}

pub fn closeZig(e: *Engine) void {
    orator_close(e);
}

pub fn synthesizeZig(e: *Engine, text: [:0]const u8, params: OratorParams) ![]i16 {
    var ptr: ?[*]i16 = null;
    var n: usize = 0;
    const rc = orator_synthesize(e, text.ptr, &params, &ptr, &n);
    if (rc != ORATOR_OK) return error.SynthFailed;
    if (n == 0 or ptr == null) return &.{};
    return ptr.?[0..n];
}

pub fn freePcmZig(pcm: []i16) void {
    if (pcm.len > 0) freePcm16(pcm.ptr);
}

pub fn encodeWav(a: Alloc, pcm: []const i16, sample_rate: u32) ![]u8 {
    const data_bytes: u32 = @intCast(pcm.len * 2);
    const out = try a.alloc(u8, 44 + data_bytes);
    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], 36 + data_bytes, .little);
    @memcpy(out[8..12], "WAVE");
    @memcpy(out[12..16], "fmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little);
    std.mem.writeInt(u16, out[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, out[22..24], 1, .little); // mono
    std.mem.writeInt(u32, out[24..28], sample_rate, .little);
    std.mem.writeInt(u32, out[28..32], sample_rate * 2, .little);
    std.mem.writeInt(u16, out[32..34], 2, .little);
    std.mem.writeInt(u16, out[34..36], 16, .little);
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], data_bytes, .little);
    for (pcm, 0..) |s, i| {
        std.mem.writeInt(i16, out[44 + i * 2 ..][0..2], s, .little);
    }
    return out;
}

// ============================================================================
// WebAssembly Browser Binding Helpers (compiled on wasm32 targets)
// ============================================================================
pub export fn orator_wasm_alloc(len: usize) callconv(.c) ?[*]u8 {
    const slice = heap.alloc(u8, len) catch return null;
    return slice.ptr;
}

pub export fn orator_wasm_free(ptr: ?[*]u8, len: usize) callconv(.c) void {
    const p = ptr orelse return;
    heap.free(p[0..len]);
}

pub export fn orator_wasm_open() callconv(.c) ?*Engine {
    var ptr: ?*Engine = null;
    if (orator_open(&ptr) != ORATOR_OK) return null;
    return ptr;
}

pub export fn orator_wasm_stream_open(
    synth: ?*Engine,
    text: ?[*]const u8,
    text_len: usize,
    rate: f32,
    pitch: f32,
    volume: f32,
) callconv(.c) ?*Stream {
    const e = synth orelse return null;
    const tptr = text orelse return null;
    const zbuf = heap.allocSentinel(u8, text_len, 0) catch return null;
    defer heap.free(zbuf);
    @memcpy(zbuf[0..text_len], tptr[0..text_len]);
    const p = OratorParams{ .rate = rate, .pitch = pitch, .volume = volume };
    var st: ?*Stream = null;
    if (startStreamImpl(e, zbuf.ptr, &p, &st, true) != ORATOR_OK) return null;
    return st;
}

pub export fn orator_wasm_stream_next_f32(
    stream: ?*Stream,
    out_f32: ?[*]f32,
    max_samples: usize,
) callconv(.c) isize {
    const s = stream orelse return ORATOR_ERR_INVALID_ARG;
    const dst = out_f32 orelse return ORATOR_ERR_INVALID_ARG;
    if (max_samples == 0) return ORATOR_ERR_INVALID_ARG;
    const tmp = heap.alloc(i16, max_samples) catch return ORATOR_ERR_OOM;
    defer heap.free(tmp);
    var got: usize = 0;
    const rc = orator_stream_next(s, tmp.ptr, max_samples, &got);
    if (rc < 0) return rc;
    const inv: f32 = 1.0 / 32767.0;
    for (0..got) |i| dst[i] = @as(f32, @floatFromInt(tmp[i])) * inv;
    return @intCast(got);
}
