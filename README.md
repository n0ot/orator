# Orator (`liborator`)

Orator is an ultra-compact (`< 3 MB`), self-contained, zero-libc, deterministic **24 kHz** text-to-speech synthesizer written in pure Zig with a portable C ABI and WebAssembly build.

**[Try the live WebAssembly browser demo →](https://n0ot.github.io/orator/)**

## Highlights

- **Single-file drop-in distribution (`< 3 MB`)**: The shared library (`liborator.dylib`, `liborator.so`, `orator.dll`) and browser WebAssembly module (`orator.wasm`) embed the pronunciation dictionary, homograph disambiguator, learned spelling model, Unicode character names, and 7-bit quantized **Cedar** voice weights in a single binary with **zero external files** and **zero libc dependency**.
- **Byte-identical across platforms**: Pure-Zig packed `i8` SIMD matrix multiplication produces identical output on macOS, Linux, Windows, and WebAssembly (`wasm32-freestanding + simd128`).
- **Low-latency streaming & high speed**:
  - Incremental hop-by-hop streaming with **< 10 ms** time-to-first-audio (even for 64 KiB paragraphs) and **> 100× real-time** single-threaded throughput on modern ARM64 CPUs.
  - Supports **0.5× to 6.0×** speaking rates (`~100–1200 WPM`), automatically engaging pitch-synchronous WSOLA time-scale modification above `1.3×` so high-speed speech stays crisp and intelligible.
- **Full screen-reader C ABI (`include/orator.h`)**: Voice enumeration & selection (`cedar`), streaming PCM with exact UTF-8 byte-range word marks (`orator_stream_start_indexed` / `orator_stream_marks`), lock-free atomic cancellation (`orator_stream_cancel`), single-character Unicode echo (`orator_synthesize_character`), direct ARPAbet synthesis (`orator_synthesize_phonemes`), and normalized broadcast loudness (`-16 LUFS` target, `-1.0 dBTP` soft peak ceiling).
- **Permissive licensing**: MIT-licensed runtime and tools with permissively licensed data (`Apache-2.0`, `BSD-2-Clause`, `Unicode-3.0`). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Architecture

1. **Deterministic English Frontend (`src/g2p.zig`, `src/reading.zig`, `src/homograph.zig`, `src/spelling.zig`)**
   - Text normalization (numbers, currencies, dates, units, identifiers, URLs, symbols, Unicode character names), context-aware homograph disambiguation, compact OVOX v8 dictionary lookup, compound splitting, and CART/neural fallback for out-of-vocabulary words.
2. **Wide-Context Prosody & Acoustic Student (`WideStudent`, 891 KiB @ 7-bit)**
   - Dilated residual encoder (`[1, 2, 4, 8, 2]`) and frame decoder distilled from 280+ hours of Cedar prosody and acoustic trajectories, predicting token durations, 12.5 ms F0 contours, voicing, and 64-band log-mel features.
3. **Hybrid KLSYN88 + Vocos-480 Vocoder (`HybridVocos88`, 440 KiB @ 7-bit)**
   - Sample-by-sample continuous KLSYN88 glottal/vocal-tract synthesis below the crossover (`1.4–3.4 kHz`) on voiced speech for clean, flange-free low-frequency resonance, smoothly combined with a phase-locked 480-point Vocos upper-band and unvoiced residual.

## Building

Requires **Zig 0.17.1** (zero other build dependencies).

```sh
# Build native shared library, static library, C header, and CLI
zig build -Doptimize=ReleaseFast

# Build self-contained WebAssembly module (zig-out/bin/orator.wasm)
zig build wasm

# Run unit and end-to-end synthesis tests
zig build test -Doptimize=ReleaseFast
```

### Cross-compilation (zero libc)

```sh
zig build -Dtarget=aarch64-linux-musl   -Doptimize=ReleaseFast
zig build -Dtarget=x86_64-linux-musl    -Doptimize=ReleaseFast
zig build -Dtarget=aarch64-windows-gnu  -Doptimize=ReleaseFast
zig build -Dtarget=x86_64-windows-gnu   -Doptimize=ReleaseFast
zig build -Dtarget=aarch64-macos        -Doptimize=ReleaseFast
```

| Target | Artifact | Stripped Size | Dynamic Dependencies |
| --- | --- | --- | --- |
| Linux ARM64 | `liborator.so` | ~2.77 MiB | None (`statically linked`) |
| Linux x86_64 | `liborator.so` | ~2.82 MiB | None (`statically linked`) |
| Windows ARM64 | `orator.dll` | ~2.74 MiB | `ntdll.dll` only |
| Windows x86_64 | `orator.dll` | ~2.83 MiB | `ntdll.dll` only |
| macOS ARM64 | `liborator.dylib` | ~2.78 MiB | `/usr/lib/libSystem.B.dylib` only |
| WebAssembly | `orator.wasm` | ~2.78 MiB | None (`imports = []`) |

## CLI Usage

```sh
# List built-in voices
./zig-out/bin/orator --list-voices

# Synthesize speech to a 24 kHz 16-bit mono WAV file
./zig-out/bin/orator "The rain finally stopped, so I walked outside." -o speech.wav

# Adjust speaking rate (0.5..6.0) and pitch (0.5..2.0)
./zig-out/bin/orator --rate 2.5 --pitch 1.05 "High-speed synthesis stays crisp." -o fast.wav
```

## C API Example

See [`include/orator.h`](include/orator.h) and [`examples/c_embed.c`](examples/c_embed.c).

```c
#include "orator.h"

Orator *synth = NULL;
orator_open(&synth);
orator_set_voice(synth, "cedar");

OratorParams params = orator_default_params();
params.rate = 1.5f;

OratorStream *stream = NULL;
orator_stream_start_indexed(synth, "Hello from Orator.", &params, &stream);

int16_t pcm[1024];
size_t got = 0;
while (orator_stream_next(stream, pcm, 1024, &got) == ORATOR_OK) {
    size_t n_marks = 0;
    const OratorPlaybackMark *marks = orator_stream_marks(stream, &n_marks);
    // Feed pcm[0..got] to your audio device and dispatch word marks.
}

orator_stream_close(stream);
orator_close(synth);
```

Compile and run the included example:

```sh
cc -O2 -Izig-out/include examples/c_embed.c -Lzig-out/lib -lorator -Wl,-rpath,@executable_path/../lib -o c_embed
./c_embed
```

## Repository Layout

- `src/` — Pure-Zig synthesis engine, G2P frontend, CLI, and embedded linguistic tables.
- `include/orator.h` — Public C ABI header.
- `examples/c_embed.c` — Minimal C streaming & word-mark embedding example.
- `voices/cedar/` — Original Cedar voice pack (`am_cedar.pt`, Apache-2.0) and packed Orator weights (`orator_cedar.bin`, `compact.ovox`).
- `tools/` — Curated Python tools for lexicon compaction, pronunciation models, Unicode tables, acoustic training, audio auditing, and `ORV3` binary weight export.
- `site/` — Static WebAssembly demo site deployed to GitHub Pages.

## License

Orator is released under the [MIT License](LICENSE). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`voices/cedar/LICENSE`](voices/cedar/LICENSE) for third-party data and voice attributions.
