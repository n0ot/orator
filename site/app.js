(() => {
  "use strict";

  const BUILD_TAG = "20261218d";
  const WASM_URL = `orator.wasm?v=${BUILD_TAG}`;
  const SAMPLE_RATE = 24000;
  const FIRST_PULL_SAMPLES = 4800;  // 200 ms first batch for fast TTFA
  const PULL_SAMPLES = 24000;       // 1.0 s steady-state pull batch (5x fewer JS<->WASM crossings)
  const FLUSH_MIN_SAMPLES = 24000;  // Flush on sentence silence after 1.0 s for faster start
  const FLUSH_MAX_SAMPLES = 240000; // Hard cap 10.0 s per buffer so long sentences never split mid-word

  const PRESETS = {
    story:
      "The first thing I noticed was the light. Someone had left a lamp burning in the upstairs window, and a narrow strip of gold fell across the snow. I set down my suitcase and reached for the bell. Before I could ring it, the door swung open.",
    rain:
      "The rain finally stopped, so I walked outside. Everything smelled like wet pavement and cedar leaves. A bicycle bell rang around the corner, and the clouds began to thin overhead.",
    tech:
      "Running zig build -Doptimize=ReleaseFast produces a self-contained 2.8 MB library with zero external dependencies. Check https://github.com/n0ot/orator for the C header and WebAssembly build.",
    numbers:
      "On December 18, 2026, the temperature dropped to -4.5°C. Total cost: $1,249.99 (down 12.5% from last quarter). Version 1.0.0 runs at 100x real-time."
  };

  const form = document.getElementById("synth-form");
  const statusEl = document.getElementById("status");
  const textInput = document.getElementById("text-input");
  const voiceSelect = document.getElementById("voice-select");
  const speedRange = document.getElementById("speed-range");
  const speedValue = document.getElementById("speed-value");
  const pitchRange = document.getElementById("pitch-range");
  const pitchValue = document.getElementById("pitch-value");
  const speakBtn = document.getElementById("speak-btn");
  const stopBtn = document.getElementById("stop-btn");
  const downloadBtn = document.getElementById("download-btn");
  const metricsEl = document.getElementById("metrics");
  const mTtfa = document.getElementById("m-ttfa");
  const mDur = document.getElementById("m-dur");
  const mSynth = document.getElementById("m-synth");
  const mRtf = document.getElementById("m-rtf");

  let wasm = null;
  let engine = 0;
  let audioCtx = null;
  let activeSources = [];
  let activeStream = 0;
  let playbackGen = 0;
  let lastChunks = [];

  function setStatus(msg, isError = false) {
    statusEl.textContent = msg;
    statusEl.classList.toggle("error", isError);
  }

  function updateSpeedLabel() {
    const rate = parseFloat(speedRange.value);
    const wpm = Math.round(rate * 205);
    speedValue.textContent = `${rate.toFixed(2)}× (~${wpm} WPM)`;
  }

  function updatePitchLabel() {
    pitchValue.textContent = `${parseFloat(pitchRange.value).toFixed(2)}×`;
  }

  function readCString(ptr) {
    if (!ptr) return "";
    const bytes = new Uint8Array(wasm.memory.buffer);
    let end = ptr;
    while (bytes[end] !== 0) end++;
    return new TextDecoder().decode(bytes.subarray(ptr, end));
  }

  function populateVoices() {
    const count = Number(wasm.orator_voice_count(engine));
    if (count <= 0) return;
    const infoPtr = wasm.orator_wasm_alloc(32);
    if (!infoPtr) return;
    voiceSelect.innerHTML = "";
    for (let i = 0; i < count; i++) {
      if (wasm.orator_voice_info(engine, i, infoPtr) === 0) {
        const dv = new DataView(wasm.memory.buffer, infoPtr, 20);
        const id = readCString(dv.getUint32(0, true));
        const name = readCString(dv.getUint32(4, true));
        const lang = readCString(dv.getUint32(8, true));
        const opt = document.createElement("option");
        opt.value = id;
        opt.textContent = `${name} (${lang})`;
        voiceSelect.appendChild(opt);
      }
    }
    wasm.orator_wasm_free(infoPtr, 32);
  }

  function stopPlayback(announce = false) {
    playbackGen++;
    if (activeStream && wasm) {
      wasm.orator_stream_cancel(activeStream);
      wasm.orator_stream_close(activeStream);
      activeStream = 0;
    }
    for (const src of activeSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch (_) {}
    }
    activeSources = [];
    stopBtn.disabled = true;
    if (announce) setStatus("Stopped.");
  }

  // Must be called synchronously inside a user gesture handler for iOS Safari.
  // Uses the hardware native sample rate (48 kHz / 44.1 kHz) instead of forcing 24 kHz.
  function unlockAudioContextSync() {
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctx();
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
    // Silent 1-sample prime guarantees iOS Safari audio hardware stays unlocked
    try {
      const silent = audioCtx.createBuffer(1, 1, audioCtx.sampleRate);
      const node = audioCtx.createBufferSource();
      node.buffer = silent;
      node.connect(audioCtx.destination);
      node.start(0);
    } catch (_) {}
  }

  // High-quality resampler to hardware AudioContext sample rate so multi-buffer playback
  // never triggers per-node CoreAudio/WebAudio resampler resets.
  // Uses an exact 8-tap Kaiser half-band FIR fast path for 24 kHz -> 48 kHz (zero imaging),
  // and 4-tap Catmull-Rom cubic interpolation for non-2x rates (e.g. 44.1 kHz).
  function resampleToContextRate(pcm24, targetRate) {
    if (targetRate === SAMPLE_RATE) return pcm24;
    const len = pcm24.length;
    if (targetRate === SAMPLE_RATE * 2) {
      const out = new Float32Array(len * 2);
      const last = len - 1;
      const h0 = 0.6012982;
      const h1 = -0.1253594;
      const h2 = 0.0254125;
      const h3 = -0.0013514;
      for (let i = 0; i < len; i++) {
        out[i * 2] = pcm24[i];
        const xm3 = pcm24[i >= 3 ? i - 3 : 0];
        const xm2 = pcm24[i >= 2 ? i - 2 : 0];
        const xm1 = pcm24[i >= 1 ? i - 1 : 0];
        const x0 = pcm24[i];
        const x1 = pcm24[i + 1 <= last ? i + 1 : last];
        const x2 = pcm24[i + 2 <= last ? i + 2 : last];
        const x3 = pcm24[i + 3 <= last ? i + 3 : last];
        const x4 = pcm24[i + 4 <= last ? i + 4 : last];
        const v = h0 * (x0 + x1) + h1 * (xm1 + x2) + h2 * (xm2 + x3) + h3 * (xm3 + x4);
        out[i * 2 + 1] = v < -1 ? -1 : v > 1 ? 1 : v;
      }
      return out;
    }
    const ratio = SAMPLE_RATE / targetRate;
    const outLen = Math.max(1, Math.round(len / ratio));
    const out = new Float32Array(outLen);
    const last = len - 1;
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const i1 = Math.floor(pos);
      const t = pos - i1;
      const i0 = i1 > 0 ? i1 - 1 : 0;
      const i2 = i1 + 1 <= last ? i1 + 1 : last;
      const i3 = i1 + 2 <= last ? i1 + 2 : last;
      const p0 = pcm24[i0];
      const p1 = pcm24[i1];
      const p2 = pcm24[i2];
      const p3 = pcm24[i3];
      const a0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
      const a1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
      const a2 = -0.5 * p0 + 0.5 * p2;
      const a3 = p1;
      const v = ((a0 * t + a1) * t + a2) * t + a3;
      out[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }
    return out;
  }

  function concatFloat32(parts, totalLen) {
    const merged = new Float32Array(totalLen);
    let off = 0;
    for (const p of parts) {
      merged.set(p, off);
      off += p.length;
    }
    return merged;
  }

  // Require >= 25 ms (600 samples) of true near-zero silence (only hits real inter-sentence gaps,
  // never mid-word stop closures like /p, t, k/).
  function endsWithSilence(chunk) {
    if (chunk.length < 600) return false;
    let peak = 0;
    const start = chunk.length - 600;
    for (let i = start; i < chunk.length; i++) {
      const a = Math.abs(chunk[i]);
      if (a > peak) peak = a;
    }
    return peak < 0.0025;
  }

  async function speak() {
    if (!wasm || !engine) return;
    const text = textInput.value.trim();
    if (!text) {
      setStatus("Enter some text to speak.");
      textInput.focus();
      return;
    }

    stopPlayback(false);
    unlockAudioContextSync();

    const myGen = ++playbackGen;
    stopBtn.disabled = false;
    downloadBtn.disabled = true;
    lastChunks = [];

    const rate = parseFloat(speedRange.value);
    const pitch = parseFloat(pitchRange.value);
    const voiceId = voiceSelect.value || "cedar";

    const vBytes = new TextEncoder().encode(voiceId + "\0");
    const vPtr = wasm.orator_wasm_alloc(vBytes.length);
    new Uint8Array(wasm.memory.buffer, vPtr, vBytes.length).set(vBytes);
    wasm.orator_set_voice(engine, vPtr);
    wasm.orator_wasm_free(vPtr, vBytes.length);

    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }
    if (myGen !== playbackGen) return;

    const encoded = new TextEncoder().encode(text);
    const txtPtr = wasm.orator_wasm_alloc(encoded.length);
    if (!txtPtr) {
      setStatus("Out of WebAssembly memory.", true);
      stopBtn.disabled = true;
      return;
    }
    new Uint8Array(wasm.memory.buffer, txtPtr, encoded.length).set(encoded);

    const tStart = performance.now();
    const stream = wasm.orator_wasm_stream_open(engine, txtPtr, encoded.length, rate, pitch, 1.0);
    wasm.orator_wasm_free(txtPtr, encoded.length);
    if (!stream) {
      setStatus("Failed to start speech synthesis stream.", true);
      stopBtn.disabled = true;
      return;
    }
    activeStream = stream;
    setStatus("Synthesizing & playing…");

    const f32Ptr = wasm.orator_wasm_alloc(PULL_SAMPLES * 4);
    let nextTime = 0;
    let totalSamples = 0;
    let synthMs = 0;
    let firstAudioMs = null;

    let pendingParts = [];
    let pendingLen = 0;
    let chunksPulled = 0;

    function flushSegment(isFinal) {
      if (pendingLen === 0 || myGen !== playbackGen) return;
      const seg24 = concatFloat32(pendingParts, pendingLen);
      pendingParts = [];
      pendingLen = 0;

      // Apply tiny 2 ms edge fade only if we had to split mid-utterance on non-silence
      if (!isFinal && !endsWithSilence(seg24)) {
        const fade = Math.min(48, Math.floor(seg24.length / 4));
        for (let i = 0; i < fade; i++) {
          seg24[seg24.length - 1 - i] *= i / fade;
        }
      }

      const targetRate = audioCtx.sampleRate;
      const resampled = resampleToContextRate(seg24, targetRate);
      const buf = audioCtx.createBuffer(1, resampled.length, targetRate);
      buf.copyToChannel(resampled, 0);

      const src = audioCtx.createBufferSource();
      src.buffer = buf;
      src.connect(audioCtx.destination);

      const now = audioCtx.currentTime;
      if (nextTime === 0 || nextTime < now + 0.04) {
        nextTime = now + 0.05;
      }
      src.start(nextTime);
      if (firstAudioMs === null) {
        firstAudioMs = performance.now() - tStart;
      }
      nextTime += resampled.length / targetRate;
      activeSources.push(src);
    }

    try {
      let burstStart = performance.now();
      while (myGen === playbackGen) {
        const req = chunksPulled === 0 ? FIRST_PULL_SAMPLES : PULL_SAMPLES;
        const got = wasm.orator_wasm_stream_next_f32(stream, f32Ptr, req);
        if (got <= 0) break;

        // Always re-read wasm.memory.buffer after any WASM call in case memory grew
        const chunk = new Float32Array(wasm.memory.buffer, f32Ptr, got).slice();
        lastChunks.push(chunk);
        pendingParts.push(chunk);
        pendingLen += got;
        totalSamples += got;
        chunksPulled++;

        // For short/normal utterances (<10s), buffer into ONE uninterrupted AudioBuffer;
        // for long texts, flush cleanly on inter-sentence silences (or at 10s cap).
        if (
          (pendingLen >= FLUSH_MIN_SAMPLES && endsWithSilence(chunk)) ||
          pendingLen >= FLUSH_MAX_SAMPLES
        ) {
          synthMs += performance.now() - burstStart;
          flushSegment(false);
          await new Promise((r) => setTimeout(r, 0));
          burstStart = performance.now();
        } else if (chunksPulled % 4 === 0) {
          synthMs += performance.now() - burstStart;
          await new Promise((r) => setTimeout(r, 0));
          burstStart = performance.now();
        }
      }
      synthMs += performance.now() - burstStart;
      flushSegment(true);
    } finally {
      wasm.orator_wasm_free(f32Ptr, PULL_SAMPLES * 4);
      if (activeStream === stream) {
        wasm.orator_stream_close(stream);
        activeStream = 0;
      }
    }

    if (myGen !== playbackGen) return;

    const durS = totalSamples / SAMPLE_RATE;
    const rtf = synthMs > 0 ? (durS * 1000) / synthMs : 0;
    mTtfa.textContent = `${(firstAudioMs ?? 0).toFixed(1)} ms`;
    mDur.textContent = `${durS.toFixed(2)} s`;
    mSynth.textContent = `${synthMs.toFixed(1)} ms`;
    mRtf.textContent = `${rtf.toFixed(1)}× RT`;
    metricsEl.hidden = false;
    downloadBtn.disabled = totalSamples === 0;

    if (activeSources.length > 0) {
      const lastSrc = activeSources[activeSources.length - 1];
      lastSrc.onended = () => {
        if (myGen === playbackGen) {
          stopBtn.disabled = true;
          activeSources = [];
          setStatus(`Finished (${durS.toFixed(2)} s synthesized at ${rtf.toFixed(1)}× real-time).`);
        }
      };
    } else {
      stopBtn.disabled = true;
      setStatus("Ready.");
    }
  }

  function downloadWav() {
    if (lastChunks.length === 0) return;
    let total = 0;
    for (const c of lastChunks) total += c.length;
    const dataBytes = total * 2;
    const ab = new ArrayBuffer(44 + dataBytes);
    const dv = new DataView(ab);
    const writeStr = (off, s) => {
      for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    dv.setUint32(4, 36 + dataBytes, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true);
    dv.setUint16(22, 1, true);
    dv.setUint32(24, SAMPLE_RATE, true);
    dv.setUint32(28, SAMPLE_RATE * 2, true);
    dv.setUint16(32, 2, true);
    dv.setUint16(34, 16, true);
    writeStr(36, "data");
    dv.setUint32(40, dataBytes, true);

    let offset = 44;
    for (const chunk of lastChunks) {
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        dv.setInt16(offset, Math.round(s * 32767), true);
        offset += 2;
      }
    }

    const blob = new Blob([ab], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "orator.wav";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  async function init() {
    updateSpeedLabel();
    updatePitchLabel();
    try {
      const t0 = performance.now();
      let result;
      if (typeof WebAssembly.instantiateStreaming === "function") {
        try {
          result = await WebAssembly.instantiateStreaming(fetch(WASM_URL), {});
        } catch (_) {
          const resp = await fetch(WASM_URL);
          result = await WebAssembly.instantiate(await resp.arrayBuffer(), {});
        }
      } else {
        const resp = await fetch(WASM_URL);
        result = await WebAssembly.instantiate(await resp.arrayBuffer(), {});
      }
      wasm = result.instance.exports;
      engine = wasm.orator_wasm_open();
      if (!engine) throw new Error("orator_wasm_open returned null");
      populateVoices();
      const loadMs = performance.now() - t0;
      speakBtn.disabled = false;
      setStatus(`Ready — Cedar loaded locally in ${loadMs.toFixed(0)} ms (24 kHz WebAssembly).`);
    } catch (err) {
      setStatus(`Failed to load orator.wasm: ${err.message}`, true);
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    speak();
  });
  stopBtn.addEventListener("click", () => stopPlayback(true));
  downloadBtn.addEventListener("click", downloadWav);
  speedRange.addEventListener("input", updateSpeedLabel);
  pitchRange.addEventListener("input", updatePitchLabel);

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-preset");
      if (PRESETS[key]) {
        textInput.value = PRESETS[key];
        textInput.focus();
      }
    });
  });

  document.querySelectorAll("[data-rate]").forEach((btn) => {
    btn.addEventListener("click", () => {
      speedRange.value = btn.getAttribute("data-rate");
      updateSpeedLabel();
    });
  });

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !speakBtn.disabled) {
      e.preventDefault();
      speak();
    } else if (e.key === "Escape" && !stopBtn.disabled) {
      e.preventDefault();
      stopPlayback(true);
    }
  });

  init();
})();
