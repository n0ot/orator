(() => {
  "use strict";

  const SAMPLE_RATE = 24000;
  const CHUNK_SAMPLES = 2400; // 100 ms streaming chunks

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
    // OratorVoiceInfo is 4 pointers + 1 u32 on wasm32 = 20 bytes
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
        src.stop();
        src.disconnect();
      } catch (_) {}
    }
    activeSources = [];
    stopBtn.disabled = true;
    if (announce) setStatus("Stopped.");
  }

  function ensureAudioContext() {
    if (!audioCtx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new Ctx({ sampleRate: SAMPLE_RATE });
    }
    if (audioCtx.state === "suspended") {
      return audioCtx.resume();
    }
    return Promise.resolve();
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
    const myGen = ++playbackGen;
    stopBtn.disabled = false;
    downloadBtn.disabled = true;
    lastChunks = [];

    const rate = parseFloat(speedRange.value);
    const pitch = parseFloat(pitchRange.value);
    const voiceId = voiceSelect.value || "cedar";

    // Select voice
    const vBytes = new TextEncoder().encode(voiceId + "\0");
    const vPtr = wasm.orator_wasm_alloc(vBytes.length);
    new Uint8Array(wasm.memory.buffer, vPtr, vBytes.length).set(vBytes);
    wasm.orator_set_voice(engine, vPtr);
    wasm.orator_wasm_free(vPtr, vBytes.length);

    await ensureAudioContext();
    if (myGen !== playbackGen) return;

    const encoded = new TextEncoder().encode(text);
    const txtPtr = wasm.orator_wasm_alloc(encoded.length);
    if (!txtPtr) {
      setStatus("Out of WebAssembly memory.", true);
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

    const f32Ptr = wasm.orator_wasm_alloc(CHUNK_SAMPLES * 4);
    let nextTime = audioCtx.currentTime + 0.02;
    let totalSamples = 0;
    let synthMs = 0;
    let firstMs = null;

    try {
      while (myGen === playbackGen) {
        const t0 = performance.now();
        const got = wasm.orator_wasm_stream_next_f32(stream, f32Ptr, CHUNK_SAMPLES);
        const dt = performance.now() - t0;
        synthMs += dt;
        if (firstMs === null) firstMs = performance.now() - tStart;

        if (got <= 0) break;

        // Always re-read wasm.memory.buffer after any WASM call in case memory grew
        const chunk = new Float32Array(wasm.memory.buffer, f32Ptr, got).slice();
        lastChunks.push(chunk);
        totalSamples += got;

        const buf = audioCtx.createBuffer(1, got, SAMPLE_RATE);
        buf.copyToChannel(chunk, 0);
        const src = audioCtx.createBufferSource();
        src.buffer = buf;
        src.connect(audioCtx.destination);
        const now = audioCtx.currentTime;
        if (nextTime < now + 0.005) nextTime = now + 0.005;
        src.start(nextTime);
        nextTime += got / SAMPLE_RATE;
        activeSources.push(src);

        // Yield cooperatively so Stop clicks and UI updates remain instant
        await new Promise((r) => setTimeout(r, 0));
      }
    } finally {
      wasm.orator_wasm_free(f32Ptr, CHUNK_SAMPLES * 4);
      if (activeStream === stream) {
        wasm.orator_stream_close(stream);
        activeStream = 0;
      }
    }

    if (myGen !== playbackGen) return;

    const durS = totalSamples / SAMPLE_RATE;
    const rtf = synthMs > 0 ? (durS * 1000) / synthMs : 0;
    mTtfa.textContent = `${(firstMs ?? 0).toFixed(1)} ms`;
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
          result = await WebAssembly.instantiateStreaming(fetch("orator.wasm"), {});
        } catch (_) {
          const resp = await fetch("orator.wasm");
          result = await WebAssembly.instantiate(await resp.arrayBuffer(), {});
        }
      } else {
        const resp = await fetch("orator.wasm");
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
