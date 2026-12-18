#!/usr/bin/env python3
"""Streaming CPU-to-GPU trainer for Orator's HybridVocos88 (KLSYN88 + Vocos-480).

CPU DataLoader workers continuously synthesize fresh 24 kHz Original Cedar speech from
public-domain sentences on the fly (zero multi-GB audio cache on disk) and stream
1.28 s acoustic/waveform pairs straight into the GPU.

Features:
  - Scientific crossover fc = 1200-2500 Hz (100% KLSYN88 across the ear-resolved
    100-1200 Hz flange zone; 100% phase-locked Vocos-480 by 2500 Hz).
  - Removes hardcoded +0.9 sawtooth bias and relaxes ah_cap_voiced=0.08 so both
    KLSYN88 and Vocos can match Original Cedar's true HNR(f) without excess buzz.
  - Differentiable BandHNRLoss + MultiResSTFTLoss + Mel-L1 + MultiDisc GAN.
  - True 7-bit STE QAT throughout so exported ORV3 weights match bit-for-bit.
  - Automatic diminishing-returns early stopping on held-out validation metrics.

Usage:
    .venv/bin/python tools/train/train_vocoder.py \
        --corpus data/corpus/sentences.txt \
        --voice voices/cedar/am_cedar.pt \
        --warm-start data/checkpoints/hv88_final_7bit.pt \
        --out data/checkpoints/hv88_debuzz_best.pt
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import pathlib
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch as t
from scipy import signal
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import (
    BandHNRLoss,
    HybridVocos88,
    MultiDisc,
    MultiResSTFTLoss,
    build_mel_analysis_960,
    enable_7bit_qat,
)

# Precomputed CPU acoustic feature matrices (identical to WideStudent training targets)
MEL_ANALYSIS = build_mel_analysis_960()
WIN960 = np.hanning(960).astype(np.float32)
SOS_LP_F0 = signal.butter(4, [70.0, 340.0], btype="bandpass", fs=24000, output="sos")

VAL_SENTENCES = [
    "The first thing I noticed was the light. Someone had left a lamp burning in the upstairs window, and a narrow strip of gold fell across the snow.",
    "The rain finally stopped, so I walked outside. Everything smelled like wet pavement and cedar leaves.",
    "Before I could ring the bell, the heavy oak door swung open and a warm draft met my face.",
    "Every instrument in the room was calibrated carefully so that no single frequency dominated the balance.",
    "When the morning train pulled into the quiet station, only three passengers stepped onto the platform.",
    "She paused near the bridge, listening to the steady rush of cold water over the dark stones below.",
]


def extract_features_67(y: np.ndarray, sr: int = 24000) -> tuple[np.ndarray, np.ndarray]:
    """Extract exact 10 ms 67-ch acoustic features (mel64 + level + f0 + voicing) and aligned y."""
    y = np.asarray(y, dtype=np.float32)
    n_fr = len(y) // 240
    if n_fr < 16:
        return np.zeros((0, 67), dtype=np.float32), np.zeros(0, dtype=np.float32)
    y = y[: n_fr * 240]

    # 1. Exact 960-pt STFT -> 64-band log-mel + frame level
    yp = np.pad(y, (360, 360), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(yp, 960)[::240][:n_fr] * WIN960
    Z = np.fft.rfft(frames, axis=-1)
    mel = 0.5 * np.log(np.abs(Z) ** 2 @ MEL_ANALYSIS + 1e-9)
    lvl = 0.5 * np.log(np.mean(frames**2, axis=-1) + 1e-9)

    # 2. Fast autocorrelation F0 + voicing on 70-340 Hz bandpass
    ylp = signal.sosfiltfilt(SOS_LP_F0, y.astype(np.float64)).astype(np.float32)
    yp_lp = np.pad(ylp, (240, 240), mode="reflect")
    f0 = np.full(n_fr, 115.0, dtype=np.float32)
    voic = np.zeros(n_fr, dtype=np.float32)
    win_l = 720
    for fi in range(n_fr):
        seg = yp_lp[fi * 240 : fi * 240 + win_l]
        e0 = float(np.dot(seg, seg))
        if e0 < 1e-4:
            continue
        # FFT autocorrelation (fast O(N log N))
        sp = np.fft.rfft(seg, n=1024)
        ac = np.fft.irfft(sp * np.conj(sp), n=1024)[:340]
        r = ac / (ac[0] + 1e-12)
        pk_lag = 85 + int(np.argmax(r[85:330]))
        r_pk = float(r[pk_lag])
        voic[fi] = float(np.clip((r_pk - 0.32) / 0.50, 0.0, 1.0))
        if r_pk > 0.35:
            # Parabolic interpolation around peak lag for smooth F0
            if 85 < pk_lag < 329:
                a, b, c = r[pk_lag - 1], r[pk_lag], r[pk_lag + 1]
                denom = a - 2.0 * b + c
                delta = 0.5 * (a - c) / denom if abs(denom) > 1e-9 else 0.0
                lag = pk_lag + np.clip(delta, -0.5, 0.5)
            else:
                lag = float(pk_lag)
            f0[fi] = float(np.clip(sr / lag, 65.0, 270.0))

    # Median-smooth F0 on voiced frames to eliminate octave glitches, interpolate across unvoiced
    v_idx = np.where(voic > 0.45)[0]
    if len(v_idx) >= 3:
        f0_v = signal.medfilt(f0[v_idx], kernel_size=min(5, len(v_idx) | 1))
        f0 = np.interp(np.arange(n_fr), v_idx, f0_v).astype(np.float32)

    feats = np.empty((n_fr, 67), dtype=np.float32)
    feats[:, :64] = np.clip(mel, -9.0, 6.0)
    feats[:, 64] = np.clip(lvl, -9.0, 0.0)
    feats[:, 65] = f0
    feats[:, 66] = voic
    return feats, y


class StreamingCedarDataset(IterableDataset):
    """CPU-worker streaming dataset: converts public-domain text -> Original Cedar audio on the fly."""

    def __init__(
        self,
        sentences: list[str],
        voice_path: str,
        seg_frames: int = 128,
        crops_per_utt: int = 4,
        mel_jitter: float = 0.07,
        seed: int = 42,
    ):
        super().__init__()
        self.sentences = sentences
        self.voice_path = voice_path
        self.seg_frames = seg_frames
        self.crops_per_utt = crops_per_utt
        self.mel_jitter = mel_jitter
        self.seed = seed

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info is not None else 0
        # Keep each worker single-threaded so multiple CPU workers don't contend with MPS GPU
        t.set_num_threads(1)
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"

        from kokoro import KPipeline

        pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
        rng = random.Random(self.seed + 1009 * wid + os.getpid())
        np_rng = np.random.default_rng(self.seed + 7919 * wid + os.getpid())

        # Small in-memory ring buffer so we mix crops from multiple recent sentences
        ring: collections.deque[tuple[np.ndarray, np.ndarray]] = collections.deque(maxlen=24)

        def refill_one():
            for _ in range(10):
                sent = self.sentences[rng.randrange(len(self.sentences))]
                try:
                    parts = [r.audio.numpy() for r in pipe(sent, voice=self.voice_path)]
                    if not parts:
                        continue
                    y = np.concatenate(parts).astype(np.float32)
                    # Trim extreme leading/trailing dead silence
                    e = np.convolve(y * y, np.ones(480, dtype=np.float32) / 480.0, mode="same")
                    act = np.where(e > 1e-5)[0]
                    if len(act) < (self.seg_frames + 8) * 240:
                        continue
                    s0 = max(0, int(act[0]) - 240)
                    s1 = min(len(y), int(act[-1]) + 240)
                    y = y[s0:s1]
                    feats, y = extract_features_67(y)
                    if len(feats) >= self.seg_frames:
                        ring.append((feats, y))
                        return
                except Exception:
                    continue

        # Prime ring with 4 utterances per worker
        for _ in range(4):
            refill_one()

        yield_count = 0
        while True:
            if yield_count % self.crops_per_utt == 0 or len(ring) < 4:
                refill_one()
            feats, y = ring[rng.randrange(len(ring))]
            max_st = len(feats) - self.seg_frames
            st = rng.randint(0, max_st)
            f_seg = feats[st : st + self.seg_frames].copy()
            y_seg = y[st * 240 : (st + self.seg_frames) * 240].copy()

            # Light acoustic feature regularization so Vocos generalizes to WideStudent predictions
            if self.mel_jitter > 0.0:
                f_seg[:, :64] += np_rng.normal(0.0, self.mel_jitter, size=(self.seg_frames, 64)).astype(
                    np.float32
                )
            yield_count += 1
            yield t.from_numpy(f_seg), t.from_numpy(y_seg)


def measure_band_hnr_and_eq(
    y_pred: np.ndarray, y_ref: np.ndarray, sr: int = 24000
) -> tuple[float, float, dict[str, float]]:
    """Compute held-out band-by-band HNR error (1200-4500 Hz) and EQ error (100-6000 Hz) vs Cedar."""
    n = min(len(y_pred), len(y_ref))
    yp = y_pred[:n].astype(np.float64)
    yr = y_ref[:n].astype(np.float64)
    yp = yp / (np.sqrt(np.mean(yp * yp)) + 1e-12)
    yr = yr / (np.sqrt(np.mean(yr * yr)) + 1e-12)

    # Pitch lags from reference
    ylp = signal.sosfiltfilt(SOS_LP_F0, yr)
    hop, win = 240, 720
    n_fr = (n - win) // hop
    lags, voiced = [], []
    for fi in range(n_fr):
        seg = ylp[fi * hop : fi * hop + win]
        if np.sum(seg * seg) < 1e-3:
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        ac /= ac[0] + 1e-12
        pk = 109 + int(np.argmax(ac[109:320]))
        if ac[pk] > 0.65:
            lags.append(pk)
            voiced.append(fi)

    hnr_bands = [(1200, 1600), (1600, 2200), (2200, 3200), (3200, 4500)]
    eq_bands = [(100, 400), (400, 900), (900, 1600), (1600, 2600), (2600, 4500), (4500, 6500)]

    hnr_errs = []
    details = {}
    for lo, hi in hnr_bands:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
        bp_p = signal.sosfiltfilt(sos, yp)
        bp_r = signal.sosfiltfilt(sos, yr)
        rp_l, rr_l = [], []
        for fi, L in zip(voiced, lags):
            s0 = fi * hop
            if s0 + 2 * L + 10 >= n:
                continue
            a, b = bp_p[s0 : s0 + L], bp_p[s0 + L : s0 + 2 * L]
            rp_l.append(np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12))
            a, b = bp_r[s0 : s0 + L], bp_r[s0 + L : s0 + 2 * L]
            rr_l.append(np.sum(a * b) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-12))
        if rp_l:
            rp = float(np.median(rp_l))
            rr = float(np.median(rr_l))
            hp = 10.0 * math.log10(max(rp, 1e-5) / max(1.0 - rp, 1e-5))
            hr = 10.0 * math.log10(max(rr, 1e-5) / max(1.0 - rr, 1e-5))
            hnr_errs.append(abs(hp - hr))
            details[f"dHNR_{lo}"] = hp - hr

    eq_errs = []
    for lo, hi in eq_bands:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
        ep = 10.0 * math.log10(np.mean(signal.sosfiltfilt(sos, yp) ** 2) + 1e-12)
        er = 10.0 * math.log10(np.mean(signal.sosfiltfilt(sos, yr) ** 2) + 1e-12)
        eq_errs.append(abs(ep - er))
    return float(np.mean(hnr_errs)) if hnr_errs else 0.0, float(np.mean(eq_errs)), details


def build_val_set(voice_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Synthesize fixed held-out Original Cedar validation items once at startup."""
    from kokoro import KPipeline

    t.set_num_threads(4)
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
    items = []
    for s in VAL_SENTENCES:
        parts = [r.audio.numpy() for r in pipe(s, voice=voice_path)]
        y = np.concatenate(parts).astype(np.float32)
        feats, y = extract_features_67(y)
        items.append((feats, y))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming CPU->GPU HybridVocos88 trainer with early stopping.")
    ap.add_argument("--corpus", type=pathlib.Path, default=pathlib.Path("data/corpus/sentences.txt"))
    ap.add_argument("--voice", type=pathlib.Path, default=pathlib.Path("voices/cedar/am_cedar.pt"))
    ap.add_argument("--warm-start", type=pathlib.Path, default=pathlib.Path("data/checkpoints/hv88_final_7bit.pt"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/checkpoints/hv88_debuzz_best.pt"))
    ap.add_argument("--sample-dir", type=pathlib.Path, default=None)
    ap.add_argument("--fc-lo", type=float, default=1200.0)
    ap.add_argument("--fc-hi", type=float, default=2500.0)
    ap.add_argument("--hcap-lo", type=float, default=2000.0)
    ap.add_argument("--hcap-hi", type=float, default=4200.0)
    ap.add_argument("--ah-cap", type=float, default=0.08)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=150)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--min-delta", type=float, default=0.008)
    ap.add_argument("--lr-g", type=float, default=1.8e-4)
    ap.add_argument("--lr-d", type=float, default=1.5e-4)
    args = ap.parse_args()

    dev = t.device("cuda" if t.cuda.is_available() else ("mps" if t.backends.mps.is_available() else "cpu"))
    print(
        f"Streaming HybridVocos88 Trainer | dev={dev} | fc={args.fc_lo:.0f}-{args.fc_hi:.0f} Hz | "
        f"hcap={args.hcap_lo:.0f}-{args.hcap_hi:.0f} Hz | ah_cap={args.ah_cap} | mix_bias=0.0 | "
        f"workers={args.workers} bs={args.batch_size}",
        flush=True,
    )

    sentences = [line.strip() for line in args.corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(sentences):,d} public-domain sentences from {args.corpus}", flush=True)

    print("Building fixed held-out Original Cedar validation set...", flush=True)
    val_items = build_val_set(str(args.voice))
    val_sec = sum(len(y) for _, y in val_items) / 24000.0
    print(f"Validation set ready: {len(val_items)} passages ({val_sec:.1f} s)", flush=True)

    # Load warm-start checkpoint (keep frozen WideStudent inside output checkpoint!)
    ck = t.load(args.warm_start, map_location="cpu", weights_only=True)
    student_sd = ck["student"]
    dim = int(ck.get("dim", 144))

    gen = HybridVocos88(
        fc_lo=args.fc_lo,
        fc_hi=args.fc_hi,
        dim=dim,
        n_blocks=4,
        hcap_lo=args.hcap_lo,
        hcap_hi=args.hcap_hi,
        mix_bias=0.0,
        ah_cap_voiced=args.ah_cap,
    )
    # Load compatible weights (strip old QAT parametrization wrapper before re-attaching cleanly)
    old_gen_sd = {k.replace("parametrizations.weight.original", "weight"): v for k, v in ck["gen"].items()}
    # Drop fixed crossover/hcap buffers from old checkpoint so new fc/hcap take effect!
    for bk in ("w_klt_480", "w_voc_480", "hcap_480"):
        old_gen_sd.pop(bk, None)
    missing, unexpected = gen.load_state_dict(old_gen_sd, strict=False)
    print(f"Warm-started HybridVocos88 from {args.warm_start} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    enable_7bit_qat(gen)
    gen = gen.to(dev)
    disc = MultiDisc().to(dev)

    stft_loss = MultiResSTFTLoss().to(dev)
    hnr_loss = BandHNRLoss().to(dev)
    mel_mat_960 = t.from_numpy(MEL_ANALYSIS).to(dev)
    win_960 = t.hann_window(960, device=dev)

    def mel64_t(y: t.Tensor) -> t.Tensor:
        frames = F.pad(y, (360, 360), mode="reflect").unfold(1, 960, 240) * win_960
        Z = t.fft.rfft(frames, dim=-1)
        return 0.5 * t.log(Z.abs().square() @ mel_mat_960 + 1e-9)

    opt_g = t.optim.AdamW(gen.parameters(), lr=args.lr_g, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = t.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = t.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.max_steps, eta_min=args.lr_g * 0.1)
    sched_d = t.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.max_steps, eta_min=args.lr_d * 0.1)

    if args.sample_dir is not None:
        args.sample_dir.mkdir(parents=True, exist_ok=True)
        sf.write(args.sample_dir / "ref_story_cedar.wav", val_items[0][1], 24000, subtype="PCM_16")

    @t.inference_mode()
    def evaluate(step_num: int):
        gen.eval()
        stfts, hnrs, eqs = [], [], []
        story_pred = None
        last_det = {}
        for idx, (f_np, y_np) in enumerate(val_items):
            ft = t.from_numpy(f_np[None]).to(dev)
            yt = t.from_numpy(y_np[None]).to(dev)
            yp, _, _, _ = gen.forward_train(ft, seed=42)
            stfts.append(float(stft_loss(yp, yt).item()))
            yp_np = yp[0].cpu().numpy()
            if idx == 0:
                story_pred = yp_np
            h_err, e_err, det = measure_band_hnr_and_eq(yp_np, y_np)
            hnrs.append(h_err)
            eqs.append(e_err)
            if idx == 0:
                last_det = det
        gen.train()
        v_stft = float(np.mean(stfts))
        v_hnr = float(np.mean(hnrs))
        v_eq = float(np.mean(eqs))
        v_score = v_stft + 0.08 * v_hnr + 0.08 * v_eq
        if args.sample_dir is not None and story_pred is not None and (step_num == 0 or step_num % (args.eval_every * 2) == 0):
            sf.write(args.sample_dir / f"step_{step_num:04d}_story.wav", np.clip(story_pred, -1.0, 1.0), 24000, subtype="PCM_16")
        det_str = " ".join(f"{k}={v:+.1f}" for k, v in last_det.items())
        return v_stft, v_hnr, v_eq, v_score, det_str

    v0_stft, v0_hnr, v0_eq, best_score, det0 = evaluate(0)
    print(
        f"VAL @    0 | stft={v0_stft:.4f} hnr_err={v0_hnr:.2f}dB eq_err={v0_eq:.2f}dB "
        f"score={best_score:.4f} | {det0}",
        flush=True,
    )

    ds = StreamingCedarDataset(
        sentences=sentences,
        voice_path=str(args.voice),
        seg_frames=128,
        crops_per_utt=4,
        mel_jitter=0.07,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.workers,
        prefetch_factor=4 if args.workers > 0 else None,
        persistent_workers=args.workers > 0,
    )

    t0 = time.monotonic()
    stale_evals = 0
    best_step = 0
    it = iter(loader)

    for step in range(1, args.max_steps + 1):
        f_b, y_ref = next(it)
        f_b = f_b.to(dev)
        y_ref = y_ref.to(dev)

        # 1. Forward generator (KLSYN88 + phase-locked Vocos-480 with 7-bit QAT)
        y_pred, y_k88, phys, v_b = gen.forward_train(f_b)

        # 2. Update MultiDisc (after 150-step warmup so generator adapts cleanly to new crossover first)
        use_gan = step > 150
        d_loss_val = 0.0
        if use_gan:
            opt_d.zero_grad(set_to_none=True)
            d_real, _ = disc(y_ref)
            d_fake, _ = disc(y_pred.detach())
            l_d = sum(F.mse_loss(r, t.ones_like(r)) + F.mse_loss(fk, t.zeros_like(fk)) for r, fk in zip(d_real, d_fake))
            l_d = l_d / len(d_real)
            l_d.backward()
            t.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_d.step()
            d_loss_val = float(l_d.item())

        # 3. Update Generator
        opt_g.zero_grad(set_to_none=True)
        l_stft = stft_loss(y_pred, y_ref)
        l_mel = (mel64_t(y_pred) - mel64_t(y_ref)).abs().mean()
        # Direct KLSYN88 low-band supervision (<1400 Hz) so KLSYN88 stays solid and phase-coherent
        l_k88_mel = (mel64_t(y_k88)[..., :26] - mel64_t(y_ref)[..., :26]).abs().mean()
        # Direct Band-HNR anti-buzz loss across 1100-4600 Hz!
        l_hnr = hnr_loss(y_pred, y_ref, f_b[..., 65], v_b)

        l_g = 2.0 * l_stft + 1.5 * l_mel + 0.8 * l_k88_mel + 2.5 * l_hnr

        if use_gan:
            d_real_g, fm_real = disc(y_ref)
            d_fake_g, fm_fake = disc(y_pred)
            l_adv = sum(F.mse_loss(fk, t.ones_like(fk)) for fk in d_fake_g) / len(d_fake_g)
            l_fm = 0.0
            n_fm = 0
            for fr_list, ff_list in zip(fm_real, fm_fake):
                for fr, ff in zip(fr_list, ff_list):
                    l_fm = l_fm + (ff - fr.detach()).abs().mean()
                    n_fm += 1
            l_fm = l_fm / max(n_fm, 1)
            gan_w = min(1.0, (step - 150) / 300.0)
            l_g = l_g + gan_w * (0.25 * l_adv + 1.2 * l_fm)

        l_g.backward()
        t.nn.utils.clip_grad_norm_(gen.parameters(), 3.0)
        opt_g.step()
        sched_g.step()
        if use_gan:
            sched_d.step()

        if step % 50 == 0:
            elapsed = time.monotonic() - t0
            print(
                f"step {step:4d}/{args.max_steps} | stft={l_stft.item():.3f} mel={l_mel.item():.3f} "
                f"hnr={l_hnr.item():.3f} d={d_loss_val:.3f} | {step/elapsed:.2f} st/s ({elapsed:.0f}s)",
                flush=True,
            )

        if step % args.eval_every == 0:
            v_stft, v_hnr, v_eq, v_score, det = evaluate(step)
            improved = (best_score - v_score) >= args.min_delta
            marker = ""
            if improved:
                best_score = v_score
                best_step = step
                stale_evals = 0
                marker = " *BEST*"
                args.out.parent.mkdir(parents=True, exist_ok=True)
                t.save(
                    {
                        "student": student_sd,
                        "gen": gen.state_dict(),
                        "dim": dim,
                        "fc_lo": args.fc_lo,
                        "fc_hi": args.fc_hi,
                        "hcap_lo": args.hcap_lo,
                        "hcap_hi": args.hcap_hi,
                        "mix_bias": 0.0,
                        "ah_cap_voiced": args.ah_cap,
                        "step": step,
                        "score": v_score,
                    },
                    args.out,
                )
            else:
                stale_evals += 1
                marker = f" (stale {stale_evals}/{args.patience})"
            print(
                f"VAL @ {step:4d} | stft={v_stft:.4f} hnr_err={v_hnr:.2f}dB eq_err={v_eq:.2f}dB "
                f"score={v_score:.4f}{marker} | {det}",
                flush=True,
            )
            if stale_evals >= args.patience and step >= 600:
                print(
                    f"Early stopping at step {step}: diminishing returns reached "
                    f"(best score {best_score:.4f} at step {best_step}).",
                    flush=True,
                )
                break

    print(f"Training complete! Best checkpoint: {args.out} (step {best_step}, score={best_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
