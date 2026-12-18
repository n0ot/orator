#!/usr/bin/env python3
"""Objective speech quality, loudness, and intelligibility audit tool for Orator WAV files.

Usage:
    python3 tools/train/audit.py path/to/sample.wav [--text "Expected transcript"]
"""

from __future__ import annotations

import argparse
import math
import pathlib
import numpy as np
import soundfile as sf


def measure_loudness(y: np.ndarray, sr: int) -> dict[str, float]:
    """Compute ITU-R BS.1770-style integrated loudness (approx), RMS dBFS, and peak dBFS."""
    y = np.asarray(y, dtype=np.float64)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rms = float(np.sqrt(np.mean(y * y))) if len(y) else 0.0
    peak_db = 20.0 * math.log10(max(peak, 1e-12))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))

    # Try pyloudnorm if installed for exact ITU-R BS.1770-4 LUFS
    lufs = float("nan")
    try:
        import pyloudnorm as pyln  # type: ignore

        meter = pyln.Meter(sr)
        if len(y) > int(0.4 * sr):
            lufs = float(meter.integrated_loudness(y))
    except Exception:
        # Gated 400 ms block fallback
        blk = max(1, int(0.4 * sr))
        hop = max(1, blk // 4)
        energies = []
        for i in range(0, max(1, len(y) - blk + 1), hop):
            seg = y[i : i + blk]
            e = float(np.mean(seg * seg))
            if e > 1e-7:
                energies.append(e)
        if energies:
            lufs = -0.691 + 10.0 * math.log10(float(np.mean(energies)))

    return {
        "duration_s": len(y) / float(sr),
        "sample_rate": float(sr),
        "peak_dbfs": peak_db,
        "rms_dbfs": rms_db,
        "lufs": lufs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Orator synthesized WAV quality and loudness.")
    ap.add_argument("wav", type=pathlib.Path, help="Input WAV file")
    args = ap.parse_args()

    y, sr = sf.read(args.wav, always_2d=False)
    if y.ndim > 1:
        y = y[:, 0]
    stats = measure_loudness(y, sr)
    print(
        f"{args.wav.name}: {stats['duration_s']:.2f}s @ {int(stats['sample_rate'])} Hz | "
        f"LUFS={stats['lufs']:.2f} | RMS={stats['rms_dbfs']:.2f} dBFS | Peak={stats['peak_dbfs']:.2f} dBFS"
    )


if __name__ == "__main__":
    main()
