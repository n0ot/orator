#!/usr/bin/env python3
"""Wide-context prosody distillation trainer for Orator's WideStudent (dilations [1, 2, 4, 8, 2]).

Expects a compressed prosody dataset `.npz` containing:
  - tok_ids: int16/int32 flattened token IDs
  - dur_raw: float32 teacher raw durations (in 25 ms frames)
  - dur_u8:  uint8 rounded integer durations
  - f0_q6:   uint16 fixed-point F0 targets (Hz * 64) at 12.5 ms resolution
  - tok_off: int64 utterance offsets into tok_ids / dur_*
  - frm_off: int64 utterance offsets into 25 ms frames (f0_q6 is 2x this)

Usage:
    python3 tools/train/train_prosody.py --dataset prosody.npz --warm-start base.pt --out wide_student_qat.pt
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import torch as t
from torch.nn import functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import WideStudent, build_position_features, enable_7bit_qat


def duration_loss(pred_log_dur: t.Tensor, target_raw: t.Tensor) -> t.Tensor:
    target = target_raw.clamp(1.0, 30.0)
    pred = t.exp(pred_log_dur).clamp(1.0, 30.0)
    l_log = (pred_log_dur - t.log(target)).abs().mean()
    l_lin = (pred - target).abs().mean() * 0.15
    l_tot = (pred.sum(dim=-1) - target.sum(dim=-1)).abs().mean() / target.shape[-1]
    return l_log + l_lin + 0.5 * l_tot


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Orator WideStudent prosody with 7-bit QAT.")
    ap.add_argument("--dataset", type=pathlib.Path, required=True, help="Input prosody .npz dataset")
    ap.add_argument("--warm-start", type=pathlib.Path, default=None, help="Optional checkpoint .pt")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output checkpoint .pt")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    args = ap.parse_args()

    dev = t.device(
        "cuda" if t.cuda.is_available() else ("mps" if t.backends.mps.is_available() else "cpu")
    )
    data = np.load(args.dataset)
    tok_ids = data["tok_ids"]
    dur_raw = data["dur_raw"]
    dur_u8 = data["dur_u8"]
    f0_q6 = data["f0_q6"]
    tok_off = data["tok_off"]
    frm_off = data["frm_off"]
    n_utts = len(tok_off) - 1
    hours = float(frm_off[-1]) * 0.025 / 3600.0
    print(f"Loaded {n_utts:,d} utterances ({hours:.1f} h) on {dev}", flush=True)

    stu = WideStudent(width=160)
    if args.warm_start and args.warm_start.exists():
        ck = t.load(args.warm_start, map_location="cpu", weights_only=True)
        sd = ck["student"] if "student" in ck else ck
        clean = {k.replace("parametrizations.weight.original", "weight"): v for k, v in sd.items()}
        stu.load_state_dict(clean, strict=False)
        print(f"Warm-started from {args.warm_start}", flush=True)
    enable_7bit_qat(stu)
    stu = stu.to(dev)

    opt = t.optim.AdamW(stu.parameters(), lr=args.lr, betas=(0.85, 0.99), weight_decay=1e-4)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.075)
    rng = np.random.default_rng(42)
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        idxs = rng.integers(0, n_utts, size=args.batch_size)
        loss_dur = t.tensor(0.0, device=dev)
        loss_f0 = t.tensor(0.0, device=dev)

        for bi in idxs:
            ts, te = int(tok_off[bi]), int(tok_off[bi + 1])
            fs, fe = int(frm_off[bi]), int(frm_off[bi + 1])
            ids_i = tok_ids[ts:te].astype(np.int64)
            raw_i = dur_raw[ts:te].astype(np.float32)
            du8_i = dur_u8[ts:te].astype(np.int64)
            f0_i = f0_q6[fs * 2 : fe * 2].astype(np.float32) / 64.0

            pos_i, ix_i = build_position_features(du8_i)
            a = t.from_numpy(ids_i).to(dev)[None, :, None]
            ix = t.from_numpy(ix_i).to(dev)[None]
            pos = t.from_numpy(pos_i).to(dev)[None]
            dr, _, o = stu(a, ix, pos)

            loss_dur = loss_dur + duration_loss(dr, t.from_numpy(raw_i).to(dev)[None])
            n_f = min(o.shape[1], len(f0_i))
            f0_tgt = t.from_numpy(f0_i[:n_f]).to(dev)[None]
            vm = (f0_tgt > 55.0).float()
            if vm.sum() > 4.0:
                log_p = o[:, :n_f, 65] / 3.0
                log_t = t.log(f0_tgt.clamp(55.0, 320.0) / 110.0)
                l_abs = ((log_p - log_t).abs() * vm).sum() / vm.sum()
                vm2 = vm[:, 1:] * vm[:, :-1]
                l_slope = (
                    ((log_p[:, 1:] - log_p[:, :-1]) - (log_t[:, 1:] - log_t[:, :-1])).abs() * vm2
                ).sum() / vm2.sum().clamp_min(1.0)
                loss_f0 = loss_f0 + (l_abs + 2.0 * l_slope)

        loss = (loss_dur + 3.0 * loss_f0) / float(args.batch_size)
        loss.backward()
        t.nn.utils.clip_grad_norm_(stu.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == args.steps:
            elapsed = time.monotonic() - t0
            print(
                f"step {step:5d}/{args.steps} | loss={loss.item():.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | {elapsed:.1f}s",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t.save({"student": stu.state_dict()}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
