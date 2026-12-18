#!/usr/bin/env python3
"""Export a trained Orator checkpoint (.pt) into the compact 7-bit ORV3 binary format.

Usage:
    python3 tools/train/export_weights.py data/checkpoints/hv88_final_7bit.pt voices/cedar/orator_cedar.bin

Binary format (little-endian, 4-byte aligned throughout):
  Header (32 bytes):
    magic:      "ORV3" (4B)
    stu_w:      u32 (160)
    voc_dim:    u32 (144)
    voc_hid:    u32 (288)
    n_blocks:   u32 (4)
    fc_lo_hz:   f32 (1400.0)
    fc_hi_hz:   f32 (3400.0)
    log_gain:   f32 (gen.log_gain)
  1. WideStudent (dilations [1, 2, 4, 8, 2], 7-bit symmetric per-row packed)
  2. HybridVocos88 (dim=144, hid=288, 4 ConvNeXt blocks, 7-bit packed)
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys

import numpy as np
import torch as t

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from model import HybridVocos88, WideStudent, enable_7bit_qat


def pack_f32(buf: bytearray, arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f4")
    buf.extend(a.tobytes())


def pack_7bit_matrix(buf: bytearray, mat: np.ndarray) -> None:
    """Pack (m, n) float32 matrix as scales[m] f32 + 7-bit unsigned (q+63), padded to 4B."""
    mat = np.ascontiguousarray(mat, dtype=np.float32)
    m, n = mat.shape
    scales = np.maximum(np.max(np.abs(mat), axis=1) / 63.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(mat / scales[:, None]), -63, 63).astype(np.int32) + 63
    pack_f32(buf, scales)

    flat = q.ravel()
    total_bits = m * n * 7
    n_bytes = ((total_bits + 31) // 32) * 4
    packed = bytearray(n_bytes + 2)
    bit_pos = 0
    for v in flat:
        byte_i = bit_pos >> 3
        shift = bit_pos & 7
        val = int(v) << shift
        packed[byte_i] |= val & 0xFF
        packed[byte_i + 1] |= (val >> 8) & 0xFF
        bit_pos += 7
    buf.extend(packed[:n_bytes])


def pack_linear(buf: bytearray, w: t.Tensor, b: t.Tensor) -> None:
    pack_7bit_matrix(buf, w.detach().cpu().numpy())
    pack_f32(buf, b.detach().cpu().numpy())


def pack_linear_f32(buf: bytearray, w: t.Tensor, b: t.Tensor) -> None:
    pack_f32(buf, w.detach().cpu().numpy())
    pack_f32(buf, b.detach().cpu().numpy())


def load_state_compat(module: t.nn.Module, sd: dict) -> None:
    """Load state_dict whether QAT parametrizations are present or already flattened."""
    has_param = any("parametrizations.weight.original" in k for k in sd)
    if has_param:
        enable_7bit_qat(module)
        module.load_state_dict(sd, strict=False)
    else:
        clean = {k.replace("parametrizations.weight.original", "weight"): v for k, v in sd.items()}
        module.load_state_dict(clean, strict=False)


def export_checkpoint(ckpt_path: pathlib.Path, out_path: pathlib.Path) -> int:
    ck = t.load(ckpt_path, map_location="cpu", weights_only=True)
    dim = int(ck.get("dim", 144))
    hid = dim * 2
    fc_lo = float(ck.get("fc_lo", 1400.0))
    fc_hi = float(ck.get("fc_hi", 3400.0))

    stu = WideStudent(width=160)
    gen = HybridVocos88(fc_lo=fc_lo, fc_hi=fc_hi, dim=dim, n_blocks=4)
    load_state_compat(stu, ck["student"])
    load_state_compat(gen, ck["gen"])
    stu.eval()
    gen.eval()

    buf = bytearray()
    buf.extend(b"ORV3")
    buf.extend(struct.pack("<IIIIfff", 160, dim, hid, 4, fc_lo, fc_hi, float(gen.log_gain.item())))

    # 1. WideStudent
    pack_7bit_matrix(buf, stu.embed.weight.detach().cpu().numpy())
    for blk in stu.enc:
        pack_f32(buf, blk.norm.weight.detach().cpu().numpy())
        pack_f32(buf, blk.norm.bias.detach().cpu().numpy())
        pack_linear(buf, blk.mix.weight, blk.mix.bias)
        pack_linear(buf, blk.out.weight, blk.out.bias)
    pack_linear_f32(buf, stu.dur.weight, stu.dur.bias)
    pack_linear(buf, stu.join.weight, stu.join.bias)
    for blk in stu.dec:
        pack_f32(buf, blk.norm.weight.detach().cpu().numpy())
        pack_f32(buf, blk.norm.bias.detach().cpu().numpy())
        pack_linear(buf, blk.mix.weight, blk.mix.bias)
        pack_linear(buf, blk.out.weight, blk.out.bias)
    pack_linear(buf, stu.proj.weight, stu.proj.bias)

    stu_bytes = len(buf)

    # 2. HybridVocos88
    ew = gen.entry.weight.detach().cpu().permute(0, 2, 1).contiguous().reshape(dim, 335)
    pack_linear(buf, ew, gen.entry.bias)
    for blk in gen.blocks:
        pack_f32(buf, blk.dw.weight.detach().cpu().numpy().reshape(dim, 7))
        pack_f32(buf, blk.dw.bias.detach().cpu().numpy())
        pack_f32(buf, blk.norm.weight.detach().cpu().numpy())
        pack_f32(buf, blk.norm.bias.detach().cpu().numpy())
        pack_linear(buf, blk.pw1.weight, blk.pw1.bias)
        pack_linear(buf, blk.pw2.weight, blk.pw2.bias)
        pack_f32(buf, blk.gamma.detach().cpu().numpy())
    pack_f32(buf, gen.final_norm.weight.detach().cpu().numpy())
    pack_f32(buf, gen.final_norm.bias.detach().cpu().numpy())
    pack_linear(buf, gen.head_k88.weight, gen.head_k88.bias)
    pack_linear(buf, gen.head_mag.weight, gen.head_mag.bias)
    pack_linear(buf, gen.head_ph.weight, gen.head_ph.bias)
    pack_linear(buf, gen.head_mix.weight, gen.head_mix.bias)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    print(
        f"Wrote {out_path}: total={len(buf):,d} B ({len(buf)/1024:.1f} KiB) | "
        f"WideStudent={stu_bytes/1024:.1f} KiB | HybridVocos88={(len(buf)-stu_bytes)/1024:.1f} KiB"
    )
    return len(buf)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Orator PyTorch checkpoint to ORV3 7-bit binary.")
    ap.add_argument("checkpoint", type=pathlib.Path, help="Input .pt checkpoint path")
    ap.add_argument("output", type=pathlib.Path, help="Output .bin path")
    args = ap.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
