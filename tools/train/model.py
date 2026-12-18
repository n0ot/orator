"""Self-contained PyTorch definitions for Orator's acoustic pipeline.

Contains:
  - WideStudent: wide-context phoneme-to-acoustic student (dilations [1, 2, 4, 8, 2], w=160)
  - HybridVocos88: unified KLSYN88 time-domain low-band + phase-locked 480-pt Vocos upper/unvoiced
  - 7-bit symmetric per-row STE quantization-aware training (QAT)
  - MultiResSTFTLoss + Multi-Period / Multi-Resolution discriminators (MultiDisc)
"""

from __future__ import annotations

import math
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
import torch.nn.utils.parametrize as P
from torch.nn.utils.parametrizations import weight_norm


WIDE_DILATIONS = (1, 2, 4, 8, 2)
N_KLSYN_PARAMS = 28
B_MIN = (35.0, 50.0, 70.0, 100.0, 120.0, 150.0)
B_MAX = (280.0, 420.0, 550.0, 650.0, 800.0, 1100.0)

MEL_EDGES = np.geomspace(650.0, 12650.0, 66) - 650.0


def build_mel_mat_480() -> np.ndarray:
    """Linear interpolation matrix mapping 64 log-spaced mel bands to 241 FFT bins (0..12 kHz)."""
    centers = 0.5 * (MEL_EDGES[:-2] + MEL_EDGES[2:])
    freqs = np.linspace(0.0, 12000.0, 241)
    mat = np.zeros((64, 241), dtype=np.float32)
    for k, freq in enumerate(freqs):
        if freq <= centers[0]:
            mat[0, k] = 1.0
        elif freq >= centers[-1]:
            mat[63, k] = 1.0
        else:
            j = int(np.searchsorted(centers, freq)) - 1
            w = (freq - centers[j]) / (centers[j + 1] - centers[j])
            mat[j, k] = 1.0 - w
            mat[j + 1, k] = w
    return mat


def fake_quant_7bit(w: t.Tensor) -> t.Tensor:
    """Symmetric per-row 7-bit [-63, 63] straight-through quantization."""
    flat = w.reshape(w.shape[0], -1)
    scale = (flat.abs().amax(dim=1, keepdim=True) / 63.0).clamp_min(1e-8)
    q = (flat / scale).round().clamp(-63.0, 63.0) * scale
    q = q.reshape_as(w)
    return w + (q - w).detach()


class QATParam(nn.Module):
    def forward(self, w: t.Tensor) -> t.Tensor:
        return fake_quant_7bit(w)


def enable_7bit_qat(module: nn.Module) -> None:
    """Attach symmetric 7-bit STE QAT to all Linear/Conv1d layers with >= 256 weights."""
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d)) and m.weight.numel() >= 256:
            P.register_parametrization(m, "weight", QATParam())


class ResidualDilatedBlock(nn.Module):
    def __init__(self, width: int, dilation: int):
        super().__init__()
        self.d = dilation
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Linear(3 * width, width)
        self.out = nn.Linear(width, width)

    def forward(self, x: t.Tensor) -> t.Tensor:
        a = self.norm(x)
        d = self.d
        left = t.cat([a[:, :1].expand(-1, d, -1), a[:, :-d]], dim=1)
        right = t.cat([a[:, d:], a[:, -1:].expand(-1, d, -1)], dim=1)
        z = t.cat([left, a, right], dim=2)
        return x + self.out(F.silu(self.mix(z))) * 0.5


class WideStudent(nn.Module):
    """Compact wide-context phoneme-to-acoustic student (160-dim, dilations [1,2,4,8,2])."""

    def __init__(self, width: int = 160, vocab_size: int = 180):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, width)
        self.enc = nn.Sequential(*[ResidualDilatedBlock(width, d) for d in WIDE_DILATIONS])
        self.dur = nn.Linear(width, 1)
        self.aux = nn.Linear(width, 64)
        self.join = nn.Linear(width + 8, width)
        self.dec = nn.Sequential(*[ResidualDilatedBlock(width, d) for d in (1, 1, 2, 1)])
        self.proj = nn.Linear(width, 138)

    def forward(self, a: t.Tensor, ix: t.Tensor, pos: t.Tensor):
        z = self.enc(self.embed(a[:, :, 0].long()))
        h = z[t.arange(len(a), device=a.device)[:, None], ix]
        x = self.dec(self.join(t.cat([h, pos], dim=-1)))
        return self.dur(z).squeeze(-1), self.aux(z), self.proj(x).reshape(len(a), -1, 69)


def build_position_features(durations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build 8-channel frame-position features and token-index map from integer token durations."""
    d = np.asarray(durations, dtype=np.int64)
    ix = np.repeat(np.arange(len(d)), d)
    left = np.arange(len(ix)) - np.repeat(np.cumsum(d) - d, d)
    right = d[ix] - 1 - left
    pos = np.c_[
        left / d[ix],
        right / d[ix],
        np.minimum(left, 4) / 4.0,
        np.minimum(right, 4) / 4.0,
        np.log(d[ix]) / 2.0,
        left == 0,
        right == 0,
        np.minimum(d[ix], 10) / 5.0,
    ].astype(np.float32)
    return pos, ix


def pred_to_10ms(o: t.Tensor, n10: int) -> t.Tensor:
    """Resample 12.5 ms student frames (B, T12, 69) to 10 ms acoustic features (B, n10, 67)."""
    B, T12, _ = o.shape
    dev = o.device
    at = (t.arange(n10, device=dev, dtype=t.float32) + 0.5) * 0.8 - 0.5
    i0 = at.floor().long().clamp(0, T12 - 1)
    i1 = (i0 + 1).clamp(0, T12 - 1)
    w = (at - i0.float()).clamp(0.0, 1.0)[None, :, None]
    lerp = o[:, i0, :67] * (1.0 - w) + o[:, i1, :67] * w
    mel = lerp[..., :64] * 3.0 - 3.0
    lvl = lerp[..., 64:65] * 2.0 - 4.0
    f0 = 110.0 * t.exp((lerp[..., 65:66] / 3.0).clamp(-1.0, 1.2))
    voic = lerp[..., 66:67].clamp(0.0, 1.0)
    return t.cat([mel, lvl, f0, voic], dim=-1)


def norm_acoustic_features(f: t.Tensor) -> t.Tensor:
    """Normalize 67-ch acoustic features (B, T, 67) -> (B, 67, T) for HybridVocos88."""
    mel = (f[..., :64] + 3.0) / 3.0
    lvl = (f[..., 64:65] + 4.0) / 2.0
    f0 = t.log(f[..., 65:66].clamp(50.0, 320.0) / 110.0) * 2.0
    v = f[..., 66:67] * 2.0 - 1.0
    return t.cat([mel, lvl, f0, v], dim=-1).transpose(1, 2)


def rescue_voicing(f: t.Tensor) -> t.Tensor:
    """Acoustic vowel voicing rescue to suppress breathiness on weak-voicing vowels."""
    v_raw = ((f[..., 66] - 0.12) / 0.48).clamp(0.0, 1.0)
    mel = f[..., :64]
    low_e = mel[..., 2:16].mean(dim=-1)
    high_e = mel[..., 38:56].mean(dim=-1)
    en_g = ((f[..., 64] + 4.8) / 1.8).clamp(0.0, 1.0)
    v_res = ((low_e - high_e - 1.1) / 0.9).clamp(0.0, 1.0) * en_g
    return t.maximum(v_raw, 0.95 * v_res)


def unpack_klsyn88_params(
    raw: t.Tensor,
    v_in: t.Tensor | None = None,
    ah_cap_voiced: float = 0.02,
    af_cap_voiced: float = 0.06,
    tl_max: float = 0.60,
) -> t.Tensor:
    """Map unconstrained (B, T, 28) logits to bounded physical KLSYN88 vocal-tract parameters."""
    dev = raw.device
    av = t.exp(raw[..., 0].clamp(-9.0, 2.5))
    ah_raw = t.exp(raw[..., 1].clamp(-10.0, 1.5))
    af_raw = t.exp(raw[..., 2].clamp(-10.0, 2.0))
    if v_in is not None:
        ah = t.minimum(ah_raw, av * ah_cap_voiced * v_in + 5.0 * (1.0 - v_in))
        v_pure = ((v_in - 0.55) / 0.45).clamp(0.0, 1.0)
        af = t.minimum(af_raw, av * af_cap_voiced * v_pure + 5.0 * (1.0 - v_pure))
    else:
        ah, af = ah_raw, af_raw

    oq = 0.42 + 0.30 * t.sigmoid(raw[..., 3])
    ta = 0.025 + 0.115 * t.sigmoid(raw[..., 4])
    a_t = 0.05 + (tl_max - 0.05) * t.sigmoid(raw[..., 5])

    sf = t.sigmoid(raw[..., 6:12])
    f1 = 210.0 + 690.0 * sf[..., 0]
    f2 = (f1 + 310.0 + 1600.0 * sf[..., 1]).clamp(680.0, 2650.0)
    f3 = (f2 + 340.0 + 1250.0 * sf[..., 2]).clamp(1600.0, 3600.0)
    f4 = (f3 + 420.0 + 1150.0 * sf[..., 3]).clamp(2600.0, 4550.0)
    f5 = (f4 + 450.0 + 1300.0 * sf[..., 4]).clamp(3600.0, 6000.0)
    f6 = (f5 + 500.0 + 2200.0 * sf[..., 5]).clamp(4800.0, 8800.0)
    F_hz = t.stack([f1, f2, f3, f4, f5, f6], dim=-1)

    b_lo = t.tensor(B_MIN, device=dev)
    b_hi = t.tensor(B_MAX, device=dev)
    B_hz = b_lo + (b_hi - b_lo) * t.sigmoid(raw[..., 12:18])

    fnp = 220.0 + 200.0 * t.sigmoid(raw[..., 18])
    fnz = (fnp - 160.0 + 520.0 * t.sigmoid(raw[..., 19])).clamp(150.0, 850.0)
    bn = 80.0 + 180.0 * t.sigmoid(raw[..., 20])
    nm = t.sigmoid(raw[..., 21] - 1.0)

    A_par = t.exp(raw[..., 22:27].clamp(-10.0, 2.0))
    ab = t.exp(raw[..., 27].clamp(-10.0, 1.5))

    return t.cat(
        [
            t.stack([av, ah, af, oq, ta, a_t], dim=-1),
            F_hz,
            B_hz,
            t.stack([fnp, fnz, bn, nm], dim=-1),
            A_par,
            ab.unsqueeze(-1),
        ],
        dim=-1,
    )


class ConvNeXtBlock1d(nn.Module):
    def __init__(self, dim: int, hidden: int, kernel: int = 7, dilation: int = 1):
        super().__init__()
        self.dw = nn.Conv1d(
            dim, dim, kernel, padding=(kernel // 2) * dilation, dilation=dilation, groups=dim
        )
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, hidden)
        self.pw2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(t.full((dim,), 0.2))

    def forward(self, x: t.Tensor) -> t.Tensor:
        h = self.dw(x).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h)))) * self.gamma
        return x + h.transpose(1, 2)


class HybridVocos88(nn.Module):
    """Single compact backbone driving KLSYN88 (low/voiced) + Vocos-480 (upper/unvoiced)."""

    def __init__(self, fc_lo: float = 1400.0, fc_hi: float = 3400.0, dim: int = 144, n_blocks: int = 4):
        super().__init__()
        self.fc_lo = fc_lo
        self.fc_hi = fc_hi
        self.n_fft = 480
        self.hop = 240
        self.n_bins = 241

        self.register_buffer("win480", t.hann_window(480))
        self.register_buffer("mel_mat", t.from_numpy(build_mel_mat_480()))

        freqs = np.linspace(0.0, 12000.0, 241, dtype=np.float32)
        ramp = np.clip((freqs - fc_lo) / max(fc_hi - fc_lo, 100.0), 0.0, 1.0)
        w_klt = (0.5 + 0.5 * np.cos(np.pi * ramp)).astype(np.float32)
        self.register_buffer("w_klt_480", t.from_numpy(w_klt).view(1, 1, 241))
        self.register_buffer("w_voc_480", t.from_numpy(1.0 - w_klt).view(1, 1, 241))

        self.entry = nn.Conv1d(67, dim, kernel_size=5, padding=2)
        self.blocks = nn.ModuleList(
            [ConvNeXtBlock1d(dim, dim * 2, kernel=7, dilation=d) for d in (1, 2, 2, 1)[:n_blocks]]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.head_k88 = nn.Linear(dim, N_KLSYN_PARAMS)
        self.head_mag = nn.Linear(dim, self.n_bins)
        self.head_ph = nn.Linear(dim, self.n_bins)
        self.head_mix = nn.Linear(dim, 64)
        self.log_gain = nn.Parameter(t.tensor(math.log(480.0 / 960.0), dtype=t.float32))

    def encode_backbone(self, f: t.Tensor) -> t.Tensor:
        x = self.entry(norm_acoustic_features(f))
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x.transpose(1, 2))

    def _stft480(self, x: t.Tensor) -> t.Tensor:
        frames = F.pad(x, (120, 120), mode="reflect").unfold(1, 480, 240) * self.win480
        return t.fft.rfft(frames, dim=-1)

    def _istft480(self, z: t.Tensor) -> t.Tensor:
        _, T, _ = z.shape
        frames = (t.fft.irfft(z, n=480, dim=-1) * self.win480).transpose(1, 2)
        out_len = T * 240 + 240
        y = F.fold(frames, (1, out_len), (1, 480), stride=(1, 240)).flatten(1)
        w2 = self.win480.square()[None, :, None].expand(1, -1, T)
        wsum = F.fold(w2, (1, out_len), (1, 480), stride=(1, 240)).flatten(1)
        return (y / wsum.clamp_min(1e-7))[:, 120:-120]

    def vocos_upper_from_base(
        self,
        h: t.Tensor,
        f: t.Tensor,
        y_k88: t.Tensor,
        v_b: t.Tensor,
        y_carrier: t.Tensor | None = None,
        seed: int | None = None,
    ) -> t.Tensor:
        """Synthesize upper-band & unvoiced Vocos residual phase-locked to KLSYN88 base."""
        B, T, _ = f.shape
        N = T * 240
        dev = f.device
        Z_k88 = self._stft480(y_k88)
        Z_carr = self._stft480(y_carrier) if y_carrier is not None else Z_k88

        if seed is not None:
            g = t.Generator(device="cpu").manual_seed(seed + 99)
            w_nz = t.randn((B, N), generator=g).to(dev)
        else:
            w_nz = t.randn((B, N), device=dev)
        win_norm = math.sqrt(float(self.win480.square().sum().item()))
        N_z = self._stft480(w_nz) / win_norm

        k88_unit = Z_carr / Z_carr.abs().clamp_min(1e-6)
        log_mag = (f[..., :64] @ self.mel_mat) + self.log_gain + self.head_mag(h).clamp(-3.5, 3.5)
        mag = t.exp(log_mag.clamp(-11.0, 4.5))
        dphi = 0.85 * t.tanh(self.head_ph(h))
        H_ph = t.polar(t.ones_like(dphi), dphi)

        p_h = (t.sigmoid(self.head_mix(h) + (0.9 if y_carrier is not None else 0.0)) @ self.mel_mat).clamp(
            0.0, 1.0
        ) * v_b.unsqueeze(-1)
        if y_carrier is not None:
            freqs = t.linspace(0.0, 12000.0, 241, device=dev)
            ramp = ((freqs - 3600.0) / 2400.0).clamp(0.0, 1.0)
            hcap = (0.5 + 0.5 * t.cos(math.pi * ramp)).view(1, 1, 241)
            p_h = t.minimum(p_h, hcap)
        p_n = (1.0 - p_h).clamp(0.0, 1.0)

        Z_voc = mag * (t.sqrt(p_h + 1e-8) * H_ph * k88_unit + t.sqrt(p_n + 1e-8) * N_z)
        w_k = v_b.unsqueeze(-1) * self.w_klt_480
        Z_out = w_k * Z_k88 + (1.0 - w_k) * Z_voc
        return self._istft480(Z_out).clamp(-1.0, 1.0)


class MultiResSTFTLoss(nn.Module):
    def __init__(self, cfgs=((256, 64, 256), (512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))):
        super().__init__()
        self.cfgs = cfgs
        for i, (_, _, w) in enumerate(cfgs):
            self.register_buffer(f"win_{i}", t.hann_window(w))

    def forward(self, pred: t.Tensor, target: t.Tensor) -> t.Tensor:
        loss = pred.new_tensor(0.0)
        for i, (n_fft, hop, win_len) in enumerate(self.cfgs):
            win = getattr(self, f"win_{i}")
            sp = t.stft(pred, n_fft, hop, win_len, win, return_complex=True).abs()
            st = t.stft(target, n_fft, hop, win_len, win, return_complex=True).abs()
            sc = t.norm(st - sp, p="fro", dim=(-2, -1)) / t.norm(st, p="fro", dim=(-2, -1)).clamp_min(1e-5)
            lm = (t.log(sp.clamp_min(1e-5)) - t.log(st.clamp_min(1e-5))).abs().mean(dim=(-2, -1))
            loss = loss + (sc + lm).mean()
        return loss / len(self.cfgs)


class PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 16, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(16, 32, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(32, 64, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(64, 128, (5, 1), (3, 1), padding=(2, 0))),
                weight_norm(nn.Conv2d(128, 128, (3, 1), 1, padding=(1, 0))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(128, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: t.Tensor):
        feats = []
        B, C, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - (T % self.period)), mode="reflect")
            T = x.shape[-1]
        x = x.view(B, C, T // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1, -1), feats


class SpecDisc(nn.Module):
    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("win", t.hann_window(n_fft))
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 16, (3, 9), padding=(1, 4))),
                weight_norm(nn.Conv2d(16, 32, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(32, 64, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 64, (3, 9), stride=(1, 2), padding=(1, 4))),
                weight_norm(nn.Conv2d(64, 64, (3, 3), padding=(1, 1))),
            ]
        )
        self.post = weight_norm(nn.Conv2d(64, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: t.Tensor):
        feats = []
        s = t.stft(x.squeeze(1), self.n_fft, self.hop, self.n_fft, self.win, return_complex=True).abs()
        h = t.log(s.clamp_min(1e-5)).unsqueeze(1)
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            feats.append(h)
        h = self.post(h)
        feats.append(h)
        return h.flatten(1, -1), feats


class MultiDisc(nn.Module):
    """Combined Multi-Period + Multi-Resolution discriminator for 24 kHz vocoder training."""

    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList(
            [
                PeriodDisc(2),
                PeriodDisc(3),
                PeriodDisc(5),
                PeriodDisc(7),
                PeriodDisc(11),
                SpecDisc(512, 128),
                SpecDisc(1024, 256),
                SpecDisc(2048, 512),
            ]
        )

    def forward(self, y: t.Tensor):
        x = y.unsqueeze(1)
        outs, fmaps = [], []
        for d in self.discs:
            o, fm = d(x)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps
