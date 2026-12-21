from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from wavemem.config import WaveletConfig

SUBBAND_NAMES: tuple[str, ...] = ("LL2", "LH2", "HL2", "HH2", "LH1", "HL1", "HH1")


def rgb_to_ycbcr(images: torch.Tensor) -> torch.Tensor:
    """Convert RGB tensor in [0, 1] with shape (B, 3, H, W) to YCbCr."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected (B, 3, H, W) tensor, got {tuple(images.shape)}")
    r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


def _get_1d_wavelet_filters(wavelet_type: str) -> tuple[torch.Tensor, torch.Tensor]:
    w = wavelet_type.lower()
    if w == "haar":
        s = 1.0 / math.sqrt(2.0)
        lo = torch.tensor([s, s], dtype=torch.float32)
        hi = torch.tensor([s, -s], dtype=torch.float32)
        return lo, hi
    if w == "db2":
        denom = 4.0 * math.sqrt(2.0)
        sq3 = math.sqrt(3.0)
        lo = torch.tensor(
            [(1.0 + sq3) / denom, (3.0 + sq3) / denom, (3.0 - sq3) / denom, (1.0 - sq3) / denom],
            dtype=torch.float32,
        )
        hi = torch.tensor([lo[3], -lo[2], lo[1], -lo[0]], dtype=torch.float32)
        return lo, hi
    raise ValueError(f"Unsupported wavelet_type '{wavelet_type}'. Use 'haar' or 'db2'.")


class DWT2D(nn.Module):
    """Pure-PyTorch GPU-friendly single-level 2D Discrete Wavelet Transform."""

    def __init__(self, wavelet_type: str = "haar") -> None:
        super().__init__()
        lo, hi = _get_1d_wavelet_filters(wavelet_type)
        ll = torch.outer(lo, lo)
        lh = torch.outer(lo, hi)
        hl = torch.outer(hi, lo)
        hh = torch.outer(hi, hi)
        bank = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("bank", bank)
        self.kernel_size = int(lo.numel())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        pad_h = (h % 2) + (self.kernel_size - 2)
        pad_w = (w % 2) + (self.kernel_size - 2)
        if pad_h > 0 or pad_w > 0:
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")

        weight = self.bank.repeat(c, 1, 1, 1)
        out = F.conv2d(x, weight, stride=2, groups=c)
        out = out.view(b, c, 4, out.shape[-2], out.shape[-1])
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]


def local_contrast_normalize(x: torch.Tensor, kernel_size: int = 5, eps: float = 1e-4) -> torch.Tensor:
    """Illumination-decoupling local contrast normalization on LL2 sub-band."""
    if kernel_size <= 1:
        return x
    pad = kernel_size // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    local_mean = F.avg_pool2d(x_pad, kernel_size=kernel_size, stride=1)
    local_sq = F.avg_pool2d(x_pad * x_pad, kernel_size=kernel_size, stride=1)
    local_var = torch.clamp(local_sq - local_mean * local_mean, min=0.0)
    local_std = torch.sqrt(local_var + eps)
    return (x - local_mean) / local_std


def _luminance_envelope(ll: torch.Tensor, kernel_size: int = 5, eps: float = 0.08) -> torch.Tensor:
    """Smooth local luminance envelope |LL_Y| for illumination-invariant high-frequency ratios."""
    lum = ll[:, 0:1].abs()
    if kernel_size > 1:
        pad = kernel_size // 2
        lum = F.avg_pool2d(F.pad(lum, (pad, pad, pad, pad), mode="reflect"), kernel_size=kernel_size, stride=1)
    return lum + eps


class MultiResWaveletExtractor(nn.Module):
    """Illumination-Normalized 2-level 2D DWT extractor aligned to patch grid (h, w).

    Dividing high-frequency bands (LH, HL, HH) by the smooth local luminance envelope |LL_Y| + eps
    cancels multiplicative illumination fields I'(x,y) = L(x,y) * R(x,y) while preserving sharp
    micro-defect contrast spikes.

    Output shape: (B, h*w, 7, 9) where:
      - 7 sub-bands: (LL2, LH2, HL2, HH2, LH1, HL1, HH1)
      - 9 channels per sub-band: 3 color channels x 3 stats (mean|x|, std(x), max|x|)
    """

    def __init__(self, cfg: WaveletConfig) -> None:
        super().__init__()
        if cfg.levels != 2:
            raise ValueError("MultiResWaveletExtractor currently supports levels=2 (7 sub-bands).")
        self.cfg = cfg
        self.dwt = DWT2D(cfg.wavelet_type)
        self.num_subbands = len(SUBBAND_NAMES)
        self.subband_dim = 9

    def decompose(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        x = rgb_to_ycbcr(images) if self.cfg.use_ycbcr else images
        ll1, lh1, hl1, hh1 = self.dwt(x)
        ll2, lh2, hl2, hh2 = self.dwt(ll1)

        env1 = _luminance_envelope(ll1, kernel_size=self.cfg.ll_lcn_kernel)
        env2 = _luminance_envelope(ll2, kernel_size=self.cfg.ll_lcn_kernel)
        ll2_norm = local_contrast_normalize(ll2, kernel_size=self.cfg.ll_lcn_kernel)

        return {
            "LL2": ll2_norm,
            "LH2": lh2 / env2,
            "HL2": hl2 / env2,
            "HH2": hh2 / env2,
            "LH1": lh1 / env1,
            "HL1": hl1 / env1,
            "HH1": hh1 / env1,
        }

    def _pool_subband(self, band: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        abs_band = band.abs()
        mean_abs = F.adaptive_avg_pool2d(abs_band, grid_hw)
        mean_val = F.adaptive_avg_pool2d(band, grid_hw)
        mean_sq = F.adaptive_avg_pool2d(band * band, grid_hw)
        std_val = torch.sqrt(torch.clamp(mean_sq - mean_val * mean_val, min=0.0) + 1e-6)
        # 2x2 local support suppresses isolated 1-px impulse spikes while preserving cracks
        if abs_band.shape[-2] >= 2 and abs_band.shape[-1] >= 2:
            local_peak = F.avg_pool2d(abs_band, kernel_size=2, stride=1)
        else:
            local_peak = abs_band
        max_abs = F.adaptive_max_pool2d(local_peak, grid_hw)
        stats = torch.cat([mean_abs, std_val, max_abs], dim=1)
        b, c, h, w = stats.shape
        return stats.permute(0, 2, 3, 1).reshape(b, h * w, c)

    def forward(self, images: torch.Tensor, grid_hw: tuple[int, int]) -> torch.Tensor:
        subbands = self.decompose(images)
        pooled = [self._pool_subband(subbands[name], grid_hw) for name in SUBBAND_NAMES]
        return torch.stack(pooled, dim=2)