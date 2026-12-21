from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import time
from typing import Any
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from wavemem.backbone import FrozenSpatialBackbone
from wavemem.config import WaveMemConfig
from wavemem.frequency_gate import (
    AnalyticalMADGate,
    BaseFrequencyGate,
    GateCalibrationReport,
    IdentityWaveletGate,
    MultiResFrequencyGate,
    calibrate_frequency_gate,
)
from wavemem.memory_bank import SpectralEntropyMemoryBank
from wavemem.perturbations import IlluminationNoisePerturber
from wavemem.wavelet import SUBBAND_NAMES, MultiResWaveletExtractor


@dataclass
class PredictionResult:
    pixel_maps: torch.Tensor
    spatial_maps: torch.Tensor
    freq_maps: torch.Tensor | None
    image_scores: torch.Tensor
    subband_gates: torch.Tensor | None
    mean_subband_gates: dict[str, float]
    inference_ms: float


def _gaussian_smooth_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kh = kernel_1d.view(1, 1, 1, -1)
    kv = kernel_1d.view(1, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, kh)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, kv)
    return x


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def pil_to_tensor(image: Image.Image, image_size: int) -> torch.Tensor:
    img = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


_FROZEN_BACKBONE_CACHE: dict[tuple[Any, ...], FrozenSpatialBackbone] = {}


def _get_cached_backbone(cfg: WaveMemConfig, device: torch.device) -> FrozenSpatialBackbone:
    key = (
        cfg.backbone.name,
        tuple(cfg.backbone.layers),
        bool(cfg.backbone.pretrained),
        bool(cfg.backbone.instance_center),
        int(cfg.backbone.spatial_pool_kernel),
        int(cfg.image_size),
        str(device),
    )
    if key not in _FROZEN_BACKBONE_CACHE:
        _FROZEN_BACKBONE_CACHE[key] = FrozenSpatialBackbone(cfg.backbone, image_size=cfg.image_size).to(device)
    return _FROZEN_BACKBONE_CACHE[key]


class WaveMemFSAD:
    """WaveMem-FSAD: Wavelet-Gated Memory-Efficient Few-Shot Anomaly Detector."""

    def __init__(self, cfg: WaveMemConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.backbone = _get_cached_backbone(cfg, self.device)
        self.wavelet = MultiResWaveletExtractor(cfg.wavelet).to(self.device)
        self.gate: BaseFrequencyGate | None = self._build_gate()
        self.memory = SpectralEntropyMemoryBank(cfg.memory)

        self.grid_hw: tuple[int, int] | None = None
        self.mu_spa: float = 0.0
        self.std_spa: float = 1.0
        self.mu_freq: float = 0.0
        self.std_freq: float = 1.0
        self.effective_alpha: float = float(cfg.scoring.freq_alpha)
        self.calibration_report: GateCalibrationReport | None = None
        self.memory_stats: dict[str, float] = {}
        self.is_fitted: bool = False

    def _build_gate(self) -> BaseFrequencyGate | None:
        mode = self.cfg.gate.mode.lower()
        if mode == "disabled":
            return None
        if mode == "raw":
            return IdentityWaveletGate().to(self.device)
        if mode == "analytical":
            return AnalyticalMADGate().to(self.device)
        if mode == "learned":
            return MultiResFrequencyGate(hidden_dim=self.cfg.gate.hidden_dim).to(self.device)
        raise ValueError(f"Unknown gate.mode '{self.cfg.gate.mode}'")

    @torch.no_grad()
    def _extract_spatial(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        return self.backbone(images)

    @torch.no_grad()
    def _extract_frequency(
        self, images: torch.Tensor, grid_hw: tuple[int, int]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.gate is None:
            return None, None, None
        u = self.wavelet(images, grid_hw)
        return self.gate(u)

    @torch.no_grad()
    def _estimate_normal_stats(
        self,
        support_images: torch.Tensor,
        spa_support: torch.Tensor,
        freq_support: torch.Tensor | None,
        grid_hw: tuple[int, int],
    ) -> None:
        k_shots, n_patches, d_s = spa_support.shape
        min_std = self.cfg.scoring.min_std

        if k_shots >= 2:
            spa_dists_list: list[torch.Tensor] = []
            freq_dists_list: list[torch.Tensor] = []
            for idx in range(k_shots):
                other_mask = [j for j in range(k_shots) if j != idx]
                ref_spa = spa_support[other_mask].reshape(-1, d_s)
                d_spa = self.memory._chunked_knn_cosine_dist(
                    spa_support[idx], ref_spa, k=self.cfg.memory.knn_k
                )
                spa_dists_list.append(d_spa)
                if freq_support is not None:
                    d_f = freq_support.shape[-1]
                    ref_freq = freq_support[other_mask].reshape(-1, d_f)
                    d_freq = self.memory._chunked_knn_l2_dist(
                        freq_support[idx], ref_freq, k=self.cfg.memory.knn_k
                    )
                    freq_dists_list.append(d_freq)

            all_spa = torch.cat(spa_dists_list, dim=0)
            self.mu_spa = float(all_spa.mean().item())
            self.std_spa = max(float(all_spa.std(unbiased=False).item()), min_std)
            if freq_dists_list:
                all_freq = torch.cat(freq_dists_list, dim=0)
                self.mu_freq = float(all_freq.mean().item())
                self.std_freq = max(float(all_freq.std(unbiased=False).item()), min_std)
                self._update_effective_alpha(all_spa, all_freq)
            else:
                self.effective_alpha = 0.0
            return

        perturber = IlluminationNoisePerturber(
            gamma_range=(0.8, 1.25),
            contrast_range=(0.88, 1.12),
            vignette_range=(-0.2, 0.2),
            gaussian_std_max=0.02,
            impulse_prob_max=0.005,
        )
        gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed + 99)
        _, aug_imgs = perturber.sample_calibration_views(support_images, num_views=4, generator=gen)
        aug_spa, _ = self._extract_spatial(aug_imgs)
        aug_freq, _, _ = self._extract_frequency(aug_imgs, grid_hw)

        ref_spa = spa_support[0]
        patch_indices = torch.arange(n_patches, device=self.device, dtype=torch.long).repeat(aug_spa.shape[0])
        d_spa = self.memory._chunked_knn_cosine_dist(
            aug_spa.reshape(-1, d_s),
            ref_spa,
            k=self.cfg.memory.knn_k,
            exclude_indices=patch_indices,
        )
        self.mu_spa = float(d_spa.mean().item())
        self.std_spa = max(float(d_spa.std(unbiased=False).item()), min_std)

        if freq_support is not None and aug_freq is not None:
            ref_freq = freq_support[0]
            d_freq = self.memory._chunked_knn_l2_dist(
                aug_freq.reshape(-1, ref_freq.shape[-1]),
                ref_freq,
                k=self.cfg.memory.knn_k,
                exclude_indices=patch_indices,
            )
            self.mu_freq = float(d_freq.mean().item())
            self.std_freq = max(float(d_freq.std(unbiased=False).item()), min_std)
            self._update_effective_alpha(d_spa, d_freq)
        else:
            self.effective_alpha = 0.0

    def _update_effective_alpha(self, norm_spa: torch.Tensor, norm_freq: torch.Tensor) -> None:
        base_alpha = float(self.cfg.scoring.freq_alpha)
        if base_alpha <= 0.0 or not self.cfg.scoring.adaptive_alpha:
            self.effective_alpha = base_alpha
            return
        min_std = self.cfg.scoring.min_std
        z_spa = (norm_spa - self.mu_spa) / max(self.std_spa, min_std)
        z_freq = (norm_freq - self.mu_freq) / max(self.std_freq, min_std)
        top_n = max(5, int(round(0.01 * z_spa.numel())))
        tail_spa = float(torch.topk(z_spa, k=min(top_n, z_spa.numel())).values.mean().item())
        tail_freq = float(torch.topk(z_freq, k=min(top_n, z_freq.numel())).values.mean().item())
        ratio = (max(tail_spa, 0.0) + 0.5) / (max(tail_freq, 0.0) + 0.5)
        adapted = base_alpha * ratio
        self.effective_alpha = float(
            min(max(adapted, self.cfg.scoring.alpha_min), self.cfg.scoring.alpha_max)
        )

    def fit(self, support_images: torch.Tensor) -> dict[str, Any]:
        if support_images.ndim != 4 or support_images.shape[1] != 3:
            raise ValueError(f"Expected support_images (K, 3, H, W), got {tuple(support_images.shape)}")
        t0 = time.perf_counter()
        support = support_images.to(self.device, dtype=torch.float32)

        torch.manual_seed(self.cfg.seed)
        self.gate = self._build_gate()
        self.memory = SpectralEntropyMemoryBank(self.cfg.memory)

        with torch.no_grad():
            spa_support, grid_hw = self._extract_spatial(support)
        self.grid_hw = grid_hw

        mode = self.cfg.gate.mode.lower()
        if mode == "learned":
            assert isinstance(self.gate, MultiResFrequencyGate)
            self.calibration_report = calibrate_frequency_gate(
                gate=self.gate,
                support_images=support,
                spatial_feats_clean=spa_support,
                wavelet_extractor=self.wavelet,
                grid_hw=grid_hw,
                cfg=self.cfg.gate,
                seed=self.cfg.seed,
            )
        elif mode == "analytical":
            assert isinstance(self.gate, AnalyticalMADGate)
            perturber = IlluminationNoisePerturber()
            gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
            clean_rep, pert_imgs = perturber.sample_calibration_views(support, num_views=4, generator=gen)
            with torch.no_grad():
                u_clean = self.wavelet(clean_rep, grid_hw)
                u_pert = self.wavelet(pert_imgs, grid_hw)
            self.calibration_report = self.gate.fit_analytical(u_clean, u_pert)
        elif mode == "raw":
            assert isinstance(self.gate, IdentityWaveletGate)
            with torch.no_grad():
                u_clean = self.wavelet(support, grid_hw)
            self.gate.fit_standardizer(u_clean)
            self.calibration_report = GateCalibrationReport(
                initial_loss=0.0,
                final_loss=0.0,
                mean_subband_gates={name: 1.0 for name in SUBBAND_NAMES},
                gate_std=0.0,
                steps=0,
            )
        else:
            self.calibration_report = None

        with torch.no_grad():
            freq_support, _, band_energies = self._extract_frequency(support, grid_hw)

        flat_spa = spa_support.reshape(-1, spa_support.shape[-1])
        flat_freq = freq_support.reshape(-1, freq_support.shape[-1]) if freq_support is not None else None
        flat_energy = band_energies.reshape(-1, band_energies.shape[-1]) if band_energies is not None else None

        self.memory_stats = self.memory.build(
            spatial_feats=flat_spa,
            freq_feats=flat_freq,
            band_energies=flat_energy,
            seed=self.cfg.seed,
        )

        self._estimate_normal_stats(support, spa_support, freq_support, grid_hw)
        self.is_fitted = True
        fit_sec = time.perf_counter() - t0

        return {
            "fit_seconds": fit_sec,
            "grid_hw": grid_hw,
            "memory_stats": self.memory_stats,
            "calibration_report": self.calibration_report,
            "z_stats": {
                "mu_spa": self.mu_spa,
                "std_spa": self.std_spa,
                "mu_freq": self.mu_freq,
                "std_freq": self.std_freq,
                "effective_alpha": self.effective_alpha,
            },
        }

    def _upsample_and_smooth(self, patch_scores: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        assert self.grid_hw is not None
        h, w = self.grid_hw
        b = patch_scores.shape[0]
        grid = patch_scores.view(b, 1, h, w)
        up = F.interpolate(grid, size=target_hw, mode="bilinear", align_corners=False)
        smooth = _gaussian_smooth_2d(up, sigma=self.cfg.scoring.gaussian_sigma)
        return smooth.squeeze(1)

    @torch.no_grad()
    def predict(self, query_images: torch.Tensor) -> PredictionResult:
        if not self.is_fitted or self.grid_hw is None:
            raise RuntimeError("Detector must be fitted before calling predict().")

        t0 = time.perf_counter()
        queries = query_images.to(self.device, dtype=torch.float32)
        b, _, img_h, img_w = queries.shape

        spa_q, grid_hw = self._extract_spatial(queries)
        freq_q, gates_q, _ = self._extract_frequency(queries, grid_hw)

        n_patches = spa_q.shape[1]
        d_spa, d_freq = self.memory.query(
            spa_q.reshape(-1, spa_q.shape[-1]),
            freq_q.reshape(-1, freq_q.shape[-1]) if freq_q is not None else None,
        )
        d_spa = d_spa.view(b, n_patches)
        z_spa = (d_spa - self.mu_spa) / max(self.std_spa, self.cfg.scoring.min_std)

        alpha = float(self.effective_alpha)
        if d_freq is not None and alpha > 0.0:
            d_freq = d_freq.view(b, n_patches)
            z_freq = (d_freq - self.mu_freq) / max(self.std_freq, self.cfg.scoring.min_std)
            fused_patch = (1.0 - alpha) * z_spa + alpha * z_freq
            freq_maps = self._upsample_and_smooth(z_freq, (img_h, img_w)).cpu()
        else:
            fused_patch = z_spa
            freq_maps = None

        spatial_maps = self._upsample_and_smooth(z_spa, (img_h, img_w)).cpu()
        pixel_maps = self._upsample_and_smooth(fused_patch, (img_h, img_w)).cpu()

        top_k = max(self.cfg.scoring.min_top_patches, int(round(n_patches * self.cfg.scoring.image_top_q)))
        top_k = min(top_k, n_patches)
        image_scores = torch.topk(fused_patch, k=top_k, dim=-1).values.mean(dim=-1).cpu()

        if gates_q is not None:
            mean_band = gates_q.mean(dim=(0, 1)).cpu()
            mean_gates = {name: float(mean_band[i].item()) for i, name in enumerate(SUBBAND_NAMES)}
            gates_out = gates_q.cpu()
        else:
            mean_gates = {name: 0.0 for name in SUBBAND_NAMES}
            gates_out = None

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResult(
            pixel_maps=pixel_maps,
            spatial_maps=spatial_maps,
            freq_maps=freq_maps,
            image_scores=image_scores,
            subband_gates=gates_out,
            mean_subband_gates=mean_gates,
            inference_ms=elapsed_ms,
        )

    def predict_image(self, image: Image.Image) -> PredictionResult:
        tensor = pil_to_tensor(image, self.cfg.image_size)
        return self.predict(tensor)

    def save(self, path: str | Path) -> Path:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted WaveMemFSAD detector.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": self.cfg.to_dict(),
            "grid_hw": self.grid_hw,
            "gate_state": self.gate.state_dict() if self.gate is not None else None,
            "memory_state": self.memory.state_dict(),
            "memory_stats": self.memory_stats,
            "z_stats": {
                "mu_spa": self.mu_spa,
                "std_spa": self.std_spa,
                "mu_freq": self.mu_freq,
                "std_freq": self.std_freq,
                "effective_alpha": self.effective_alpha,
            },
        }
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "WaveMemFSAD":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        cfg = WaveMemConfig.from_dict(payload["config"])
        if device is not None:
            cfg.device = device
        detector = cls(cfg)
        detector.grid_hw = tuple(payload["grid_hw"])
        if detector.gate is not None and payload.get("gate_state") is not None:
            detector.gate.load_state_dict(payload["gate_state"])
            detector.gate.eval()
        detector.memory.load_state_dict(payload["memory_state"], detector.device)
        detector.memory_stats = dict(payload.get("memory_stats", {}))
        z_stats = payload["z_stats"]
        detector.mu_spa = float(z_stats["mu_spa"])
        detector.std_spa = float(z_stats["std_spa"])
        detector.mu_freq = float(z_stats["mu_freq"])
        detector.std_freq = float(z_stats["std_freq"])
        detector.effective_alpha = float(z_stats.get("effective_alpha", cfg.scoring.freq_alpha))
        detector.is_fitted = True
        return detector