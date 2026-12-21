from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import copy
import yaml


@dataclass
class BackboneConfig:
    name: str = "vit_small_patch14_dinov2.lvd142m"
    layers: list[int] = field(default_factory=lambda: [4, 8, 12])
    pretrained: bool = True
    instance_center: bool = True
    spatial_pool_kernel: int = 3


@dataclass
class WaveletConfig:
    wavelet_type: str = "haar"
    levels: int = 2
    use_ycbcr: bool = True
    ll_lcn_kernel: int = 5


@dataclass
class GateConfig:
    mode: str = "learned"  # learned | analytical | raw | disabled
    hidden_dim: int = 9
    calibration_steps: int = 40
    calibration_lr: float = 2e-3
    weight_decay: float = 1e-4
    views_per_step: int = 4
    lambda_var: float = 0.4
    lambda_cons: float = 0.5
    lambda_gate: float = 0.05
    lambda_prior: float = 0.25
    var_target: float = 0.20
    gate_target: float = 0.5


@dataclass
class MemoryConfig:
    strategy: str = "se_coreset"  # se_coreset (SN-Coreset) | kcenter | random | full
    coreset_ratio: float = 0.15
    min_patches: int = 128
    max_patches: int = 2048
    entropy_weight: float = 0.25
    fp16: bool = True
    knn_k: int = 3
    chunk_size: int = 1024


@dataclass
class ScoringConfig:
    freq_alpha: float = 0.35
    adaptive_alpha: bool = True
    alpha_min: float = 0.15
    alpha_max: float = 0.45
    gaussian_sigma: float = 4.0
    image_top_q: float = 0.01
    min_top_patches: int = 3
    min_std: float = 1e-4


@dataclass
class WaveMemConfig:
    seed: int = 0
    image_size: int = 448
    device: str = "auto"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    wavelet: WaveletConfig = field(default_factory=WaveletConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WaveMemConfig":
        raw = copy.deepcopy(data)
        return cls(
            seed=int(raw.get("seed", 0)),
            image_size=int(raw.get("image_size", 448)),
            device=str(raw.get("device", "auto")),
            backbone=BackboneConfig(**raw.get("backbone", {})),
            wavelet=WaveletConfig(**raw.get("wavelet", {})),
            gate=GateConfig(**raw.get("gate", {})),
            memory=MemoryConfig(**raw.get("memory", {})),
            scoring=ScoringConfig(**raw.get("scoring", {})),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "WaveMemConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def with_overrides(self, overrides: dict[str, Any]) -> "WaveMemConfig":
        merged = _deep_merge(self.to_dict(), overrides)
        return WaveMemConfig.from_dict(merged)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_ablation_config(
    preset_name: str,
    default_path: str | Path = "configs/default.yaml",
    ablations_path: str | Path = "configs/ablations.yaml",
) -> WaveMemConfig:
    base = WaveMemConfig.from_yaml(default_path)
    with Path(ablations_path).open("r", encoding="utf-8") as f:
        ablation_doc = yaml.safe_load(f) or {}
    presets = ablation_doc.get("presets", {})
    if preset_name not in presets:
        available = ", ".join(sorted(presets.keys()))
        raise KeyError(f"Unknown ablation preset '{preset_name}'. Available: {available}")
    return base.with_overrides(presets[preset_name])