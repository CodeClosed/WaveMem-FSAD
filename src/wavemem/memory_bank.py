from __future__ import annotations

import math
from typing import Any
import torch
import torch.nn.functional as F

from wavemem.config import MemoryConfig


def compute_spectral_entropy(band_energies: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute normalized Shannon spectral entropy H_spec in [0, 1] from (N, M) band energies."""
    total = band_energies.sum(dim=-1, keepdim=True) + eps
    probs = band_energies / total
    num_bands = band_energies.shape[-1]
    entropy = -(probs * torch.log(probs + eps)).sum(dim=-1) / math.log(max(num_bands, 2))
    return entropy.clamp(0.0, 1.0)


def compute_structural_saliency(band_energies: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute Spectral Negentropy x HF Saliency S_struct in [0, 1].

    Isotropic white noise / uniform flat backgrounds have flat power across sub-bands
    (H_spec -> 1, negentropy -> 0). Directional structural edges and fine surface boundaries
    concentrate energy into specific oriented HF sub-bands (high 1 - H_spec and high HF energy).
    """
    h_spec = compute_spectral_entropy(band_energies, eps=eps)
    negentropy = (1.0 - h_spec).clamp(0.0, 1.0)
    # Sum the 6 high-frequency detail bands (indices 1..6: LH2, HL2, HH2, LH1, HL1, HH1)
    hf_energy = band_energies[:, 1:].sum(dim=-1) if band_energies.shape[-1] > 1 else band_energies.sum(dim=-1)
    scale = torch.quantile(hf_energy.float(), 0.95).clamp(min=eps)
    hf_norm = (hf_energy / scale).clamp(0.0, 1.0)
    return (negentropy * hf_norm).clamp(0.0, 1.0)


def _select_greedy_coreset(
    joint_feats: torch.Tensor,
    target_size: int,
    priority_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast O(B * M) greedy k-center coreset with optional structural saliency priority weighting."""
    n = joint_feats.shape[0]
    if target_size >= n:
        return torch.arange(n, device=joint_feats.device, dtype=torch.long)

    feats = F.normalize(joint_feats.float(), p=2, dim=-1, eps=1e-6)
    selected: list[int] = []

    if priority_weights is not None:
        first_idx = int(torch.argmax(priority_weights).item())
    else:
        centroid = F.normalize(feats.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6)
        first_idx = int(torch.argmax((feats * centroid).sum(dim=-1)).item())

    selected.append(first_idx)
    min_dists = (1.0 - torch.mv(feats, feats[first_idx])).clamp(min=0.0)
    min_dists[first_idx] = -1.0

    for _ in range(1, target_size):
        scores = min_dists * priority_weights if priority_weights is not None else min_dists
        next_idx = int(torch.argmax(scores).item())
        selected.append(next_idx)
        new_dists = (1.0 - torch.mv(feats, feats[next_idx])).clamp(min=0.0)
        min_dists = torch.minimum(min_dists, new_dists)
        min_dists[next_idx] = -1.0

    return torch.tensor(selected, device=joint_feats.device, dtype=torch.long)


class SpectralEntropyMemoryBank:
    """Compact FP16 dual-stream memory bank supporting SN-Coreset, k-center, random, and full."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg
        self.spatial_bank: torch.Tensor | None = None
        self.freq_bank: torch.Tensor | None = None
        self.selected_indices: torch.Tensor | None = None
        self.num_raw_patches: int = 0

    def _compute_target_size(self, num_patches: int) -> int:
        if self.cfg.strategy == "full" or self.cfg.coreset_ratio >= 0.999:
            return num_patches
        raw_target = int(round(num_patches * self.cfg.coreset_ratio))
        clamped = max(self.cfg.min_patches, min(self.cfg.max_patches, raw_target))
        return min(num_patches, max(1, clamped))

    @torch.no_grad()
    def build(
        self,
        spatial_feats: torch.Tensor,
        freq_feats: torch.Tensor | None = None,
        band_energies: torch.Tensor | None = None,
        seed: int = 0,
    ) -> dict[str, float]:
        n = spatial_feats.shape[0]
        self.num_raw_patches = n
        target_size = self._compute_target_size(n)
        device = spatial_feats.device

        spa_norm = F.normalize(spatial_feats.float(), p=2, dim=-1, eps=1e-6)
        if freq_feats is not None:
            freq_raw = freq_feats.float()
            freq_dir = F.normalize(freq_raw, p=2, dim=-1, eps=1e-6)
            joint = F.normalize(torch.cat([spa_norm, freq_dir], dim=-1), p=2, dim=-1, eps=1e-6)
        else:
            freq_raw = None
            joint = spa_norm

        strategy = self.cfg.strategy.lower()
        if strategy == "full" or target_size >= n:
            indices = torch.arange(n, device=device, dtype=torch.long)
        elif strategy == "random":
            gen = torch.Generator(device=device).manual_seed(seed)
            indices = torch.randperm(n, device=device, generator=gen)[:target_size]
        elif strategy == "kcenter":
            indices = _select_greedy_coreset(joint, target_size, priority_weights=None)
        elif strategy in ("se_coreset", "sn_coreset"):
            if band_energies is not None:
                s_struct = compute_structural_saliency(band_energies.float())
                priority = 1.0 + self.cfg.entropy_weight * s_struct
            else:
                priority = None
            indices = _select_greedy_coreset(joint, target_size, priority_weights=priority)
        else:
            raise ValueError(f"Unknown memory strategy '{self.cfg.strategy}'")

        self.selected_indices = indices
        store_dtype = torch.float16 if self.cfg.fp16 else torch.float32
        self.spatial_bank = spa_norm[indices].to(dtype=store_dtype).contiguous()
        self.freq_bank = freq_raw[indices].to(dtype=store_dtype).contiguous() if freq_raw is not None else None

        return {
            "raw_patches": float(n),
            "retained_patches": float(len(indices)),
            "compression_ratio": float(len(indices)) / float(max(n, 1)),
            "memory_mb": self.memory_mb(),
        }

    def memory_mb(self) -> float:
        total_bytes = 0
        if self.spatial_bank is not None:
            total_bytes += self.spatial_bank.numel() * self.spatial_bank.element_size()
        if self.freq_bank is not None:
            total_bytes += self.freq_bank.numel() * self.freq_bank.element_size()
        return total_bytes / (1024.0 * 1024.0)

    def _chunked_knn_cosine_dist(
        self,
        queries: torch.Tensor,
        bank: torch.Tensor,
        k: int,
        exclude_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_norm = F.normalize(queries.float(), p=2, dim=-1, eps=1e-6)
        b_norm = F.normalize(bank.float(), p=2, dim=-1, eps=1e-6)
        k_eff = min(max(1, k), b_norm.shape[0])
        out = torch.empty(q_norm.shape[0], device=q_norm.device, dtype=torch.float32)

        chunk = max(1, int(self.cfg.chunk_size))
        for start in range(0, q_norm.shape[0], chunk):
            end = min(start + chunk, q_norm.shape[0])
            sim = torch.matmul(q_norm[start:end], b_norm.T)
            if exclude_indices is not None:
                excl = exclude_indices[start:end]
                valid = (excl >= 0) & (excl < b_norm.shape[0])
                if valid.any():
                    rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    sim[rows, excl[valid]] = -2.0
            topk_sim, _ = torch.topk(sim, k=k_eff, dim=-1, largest=True)
            out[start:end] = (1.0 - topk_sim).clamp(min=0.0).mean(dim=-1)
        return out

    def _chunked_knn_l2_dist(
        self,
        queries: torch.Tensor,
        bank: torch.Tensor,
        k: int,
        exclude_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_f = queries.float()
        b_f = bank.float()
        k_eff = min(max(1, k), b_f.shape[0])
        out = torch.empty(q_f.shape[0], device=q_f.device, dtype=torch.float32)

        chunk = max(1, int(self.cfg.chunk_size))
        for start in range(0, q_f.shape[0], chunk):
            end = min(start + chunk, q_f.shape[0])
            dists = torch.cdist(q_f[start:end], b_f, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
            if exclude_indices is not None:
                excl = exclude_indices[start:end]
                valid = (excl >= 0) & (excl < b_f.shape[0])
                if valid.any():
                    rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                    dists[rows, excl[valid]] = 1e6
            topk_d, _ = torch.topk(dists, k=k_eff, dim=-1, largest=False)
            out[start:end] = topk_d.mean(dim=-1)
        return out

    @torch.no_grad()
    def query(
        self,
        spatial_feats: torch.Tensor,
        freq_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.spatial_bank is None:
            raise RuntimeError("Memory bank has not been built yet. Call build() first.")
        spa_dist = self._chunked_knn_cosine_dist(spatial_feats, self.spatial_bank, k=self.cfg.knn_k)
        freq_dist = None
        if freq_feats is not None and self.freq_bank is not None:
            freq_dist = self._chunked_knn_l2_dist(freq_feats, self.freq_bank, k=self.cfg.knn_k)
        return spa_dist, freq_dist

    def to(self, device: torch.device) -> "SpectralEntropyMemoryBank":
        if self.spatial_bank is not None:
            self.spatial_bank = self.spatial_bank.to(device)
        if self.freq_bank is not None:
            self.freq_bank = self.freq_bank.to(device)
        if self.selected_indices is not None:
            self.selected_indices = self.selected_indices.to(device)
        return self

    def state_dict(self) -> dict[str, Any]:
        return {
            "spatial_bank": self.spatial_bank.cpu() if self.spatial_bank is not None else None,
            "freq_bank": self.freq_bank.cpu() if self.freq_bank is not None else None,
            "num_raw_patches": self.num_raw_patches,
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        self.spatial_bank = state["spatial_bank"].to(device) if state.get("spatial_bank") is not None else None
        self.freq_bank = state["freq_bank"].to(device) if state.get("freq_bank") is not None else None
        self.num_raw_patches = int(state.get("num_raw_patches", 0))