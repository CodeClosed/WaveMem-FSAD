from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavemem.wavelet import SUBBAND_NAMES


def normalize_map(amap: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(amap)), float(np.max(amap))
    if hi - lo < 1e-8:
        return np.zeros_like(amap, dtype=np.float32)
    return ((amap - lo) / (hi - lo)).astype(np.float32)


def overlay_heatmap(rgb_01: np.ndarray, anomaly_map: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    norm = normalize_map(anomaly_map)
    cmap = plt.get_cmap("inferno")
    heat_rgb = cmap(norm)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * rgb_01.astype(np.float32) + alpha * heat_rgb
    return np.clip(blended, 0.0, 1.0)


def render_anomaly_strip(
    rgb_01: np.ndarray,
    spatial_map: np.ndarray,
    freq_map: np.ndarray | None,
    fused_map: np.ndarray,
    gt_mask: np.ndarray | None = None,
    title: str = "",
    save_path: str | Path | None = None,
) -> plt.Figure:
    panels: list[tuple[str, np.ndarray, str | None]] = [("Input RGB", rgb_01, None)]
    if gt_mask is not None:
        panels.append(("Ground Truth", gt_mask, "gray"))
    panels.append(("Spatial Map (DINOv2)", normalize_map(spatial_map), "inferno"))
    if freq_map is not None:
        panels.append(("Gated Freq Map (MR-FAG)", normalize_map(freq_map), "inferno"))
    panels.append(("Fused Overlay (WaveMem)", overlay_heatmap(rgb_01, fused_map, alpha=0.5), None))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4), dpi=150)
    if len(panels) == 1:
        axes = [axes]
    for ax, (label, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11, y=1.01)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
    return fig


def render_subband_gate_chart(
    gate_weights: dict[str, float],
    title: str = "Learned MR-FAG Sub-Band Attention Weights",
    save_path: str | Path | None = None,
) -> plt.Figure:
    names = list(SUBBAND_NAMES)
    vals = [float(gate_weights.get(k, 0.0)) for k in names]
    colors = ["#4C78A8", "#F58518", "#F58518", "#F58518", "#E45756", "#E45756", "#E45756"]

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
    bars = ax.bar(names, vals, color=colors, edgecolor="#222222", linewidth=0.7)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean Gate Weight (0–1)")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
    return fig


def render_memory_pareto(
    se_points: list[tuple[float, float]],
    kcenter_points: list[tuple[float, float]],
    metric_label: str = "AU-PRO@0.05",
    save_path: str | Path | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=150)
    if se_points:
        se_sorted = sorted(se_points, key=lambda t: t[0])
        ax.plot([p[0] for p in se_sorted], [p[1] for p in se_sorted], "-o", label="WaveMem SE-Coreset", linewidth=2.2)
    if kcenter_points:
        kc_sorted = sorted(kcenter_points, key=lambda t: t[0])
        ax.plot([p[0] for p in kc_sorted], [p[1] for p in kc_sorted], "--s", label="Standard k-Center", linewidth=1.8)
    ax.set_xlabel("Memory Bank Footprint (MB)")
    ax.set_ylabel(metric_label)
    ax.set_title(f"Memory Efficiency Pareto: {metric_label} vs. Memory (MB)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=200)
        plt.close(fig)
    return fig