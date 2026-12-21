from __future__ import annotations

import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wavemem.visualization import render_memory_pareto


def main() -> None:
    p = argparse.ArgumentParser(description="Export paper-ready plots from benchmark CSV outputs.")
    p.add_argument("--summary-csv", required=True, help="Path to results_summary.csv")
    p.add_argument("--output-dir", default="outputs/paper_figures")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.summary_csv).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 1. Memory Pareto curve (if multiple coreset ratios exist)
    se_pts = [
        (float(r["memory_mb_mean"]), float(r["aupro_005_mean"]))
        for r in rows
        if r["preset"] == "full_wavemem" and r["corruption"] == "clean"
    ]
    kc_pts = [
        (float(r["memory_mb_mean"]), float(r["aupro_005_mean"]))
        for r in rows
        if r["preset"] in ("mrfag_kcenter", "spatial_only") and r["corruption"] == "clean"
    ]
    if len(se_pts) >= 2 or len(kc_pts) >= 2:
        render_memory_pareto(se_pts, kc_pts, save_path=out_dir / "fig_memory_pareto.png")

    # 2. Ablation bar chart for clean AU-PRO@0.05 & Image AUROC
    clean_rows = [r for r in rows if r["corruption"] == "clean"]
    if clean_rows:
        labels = [f"{r['preset']}\n(K={r['k_shots']})" for r in clean_rows]
        i_auroc = [float(r["image_auroc_mean"]) * 100.0 for r in clean_rows]
        aupro05 = [float(r["aupro_005_mean"]) * 100.0 for r in clean_rows]
        x = np.arange(len(labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(max(6.5, 1.4 * len(labels)), 4.0), dpi=160)
        ax.bar(x - width / 2, i_auroc, width, label="Image AUROC (%)", color="#4C78A8")
        ax.bar(x + width / 2, aupro05, width, label="AU-PRO@0.05 (%)", color="#E45756")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Score (%)")
        ax.set_title("WaveMem-FSAD Component Ablation Comparison", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "fig_ablation_bar.png", bbox_inches="tight", dpi=200)
        plt.close(fig)

    print(f"Exported figures to {out_dir}")


if __name__ == "__main__":
    main()