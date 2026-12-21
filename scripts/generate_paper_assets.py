from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
PHASE1_DIR = ROOT / "outputs" / "kaggle_phase1_v3"
PHASE2_DIR = ROOT / "outputs" / "kaggle_phase2_v3"
PHASE3_DIR = ROOT / "outputs" / "kaggle_phase3_v3"

OUT_ROOT = ROOT / "outputs" / "paper_assets"
FIG_DIR = OUT_ROOT / "figures"
TAB_DIR = OUT_ROOT / "tables"

METHOD_ORDER = [
    "spatial_only",
    "raw_dwt",
    "analytical_gate",
    "mrfag_kcenter",
    "full_wavemem",
    "patchcore_wrn50",
]

METHOD_LABELS = {
    "spatial_only": "Spatial Only",
    "raw_dwt": "Raw DWT",
    "analytical_gate": "Analytical Gate",
    "mrfag_kcenter": "MR-FAG + k-Center",
    "full_wavemem": "WaveMem-FSAD (Ours)",
    "patchcore_wrn50": "PatchCore (WRN-50)",
}

METHOD_SHORT = {
    "spatial_only": "Spatial\nOnly",
    "raw_dwt": "Raw\nDWT",
    "analytical_gate": "Analyt.\nGate",
    "mrfag_kcenter": "MR-FAG\n+ kCtr",
    "full_wavemem": "WaveMem\n(Ours)",
    "patchcore_wrn50": "PatchCore\nWRN-50",
}

METHOD_COLORS = {
    "spatial_only": "#7F8C8D",
    "raw_dwt": "#56B4E9",
    "analytical_gate": "#E69F00",
    "mrfag_kcenter": "#009E73",
    "full_wavemem": "#D55E00",
    "patchcore_wrn50": "#0072B2",
}

CORRUPTION_ORDER = [
    "clean",
    "gamma_dark",
    "vignette",
    "gaussian_high",
    "impulse_high",
    "mixed_lighting_noise",
]

CORRUPTION_LABELS = {
    "clean": "Clean",
    "gamma_dark": "Gamma\nDark",
    "vignette": "Vignette",
    "gaussian_high": "Gaussian\nHigh",
    "impulse_high": "Impulse\nHigh",
    "mixed_lighting_noise": "Mixed\nLight+Noise",
}

SUBBANDS = ["LL2", "LH2", "HL2", "HH2", "LH1", "HL1", "HH1"]

DATASET_TITLES = {
    "mvtec": "MVTec AD v1 (15 classes)",
    "mvtec2": "MVTec AD 2 Public (8 classes)",
    "visa": "VisA (12 classes)",
}


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
        }
    )


def index_rows(rows: list[dict[str, str]], key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    return {tuple(r[k] for k in key_fields): r for r in rows}


def make_fig1_cross_dataset_ablation(
    summaries: dict[str, list[dict[str, str]]],
) -> None:
    metrics = [
        ("image_auroc_mean", "Image AUROC (%)"),
        ("pixel_auroc_mean", "Pixel AUROC (%)"),
        ("aupro_005_mean", "AU-PRO@0.05 (%)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), sharey=True)
    x = np.arange(len(METHOD_ORDER))
    w = 0.255
    metric_colors = ["#2C7FB8", "#41B6C4", "#D95F0E"]

    for ax, ds_key in zip(axes, ("mvtec", "mvtec2", "visa")):
        idx = index_rows(summaries[ds_key], ("preset", "k_shots", "corruption"))
        for m_i, ((m_col, m_lbl), color) in enumerate(zip(metrics, metric_colors)):
            vals = [float(idx[(m, "5", "clean")][m_col]) * 100.0 for m in METHOD_ORDER]
            offset = (m_i - 1) * w
            bars = ax.bar(
                x + offset,
                vals,
                width=w * 0.94,
                color=color,
                edgecolor="#222222",
                linewidth=0.55,
                label=m_lbl if ds_key == "mvtec" else None,
                zorder=3,
            )
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.8,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    rotation=90,
                )

        # Highlight compact (<=1.78 MB) vs PatchCore (6.00 MB) divider
        ax.axvline(4.5, color="#555555", linestyle=":", linewidth=1.2, zorder=2)
        ax.text(
            2.0,
            112.0,
            "Compact DINOv2+Wavelet (≤1.78 MB)",
            ha="center",
            va="top",
            fontsize=7.8,
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F5F5F5", ec="#CCCCCC", lw=0.6),
        )
        ax.text(
            5.0,
            112.0,
            "6.00 MB",
            ha="center",
            va="top",
            fontsize=7.5,
            color="#005282",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EAF3FA", ec="#99C2DE", lw=0.6),
        )

        # Emphasize Ours x-tick label
        ax.set_xticks(x)
        labels = [METHOD_SHORT[m] for m in METHOD_ORDER]
        ax.set_xticklabels(labels, fontsize=8.0)
        ax.get_xticklabels()[4].set_fontweight("bold")
        ax.get_xticklabels()[4].set_color("#A63A00")

        ax.set_title(DATASET_TITLES[ds_key], pad=10)
        ax.set_ylim(0, 115)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        if ds_key == "mvtec":
            ax.set_ylabel("Score (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        fontsize=9.5,
    )
    fig.suptitle(
        "Cross-Dataset Ablation Comparison (K=5, Clean, Coreset Ratio = 0.15)",
        fontsize=12.5,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout()
    save_fig(fig, "fig1_cross_dataset_ablation")


def make_fig2_few_shot_scaling(summaries: dict[str, list[dict[str, str]]]) -> None:
    ks = [1, 2, 5]
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.6), sharex=True)
    plot_methods = [
        "spatial_only",
        "raw_dwt",
        "analytical_gate",
        "mrfag_kcenter",
        "full_wavemem",
        "patchcore_wrn50",
    ]
    markers = {
        "spatial_only": "o",
        "raw_dwt": "^",
        "analytical_gate": "D",
        "mrfag_kcenter": "v",
        "full_wavemem": "s",
        "patchcore_wrn50": "*",
    }
    linestyles = {
        "spatial_only": "--",
        "raw_dwt": ":",
        "analytical_gate": "-.",
        "mrfag_kcenter": "--",
        "full_wavemem": "-",
        "patchcore_wrn50": "-",
    }

    row_specs = [
        ("image_auroc_mean", "Image AUROC (%)"),
        ("aupro_005_mean", "AU-PRO@0.05 (%)"),
    ]

    for col_i, ds_key in enumerate(("mvtec", "mvtec2", "visa")):
        idx = index_rows(summaries[ds_key], ("preset", "k_shots", "corruption"))
        for row_i, (m_col, m_lbl) in enumerate(row_specs):
            ax = axes[row_i, col_i]
            for method in plot_methods:
                ys = [float(idx[(method, str(k), "clean")][m_col]) * 100.0 for k in ks]
                lw = 2.6 if method == "full_wavemem" else (2.1 if method == "patchcore_wrn50" else 1.55)
                ms = 9.0 if method == "patchcore_wrn50" else (7.0 if method == "full_wavemem" else 5.5)
                ax.plot(
                    ks,
                    ys,
                    label=METHOD_LABELS[method],
                    color=METHOD_COLORS[method],
                    marker=markers[method],
                    linestyle=linestyles[method],
                    linewidth=lw,
                    markersize=ms,
                    zorder=4 if method == "full_wavemem" else 3,
                )
            if row_i == 0:
                ax.set_title(DATASET_TITLES[ds_key])
            if col_i == 0:
                ax.set_ylabel(m_lbl)
            if row_i == 1:
                ax.set_xlabel("Support shots (K)")
            ax.set_xticks(ks)
            ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6, fontsize=8.8)
    fig.suptitle(
        "Few-Shot Scaling Across Benchmarks (K ∈ {1, 2, 5}, 3 Seeds per Category)",
        fontsize=12.5,
        fontweight="bold",
        y=1.08,
    )
    fig.tight_layout()
    save_fig(fig, "fig2_few_shot_scaling")


def make_fig3_robustness_stress(rob_rows: list[dict[str, str]]) -> None:
    idx = index_rows(rob_rows, ("preset", "corruption"))
    methods = ["spatial_only", "raw_dwt", "analytical_gate", "full_wavemem"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), sharex=True)
    x = np.arange(len(CORRUPTION_ORDER))
    w = 0.195

    panels = [
        ("image_auroc_mean", "Image AUROC (%)"),
        ("aupro_005_mean", "AU-PRO@0.05 (%)"),
    ]
    for ax, (m_col, m_lbl) in zip(axes, panels):
        for m_i, method in enumerate(methods):
            vals = [float(idx[(method, c)][m_col]) * 100.0 for c in CORRUPTION_ORDER]
            offset = (m_i - 1.5) * w
            bars = ax.bar(
                x + offset,
                vals,
                width=w * 0.94,
                color=METHOD_COLORS[method],
                edgecolor="#222222",
                linewidth=0.55,
                label=METHOD_LABELS[method],
                zorder=3,
            )
            for b, v in zip(bars, vals):
                if method == "full_wavemem" or c_highlight(m_i, b):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + 1.0,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.2,
                        fontweight="bold" if method == "full_wavemem" else "normal",
                        color="#8A2E00" if method == "full_wavemem" else "#333333",
                        rotation=90,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([CORRUPTION_LABELS[c] for c in CORRUPTION_ORDER], fontsize=8.8)
        ax.set_ylabel(m_lbl)
        ax.set_title(f"MVTec AD v1 Stress Test: {m_lbl}")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=9.5)
    fig.suptitle(
        "Illumination & Sensor-Noise Robustness (MVTec AD v1, K=5, Seed 0)",
        fontsize=12.5,
        fontweight="bold",
        y=1.10,
    )
    fig.tight_layout()
    save_fig(fig, "fig3_robustness_stress")


def c_highlight(m_i: int, _bar: Any) -> bool:
    return m_i == 0


def make_fig4_dual_memory_pareto(
    pareto1: list[dict[str, str]],
    pareto2: list[dict[str, str]],
    sum1: list[dict[str, str]],
    sum2: list[dict[str, str]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    specs = [
        (axes[0], "MVTec AD v1 (15 classes, K=5)", pareto1, sum1),
        (axes[1], "MVTec AD 2 Public (8 classes, K=5)", pareto2, sum2),
    ]

    for ax, title, prows, srows in specs:
        for method, style, marker, label in [
            ("full_wavemem", "-", "o", "SE-Coreset (WaveMem-FSAD)"),
            ("mrfag_kcenter", "--", "s", "k-Center (MR-FAG)"),
        ]:
            pts = sorted(
                [r for r in prows if r["preset"] == method],
                key=lambda r: float(r["memory_mb_mean"]),
            )
            xs = [float(r["memory_mb_mean"]) for r in pts]
            ys = [float(r["image_auroc_mean"]) * 100.0 for r in pts]
            fpss = [float(r["fps_mean"]) for r in pts]
            ratios = [float(r["coreset_ratio"]) for r in pts]

            ax.plot(
                xs,
                ys,
                linestyle=style,
                marker=marker,
                color=METHOD_COLORS[method],
                linewidth=2.3 if method == "full_wavemem" else 1.85,
                markersize=7.0,
                label=label,
                zorder=4 if method == "full_wavemem" else 3,
            )
            if method == "full_wavemem":
                for xv, yv, fp, rt in zip(xs, ys, fpss, ratios):
                    if rt in (0.05, 0.15, 0.5, 1.0):
                        off_y = 8 if rt != 1.0 else 8
                        ha = "right" if rt == 1.0 else "center"
                        off_x = 0 if rt != 1.0 else 4
                        ax.annotate(
                            f"r={rt:g}\n{fp:.0f} FPS",
                            xy=(xv, yv),
                            xytext=(off_x, off_y),
                            textcoords="offset points",
                            ha=ha,
                            va="bottom",
                            fontsize=6.5,
                            color="#7D2900",
                        )
                    else:
                        ax.annotate(
                            f"r={rt:g}\n{fp:.0f} FPS",
                            xy=(xv, yv),
                            xytext=(0, -10),
                            textcoords="offset points",
                            ha="center",
                            va="top",
                            fontsize=6.5,
                            color="#7D2900",
                        )

        # Reference star for PatchCore (WRN-50) at ratio 0.15
        pc = [r for r in srows if r["preset"] == "patchcore_wrn50" and r["k_shots"] == "5" and r["corruption"] == "clean"][0]
        ax.scatter(
            [float(pc["memory_mb_mean"])],
            [float(pc["image_auroc_mean"]) * 100.0],
            marker="*",
            s=240,
            color=METHOD_COLORS["patchcore_wrn50"],
            edgecolor="#111111",
            linewidth=0.7,
            zorder=6,
            label="PatchCore WRN-50 (r=0.15)",
        )
        ax.annotate(
            f"{float(pc['image_auroc_mean'])*100:.1f}%\n({float(pc['fps_mean']):.0f} FPS)",
            xy=(float(pc["memory_mb_mean"]), float(pc["image_auroc_mean"]) * 100.0),
            xytext=(10, -24),
            textcoords="offset points",
            fontsize=6.9,
            color="#004C78",
            arrowprops=dict(arrowstyle="-", color="#004C78", lw=0.6, alpha=0.6),
        )

        # Add generous top headroom so r=0.5 / r=1.0 labels never touch the title
        ymin, ymax = ax.get_ylim()
        span = ymax - ymin
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.24 * span)

        ax.set_title(title)
        ax.set_xlabel("Memory Bank Footprint (MB, FP16)")
        ax.set_ylabel("Image AUROC (%)")
        ax.set_xlim(0, 12.8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.3)

    fig.suptitle(
        "Memory–Accuracy–Speed Pareto Frontier (Coreset Ratio 0.05 → 1.00)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    save_fig(fig, "fig4_dual_memory_pareto")


def make_fig5_learned_subband_gates(
    det_rows: list[tuple[str, dict[str, str]]],
) -> None:
    matrix = np.array(
        [[float(r[f"gate_{b}"]) for b in SUBBANDS] for _, r in det_rows],
        dtype=np.float32,
    )
    ylabels = [f"{r['category']}" for _, r in det_rows]
    ds_tags = [ds for ds, _ in det_rows]

    fig, ax = plt.subplots(figsize=(8.6, 10.8))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0.15, vmax=0.85)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            txt_color = "white" if val >= 0.62 else "#222222"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.7, color=txt_color)

    ax.set_xticks(np.arange(len(SUBBANDS)))
    ax.set_xticklabels(SUBBANDS, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8.0)

    # Draw dataset group dividers and side labels
    groups: list[tuple[str, int, int]] = []
    start = 0
    for i in range(1, len(ds_tags) + 1):
        if i == len(ds_tags) or ds_tags[i] != ds_tags[start]:
            groups.append((ds_tags[start], start, i - 1))
            start = i

    group_names = {"mvtec": "MVTec AD v1\n(15)", "mvtec2": "MVTec AD 2\n(8)", "visa": "VisA\n(12)"}
    group_colors = {"mvtec": "#1F77B4", "mvtec2": "#D62728", "visa": "#2CA02C"}
    for g_name, s, e in groups:
        if s > 0:
            ax.axhline(s - 0.5, color="#111111", linewidth=2.0)
        mid = (s + e) / 2.0
        ax.text(
            len(SUBBANDS) - 0.35,
            mid,
            group_names[g_name],
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=group_colors[g_name],
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.14)
    cbar.set_label("Mean Learned MR-FAG Gate Weight", fontsize=9.5)
    ax.set_title(
        "Learned 7-Band MR-FAG Attention Gates Across All 35 Categories (K=5, Seed 0)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("2-Level 2D DWT Sub-Band (Coarse LL2 → Fine Diagonal HH1)")
    fig.tight_layout()
    save_fig(fig, "fig5_learned_subband_gates")


def fmt_pm(row: dict[str, str], mean_key: str, std_key: str) -> str:
    return f"{float(row[mean_key]) * 100:.2f} $\\pm$ {float(row[std_key]) * 100:.2f}"


def write_table1_main_cross_dataset(summaries: dict[str, list[dict[str, str]]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cross-dataset few-shot anomaly detection results (mean $\pm$ std over 3 seeds per category, \texttt{clean}, coreset ratio $r=0.15$). Best result among compact methods ($\le 1.78$ MB) per $(K,\text{dataset})$ is in \textbf{bold}.}",
        r"\label{tab:main_cross_dataset}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Method & $K$ & I-AUROC (\%) & P-AUROC (\%) & AU-PRO$_{0.30}$ (\%) & AU-PRO$_{0.05}$ (\%) & RAM (MB) & FPS \\",
        r"\midrule",
    ]
    compact_methods = [m for m in METHOD_ORDER if m != "patchcore_wrn50"]

    for ds_i, ds_key in enumerate(("mvtec", "mvtec2", "visa")):
        idx = index_rows(summaries[ds_key], ("preset", "k_shots", "corruption"))
        ds_label = {"mvtec": "MVTec AD v1", "mvtec2": "MVTec AD 2", "visa": "VisA"}[ds_key]
        for k_i, k in enumerate(("1", "2", "5")):
            best_i = max(float(idx[(m, k, "clean")]["image_auroc_mean"]) for m in compact_methods)
            best_p = max(float(idx[(m, k, "clean")]["pixel_auroc_mean"]) for m in compact_methods)
            best_a30 = max(float(idx[(m, k, "clean")]["aupro_030_mean"]) for m in compact_methods)
            best_a05 = max(float(idx[(m, k, "clean")]["aupro_005_mean"]) for m in compact_methods)

            for m_i, method in enumerate(METHOD_ORDER):
                r = idx[(method, k, "clean")]
                d_col = ds_label if (k_i == 0 and m_i == 0) else ""
                m_name = METHOD_LABELS[method]
                if method == "full_wavemem":
                    m_name = f"\\textbf{{{m_name}}}"

                def cell(mcol: str, scol: str, best_val: float) -> str:
                    txt = fmt_pm(r, mcol, scol)
                    if method != "patchcore_wrn50" and abs(float(r[mcol]) - best_val) < 1e-9:
                        return f"\\textbf{{{txt}}}"
                    return txt

                i_c = cell("image_auroc_mean", "image_auroc_std", best_i)
                p_c = cell("pixel_auroc_mean", "pixel_auroc_std", best_p)
                a30_c = cell("aupro_030_mean", "aupro_030_std", best_a30)
                a05_c = cell("aupro_005_mean", "aupro_005_std", best_a05)
                ram = f"{float(r['memory_mb_mean']):.2f}"
                fps = f"{float(r['fps_mean']):.1f}"
                lines.append(f"{d_col} & {m_name} & {k} & {i_c} & {p_c} & {a30_c} & {a05_c} & {ram} & {fps} \\\\")
            if k_i < 2:
                lines.append(r"\cmidrule(lr){2-9}")
        if ds_i < 2:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "table1_main_cross_dataset.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table2_robustness(rob_rows: list[dict[str, str]]) -> None:
    idx = index_rows(rob_rows, ("preset", "corruption"))
    methods = ["spatial_only", "raw_dwt", "analytical_gate", "full_wavemem"]
    corr_names = {
        "clean": "Clean",
        "gamma_dark": "Gamma dark",
        "vignette": "Vignette",
        "gaussian_high": "Gaussian high",
        "impulse_high": "Impulse high",
        "mixed_lighting_noise": "Mixed light + noise",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Illumination and sensor-noise robustness stress test on MVTec AD v1 ($K=5$, seed 0, coreset ratio $r=0.15$). Best per corruption is in \textbf{bold}.}",
        r"\label{tab:robustness_mvtec}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Corruption & Method & I-AUROC (\%) & P-AUROC (\%) & AU-PRO$_{0.30}$ (\%) & AU-PRO$_{0.05}$ (\%) \\",
        r"\midrule",
    ]
    for c_i, c in enumerate(CORRUPTION_ORDER):
        bi = max(float(idx[(m, c)]["image_auroc_mean"]) for m in methods)
        bp = max(float(idx[(m, c)]["pixel_auroc_mean"]) for m in methods)
        ba30 = max(float(idx[(m, c)]["aupro_030_mean"]) for m in methods)
        ba05 = max(float(idx[(m, c)]["aupro_005_mean"]) for m in methods)
        for m_i, method in enumerate(methods):
            r = idx[(method, c)]
            ccol = corr_names[c] if m_i == 0 else ""

            def fmt_b(col: str, best: float) -> str:
                val = float(r[col]) * 100.0
                s = f"{val:.2f}"
                return f"\\textbf{{{s}}}" if abs(float(r[col]) - best) < 1e-9 else s

            lines.append(
                f"{ccol} & {METHOD_LABELS[method]} & {fmt_b('image_auroc_mean', bi)} & "
                f"{fmt_b('pixel_auroc_mean', bp)} & {fmt_b('aupro_030_mean', ba30)} & "
                f"{fmt_b('aupro_005_mean', ba05)} \\\\"
            )
        if c_i < len(CORRUPTION_ORDER) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TAB_DIR / "table2_robustness_mvtec.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table3_memory_pareto(
    pareto1: list[dict[str, str]], pareto2: list[dict[str, str]]
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Memory--accuracy--speed Pareto sweep ($K=5$, seed 0, \texttt{clean}).}",
        r"\label{tab:memory_pareto}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Dataset & Method & Ratio $r$ & RAM (MB) & I-AUROC (\%) & P-AUROC (\%) & AU-PRO$_{0.30}$ (\%) & AU-PRO$_{0.05}$ (\%) & FPS \\",
        r"\midrule",
    ]
    for ds_i, (ds_lbl, rows) in enumerate([("MVTec AD v1", pareto1), ("MVTec AD 2", pareto2)]):
        idx = index_rows(rows, ("preset", "coreset_ratio"))
        ratios = sorted({r["coreset_ratio"] for r in rows}, key=float)
        row_count = 0
        for method in ("full_wavemem", "mrfag_kcenter"):
            for rt in ratios:
                r = idx[(method, rt)]
                dcol = ds_lbl if row_count == 0 else ""
                lines.append(
                    f"{dcol} & {METHOD_LABELS[method]} & {float(rt):.2f} & {float(r['memory_mb_mean']):.2f} & "
                    f"{float(r['image_auroc_mean'])*100:.2f} & {float(r['pixel_auroc_mean'])*100:.2f} & "
                    f"{float(r['aupro_030_mean'])*100:.2f} & {float(r['aupro_005_mean'])*100:.2f} & "
                    f"{float(r['fps_mean']):.1f} \\\\"
                )
                row_count += 1
            if method == "full_wavemem":
                lines.append(r"\cmidrule(lr){2-9}")
        if ds_i == 0:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}"])
    (TAB_DIR / "table3_memory_pareto.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table4_per_category(det_rows: list[tuple[str, dict[str, str]]]) -> None:
    ds_labels = {"mvtec": "MVTec v1", "mvtec2": "MVTec 2", "visa": "VisA"}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-category performance of WaveMem-FSAD (\texttt{full\_wavemem}, $K=5$, seed 0, 1.78 MB/category) across all 35 industrial categories.}",
        r"\label{tab:per_category}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Dataset & Category & I-AUROC (\%) & P-AUROC (\%) & AU-PRO$_{0.05}$ (\%) & Top Band & Gate Weight \\",
        r"\midrule",
    ]
    prev_ds = None
    for ds, r in det_rows:
        if prev_ds is not None and ds != prev_ds:
            lines.append(r"\midrule")
        band_vals = {b: float(r[f"gate_{b}"]) for b in SUBBANDS}
        top_band = max(band_vals, key=band_vals.get)
        lines.append(
            f"{ds_labels[ds]} & {tex_escape(r['category'])} & "
            f"{float(r['image_auroc'])*100:.2f} & {float(r['pixel_auroc'])*100:.2f} & "
            f"{float(r['aupro_005'])*100:.2f} & {top_band} & {band_vals[top_band]:.3f} \\\\"
        )
        prev_ds = ds
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TAB_DIR / "table4_per_category_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    summaries = {
        "mvtec": load_csv(PHASE1_DIR / "phase1a_summary.csv"),
        "mvtec2": load_csv(PHASE2_DIR / "phase2_mvtec2_summary.csv"),
        "visa": load_csv(PHASE3_DIR / "phase3_visa_summary.csv"),
    }
    rob_rows = load_csv(PHASE1_DIR / "phase1b_robustness_summary.csv")
    pareto1 = load_csv(PHASE1_DIR / "phase1c_pareto_summary.csv")
    pareto2 = load_csv(PHASE2_DIR / "phase2_pareto_summary.csv")

    det_rows: list[tuple[str, dict[str, str]]] = []
    for ds_key, p in [
        ("mvtec", PHASE1_DIR / "outputs" / "phase1_demo_assets" / "results_detailed.csv"),
        ("mvtec2", PHASE2_DIR / "outputs" / "phase2_demo_assets" / "results_detailed.csv"),
        ("visa", PHASE3_DIR / "outputs" / "phase3_demo_assets" / "results_detailed.csv"),
    ]:
        for r in sorted(load_csv(p), key=lambda x: x["category"]):
            det_rows.append((ds_key, r))

    make_fig1_cross_dataset_ablation(summaries)
    make_fig2_few_shot_scaling(summaries)
    make_fig3_robustness_stress(rob_rows)
    make_fig4_dual_memory_pareto(pareto1, pareto2, summaries["mvtec"], summaries["mvtec2"])
    make_fig5_learned_subband_gates(det_rows)

    write_table1_main_cross_dataset(summaries)
    write_table2_robustness(rob_rows)
    write_table3_memory_pareto(pareto1, pareto2)
    write_table4_per_category(det_rows)

    print(f"Generated 5 figures (.png + .pdf) in {FIG_DIR}")
    print(f"Generated 4 LaTeX tables (.tex) in {TAB_DIR}")


if __name__ == "__main__":
    main()
