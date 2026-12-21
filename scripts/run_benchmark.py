from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
import torch

from wavemem.config import WaveMemConfig, load_ablation_config
from wavemem.datasets import (
    AnomalySample,
    list_categories,
    load_category_split,
    materialize_images,
    materialize_masks,
    sample_few_shot,
)
from wavemem.detector import WaveMemFSAD
from wavemem.metrics import compute_all_metrics
from wavemem.perturbations import apply_stress_corruption
from wavemem.visualization import render_anomaly_strip, render_subband_gate_chart


def evaluate_category_cached(
    dataset: str,
    category: str,
    cfg: WaveMemConfig,
    support_imgs: torch.Tensor,
    test_samples: list[AnomalySample],
    test_imgs_by_corr: dict[str, torch.Tensor],
    test_masks: np.ndarray | None,
    labels: np.ndarray,
    k_shots: int,
    seed: int,
    corruptions: list[str],
    split_variant: str = "default",
    batch_size: int = 16,
    eval_size: int = 256,
    save_ckpt_dir: Path | None = None,
    save_viz_dir: Path | None = None,
    export_mvtec2_dir: Path | None = None,
) -> list[dict[str, Any]]:
    run_cfg = cfg.with_overrides({"seed": seed})
    detector = WaveMemFSAD(run_cfg)
    fit_info = detector.fit(support_imgs)

    if save_ckpt_dir is not None:
        ckpt_path = save_ckpt_dir / f"{dataset}_{category}_k{k_shots}_s{seed}.pt"
        detector.save(ckpt_path)

    rows: list[dict[str, Any]] = []
    has_labels = test_masks is not None and all(s.label >= 0 for s in test_samples)

    for corruption in corruptions:
        test_imgs = test_imgs_by_corr[corruption]
        all_pixel_maps: list[np.ndarray] = []
        all_spatial_maps: list[np.ndarray] = []
        all_freq_maps: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        total_ms = 0.0
        mean_gates_accum: dict[str, float] = {}
        n_batches = 0

        for start in range(0, len(test_samples), batch_size):
            batch = test_imgs[start : start + batch_size]
            pred = detector.predict(batch)
            total_ms += pred.inference_ms
            all_pixel_maps.append(pred.pixel_maps.numpy())
            all_spatial_maps.append(pred.spatial_maps.numpy())
            if pred.freq_maps is not None:
                all_freq_maps.append(pred.freq_maps.numpy())
            all_scores.append(pred.image_scores.numpy())
            for k_band, v_band in pred.mean_subband_gates.items():
                mean_gates_accum[k_band] = mean_gates_accum.get(k_band, 0.0) + v_band
            n_batches += 1

        pixel_maps = np.concatenate(all_pixel_maps, axis=0)
        spatial_maps = np.concatenate(all_spatial_maps, axis=0)
        freq_maps = np.concatenate(all_freq_maps, axis=0) if all_freq_maps else None
        image_scores = np.concatenate(all_scores, axis=0)
        mean_gates = {k_band: v / max(1, n_batches) for k_band, v in mean_gates_accum.items()}

        if export_mvtec2_dir is not None and corruption == "clean":
            sub_dir = export_mvtec2_dir / category / split_variant
            sub_dir.mkdir(parents=True, exist_ok=True)
            for s, amap in zip(test_samples, pixel_maps):
                stem = s.image_path.stem if s.image_path is not None else "sample"
                Image.fromarray(amap.astype(np.float32)).save(sub_dir / f"{stem}.tiff")

        if save_viz_dir is not None and corruption == "clean":
            anom_indices = [i for i, s in enumerate(test_samples) if s.label == 1]
            pick = anom_indices[int(np.argmax(image_scores[anom_indices]))] if anom_indices else int(np.argmax(image_scores))
            rgb = test_imgs[pick].permute(1, 2, 0).numpy()
            gt = test_masks[pick] if test_masks is not None else None
            render_anomaly_strip(
                rgb_01=rgb,
                spatial_map=spatial_maps[pick],
                freq_map=freq_maps[pick] if freq_maps is not None else None,
                fused_map=pixel_maps[pick],
                gt_mask=gt,
                title=f"{dataset}/{category} (K={k_shots}, score={image_scores[pick]:.2f})",
                save_path=save_viz_dir / f"{dataset}_{category}_k{k_shots}_s{seed}_strip.png",
            )
            if detector.gate is not None:
                render_subband_gate_chart(
                    mean_gates,
                    title=f"MR-FAG Sub-Band Gates — {category} (K={k_shots})",
                    save_path=save_viz_dir / f"{dataset}_{category}_k{k_shots}_s{seed}_gates.png",
                )

        if has_labels and test_masks is not None:
            metrics = compute_all_metrics(
                labels=labels,
                image_scores=image_scores,
                masks=test_masks,
                anomaly_maps=pixel_maps,
                memory_mb=detector.memory.memory_mb(),
                total_inference_ms=total_ms,
                eval_size=(eval_size if eval_size > 0 else None),
            )
        else:
            metrics = {
                "image_auroc": float("nan"),
                "pixel_auroc": float("nan"),
                "aupro_030": float("nan"),
                "aupro_005": float("nan"),
                "memory_mb": detector.memory.memory_mb(),
                "fps": float(len(test_samples) / max(total_ms / 1000.0, 1e-6)),
            }

        rows.append(
            {
                "dataset": dataset,
                "category": category,
                "split": split_variant,
                "k_shots": k_shots,
                "seed": seed,
                "corruption": corruption,
                "strategy": run_cfg.memory.strategy,
                "coreset_ratio": run_cfg.memory.coreset_ratio,
                "gate_mode": run_cfg.gate.mode,
                "fit_seconds": round(float(fit_info["fit_seconds"]), 3),
                "retained_patches": int(fit_info["memory_stats"]["retained_patches"]),
                "effective_alpha": round(float(fit_info["z_stats"].get("effective_alpha", run_cfg.scoring.freq_alpha)), 4),
                **metrics,
                **{f"gate_{k_band}": round(v, 4) for k_band, v in mean_gates.items()},
            }
        )
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["dataset"], r["preset"], r["k_shots"], r["corruption"], r["coreset_ratio"])
        groups.setdefault(key, []).append(r)

    metric_cols = ("image_auroc", "pixel_auroc", "aupro_030", "aupro_005", "memory_mb", "fps")
    summary: list[dict[str, Any]] = []
    for (dataset, preset, k_shots, corruption, ratio), items in sorted(groups.items()):
        entry: dict[str, Any] = {
            "dataset": dataset,
            "preset": preset,
            "k_shots": k_shots,
            "corruption": corruption,
            "coreset_ratio": ratio,
            "num_runs": len(items),
        }
        for m in metric_cols:
            vals = [float(x[m]) for x in items if not np.isnan(float(x[m]))]
            entry[f"{m}_mean"] = float(np.mean(vals)) if vals else float("nan")
            entry[f"{m}_std"] = float(np.std(vals)) if vals else float("nan")
        summary.append(entry)
    return summary


def export_latex_table(summary: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{WaveMem-FSAD benchmark and ablation results (mean $\pm$ std).}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Method & $K$ & Corr. & I-AUROC & P-AUROC & AU-PRO$_{0.05}$ & RAM (MB) & FPS \\",
        r"\midrule",
    ]
    for row in summary:
        def fmt_pct(k: str) -> str:
            m, s = row[f"{k}_mean"], row[f"{k}_std"]
            return "--" if np.isnan(m) else f"{m * 100:.2f} $\\pm$ {s * 100:.2f}"

        preset = str(row["preset"]).replace("_", r"\_")
        corr = str(row["corruption"]).replace("_", r"\_")
        lines.append(
            f"{preset} & {row['k_shots']} & {corr} & "
            f"{fmt_pct('image_auroc')} & {fmt_pct('pixel_auroc')} & {fmt_pct('aupro_005')} & "
            f"{row['memory_mb_mean']:.2f} & {row['fps_mean']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run WaveMem-FSAD benchmarks and paper ablations.")
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "mvtec", "mvtec2", "visa"])
    p.add_argument("--data-root", default=".")
    p.add_argument("--categories", default="all", help="'all' or comma-separated category names")
    p.add_argument("--split-variant", default="default", help="For MVTec AD 2: test_public | test_private | test_private_mixed")
    p.add_argument("--presets", default="full_wavemem", help="Comma-separated presets or 'all_ablations'")
    p.add_argument("--k-shots", default="1,5", help="Comma-separated shot counts")
    p.add_argument("--seeds", default="0", help="Comma-separated random seeds")
    p.add_argument("--corruptions", default="clean", help="Comma-separated test corruptions")
    p.add_argument("--coreset-ratios", default="", help="Optional comma-separated coreset ratio sweep")
    p.add_argument("--backbone", default="", help="Optional backbone override")
    p.add_argument("--image-size", type=int, default=0, help="Optional image size override")
    p.add_argument("--eval-size", type=int, default=256, help="Pixel evaluation resolution (256=standard fast, 0=native)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default="outputs/benchmark")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--save-visuals", action="store_true")
    p.add_argument("--export-mvtec2-submission", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.presets == "all_ablations":
        preset_list = ["spatial_only", "raw_dwt", "analytical_gate", "mrfag_kcenter", "full_wavemem"]
    else:
        preset_list = [x.strip() for x in args.presets.split(",") if x.strip()]

    categories = (
        list_categories(args.dataset, args.data_root)
        if args.categories.lower() == "all"
        else [x.strip() for x in args.categories.split(",") if x.strip()]
    )
    k_list = [int(x) for x in args.k_shots.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    corruptions = [x.strip() for x in args.corruptions.split(",") if x.strip()]
    ratios = [float(x) for x in args.coreset_ratios.split(",") if x.strip()] if args.coreset_ratios else [None]

    # Resolve image_size once so each category's images & masks are decoded from disk ONCE
    probe_cfg = load_ablation_config(preset_list[0])
    img_size = args.image_size if args.image_size > 0 else probe_cfg.image_size

    detailed_rows: list[dict[str, Any]] = []

    for cat_idx, category in enumerate(categories, start=1):
        print(f"\n=== [{cat_idx}/{len(categories)}] Caching {args.dataset}/{category} ({img_size}x{img_size}) ===", flush=True)
        train_samples, test_samples = load_category_split(
            args.dataset, args.data_root, category, split_variant=args.split_variant, image_size=img_size
        )
        if not train_samples or not test_samples:
            print(f"Skipping empty category {category}: train={len(train_samples)}, test={len(test_samples)}")
            continue

        # Pre-materialize ONLY the support images actually used by (k_shots, seeds)
        support_cache: dict[tuple[int, int], torch.Tensor] = {}
        for k_shots in k_list:
            for seed in seeds:
                sup_samples = sample_few_shot(train_samples, k_shots=k_shots, seed=seed)
                support_cache[(k_shots, seed)] = materialize_images(sup_samples, img_size)

        # Decode test images & masks ONCE into RAM (~20-60 MB per category)
        clean_test_imgs = materialize_images(test_samples, img_size)
        has_labels = all(s.label >= 0 for s in test_samples)
        labels = np.array([s.label for s in test_samples], dtype=np.int32)
        test_masks = materialize_masks(test_samples, img_size).numpy() if has_labels else None

        test_imgs_by_corr: dict[str, torch.Tensor] = {}
        for corr in corruptions:
            test_imgs_by_corr[corr] = (
                clean_test_imgs if corr in ("clean", "none") else apply_stress_corruption(clean_test_imgs, corr, seed=42)
            )

        for preset in preset_list:
            base_cfg = load_ablation_config(preset)
            overrides: dict[str, Any] = {"device": args.device, "image_size": img_size}
            if args.backbone:
                overrides["backbone"] = {"name": args.backbone}
                if args.backbone == "mock":
                    overrides["backbone"]["pretrained"] = False

            for ratio in ratios:
                cfg = base_cfg.with_overrides(overrides)
                if ratio is not None:
                    cfg = cfg.with_overrides({"memory": {"coreset_ratio": ratio, "max_patches": 16384}})

                for k_shots in k_list:
                    for seed in seeds:
                        cat_rows = evaluate_category_cached(
                            dataset=args.dataset,
                            category=category,
                            cfg=cfg,
                            support_imgs=support_cache[(k_shots, seed)],
                            test_samples=test_samples,
                            test_imgs_by_corr=test_imgs_by_corr,
                            test_masks=test_masks,
                            labels=labels,
                            k_shots=k_shots,
                            seed=seed,
                            corruptions=corruptions,
                            split_variant=args.split_variant,
                            batch_size=args.batch_size,
                            eval_size=args.eval_size,
                            save_ckpt_dir=(out_dir / "checkpoints" / preset) if args.save_checkpoints else None,
                            save_viz_dir=(out_dir / "visuals" / preset) if args.save_visuals else None,
                            export_mvtec2_dir=(out_dir / "mvtec2_submission" / preset) if args.export_mvtec2_submission else None,
                        )
                        for r in cat_rows:
                            r["preset"] = preset
                            detailed_rows.append(r)

        # Free category image cache before loading the next category
        del support_cache, clean_test_imgs, test_imgs_by_corr, test_masks
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Incremental checkpoint of CSVs after every category so partial progress is always preserved
        summary = summarize_rows(detailed_rows)
        write_csv(detailed_rows, out_dir / "results_detailed.csv")
        write_csv(summary, out_dir / "results_summary.csv")
        (out_dir / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        export_latex_table(summary, out_dir / "paper_table.tex")

    print(f"\nSaved benchmark artifacts to {out_dir}")
    for row in summarize_rows(detailed_rows):
        print(
            f"  {row['preset']:16s} | K={row['k_shots']} | {row['corruption']:12s} | "
            f"I-AUROC={row['image_auroc_mean']*100:5.2f}% | P-AUROC={row['pixel_auroc_mean']*100:5.2f}% | "
            f"AU-PRO@0.05={row['aupro_005_mean']*100:5.2f}% | RAM={row['memory_mb_mean']:.2f}MB | FPS={row['fps_mean']:.1f}"
        )


if __name__ == "__main__":
    main()