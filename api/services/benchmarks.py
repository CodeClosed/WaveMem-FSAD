from __future__ import annotations

import csv
import math
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

from api.schemas import (
    AblationRow,
    BenchmarkSummaryRow,
    CategoryBenchmarkRow,
    ParetoRow,
    RobustnessRow,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ABLATION_CSVS: tuple[Path, ...] = (
    PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "phase1a_summary.csv",
    PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "phase2_mvtec2_summary.csv",
    PROJECT_ROOT / "outputs" / "kaggle_phase3_v3" / "phase3_visa_summary.csv",
)

ROBUSTNESS_CSVS: tuple[Path, ...] = (
    PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "phase1b_robustness_summary.csv",
)

PARETO_CSVS: tuple[Path, ...] = (
    PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "phase1c_pareto_summary.csv",
    PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "phase2_pareto_summary.csv",
)

CATEGORY_SOURCES: tuple[tuple[Path, Path], ...] = (
    (
        PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "outputs" / "phase1_demo_assets" / "results_detailed.csv",
        PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "outputs" / "phase1_demo_assets" / "visuals" / "full_wavemem",
    ),
    (
        PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "outputs" / "phase2_demo_assets" / "results_detailed.csv",
        PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "outputs" / "phase2_demo_assets" / "visuals" / "full_wavemem",
    ),
    (
        PROJECT_ROOT / "outputs" / "kaggle_phase3_v3" / "outputs" / "phase3_demo_assets" / "results_detailed.csv",
        PROJECT_ROOT / "outputs" / "kaggle_phase3_v3" / "outputs" / "phase3_demo_assets" / "visuals" / "full_wavemem",
    ),
)

_SummaryT = TypeVar("_SummaryT", bound=BenchmarkSummaryRow)
_NON_FINITE_TOKENS = frozenset({"", "nan", "inf", "-inf", "+inf", "none", "null"})


def _parse_str(value: str | None) -> str:
    return (value or "").strip()


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if text.lower() in _NON_FINITE_TOKENS:
        return None
    try:
        parsed = float(text)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _parse_required_float(value: str | None, default: float = 0.0) -> float:
    parsed = _parse_float(value)
    return parsed if parsed is not None else default


def _parse_int(value: str | None, default: int = 0) -> int:
    parsed = _parse_float(value)
    return int(parsed) if parsed is not None else default


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            return list(reader)
    except OSError:
        return []


def _parse_summary_rows(csv_paths: tuple[Path, ...], model_cls: type[_SummaryT]) -> tuple[_SummaryT, ...]:
    rows: list[_SummaryT] = []
    for path in csv_paths:
        for raw in _read_csv_rows(path):
            rows.append(
                model_cls(
                    dataset=_parse_str(raw.get("dataset")),
                    preset=_parse_str(raw.get("preset")),
                    k_shots=_parse_int(raw.get("k_shots")),
                    corruption=_parse_str(raw.get("corruption")),
                    coreset_ratio=_parse_required_float(raw.get("coreset_ratio")),
                    num_runs=_parse_int(raw.get("num_runs")),
                    image_auroc_mean=_parse_float(raw.get("image_auroc_mean")),
                    image_auroc_std=_parse_float(raw.get("image_auroc_std")),
                    pixel_auroc_mean=_parse_float(raw.get("pixel_auroc_mean")),
                    pixel_auroc_std=_parse_float(raw.get("pixel_auroc_std")),
                    aupro_030_mean=_parse_float(raw.get("aupro_030_mean")),
                    aupro_030_std=_parse_float(raw.get("aupro_030_std")),
                    aupro_005_mean=_parse_float(raw.get("aupro_005_mean")),
                    aupro_005_std=_parse_float(raw.get("aupro_005_std")),
                    memory_mb_mean=_parse_float(raw.get("memory_mb_mean")),
                    memory_mb_std=_parse_float(raw.get("memory_mb_std")),
                    fps_mean=_parse_float(raw.get("fps_mean")),
                    fps_std=_parse_float(raw.get("fps_std")),
                )
            )
    return tuple(rows)


def _normalize_dataset_filter(dataset: str | None) -> str | None:
    if dataset is None:
        return None
    normalized = dataset.strip().lower()
    return normalized or None


@lru_cache(maxsize=1)
def _load_all_ablations() -> tuple[AblationRow, ...]:
    return _parse_summary_rows(ABLATION_CSVS, AblationRow)


@lru_cache(maxsize=1)
def _load_all_robustness() -> tuple[RobustnessRow, ...]:
    return _parse_summary_rows(ROBUSTNESS_CSVS, RobustnessRow)


@lru_cache(maxsize=1)
def _load_all_pareto() -> tuple[ParetoRow, ...]:
    return _parse_summary_rows(PARETO_CSVS, ParetoRow)


@lru_cache(maxsize=1)
def _load_all_categories() -> tuple[CategoryBenchmarkRow, ...]:
    rows: list[CategoryBenchmarkRow] = []
    for csv_path, visuals_dir in CATEGORY_SOURCES:
        for raw in _read_csv_rows(csv_path):
            ds = _parse_str(raw.get("dataset"))
            cat = _parse_str(raw.get("category"))
            strip_name = f"{ds}_{cat}_k5_s0_strip.png"
            gates_name = f"{ds}_{cat}_k5_s0_gates.png"
            strip_url = f"/assets/v3/{ds}/{strip_name}" if (visuals_dir / strip_name).is_file() else None
            gates_url = f"/assets/v3/{ds}/{gates_name}" if (visuals_dir / gates_name).is_file() else None

            rows.append(
                CategoryBenchmarkRow(
                    dataset=ds,
                    category=cat,
                    split=_parse_str(raw.get("split")),
                    k_shots=_parse_int(raw.get("k_shots")),
                    seed=_parse_int(raw.get("seed")),
                    corruption=_parse_str(raw.get("corruption")),
                    strategy=_parse_str(raw.get("strategy")),
                    coreset_ratio=_parse_required_float(raw.get("coreset_ratio")),
                    gate_mode=_parse_str(raw.get("gate_mode")),
                    fit_seconds=_parse_float(raw.get("fit_seconds")),
                    retained_patches=_parse_int(raw.get("retained_patches")),
                    effective_alpha=_parse_float(raw.get("effective_alpha")),
                    image_auroc=_parse_float(raw.get("image_auroc")),
                    pixel_auroc=_parse_float(raw.get("pixel_auroc")),
                    aupro_030=_parse_float(raw.get("aupro_030")),
                    aupro_005=_parse_float(raw.get("aupro_005")),
                    memory_mb=_parse_float(raw.get("memory_mb")),
                    fps=_parse_float(raw.get("fps")),
                    gate_LL2=_parse_float(raw.get("gate_LL2")),
                    gate_LH2=_parse_float(raw.get("gate_LH2")),
                    gate_HL2=_parse_float(raw.get("gate_HL2")),
                    gate_HH2=_parse_float(raw.get("gate_HH2")),
                    gate_LH1=_parse_float(raw.get("gate_LH1")),
                    gate_HL1=_parse_float(raw.get("gate_HL1")),
                    gate_HH1=_parse_float(raw.get("gate_HH1")),
                    preset=_parse_str(raw.get("preset")),
                    strip_url=strip_url,
                    gates_url=gates_url,
                )
            )
    return tuple(rows)


def load_ablations(dataset: str | None = None, k_shots: int | None = None) -> list[AblationRow]:
    ds_filter = _normalize_dataset_filter(dataset)
    rows = _load_all_ablations()
    return [
        row
        for row in rows
        if (ds_filter is None or row.dataset.lower() == ds_filter)
        and (k_shots is None or row.k_shots == k_shots)
    ]


def load_robustness() -> list[RobustnessRow]:
    return list(_load_all_robustness())


def load_pareto(dataset: str | None = None) -> list[ParetoRow]:
    ds_filter = _normalize_dataset_filter(dataset)
    rows = _load_all_pareto()
    if ds_filter is None:
        return list(rows)
    return [row for row in rows if row.dataset.lower() == ds_filter]


def load_categories(dataset: str | None = None) -> list[CategoryBenchmarkRow]:
    ds_filter = _normalize_dataset_filter(dataset)
    rows = _load_all_categories()
    if ds_filter is None:
        return list(rows)
    return [row for row in rows if row.dataset.lower() == ds_filter]
