from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import pandas as pd

from api.schemas import (
    BundledSample,
    CatalogResponse,
    CategoryEntry,
    CategoryMetrics,
    DatasetCatalog,
    LeatherEnrollmentSamples,
    SamplesResponse,
    SampleTag,
    SubbandGates,
)
from wavemem.wavelet import SUBBAND_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SAMPLES_DIR = PROJECT_ROOT / "sample_test_images"
LEATHER_ENROLLMENT_DIR = SAMPLES_DIR / "live_enrollment_leather"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

V3_DATASET_SPECS: dict[str, dict[str, Path | str]] = {
    "mvtec": {
        "label": "MVTec AD v1",
        "assets_dir": PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "outputs" / "phase1_demo_assets",
    },
    "mvtec2": {
        "label": "MVTec AD 2",
        "assets_dir": PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "outputs" / "phase2_demo_assets",
    },
    "visa": {
        "label": "VisA",
        "assets_dir": PROJECT_ROOT / "outputs" / "kaggle_phase3_v3" / "outputs" / "phase3_demo_assets",
    },
}

_lock = threading.Lock()
_catalog_cache: CatalogResponse | None = None
_checkpoint_allowlist: dict[tuple[str, str], Path] = {}
_samples_cache: SamplesResponse | None = None
_sample_allowlist: dict[str, tuple[BundledSample, Path]] = {}
_leather_ref_paths: list[Path] = []


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        parsed = float(value)
        return int(round(parsed)) if math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


def _parse_category_metrics(row: dict[str, Any]) -> CategoryMetrics | None:
    required = ("image_auroc", "pixel_auroc", "aupro_030", "aupro_005", "memory_mb")
    if not all(k in row for k in required):
        return None
    gates = SubbandGates(
        **{name: _safe_float(row.get(f"gate_{name}"), 0.0) for name in SUBBAND_NAMES}
    )
    return CategoryMetrics(
        image_auroc=_safe_float(row.get("image_auroc")),
        pixel_auroc=_safe_float(row.get("pixel_auroc")),
        aupro_030=_safe_float(row.get("aupro_030")),
        aupro_005=_safe_float(row.get("aupro_005")),
        memory_mb=_safe_float(row.get("memory_mb")),
        retained_patches=_safe_int(row.get("retained_patches")),
        effective_alpha=_safe_float(row.get("effective_alpha")),
        fps=_safe_float(row.get("fps")),
        fit_seconds=_safe_float(row.get("fit_seconds")),
        subband_gates=gates,
    )


def _scan_catalog_locked() -> tuple[CatalogResponse, dict[tuple[str, str], Path]]:
    datasets: list[DatasetCatalog] = []
    allowlist: dict[tuple[str, str], Path] = {}

    for ds_key, spec in V3_DATASET_SPECS.items():
        assets_dir = Path(spec["assets_dir"])
        ds_label = str(spec["label"])
        ckpt_dir = assets_dir / "checkpoints" / "full_wavemem"
        vis_dir = assets_dir / "visuals" / "full_wavemem"
        csv_path = assets_dir / "results_detailed.csv"

        if not ckpt_dir.exists():
            continue

        metrics_by_cat: dict[str, dict[str, Any]] = {}
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            for row in df.to_dict(orient="records"):
                cat = str(row.get("category", "")).strip()
                if cat:
                    metrics_by_cat[cat] = row

        entries: list[CategoryEntry] = []
        prefix = f"{ds_key}_"
        suffix = "_k5_s0.pt"
        for ckpt_path in sorted(ckpt_dir.glob(f"{ds_key}_*_k5_s0.pt")):
            if not ckpt_path.is_file():
                continue
            cat_name = ckpt_path.name[len(prefix) : -len(suffix)]
            if not cat_name:
                continue

            strip_path = vis_dir / f"{ds_key}_{cat_name}_k5_s0_strip.png"
            gates_path = vis_dir / f"{ds_key}_{cat_name}_k5_s0_gates.png"
            row = metrics_by_cat.get(cat_name)
            metrics = _parse_category_metrics(row) if row is not None else None

            entries.append(
                CategoryEntry(
                    category=cat_name,
                    ckpt_filename=ckpt_path.name,
                    strip_url=f"/assets/v3/{ds_key}/{strip_path.name}" if strip_path.exists() else None,
                    gates_url=f"/assets/v3/{ds_key}/{gates_path.name}" if gates_path.exists() else None,
                    metrics=metrics,
                )
            )
            allowlist[(ds_key, cat_name)] = ckpt_path.resolve()

        if entries:
            datasets.append(DatasetCatalog(key=ds_key, label=ds_label, categories=entries))

    return CatalogResponse(datasets=datasets), allowlist


def _format_top_level_sample(path: Path) -> tuple[str, BundledSample]:
    stem = path.stem
    parts = stem.split("_")
    category_hint = parts[0].lower() if parts else None
    sample_id = stem.lower()

    if len(parts) >= 2 and parts[1].upper() == "DEFECT":
        tag: SampleTag = "DEFECT"
        detail = " ".join(parts[2:]).strip().lower()
        cat_display = (category_hint or "sample").replace("_", " ").title()
        label = f"{cat_display} · Defect ({detail})" if detail else f"{cat_display} · Defect"
    elif len(parts) >= 2 and parts[1].upper() == "GOOD":
        tag = "GOOD"
        cat_display = (category_hint or "sample").replace("_", " ").title()
        label = f"{cat_display} · Good"
    else:
        tag = "REF" if "ref" in sample_id else ("DEFECT" if "defect" in sample_id else "GOOD")
        label = stem.replace("_", " ").title()

    sample = BundledSample(
        sample_id=sample_id,
        filename=path.name,
        url=f"/assets/samples/{path.name}",
        category_hint=category_hint,
        tag=tag,
        label=label,
    )
    return sample_id, sample


def _format_leather_sample(path: Path) -> tuple[str, BundledSample]:
    stem = path.stem
    lower_stem = stem.lower()

    if lower_stem.startswith("ref_normal_"):
        idx = lower_stem.removeprefix("ref_normal_")
        sample_id = f"leather_ref_{idx}"
        tag: SampleTag = "REF"
        label = f"Leather · Reference {idx}"
    elif lower_stem.startswith("test_defect"):
        detail = lower_stem.removeprefix("test_defect").lstrip("_")
        sample_id = f"leather_test_defect_{detail}" if detail else "leather_test_defect"
        tag = "DEFECT"
        label = f"Leather · Defect ({detail.replace('_', ' ')})" if detail else "Leather · Defect"
    elif lower_stem == "test_good":
        sample_id = "leather_test_good"
        tag = "GOOD"
        label = "Leather · Good"
    else:
        sample_id = f"leather_{lower_stem}"
        tag = "REF" if "ref" in lower_stem else ("DEFECT" if "defect" in lower_stem else "GOOD")
        label = f"Leather · {stem.replace('_', ' ').title()}"

    sample = BundledSample(
        sample_id=sample_id,
        filename=path.name,
        url=f"/assets/samples/live_enrollment_leather/{path.name}",
        category_hint="leather",
        tag=tag,
        label=label,
    )
    return sample_id, sample


def _scan_samples_locked() -> tuple[SamplesResponse, dict[str, tuple[BundledSample, Path]], list[Path]]:
    samples: list[BundledSample] = []
    leather_refs: list[BundledSample] = []
    leather_tests: list[BundledSample] = []
    leather_ref_paths: list[Path] = []
    allowlist: dict[str, tuple[BundledSample, Path]] = {}

    if SAMPLES_DIR.exists():
        for path in sorted(SAMPLES_DIR.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            sample_id, bundled = _format_top_level_sample(path)
            samples.append(bundled)
            allowlist[sample_id] = (bundled, path.resolve())

    if LEATHER_ENROLLMENT_DIR.exists():
        for path in sorted(LEATHER_ENROLLMENT_DIR.iterdir()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            sample_id, bundled = _format_leather_sample(path)
            resolved = path.resolve()
            allowlist[sample_id] = (bundled, resolved)
            if bundled.tag == "REF":
                leather_refs.append(bundled)
                leather_ref_paths.append(resolved)
            else:
                leather_tests.append(bundled)

    response = SamplesResponse(
        samples=samples,
        leather_enrollment=LeatherEnrollmentSamples(refs=leather_refs, tests=leather_tests),
    )
    return response, allowlist, leather_ref_paths


def _ensure_catalog_loaded() -> None:
    global _catalog_cache, _checkpoint_allowlist
    if _catalog_cache is not None:
        return
    with _lock:
        if _catalog_cache is None:
            _catalog_cache, _checkpoint_allowlist = _scan_catalog_locked()


def _ensure_samples_loaded() -> None:
    global _samples_cache, _sample_allowlist, _leather_ref_paths
    if _samples_cache is not None:
        return
    with _lock:
        if _samples_cache is None:
            _samples_cache, _sample_allowlist, _leather_ref_paths = _scan_samples_locked()


def get_catalog_response() -> CatalogResponse:
    _ensure_catalog_loaded()
    assert _catalog_cache is not None
    return _catalog_cache


def get_v3_checkpoint_count() -> int:
    catalog = get_catalog_response()
    return sum(len(ds.categories) for ds in catalog.datasets)


def resolve_v3_checkpoint(dataset_key: str, category: str) -> Path | None:
    _ensure_catalog_loaded()
    return _checkpoint_allowlist.get((dataset_key, category))


def get_samples_response() -> SamplesResponse:
    _ensure_samples_loaded()
    assert _samples_cache is not None
    return _samples_cache


def resolve_sample_entry(sample_id: str) -> tuple[BundledSample, Path] | None:
    _ensure_samples_loaded()
    return _sample_allowlist.get(sample_id)


def resolve_sample_path(sample_id: str) -> Path | None:
    entry = resolve_sample_entry(sample_id)
    return entry[1] if entry is not None else None


def get_leather_ref_paths() -> list[Path]:
    _ensure_samples_loaded()
    return list(_leather_ref_paths)
