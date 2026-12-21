from __future__ import annotations

import math
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from api.routers import benchmarks as benchmarks_router
from api.services import benchmarks as benchmarks_service

EXPECTED_PRESETS = {
    "full_wavemem",
    "spatial_only",
    "raw_dwt",
    "analytical_gate",
    "mrfag_kcenter",
    "patchcore_wrn50",
}

EXPECTED_CORRUPTIONS = {
    "clean",
    "gamma_dark",
    "gaussian_high",
    "impulse_high",
    "mixed_lighting_noise",
    "vignette",
}

GATE_FIELDS = (
    "gate_LL2",
    "gate_LH2",
    "gate_HL2",
    "gate_HH2",
    "gate_LH1",
    "gate_HL1",
    "gate_HH1",
)


def _create_client() -> TestClient:
    app = FastAPI()
    app.include_router(benchmarks_router.router)
    return TestClient(app)


def test_ablations_datasets_presets_and_filters() -> None:
    client = _create_client()

    resp = client.get("/api/benchmarks/ablations")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) > 0

    datasets = {row["dataset"] for row in rows}
    assert {"mvtec", "mvtec2", "visa"}.issubset(datasets)

    presets = {row["preset"] for row in rows}
    assert EXPECTED_PRESETS.issubset(presets)

    for ds in ("mvtec", "mvtec2", "visa"):
        ds_resp = client.get("/api/benchmarks/ablations", params={"dataset": ds})
        assert ds_resp.status_code == 200
        ds_rows = ds_resp.json()
        assert len(ds_rows) > 0
        assert all(row["dataset"] == ds for row in ds_rows)
        assert EXPECTED_PRESETS.issubset({row["preset"] for row in ds_rows})

    k5_resp = client.get("/api/benchmarks/ablations", params={"dataset": "mvtec", "k_shots": 5})
    assert k5_resp.status_code == 200
    k5_rows = k5_resp.json()
    assert len(k5_rows) == 6
    assert all(row["dataset"] == "mvtec" and row["k_shots"] == 5 for row in k5_rows)


def test_robustness_corruptions() -> None:
    client = _create_client()

    resp = client.get("/api/benchmarks/robustness")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) > 0

    corruptions = {row["corruption"] for row in rows}
    assert corruptions == EXPECTED_CORRUPTIONS


def test_pareto_coreset_ratios_for_mvtec_and_mvtec2() -> None:
    client = _create_client()

    for ds in ("mvtec", "mvtec2"):
        resp = client.get("/api/benchmarks/pareto", params={"dataset": ds})
        assert resp.status_code == 200
        rows = resp.json()
        assert len(rows) > 0
        assert all(row["dataset"] == ds for row in rows)
        ratios = [row["coreset_ratio"] for row in rows]
        assert min(ratios) == 0.05
        assert max(ratios) == 1.0
        assert len(set(ratios)) >= 6


def test_categories_total_35_and_gates_present() -> None:
    client = _create_client()

    resp = client.get("/api/benchmarks/categories")
    assert resp.status_code == 200
    rows = resp.json()
    assert len(rows) == 35

    for row in rows:
        for field in GATE_FIELDS:
            assert field in row
            assert isinstance(row[field], (int, float))
            assert math.isfinite(row[field])

        if row["strip_url"] is not None:
            assert row["strip_url"] == f"/assets/v3/{row['dataset']}/{row['dataset']}_{row['category']}_k5_s0_strip.png"
        if row["gates_url"] is not None:
            assert row["gates_url"] == f"/assets/v3/{row['dataset']}/{row['dataset']}_{row['category']}_k5_s0_gates.png"

    mvtec_resp = client.get("/api/benchmarks/categories", params={"dataset": "mvtec"})
    assert mvtec_resp.status_code == 200
    assert len(mvtec_resp.json()) == 15

    mvtec2_resp = client.get("/api/benchmarks/categories", params={"dataset": "mvtec2"})
    assert mvtec2_resp.status_code == 200
    assert len(mvtec2_resp.json()) == 8

    visa_resp = client.get("/api/benchmarks/categories", params={"dataset": "visa"})
    assert visa_resp.status_code == 200
    assert len(visa_resp.json()) == 12


def test_non_finite_values_and_missing_csv_handled_gracefully(tmp_path: Path, monkeypatch) -> None:
    assert benchmarks_service._parse_float("NaN") is None
    assert benchmarks_service._parse_float("nan") is None
    assert benchmarks_service._parse_float("inf") is None
    assert benchmarks_service._parse_float("-inf") is None
    assert benchmarks_service._parse_float("") is None
    assert benchmarks_service._parse_float("0.912") == 0.912

    missing_csv = tmp_path / "does_not_exist.csv"
    bad_csv = tmp_path / "bad_values.csv"
    bad_csv.write_text(
        "dataset,preset,k_shots,corruption,coreset_ratio,num_runs,"
        "image_auroc_mean,image_auroc_std,pixel_auroc_mean,pixel_auroc_std,"
        "aupro_030_mean,aupro_030_std,aupro_005_mean,aupro_005_std,"
        "memory_mb_mean,memory_mb_std,fps_mean,fps_std\n"
        "mvtec,full_wavemem,5,clean,0.15,15,NaN,,inf,-inf,0.85,0.01,0.6,0.02,1.78,0.0,56.0,1.0\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(benchmarks_service, "ABLATION_CSVS", (missing_csv, bad_csv))
    benchmarks_service._load_all_ablations.cache_clear()
    try:
        rows = benchmarks_service.load_ablations()
        assert len(rows) == 1
        row = rows[0]
        assert row.image_auroc_mean is None
        assert row.image_auroc_std is None
        assert row.pixel_auroc_mean is None
        assert row.pixel_auroc_std is None
        assert row.aupro_030_mean == 0.85
    finally:
        benchmarks_service._load_all_ablations.cache_clear()
