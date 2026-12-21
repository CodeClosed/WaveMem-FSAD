from __future__ import annotations

import base64
import io
from pathlib import Path
import sys
import tempfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.routers.inspector import router as inspector_router
from api.services.inference import get_demo_detector


def _make_test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(inspector_router)
    return app


def _decode_f32_map(payload: dict) -> np.ndarray:
    raw = base64.b64decode(payload["data_b64"])
    arr = np.frombuffer(raw, dtype="<f4")
    return arr.reshape((payload["height"], payload["width"]))


def _make_png_bytes(color: tuple[int, int, int] = (120, 140, 160), size: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(_make_test_app())


def test_health(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["device"] in ("cpu", "cuda")
    assert isinstance(data["cuda_available"], bool)
    assert isinstance(data["v3_checkpoint_count"], int)
    assert data["v3_checkpoint_count"] >= 0


def test_catalog(client: TestClient) -> None:
    res = client.get("/api/catalog")
    assert res.status_code == 200
    data = res.json()
    assert "datasets" in data
    assert isinstance(data["datasets"], list)
    if data["datasets"]:
        ds = data["datasets"][0]
        assert ds["key"] in ("mvtec", "mvtec2", "visa")
        assert len(ds["categories"]) > 0
        cat = ds["categories"][0]
        assert cat["ckpt_filename"].endswith(".pt")
        assert "/" not in cat["ckpt_filename"]
        if cat["strip_url"] is not None:
            assert cat["strip_url"].startswith(f"/assets/v3/{ds['key']}/")
        if cat["gates_url"] is not None:
            assert cat["gates_url"].startswith(f"/assets/v3/{ds['key']}/")


def test_samples(client: TestClient) -> None:
    res = client.get("/api/samples")
    assert res.status_code == 200
    data = res.json()
    assert len(data["samples"]) >= 1
    ids = {s["sample_id"] for s in data["samples"]}
    assert "bottle_good" in ids
    assert "bottle_defect_broken_large" in ids
    for s in data["samples"]:
        assert s["url"].startswith("/assets/samples/")
        assert s["tag"] in ("GOOD", "DEFECT", "REF")

    leather = data["leather_enrollment"]
    assert len(leather["refs"]) == 3
    assert len(leather["tests"]) >= 2
    ref_ids = {s["sample_id"] for s in leather["refs"]}
    assert {"leather_ref_1", "leather_ref_2", "leather_ref_3"}.issubset(ref_ids)


def test_demo_samples(client: TestClient) -> None:
    res = client.get("/api/demo/samples", params={"category": "brushed_metal"})
    assert res.status_code == 200
    data = res.json()
    assert data["category"] == "brushed_metal"
    assert data["image_size"] == 224
    assert len(data["samples"]) == 12
    sample0 = data["samples"][0]
    assert sample0["index"] == 0
    assert isinstance(sample0["is_defective"], bool)
    assert len(base64.b64decode(sample0["preview_png_b64"])) > 0


def test_inspect_demo_mock(client: TestClient) -> None:
    res = client.post(
        "/api/inspect/demo",
        json={
            "category": "brushed_metal",
            "backbone": "mock",
            "k_shots": 2,
            "sample_index": 6,
            "stress_mode": "gamma_dark",
        },
    )
    assert res.status_code == 200
    data = res.json()
    assert data["stress_mode"] == "gamma_dark"
    assert data["image_size"] == 224
    assert np.isfinite(data["image_score"])
    assert data["inference_ms"] >= 0.0
    assert data["memory_mb"] > 0.0
    assert data["retained_patches"] > 0
    assert set(data["subband_gates"].keys()) == {"LL2", "LH2", "HL2", "HH2", "LH1", "HL1", "HH1"}

    pixel_map = _decode_f32_map(data["pixel_map"])
    spatial_map = _decode_f32_map(data["spatial_map"])
    assert pixel_map.shape == (224, 224)
    assert spatial_map.shape == (224, 224)
    assert np.isclose(pixel_map.min(), data["pixel_map"]["min_val"], atol=1e-5)
    assert np.isclose(pixel_map.max(), data["pixel_map"]["max_val"], atol=1e-5)
    assert data["freq_map"] is not None
    assert _decode_f32_map(data["freq_map"]).shape == (224, 224)


def test_enroll_leather_preset_and_inspect_session(client: TestClient) -> None:
    enroll_res = client.post(
        "/api/enroll",
        data={"preset": "leather", "backbone": "mock", "image_size": "224"},
    )
    assert enroll_res.status_code == 200
    enrolled = enroll_res.json()
    session_id = enrolled["session_id"]
    assert len(session_id) == 32
    assert enrolled["num_shots"] == 3
    assert enrolled["backbone"] == "mock"
    assert enrolled["image_size"] == 224
    assert enrolled["memory_mb"] > 0.0
    assert enrolled["retained_patches"] > 0

    inspect_res = client.post(
        "/api/inspect/session",
        data={
            "session_id": session_id,
            "stress_mode": "clean",
            "sample_id": "leather_test_defect_cut",
        },
    )
    assert inspect_res.status_code == 200
    inspected = inspect_res.json()
    assert inspected["image_size"] == 224
    assert _decode_f32_map(inspected["pixel_map"]).shape == (224, 224)

    # Also test inspecting with direct PNG upload
    upload_res = client.post(
        "/api/inspect/session",
        data={"session_id": session_id, "stress_mode": "vignette"},
        files={"file": ("probe.png", _make_png_bytes(), "image/png")},
    )
    assert upload_res.status_code == 200
    assert upload_res.json()["stress_mode"] == "vignette"


def test_checkpoint_upload_roundtrip_and_invalid(client: TestClient) -> None:
    det = get_demo_detector("brushed_metal", "mock", 2)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        det.save(tmp_path)
        ckpt_bytes = tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)

    res = client.post(
        "/api/checkpoint/upload",
        files={"file": ("mock_demo.pt", ckpt_bytes, "application/octet-stream")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["filename"] == "mock_demo.pt"
    assert data["backbone_name"] == "mock"
    assert data["has_gate"] is True

    bad_ext = client.post(
        "/api/checkpoint/upload",
        files={"file": ("bad.txt", b"not a checkpoint", "text/plain")},
    )
    assert bad_ext.status_code == 400

    bad_pt = client.post(
        "/api/checkpoint/upload",
        files={"file": ("corrupt.pt", b"definitely not valid torch data", "application/octet-stream")},
    )
    assert bad_pt.status_code == 400


def test_error_handling(client: TestClient) -> None:
    # Unknown session_id -> 404
    res_sess = client.post(
        "/api/inspect/session",
        data={"session_id": "nonexistent_session_id", "stress_mode": "clean", "sample_id": "bottle_good"},
    )
    assert res_sess.status_code == 404

    # Unknown v3 dataset/category -> 404
    res_v3 = client.post(
        "/api/inspect/v3",
        data={"dataset_key": "mvtec", "category": "does_not_exist", "stress_mode": "clean", "sample_id": "bottle_good"},
    )
    assert res_v3.status_code == 404

    # Enroll once for session error checks
    enroll_res = client.post(
        "/api/enroll",
        data={"preset": "leather", "backbone": "mock", "image_size": "224"},
    )
    assert enroll_res.status_code == 200
    session_id = enroll_res.json()["session_id"]

    # Invalid image upload -> 400
    res_bad_img = client.post(
        "/api/inspect/session",
        data={"session_id": session_id, "stress_mode": "clean"},
        files={"file": ("broken.png", b"not-a-valid-png", "image/png")},
    )
    assert res_bad_img.status_code == 400

    # Missing image input -> 400
    res_missing_img = client.post(
        "/api/inspect/session",
        data={"session_id": session_id, "stress_mode": "clean"},
    )
    assert res_missing_img.status_code == 400

    # Unknown sample_id -> 404
    res_unknown_sample = client.post(
        "/api/inspect/session",
        data={"session_id": session_id, "stress_mode": "clean", "sample_id": "no_such_sample"},
    )
    assert res_unknown_sample.status_code == 404

    # Path traversal attempt in sample_id -> 404
    res_traversal = client.post(
        "/api/inspect/session",
        data={"session_id": session_id, "stress_mode": "clean", "sample_id": "../../configs/default.yaml"},
    )
    assert res_traversal.status_code == 404

    # Invalid stress_mode -> 400
    res_bad_stress = client.post(
        "/api/inspect/session",
        data={"session_id": session_id, "stress_mode": "solar_flare", "sample_id": "bottle_good"},
    )
    assert res_bad_stress.status_code == 400
