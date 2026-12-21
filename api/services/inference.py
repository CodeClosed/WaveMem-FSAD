from __future__ import annotations

import base64
from collections import OrderedDict
import io
import os
from pathlib import Path
import tempfile
import threading
from typing import Callable, Generic, TypeVar, get_args
from uuid import uuid4

from fastapi import HTTPException
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from api.schemas import (
    CheckpointUploadResponse,
    DemoSampleItem,
    DemoSamplesResponse,
    EnrollResponse,
    Float32MapPayload,
    InspectResponse,
    StressMode,
)
from api.services.catalog import (
    PROJECT_ROOT,
    get_leather_ref_paths,
    resolve_sample_entry,
    resolve_v3_checkpoint,
)
from wavemem.config import WaveMemConfig
from wavemem.datasets import (
    AnomalySample,
    load_category_split,
    materialize_images,
    sample_few_shot,
)
from wavemem.detector import PredictionResult, WaveMemFSAD, pil_to_tensor
from wavemem.perturbations import apply_stress_corruption
from wavemem.wavelet import SUBBAND_NAMES

CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
DEMO_IMAGE_SIZE = 224
ALLOWED_CHECKPOINT_EXTS = {".pt", ".pth"}
ALLOWED_BACKBONES = {"vit_small_patch14_dinov2.lvd142m", "mock"}
VALID_STRESS_MODES: frozenset[str] = frozenset(get_args(StressMode))

K = TypeVar("K")
V = TypeVar("V")


class BoundedLRUCache(Generic[K, V]):
    """Thread-safe bounded LRU cache."""

    def __init__(self, max_size: int) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self._max_size = max_size
        self._lock = threading.Lock()
        self._data: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key: K, value: V) -> None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = value
            while len(self._data) > self._max_size:
                self._data.popitem(last=False)

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = factory()
        self.put(key, value)
        return value


_V3_CACHE_SIZE = max(1, int(os.environ.get("WAVEMEM_V3_CACHE_SIZE", "4")))
v3_detector_cache: BoundedLRUCache[tuple[str, str], WaveMemFSAD] = BoundedLRUCache(max_size=_V3_CACHE_SIZE)
v3_response_cache: BoundedLRUCache[tuple[str, str, str, str], InspectResponse] = BoundedLRUCache(max_size=16)
demo_detector_cache: BoundedLRUCache[tuple[str, str, int], WaveMemFSAD] = BoundedLRUCache(max_size=6)
session_detector_cache: BoundedLRUCache[str, WaveMemFSAD] = BoundedLRUCache(max_size=8)

_synthetic_split_lock = threading.Lock()
_synthetic_splits: dict[str, tuple[list[AnomalySample], list[AnomalySample]]] = {}


def resolve_runtime_device() -> tuple[str, bool]:
    cuda_ok = bool(torch.cuda.is_available())
    return ("cuda" if cuda_ok else "cpu"), cuda_ok


def validate_stress_mode(stress_mode: str) -> StressMode:
    if stress_mode not in VALID_STRESS_MODES:
        allowed = ", ".join(sorted(VALID_STRESS_MODES))
        raise HTTPException(
            status_code=400,
            detail=f"Invalid stress_mode '{stress_mode}'. Allowed values: {allowed}.",
        )
    return stress_mode  # type: ignore[return-value]


def encode_float32_map(tensor_hw: torch.Tensor) -> Float32MapPayload:
    arr = tensor_hw.detach().cpu().to(torch.float32).contiguous().numpy()
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (H, W) tensor for float32 map, got {arr.shape}")
    arr_le = np.ascontiguousarray(arr, dtype="<f4")
    finite_mask = np.isfinite(arr_le)
    if np.any(finite_mask):
        finite_vals = arr_le[finite_mask]
        min_val = float(finite_vals.min())
        max_val = float(finite_vals.max())
    else:
        min_val = 0.0
        max_val = 0.0
    data_b64 = base64.b64encode(arr_le.tobytes(order="C")).decode("ascii")
    height, width = arr_le.shape
    return Float32MapPayload(
        width=int(width),
        height=int(height),
        min_val=min_val,
        max_val=max_val,
        data_b64=data_b64,
    )


def encode_rgb_png_b64(tensor_chw: torch.Tensor) -> str:
    arr = (
        tensor_chw.detach()
        .cpu()
        .to(torch.float32)
        .clamp(0.0, 1.0)
        .permute(1, 2, 0)
        .numpy()
    )
    u8 = (arr * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_image_upload_tensor(raw_bytes: bytes, image_size: int) -> torch.Tensor:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return pil_to_tensor(img, image_size)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc


def load_sample_tensor(sample_id: str, image_size: int) -> tuple[torch.Tensor, str]:
    entry = resolve_sample_entry(sample_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'.")
    bundled, path = entry
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise HTTPException(status_code=404, detail=f"Sample file unavailable for '{sample_id}'.") from exc
    return load_image_upload_tensor(raw, image_size), bundled.label


def _get_synthetic_split(category: str) -> tuple[list[AnomalySample], list[AnomalySample]]:
    with _synthetic_split_lock:
        cached = _synthetic_splits.get(category)
        if cached is not None:
            return cached
        split = load_category_split("synthetic", ".", category, image_size=DEMO_IMAGE_SIZE)
        _synthetic_splits[category] = split
        return split


def get_demo_samples_response(category: str) -> DemoSamplesResponse:
    _, test_samples = _get_synthetic_split(category)
    items: list[DemoSampleItem] = []
    for idx, sample in enumerate(test_samples):
        if sample.image_tensor is None:
            continue
        is_defective = sample.label == 1
        tag = "Defective (scratch)" if is_defective else "Normal (lighting shift)"
        items.append(
            DemoSampleItem(
                index=idx,
                label=f"Sample {idx + 1}: {tag}",
                is_defective=is_defective,
                preview_png_b64=encode_rgb_png_b64(sample.image_tensor),
            )
        )
    return DemoSamplesResponse(category=category, image_size=DEMO_IMAGE_SIZE, samples=items)


def get_demo_sample_tensor(category: str, sample_index: int) -> tuple[torch.Tensor, str]:
    _, test_samples = _get_synthetic_split(category)
    if sample_index < 0 or sample_index >= len(test_samples):
        raise HTTPException(
            status_code=404,
            detail=f"sample_index {sample_index} out of range for category '{category}' (0..{len(test_samples) - 1}).",
        )
    sample = test_samples[sample_index]
    if sample.image_tensor is None:
        raise HTTPException(status_code=500, detail="Synthetic sample image tensor is missing.")
    tag = "Defective (scratch)" if sample.label == 1 else "Normal (lighting shift)"
    return sample.image_tensor.unsqueeze(0), f"Sample {sample_index + 1}: {tag}"


def get_v3_detector(dataset_key: str, category: str) -> WaveMemFSAD:
    ckpt_path = resolve_v3_checkpoint(dataset_key, category)
    if ckpt_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown v3 checkpoint for dataset '{dataset_key}', category '{category}'.",
        )
    return v3_detector_cache.get_or_create(
        (dataset_key, category),
        lambda: WaveMemFSAD.load(ckpt_path, device="auto"),
    )


def get_demo_detector(category: str, backbone: str, k_shots: int) -> WaveMemFSAD:
    if backbone not in ALLOWED_BACKBONES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported backbone '{backbone}'. Allowed: {sorted(ALLOWED_BACKBONES)}.",
        )

    def _build() -> WaveMemFSAD:
        cfg = WaveMemConfig.from_yaml(CONFIG_PATH).with_overrides(
            {
                "seed": 0,
                "image_size": DEMO_IMAGE_SIZE,
                "device": "auto",
                "backbone": {
                    "name": backbone,
                    "pretrained": backbone != "mock",
                },
                "gate": {"calibration_steps": 30, "views_per_step": 3},
                "memory": {"coreset_ratio": 0.20, "min_patches": 48, "max_patches": 512},
            }
        )
        train_samples, _ = _get_synthetic_split(category)
        support = materialize_images(
            sample_few_shot(train_samples, k_shots=int(k_shots), seed=0),
            DEMO_IMAGE_SIZE,
        )
        det = WaveMemFSAD(cfg)
        det.fit(support)
        return det

    return demo_detector_cache.get_or_create((category, backbone, int(k_shots)), _build)


def get_session_detector(session_id: str) -> WaveMemFSAD:
    detector = session_detector_cache.get(session_id)
    if detector is None:
        raise HTTPException(status_code=404, detail=f"Unknown or expired session_id '{session_id}'.")
    return detector


def run_inspection(
    detector: WaveMemFSAD,
    query_tensor: torch.Tensor,
    stress_mode: str,
    query_label: str,
) -> InspectResponse:
    mode = validate_stress_mode(stress_mode)
    if query_tensor.ndim == 3:
        query_batch = query_tensor.unsqueeze(0)
    elif query_tensor.ndim == 4:
        query_batch = query_tensor
    else:
        raise HTTPException(status_code=400, detail="Invalid query tensor shape.")

    stressed = apply_stress_corruption(query_batch.to(torch.float32), mode, seed=42)
    result: PredictionResult = detector.predict(stressed)

    pixel_map = encode_float32_map(result.pixel_maps[0])
    spatial_map = encode_float32_map(result.spatial_maps[0])
    freq_map = encode_float32_map(result.freq_maps[0]) if result.freq_maps is not None else None
    gates = {name: float(result.mean_subband_gates.get(name, 0.0)) for name in SUBBAND_NAMES}

    return InspectResponse(
        query_label=query_label,
        stress_mode=mode,
        image_size=int(stressed.shape[-1]),
        image_score=float(result.image_scores[0].item()),
        inference_ms=float(result.inference_ms),
        memory_mb=float(detector.memory.memory_mb()),
        retained_patches=int(detector.memory_stats.get("retained_patches", 0)),
        effective_alpha=float(detector.effective_alpha),
        subband_gates=gates,
        query_png_b64=encode_rgb_png_b64(stressed[0]),
        pixel_map=pixel_map,
        spatial_map=spatial_map,
        freq_map=freq_map,
    )


def load_checkpoint_session(raw_bytes: bytes, filename: str) -> CheckpointUploadResponse:
    safe_name = Path(filename or "checkpoint.pt").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_CHECKPOINT_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported checkpoint extension '{ext}'. Expected .pt or .pth.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded checkpoint file is empty.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        detector = WaveMemFSAD.load(tmp_path, device="auto")
        if not detector.is_fitted or detector.grid_hw is None:
            raise HTTPException(status_code=400, detail="Checkpoint does not contain a fitted detector.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or corrupted checkpoint file: {exc}",
        ) from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    session_id = uuid4().hex
    session_detector_cache.put(session_id, detector)
    return CheckpointUploadResponse(
        session_id=session_id,
        filename=safe_name,
        image_size=int(detector.cfg.image_size),
        backbone_name=str(detector.cfg.backbone.name),
        memory_mb=float(detector.memory.memory_mb()),
        retained_patches=int(detector.memory_stats.get("retained_patches", 0)),
        has_gate=detector.gate is not None,
    )


def enroll_session(
    raw_images: list[bytes] | None,
    preset: str | None,
    backbone: str,
    image_size: int,
) -> EnrollResponse:
    if backbone not in ALLOWED_BACKBONES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported backbone '{backbone}'. Allowed: {sorted(ALLOWED_BACKBONES)}.",
        )
    if image_size < 64 or image_size > 512 or image_size % 14 != 0:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image_size {image_size}. Use a multiple of 14 between 64 and 512 (e.g., 224, 336, 448).",
        )

    normalized_preset = preset.strip().lower() if preset and preset.strip() else None
    if normalized_preset is not None:
        if normalized_preset != "leather":
            raise HTTPException(status_code=400, detail=f"Unknown enrollment preset '{preset}'.")
        ref_paths = get_leather_ref_paths()
        if not ref_paths:
            raise HTTPException(status_code=404, detail="Leather preset reference images not found.")
        payloads = [p.read_bytes() for p in ref_paths]
    else:
        if not raw_images:
            raise HTTPException(
                status_code=400,
                detail="Provide 1 to 5 reference images or preset='leather'.",
            )
        if len(raw_images) > 5:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum 5 reference images allowed for live enrollment (received {len(raw_images)}).",
            )
        payloads = raw_images

    support_tensors = [load_image_upload_tensor(b, image_size) for b in payloads]
    support_batch = torch.cat(support_tensors, dim=0)

    cfg = WaveMemConfig.from_yaml(CONFIG_PATH).with_overrides(
        {
            "image_size": int(image_size),
            "device": "auto",
            "backbone": {"name": backbone, "pretrained": backbone != "mock"},
            "gate": {"calibration_steps": 35, "views_per_step": 3},
        }
    )
    detector = WaveMemFSAD(cfg)
    info = detector.fit(support_batch)

    report = info.get("calibration_report")
    if report is not None and hasattr(report, "mean_subband_gates"):
        mean_gates = {name: float(report.mean_subband_gates.get(name, 0.0)) for name in SUBBAND_NAMES}
    else:
        mean_gates = {name: 0.0 for name in SUBBAND_NAMES}

    session_id = uuid4().hex
    session_detector_cache.put(session_id, detector)
    return EnrollResponse(
        session_id=session_id,
        num_shots=len(support_tensors),
        backbone=backbone,
        image_size=int(image_size),
        fit_seconds=float(info.get("fit_seconds", 0.0)),
        memory_mb=float(detector.memory.memory_mb()),
        retained_patches=int(detector.memory_stats.get("retained_patches", 0)),
        mean_subband_gates=mean_gates,
    )


def inspect_v3_cached(
    dataset_key: str,
    category: str,
    sample_id: str,
    stress_mode: str,
) -> InspectResponse:
    cache_key = (dataset_key, category, sample_id, stress_mode)
    cached = v3_response_cache.get(cache_key)
    if cached is not None:
        return cached
    detector = get_v3_detector(dataset_key, category)
    query_tensor, query_label = load_sample_tensor(sample_id, detector.cfg.image_size)
    response = run_inspection(
        detector,
        query_tensor,
        stress_mode,
        f"{dataset_key} / {category} — {query_label}",
    )
    v3_response_cache.put(cache_key, response)
    return response


def warmup_default_v3() -> None:
    """Pre-warm the default landing checkpoint + sample so first load is instant."""
    try:
        if resolve_v3_checkpoint("mvtec", "bottle") is None:
            return
        if resolve_sample_entry("bottle_defect_broken_large") is None:
            return
        inspect_v3_cached("mvtec", "bottle", "bottle_defect_broken_large", "clean")
    except Exception:
        # Warmup is best-effort and must never break server startup
        pass
