from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile

from api.schemas import (
    CatalogResponse,
    CheckpointUploadResponse,
    DemoCategory,
    DemoSamplesResponse,
    EnrollResponse,
    HealthResponse,
    InspectDemoRequest,
    InspectResponse,
    SamplesResponse,
)
from api.services.catalog import (
    get_catalog_response,
    get_samples_response,
    get_v3_checkpoint_count,
    resolve_v3_checkpoint,
)
from api.services.inference import (
    enroll_session,
    get_demo_detector,
    get_demo_sample_tensor,
    get_demo_samples_response,
    get_session_detector,
    get_v3_detector,
    inspect_v3_cached,
    load_checkpoint_session,
    load_image_upload_tensor,
    load_sample_tensor,
    resolve_runtime_device,
    run_inspection,
    validate_stress_mode,
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 100 * 1024 * 1024

router = APIRouter(prefix="/api", tags=["inspector"])


def _read_bounded_upload(upload: UploadFile, max_bytes: int, label: str) -> bytes:
    data = upload.file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=400,
            detail=f"{label} exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB).",
        )
    return data


def _resolve_query_input(
    image_size: int,
    sample_id: str | None,
    file: UploadFile | None,
) -> tuple:
    has_file = file is not None and bool(file.filename)
    clean_sample_id = sample_id.strip() if sample_id and sample_id.strip() else None

    if has_file and file is not None:
        raw = _read_bounded_upload(file, MAX_IMAGE_BYTES, "Uploaded image")
        tensor = load_image_upload_tensor(raw, image_size)
        return tensor, file.filename or "uploaded_image"
    if clean_sample_id is not None:
        return load_sample_tensor(clean_sample_id, image_size)
    raise HTTPException(
        status_code=400,
        detail="Provide either an image file upload or a valid bundled sample_id.",
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    device, cuda_available = resolve_runtime_device()
    return HealthResponse(
        status="ok",
        device=device,
        cuda_available=cuda_available,
        v3_checkpoint_count=get_v3_checkpoint_count(),
    )


@router.get("/catalog", response_model=CatalogResponse)
def catalog() -> CatalogResponse:
    return get_catalog_response()


@router.get("/samples", response_model=SamplesResponse)
def samples() -> SamplesResponse:
    return get_samples_response()


@router.get("/demo/samples", response_model=DemoSamplesResponse)
def demo_samples(
    category: DemoCategory = Query(default="brushed_metal"),
) -> DemoSamplesResponse:
    return get_demo_samples_response(category)


@router.post("/inspect/v3", response_model=InspectResponse)
def inspect_v3(
    dataset_key: str = Form(...),
    category: str = Form(...),
    stress_mode: str = Form("clean"),
    sample_id: str | None = Form(None),
    file: UploadFile | None = File(None),
) -> InspectResponse:
    validate_stress_mode(stress_mode)
    if resolve_v3_checkpoint(dataset_key, category) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown v3 checkpoint for dataset '{dataset_key}', category '{category}'.",
        )
    has_file = file is not None and bool(file.filename)
    clean_sample_id = sample_id.strip() if sample_id and sample_id.strip() else None
    if not has_file and clean_sample_id is None:
        raise HTTPException(
            status_code=400,
            detail="Provide either an image file upload or a valid bundled sample_id.",
        )
    if not has_file and clean_sample_id is not None:
        # Validate sample_id before paying checkpoint load cost.
        load_sample_tensor(clean_sample_id, 14)
        return inspect_v3_cached(dataset_key, category, clean_sample_id, stress_mode)

    detector = get_v3_detector(dataset_key, category)
    query_tensor, query_label = _resolve_query_input(detector.cfg.image_size, sample_id, file)
    return run_inspection(detector, query_tensor, stress_mode, f"{dataset_key} / {category} — {query_label}")


@router.post("/inspect/demo", response_model=InspectResponse)
def inspect_demo(body: InspectDemoRequest) -> InspectResponse:
    validate_stress_mode(body.stress_mode)
    query_tensor, query_label = get_demo_sample_tensor(body.category, body.sample_index)
    detector = get_demo_detector(body.category, body.backbone, int(body.k_shots))
    return run_inspection(detector, query_tensor, body.stress_mode, query_label)


@router.post("/checkpoint/upload", response_model=CheckpointUploadResponse)
def upload_checkpoint(file: UploadFile = File(...)) -> CheckpointUploadResponse:
    raw = _read_bounded_upload(file, MAX_CHECKPOINT_BYTES, "Checkpoint file")
    return load_checkpoint_session(raw, file.filename or "checkpoint.pt")


@router.post("/enroll", response_model=EnrollResponse)
def enroll(
    files: list[UploadFile] | None = File(None),
    preset: str | None = Form(None),
    backbone: str = Form("vit_small_patch14_dinov2.lvd142m"),
    image_size: int = Form(224),
) -> EnrollResponse:
    raw_images: list[bytes] | None = None
    if files:
        active_files = [f for f in files if f is not None and f.filename]
        if len(active_files) > 5:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum 5 reference images allowed for live enrollment (received {len(active_files)}).",
            )
        if active_files:
            raw_images = [_read_bounded_upload(f, MAX_IMAGE_BYTES, "Reference image") for f in active_files]
    return enroll_session(raw_images=raw_images, preset=preset, backbone=backbone, image_size=image_size)


@router.post("/inspect/session", response_model=InspectResponse)
def inspect_session(
    session_id: str = Form(...),
    stress_mode: str = Form("clean"),
    sample_id: str | None = Form(None),
    file: UploadFile | None = File(None),
) -> InspectResponse:
    validate_stress_mode(stress_mode)
    detector = get_session_detector(session_id)
    query_tensor, query_label = _resolve_query_input(detector.cfg.image_size, sample_id, file)
    return run_inspection(detector, query_tensor, stress_mode, query_label)
