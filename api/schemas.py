from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

StressMode = Literal[
    "clean",
    "gamma_dark",
    "gamma_bright",
    "vignette",
    "gaussian_low",
    "gaussian_high",
    "impulse_low",
    "impulse_high",
    "mixed_lighting_noise",
]

DatasetKey = Literal["mvtec", "mvtec2", "visa"]
SampleTag = Literal["GOOD", "DEFECT", "REF"]
DemoCategory = Literal["brushed_metal", "woven_grid"]
ShotCount = Literal[1, 2, 5]


class HealthResponse(BaseModel):
    status: str = "ok"
    device: str
    cuda_available: bool
    v3_checkpoint_count: int


class SubbandGates(BaseModel):
    LL2: float = 0.0
    LH2: float = 0.0
    HL2: float = 0.0
    HH2: float = 0.0
    LH1: float = 0.0
    HL1: float = 0.0
    HH1: float = 0.0


class CategoryMetrics(BaseModel):
    image_auroc: float
    pixel_auroc: float
    aupro_030: float
    aupro_005: float
    memory_mb: float
    retained_patches: int
    effective_alpha: float
    fps: float
    fit_seconds: float
    subband_gates: SubbandGates


class CategoryEntry(BaseModel):
    category: str
    ckpt_filename: str
    strip_url: str | None = None
    gates_url: str | None = None
    metrics: CategoryMetrics | None = None


class DatasetCatalog(BaseModel):
    key: str
    label: str
    categories: list[CategoryEntry]


class CatalogResponse(BaseModel):
    datasets: list[DatasetCatalog]


class BundledSample(BaseModel):
    sample_id: str
    filename: str
    url: str
    category_hint: str | None = None
    tag: SampleTag
    label: str


class LeatherEnrollmentSamples(BaseModel):
    refs: list[BundledSample]
    tests: list[BundledSample]


class SamplesResponse(BaseModel):
    samples: list[BundledSample]
    leather_enrollment: LeatherEnrollmentSamples


class DemoSampleItem(BaseModel):
    index: int
    label: str
    is_defective: bool
    preview_png_b64: str


class DemoSamplesResponse(BaseModel):
    category: str
    image_size: int
    samples: list[DemoSampleItem]


class Float32MapPayload(BaseModel):
    width: int
    height: int
    min_val: float
    max_val: float
    data_b64: str


class InspectDemoRequest(BaseModel):
    category: DemoCategory = "brushed_metal"
    backbone: str = "mock"
    k_shots: ShotCount = 5
    sample_index: int = Field(default=0, ge=0)
    stress_mode: StressMode = "clean"


class InspectResponse(BaseModel):
    query_label: str
    stress_mode: StressMode
    image_size: int
    image_score: float
    inference_ms: float
    memory_mb: float
    retained_patches: int
    effective_alpha: float
    subband_gates: dict[str, float]
    query_png_b64: str
    pixel_map: Float32MapPayload
    spatial_map: Float32MapPayload
    freq_map: Float32MapPayload | None = None


class CheckpointUploadResponse(BaseModel):
    session_id: str
    filename: str
    image_size: int
    backbone_name: str
    memory_mb: float
    retained_patches: int
    has_gate: bool


class EnrollResponse(BaseModel):
    session_id: str
    num_shots: int
    backbone: str
    image_size: int
    fit_seconds: float
    memory_mb: float
    retained_patches: int
    mean_subband_gates: dict[str, float]


class BenchmarkSummaryRow(BaseModel):
    dataset: str
    preset: str
    k_shots: int
    corruption: str
    coreset_ratio: float
    num_runs: int
    image_auroc_mean: float | None = None
    image_auroc_std: float | None = None
    pixel_auroc_mean: float | None = None
    pixel_auroc_std: float | None = None
    aupro_030_mean: float | None = None
    aupro_030_std: float | None = None
    aupro_005_mean: float | None = None
    aupro_005_std: float | None = None
    memory_mb_mean: float | None = None
    memory_mb_std: float | None = None
    fps_mean: float | None = None
    fps_std: float | None = None


class AblationRow(BenchmarkSummaryRow):
    pass


class RobustnessRow(BenchmarkSummaryRow):
    pass


class ParetoRow(BenchmarkSummaryRow):
    pass


class CategoryBenchmarkRow(BaseModel):
    dataset: str
    category: str
    split: str
    k_shots: int
    seed: int
    corruption: str
    strategy: str
    coreset_ratio: float
    gate_mode: str
    fit_seconds: float | None = None
    retained_patches: int
    effective_alpha: float | None = None
    image_auroc: float | None = None
    pixel_auroc: float | None = None
    aupro_030: float | None = None
    aupro_005: float | None = None
    memory_mb: float | None = None
    fps: float | None = None
    gate_LL2: float | None = None
    gate_LH2: float | None = None
    gate_HL2: float | None = None
    gate_HH2: float | None = None
    gate_LH1: float | None = None
    gate_HL1: float | None = None
    gate_HH1: float | None = None
    preset: str
    strip_url: str | None = None
    gates_url: str | None = None
