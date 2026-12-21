from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routers import benchmarks, inspector

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STATIC_MOUNTS: list[tuple[str, Path, str]] = [
    ("/assets/samples", PROJECT_ROOT / "sample_test_images", "samples"),
    (
        "/assets/v3/mvtec",
        PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "outputs" / "phase1_demo_assets" / "visuals" / "full_wavemem",
        "v3_mvtec",
    ),
    (
        "/assets/v3/mvtec2",
        PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "outputs" / "phase2_demo_assets" / "visuals" / "full_wavemem",
        "v3_mvtec2",
    ),
    (
        "/assets/v3/visa",
        PROJECT_ROOT / "outputs" / "kaggle_phase3_v3" / "outputs" / "phase3_demo_assets" / "visuals" / "full_wavemem",
        "v3_visa",
    ),
]


def create_app() -> FastAPI:
    app = FastAPI(
        title="WaveMem-FSAD Workbench API",
        version="1.0.0",
        description="Local FastAPI backend powering the WaveMem-FSAD React inspection workbench and benchmark explorer.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    for mount_path, directory, name in STATIC_MOUNTS:
        if directory.is_dir():
            app.mount(mount_path, StaticFiles(directory=str(directory)), name=name)

    app.include_router(inspector.router)
    app.include_router(benchmarks.router)

    return app


app = create_app()
