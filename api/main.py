from __future__ import annotations

import os
from pathlib import Path
import threading

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routers import benchmarks, inspector

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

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


def _get_cors_origins() -> list[str]:
    origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
    extra = os.environ.get("CORS_ORIGINS", "")
    for item in extra.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins


def create_app() -> FastAPI:
    app = FastAPI(
        title="WaveMem-FSAD Workbench API",
        version="1.0.0",
        description="FastAPI backend powering the WaveMem-FSAD React inspection workbench and benchmark explorer.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    for mount_path, directory, name in STATIC_MOUNTS:
        if directory.is_dir():
            app.mount(mount_path, StaticFiles(directory=str(directory)), name=name)

    app.include_router(inspector.router)
    app.include_router(benchmarks.router)

    if os.environ.get("WAVEMEM_WARMUP") == "1":
        from api.services.inference import warmup_default_v3

        threading.Thread(target=warmup_default_v3, daemon=True, name="wavemem-warmup").start()

    index_html = FRONTEND_DIST / "index.html"
    if index_html.is_file():
        dist_root = FRONTEND_DIST.resolve()

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            if full_path:
                candidate = (dist_root / full_path).resolve()
                if candidate.is_relative_to(dist_root) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app


app = create_app()
