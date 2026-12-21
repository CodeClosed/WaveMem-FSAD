from __future__ import annotations

from fastapi import APIRouter

from api.schemas import (
    AblationRow,
    CategoryBenchmarkRow,
    ParetoRow,
    RobustnessRow,
)
from api.services.benchmarks import (
    load_ablations,
    load_categories,
    load_pareto,
    load_robustness,
)

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])


@router.get("/ablations", response_model=list[AblationRow])
def get_ablations(dataset: str | None = None, k_shots: int | None = None) -> list[AblationRow]:
    return load_ablations(dataset=dataset, k_shots=k_shots)


@router.get("/robustness", response_model=list[RobustnessRow])
def get_robustness() -> list[RobustnessRow]:
    return load_robustness()


@router.get("/pareto", response_model=list[ParetoRow])
def get_pareto(dataset: str | None = None) -> list[ParetoRow]:
    return load_pareto(dataset=dataset)


@router.get("/categories", response_model=list[CategoryBenchmarkRow])
def get_categories(dataset: str | None = None) -> list[CategoryBenchmarkRow]:
    return load_categories(dataset=dataset)
