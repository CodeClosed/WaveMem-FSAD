# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Vite + React 19 + TypeScript + Tailwind CSS v4 + ECharts + local FastAPI over PyTorch `wavemem` (existing Python 3.12 `.venv`).

## Users

Machine Vision researchers, thesis/project evaluators, and QA engineers inspecting industrial defect localization locally on CPU or GPU.

## Product Purpose

Replaces the full-script rerun Streamlit demo with a responsive local defect inspection workbench and interactive benchmark explorer. Success means zero-latency client-side threshold/opacity/mask exploration over real anomaly maps, one-click reproduction of v3 checkpoint inspections and live few-shot enrollment, and direct exploration of verified cross-dataset benchmark CSVs.

## Positioning

A 60fps client-side `<canvas>` localization workbench backed by a thin FastAPI service returning raw little-endian `Float32` base64 anomaly grids (`pixel_map`, `spatial_map`, `freq_map`) from frozen DINOv2 + self-supervised MR-FAG + FP16 SE-Coreset PyTorch detectors, enabling zero-round-trip thresholding, binary mask overlay, split-wipe comparison, synchronized zoom/pan, and exact per-pixel z-score inspection alongside verified v3 benchmark summaries.

## Operating Context

Local-only execution on `localhost` (FastAPI `:8000` + Vite React `:5173`) on Windows/PowerShell, used for live thesis defenses, interactive defect inspection, stress-corruption evaluation, and reviewing benchmark ablations, robustness, and memory-efficiency Pareto curves.

## Capabilities and Constraints

- Four inspection modes matching `app/demo.py` parity: Trained v3 checkpoints, Built-in demo (`brushed_metal`, `woven_grid`), Upload `.pt` checkpoint, and Live enrollment (1–5 normal shots or 3-shot leather preset).
- Nine deterministic test-time stress modes (`clean`, `gamma_dark`, `gamma_bright`, `vignette`, `gaussian_low`, `gaussian_high`, `impulse_low`, `impulse_high`, `mixed_lighting_noise`).
- Zero fabricated metrics or synthetic benchmark claims.
- Keep `app/demo.py`, `tests/test_demo_app.py`, and `src/wavemem/*` strictly untouched so the Streamlit fallback and ML core remain intact.
- Local-only workbench (no cloud auth, deployment, or external telemetry).

## Evidence on Hand

- 35 local v3 5-shot checkpoints across `outputs/kaggle_phase{1,2,3}_v3/outputs/phase{1,2,3}_demo_assets/` (`mvtec`: 15, `mvtec2`: 8, `visa`: 12) with per-category `results_detailed.csv` and pre-rendered localization/gate PNGs.
- Verified summary CSVs: `outputs/kaggle_phase1_v3/phase1a_summary.csv`, `outputs/kaggle_phase2_v3/phase2_mvtec2_summary.csv`, `outputs/kaggle_phase3_v3/phase3_visa_summary.csv`, `outputs/kaggle_phase1_v3/phase1b_robustness_summary.csv`, `outputs/kaggle_phase1_v3/phase1c_pareto_summary.csv`, `outputs/kaggle_phase2_v3/phase2_pareto_summary.csv`.
- Bundled test images in `sample_test_images/` (bottle, carpet, hazelnut, tile, wood GOOD/DEFECT pairs) and `sample_test_images/live_enrollment_leather/` (3 normal refs + 2 test images).
- Absences: no user-supplied production camera feed, no customer logos or testimonials, no cloud API endpoints.

## Product Principles

- **Immediate visual evidence:** Surface real RGB inputs, spatial/wavelet/fused anomaly grids, and pixel-level z-scores before explanatory prose.
- **Zero-latency local manipulation:** Separate expensive model inference from instant client-side visualization controls (threshold, opacity, binary mask, wipe, zoom/pan).
- **Traceable research integrity:** Every KPI, chart series, and category row traces directly to a live checkpoint inference or verified v3 CSV.
- **Parity without regression:** Preserve every inspection capability of `app/demo.py` while keeping it untouched as a fallback.

## Accessibility & Inclusion

- WCAG AA contrast across all text, badges, chart labels, and interactive states.
- Full keyboard control for sliders, segmented controls, zoom controls, and the split-wipe divider.
