# WaveMem-FSAD React Workbench & FastAPI Backend — Design Spec

**Date:** 2026-12-21  
**Status:** Draft for Execution (Approach A Approved)  
**Target Environment:** Local-only workbench (`localhost`: FastAPI `:8000` + Vite React `:5173`), Windows / PowerShell, existing `.venv` (Python 3.12) + Node `v24.14.0` / npm `11.11.0`.  
**Existing Fallback:** `app/demo.py` and `tests/test_demo_app.py` remain **untouched** so the Streamlit demo continues working as a fallback.

---

## 1. Purpose & Core Upgrade Over Streamlit

The existing Streamlit demo (`app/demo.py`) exposes all WaveMem-FSAD capabilities (`Trained v3 checkpoints`, `Built-in demo`, `Upload .pt`, `Live enrollment`), but suffers from Streamlit's full-script rerun model:
- Every threshold or opacity slider movement reruns Python inference and Matplotlib PNG encoding.
- Side-by-side anomaly maps are static images with no synchronized zoom/pan, no split-wipe comparison, and no per-pixel z-score inspection.
- Switching between live inspection and the paper's verified v3 benchmark numbers requires opening separate CSVs or PDFs.

This spec replaces the interactive demo surface with a **local React + TypeScript workbench** backed by a **thin FastAPI service** over `src/wavemem/`:
1. **60fps Client-Side `<canvas>` Localization Workbench:** The backend returns the stressed query image plus raw `Float32` anomaly grids (`pixel_map`, `spatial_map`, `freq_map`) encoded as base64. Thresholding, binary defect mask rendering, heatmap opacity blending, split-wipe comparison, synchronized zoom/pan, and exact per-pixel z-score hover readouts execute in the browser at 60fps with **zero PyTorch round-trips**.
2. **All 4 Inspection Modes + 1-Click Bundled Sample Tray:** Full parity with `app/demo.py`, plus instant loading of bundled images in `sample_test_images/` (including 1-click 3-shot `live_enrollment_leather` enrollment).
3. **Interactive Benchmark Explorer:** Dedicated second view reading the verified v3 CSVs in `outputs/kaggle_phase{1,2,3}_v3/` for cross-dataset ablations (`K ∈ {1, 2, 5}`), stress-corruption robustness, SE-Coreset vs. k-Center memory Pareto curves, and sortable per-category tables.
4. **Impeccable `Operate`-Mode Craft + Swarm Parallelism:** Visual identity and quality gates are owned sequentially by `impeccable`; implementation splits cleanly across 5 non-overlapping Swarm agent tracks.

---

## 2. Architecture & Directory Structure

```text
MV_project/
├── api/                                # NEW: Thin FastAPI service over src/wavemem/
│   ├── __init__.py
│   ├── main.py                         # App factory, CORS, static mounts, router wiring
│   ├── schemas.py                      # Frozen Pydantic v2 request/response contracts (Gate 0)
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── inspector.py                # /api/health, /api/catalog, /api/samples, /api/demo/samples, /api/inspect/*, /api/enroll, /api/checkpoint/upload
│   │   └── benchmarks.py               # /api/benchmarks/ablations, /robustness, /pareto, /categories
│   └── services/
│       ├── __init__.py
│       ├── catalog.py                  # v3 checkpoint discovery + sample_test_images scanner
│       ├── inference.py                # LRU detector cache, live/uploaded session store, prediction serializer
│       └── benchmarks.py               # Cached CSV loader for kaggle_phase{1,2,3}_v3 summaries & detailed CSVs
├── frontend/                           # NEW: Vite + React 19 + TypeScript + Tailwind CSS v4
│   ├── index.html
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts                  # /api and /assets proxy to http://127.0.0.1:8000
│   └── src/
│       ├── main.tsx
│       ├── App.tsx                     # Top-level Operate shell + React.lazy Benchmark Explorer
│       ├── styles/
│       │   ├── index.css               # Tailwind v4 entrypoint + base rules
│       │   └── tokens.css              # Design tokens locked in Gate 0 (Impeccable world)
│       ├── types/
│       │   └── api.ts                  # Frozen TypeScript mirror of api/schemas.py (Gate 0)
│       ├── lib/
│       │   ├── api.ts                  # Typed fetch client + AbortController helpers
│       │   ├── colormap.ts             # Exact 256-entry Matplotlib inferno LUT + base64 Float32 decoder
│       │   └── echarts.ts              # Tree-shaken echarts/core registry (Bar, Line, Scatter, Grid, Tooltip)
│       ├── components/                 # Shared Operate-mode UI primitives (buttons, cards, sliders, skeletons)
│       └── features/
│           ├── canvas/                 # Swarm Track C: 60fps <canvas> engine, split-wipe, zoom/pan, hover HUD
│           ├── inspector/              # Swarm Track D: 4 modes, stress rail, sample tray, KPIs, MR-FAG chart
│           └── benchmarks/             # Swarm Track E: Cross-dataset ablations, robustness, Pareto, table
├── scripts/
│   └── dev_workbench.ps1               # NEW: Launches FastAPI (:8000) + Vite (:5173) together on Windows
├── tests/
│   ├── test_api_inspector.py           # NEW: FastAPI TestClient / httpx tests for inspector endpoints
│   └── test_api_benchmarks.py          # NEW: FastAPI tests for benchmark CSV endpoints
├── app/demo.py                         # UNTOUCHED fallback
└── src/wavemem/                        # UNTOUCHED ML core
```

---

## 3. Data & Binary Transport Contract

### 3.1 Anomaly Map Encoding (`Float32MapPayload`)
Rather than sending server-baked heatmap PNGs on every slider change:
- `WaveMemFSAD.predict()` produces `(1, H, W)` float32 tensors for `pixel_maps`, `spatial_maps`, and optional `freq_maps`, where `H = W` (`224`, `336`, or `448`).
- The backend serializes each map as little-endian `float32` bytes encoded in base64 (`data_b64`) alongside `{ width, height, min_val, max_val }`.
  - Payload size at `224x224`: `200 KB` raw (~`267 KB` base64); at `448x448`: `800 KB` raw (~`1.06 MB` base64). On `localhost`, transfer + decode takes < 5 ms.
- The stressed RGB query image is sent as lossless PNG base64 (`query_png_b64`) so the `<canvas>` draws pixel-exact RGB under the chosen stress corruption (`seed=42`).

### 3.2 REST API Endpoints

#### Inspector & Catalog (`/api/...`)
| Method & Path | Purpose | Request | Response |
|---|---|---|---|
| `GET /api/health` | Liveness & compute device info | — | `{ status, device, cuda_available, v3_checkpoint_count }` |
| `GET /api/catalog` | Discover local v3 checkpoints & metrics (`mvtec`, `mvtec2`, `visa`) | — | `{ datasets: DatasetCatalog[] }` with per-category metrics, 7-band gate weights, `strip_url`, `gates_url` |
| `GET /api/samples` | List bundled `sample_test_images/` files | — | `{ samples: BundledSample[], leather_enrollment: { refs: BundledSample[], tests: BundledSample[] } }` |
| `GET /api/demo/samples` | Synthetic built-in test samples (`brushed_metal`, `woven_grid`) | `?category=brushed_metal` | `{ category, image_size, samples: DemoSampleItem[] }` (with preview PNG data URLs + `index` + `label`) |
| `POST /api/inspect/v3` | Run inference on a v3 checkpoint using either an uploaded file or `sample_id` | `multipart/form-data`: `dataset_key`, `category`, `stress_mode`, `file?`, `sample_id?` | `InspectResponse` |
| `POST /api/inspect/demo` | Run built-in synthetic demo (`mock` or `vit_small_patch14_dinov2.lvd142m`, `K ∈ {1,2,5}`) | JSON: `{ category, backbone, k_shots, sample_index, stress_mode }` | `InspectResponse` |
| `POST /api/checkpoint/upload` | Upload `.pt`/`.pth` checkpoint into session LRU cache | `multipart/form-data`: `file` | `{ session_id, filename, image_size, backbone_name, memory_mb, retained_patches, has_gate }` |
| `POST /api/enroll` | Calibrate MR-FAG + SE-Coreset from 1–5 normal images (uploaded files or `preset="leather"`) | `multipart/form-data`: `files[]?`, `preset?`, `backbone`, `image_size` | `{ session_id, num_shots, backbone, image_size, fit_seconds, memory_mb, retained_patches, mean_subband_gates }` |
| `POST /api/inspect/session` | Inspect an uploaded image or `sample_id` against an active `session_id` (uploaded `.pt` or enrolled detector) | `multipart/form-data`: `session_id`, `stress_mode`, `file?`, `sample_id?` | `InspectResponse` |

**Core `InspectResponse` fields:**
- `query_label: str`, `stress_mode: str`, `image_size: int`
- `image_score: float`, `inference_ms: float`, `memory_mb: float`, `retained_patches: int`, `effective_alpha: float`
- `subband_gates: dict[str, float]` (keys: `LL2, LH2, HL2, HH2, LH1, HL1, HH1`)
- `query_png_b64: str`
- `pixel_map: Float32MapPayload` (fused WaveMem z-score map)
- `spatial_map: Float32MapPayload` (frozen DINOv2 spatial z-score map)
- `freq_map: Float32MapPayload | null` (MR-FAG gated wavelet z-score map, or `null` when gate is disabled)

**Stress modes supported** (exact parity with `src/wavemem/perturbations.py`):
`clean`, `gamma_dark`, `gamma_bright`, `vignette`, `gaussian_low`, `gaussian_high`, `impulse_low`, `impulse_high`, `mixed_lighting_noise`.

#### Benchmarks (`/api/benchmarks/...`)
| Method & Path | Data Source Files | Response |
|---|---|---|
| `GET /api/benchmarks/ablations` | `outputs/kaggle_phase1_v3/phase1a_summary.csv`, `outputs/kaggle_phase2_v3/phase2_mvtec2_summary.csv`, `outputs/kaggle_phase3_v3/phase3_visa_summary.csv` | Normalized rows `{ dataset, preset, k_shots, num_runs, image_auroc_mean/std, pixel_auroc_mean/std, aupro_030_mean/std, aupro_005_mean/std, memory_mb_mean, fps_mean }` |
| `GET /api/benchmarks/robustness` | `outputs/kaggle_phase1_v3/phase1b_robustness_summary.csv` | Rows grouped by `preset` × `corruption` (`clean`, `gamma_dark`, `gaussian_high`, `impulse_high`, `mixed_lighting_noise`, `vignette`) |
| `GET /api/benchmarks/pareto` | `outputs/kaggle_phase1_v3/phase1c_pareto_summary.csv`, `outputs/kaggle_phase2_v3/phase2_pareto_summary.csv` | Rows for `full_wavemem` vs `mrfag_kcenter` across `coreset_ratio ∈ {0.05, 0.1, 0.15, 0.25, 0.5, 1.0}` |
| `GET /api/benchmarks/categories` | `outputs/kaggle_phase{1,2,3}_v3/outputs/phase{1,2,3}_demo_assets/results_detailed.csv` | Per-category 5-shot metrics + all 7 `gate_*` columns + `strip_url` / `gates_url` |

#### Static Asset Mounts
- `/assets/samples` → `sample_test_images/`
- `/assets/v3/mvtec` → `outputs/kaggle_phase1_v3/outputs/phase1_demo_assets/visuals/full_wavemem/`
- `/assets/v3/mvtec2` → `outputs/kaggle_phase2_v3/outputs/phase2_demo_assets/visuals/full_wavemem/`
- `/assets/v3/visa` → `outputs/kaggle_phase3_v3/outputs/phase3_demo_assets/visuals/full_wavemem/`

*(All static mounts are strictly scoped to read-only asset subdirectories—never the repository root—and `sample_id` lookups validate against an allowlisted in-memory map to prevent path traversal.)*

---

## 4. Frontend UX & Canvas Workbench Design

### 4.1 Surface Mode & Impeccable Design Rules
- **Visitor Mode:** `Operate` (technical industrial/research inspection workbench).
- **Color & Type Strategy:** Locked during Gate 0 via Impeccable (`init` + `concept-seed --scope direction --mode operate`). Follows `Operate` discipline: restrained tinted neutrals + purposeful semantic status colors (Normal vs. Anomaly Detected, active control highlight, warning/error states), fixed `rem` typographic scale, monospace tabular numerals (`font-variant-numeric: tabular-nums`) for all scores/metrics/coordinates, 150–250 ms state transitions, skeleton loading states, and zero decorative AI-dashboard slop.
- **Impeccable hygiene:** Never place Impeccable direction contract prose in source code, comments, JSX, or `data-*` attributes.

### 4.2 Top-Level Navigation & Layout
- **Compact Top Bar:** Brand title (`WaveMem-FSAD`), primary view switcher (**Inspector Workbench** | **Benchmark Explorer**), and live compute/health pill (e.g., `CPU` or `CUDA` + count of discovered v3 checkpoints).
- **View 1 — Inspector Workbench:**
  - **Left Control Rail (collapsible on smaller viewports):**
    - Mode segmented tabs: `v3 Checkpoints` · `Built-in Demo` · `Upload .pt` · `Live Enroll`
    - Mode-specific selectors (dataset + category selector with v3 KPI summary badge; demo category/backbone/K-shot/sample picker; `.pt` drag-and-drop uploader; 1–5 shot reference uploader + 1-click **"Load Leather 3-Shot Preset"** + resolution/backbone/Calibrate button).
    - **1-Click Sample Tray:** Thumbnails from `sample_test_images/` filtered/badged (`GOOD` vs `DEFECT`, matched to category when in `v3 Checkpoints` mode) so live demos take one click.
    - **Inference Stress Selector:** 9 perturbation presets (`clean` + 8 corruptions) — triggers `/api/inspect/*` with automatic `AbortController` cancellation of stale requests.
    - **Client-Side Display Controls (0 ms latency, no backend call):**
      - Anomaly score threshold slider (`0.0 – 8.0`, step `0.1`, default `2.0`) — immediately recalculates verdict badge, delta, and binary mask pixels.
      - Heatmap overlay opacity slider (`0.10 – 0.90`, step `0.05`, default `0.50`).
      - Binary defect contour / mask overlay toggle.
  - **Main Inspection Stage:**
    - **KPI Strip (4 compact cards, fixed height to prevent CLS):** Anomaly Score (`z`), Inspection Verdict (`Normal` / `Anomaly Detected` + delta vs threshold), Memory Bank Footprint (`MB` + FP16 patch count), Inference Latency (`ms` + active stress mode).
    - **Localization Canvas Stage:**
      - View mode switch: **4-Panel Quad** (`Query Input` | `Spatial Backbone` | `Gated Wavelet (MR-FAG)` | `Fused Overlay`) **or** **Focus + Split-Wipe** (large single canvas with draggable vertical curtain comparing raw Query RGB on left vs. Fused Overlay / Binary Mask on right).
      - **Synchronized Zoom & Pan:** Wheel zoom (`1x – 8x`) and drag pan synchronized across all 4 panels, plus `Reset View (1:1)` button.
      - **Live Pixel Probe HUD:** Hovering any pixel across any panel displays `(x, y)` coordinates plus exact fused, spatial, and wavelet z-scores in real time, and highlights whether the pixel exceeds the current threshold.
    - **MR-FAG 7-Band Attention Panel:** ECharts bar chart across `LL2, LH2, HL2, HH2, LH1, HL1, HH1` grouping Level-2 coarse vs. Level-1 micro-defect bands, with peak band callout and pre-rendered v3 benchmark strip expandable preview in `v3 Checkpoints` mode.
- **View 2 — Benchmark Explorer (Lazy-loaded via `React.lazy`):**
  - **Dataset & Metric Controls:** Dataset toggle (`MVTec AD v1` · `MVTec AD 2` · `VisA`), shot selector (`K = 1, 2, 5`), metric selector (`Image AUROC`, `Pixel AUROC`, `AU-PRO@0.30`, `AU-PRO@0.05`).
  - **Chart 1 — Cross-Dataset Ablation Comparison:** Grouped bar/line chart comparing `full_wavemem`, `spatial_only`, `raw_dwt`, `analytical_gate`, `mrfag_kcenter`, and `patchcore_wrn50` with ± std tooltips and memory footprint comparison.
  - **Chart 2 — Illumination & Sensor-Noise Robustness (MVTec AD v1, K=5):** Multi-series line/grouped chart across all 6 stress conditions (`clean`, `gamma_dark`, `vignette`, `gaussian_high`, `impulse_high`, `mixed_lighting_noise`).
  - **Chart 3 — Memory Efficiency Pareto (`SE-Coreset` vs `k-Center`):** Metric vs. Memory MB curve across `coreset_ratio ∈ {5%, 10%, 15%, 25%, 50%, 100%}` for MVTec AD v1 and MVTec AD 2, with FPS annotated in tooltips.
  - **Per-Category Results Table:** Sortable, searchable table across all 35 v3 benchmark categories (15 MVTec v1 + 8 MVTec AD 2 + 12 VisA) with inline 7-band sparkbars and a **"Load in Inspector"** button that jumps directly to that category in View 1.

---

## 5. React & Client Performance Engineering Rules

To hit Core Web Vitals targets (`LCP < 2.5s`, `INP < 200ms`, `CLS < 0.1`):
1. **Zero React re-renders during slider scrub / mouse move / pan-zoom:** Store active zoom/pan transform, hover coordinates, and wipe split position in `useRef` and schedule canvas repaints via `requestAnimationFrame`. Update lightweight HUD text via throttled state or direct DOM ref updates (`INP < 16ms`).
2. **Precomputed Colormap LUT:** Build the 256×3 Matplotlib `inferno` `Uint8Array` LUT once at module initialization; allocate offscreen `ImageData` buffers per map dimensions and reuse them across frames.
3. **Tree-Shaken Charts & Code Splitting:**
   - Import only needed ECharts modules from `echarts/core` (`BarChart`, `LineChart`, `ScatterChart`, `GridComponent`, `TooltipComponent`, `LegendComponent`, `CanvasRenderer`).
   - Lazy-load `BenchmarkExplorer` via `React.lazy()` + `<Suspense>` with fixed-height skeleton fallback so Inspector startup bundle stays minimal.
4. **No Request Waterfalls:** Fetch `/api/health`, `/api/catalog`, and `/api/samples` concurrently via `Promise.all()` on mount. Cancel in-flight `/api/inspect/*` requests via `AbortController` whenever the user switches category, sample, or stress mode.
5. **Fixed Aspect-Ratio Containers & Skeletons:** Reserve explicit square aspect ratios on the 4 canvas panels and fixed heights on KPI cards and charts to guarantee `CLS = 0`.

---

## 6. Error Handling, Concurrency & Testing

- **Backend Thread Safety:** PyTorch CPU/CUDA inference and LRU cache access in `api/services/inference.py` are guarded cleanly (`threading.Lock` for cache mutation + `asyncio.to_thread` / FastAPI sync `def` route handlers so CPU inference runs in FastAPI's threadpool without blocking health/static endpoints).
- **Graceful Degradation:**
  - If `outputs/kaggle_phase*_v3` is partially missing, `/api/catalog` and `/api/benchmarks/*` return the available datasets without crashing and the UI shows clear inline empty states.
  - Invalid image files or corrupted `.pt` uploads return HTTP `400` with human-readable error payloads surfaced inline (never silent failures or alert popups).
  - Live enrollment calibration displays an explicit progress skeleton noting CPU calibration time (~2–8s for `mock`, ~15–30s for `DINOv2` on CPU).
- **Verification Suite:**
  - **Backend (`pytest`):** `tests/test_api_inspector.py` (catalog, samples, built-in demo inspect with `mock` backbone, live enrollment + session inspect, bad-upload 400 checks, path-traversal guard) and `tests/test_api_benchmarks.py` (ablations, robustness, Pareto, categories schema checks). Existing `tests/test_demo_app.py` and all `tests/test_*.py` must stay green.
  - **Frontend (`vitest` + `tsc --noEmit` + `vite build`):** Unit tests for `inferno` LUT & Float32 base64 decoding (`colormap.test.ts`), canvas coordinate/threshold math (`canvasMath.test.ts`), client-side verdict calculation, and component render tests for Inspector & Benchmark Explorer with mocked API responses.
  - **End-to-End & Impeccable Gates:** Live verification against running FastAPI + Vite servers, mechanical detector (`impeccable detect --json --changed`), desktop/mobile viewport captures, finish review, and `DESIGN.md` generation.

