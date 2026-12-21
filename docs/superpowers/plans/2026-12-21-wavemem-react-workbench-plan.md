# WaveMem-FSAD React Workbench — Impeccable + Swarm Implementation Plan

**Date:** 2026-12-21  
**Design Spec:** [`docs/superpowers/specs/2026-12-21-wavemem-react-workbench-design.md`](../specs/2026-12-21-wavemem-react-workbench-design.md)  
**Execution Model:** Sequential **Impeccable** Design Gates (`Gate 0` & `Gate 3`) bracketing a 5-agent parallel **Swarm** build (`Wave 1`) and single-owner integration (`Wave 2`).

> **How to kick this off in your Main Agent:**  
> *"Follow `docs/superpowers/plans/2026-12-21-wavemem-react-workbench-plan.md` and its spec `docs/superpowers/specs/2026-12-21-wavemem-react-workbench-design.md`. Start with Gate 0 using the `impeccable` skill, then launch Wave 1 in parallel using the `swarm` skill, then finish Wave 2 and Gate 3."*

---

## Strict File-Ownership Matrix (Zero Merge Conflicts in Wave 1)

| Phase / Owner | Exclusive Write Paths | Read-Only Inputs |
|---|---|---|
| **Gate 0 — Main Agent + `impeccable`** | `PRODUCT.md`, `.impeccable/*`, `requirements.txt`, `api/__init__.py`, `api/schemas.py`, `frontend/` scaffold, `frontend/src/styles/tokens.css`, `frontend/src/styles/index.css`, `frontend/src/types/api.ts`, `frontend/src/lib/api.ts`, `frontend/src/lib/echarts.ts`, `frontend/src/components/*` | Spec, `app/demo.py`, `src/wavemem/*` |
| **Wave 1 · Swarm Agent 1 (Backend Core)** | `api/services/__init__.py`, `api/services/catalog.py`, `api/services/inference.py`, `api/routers/__init__.py`, `api/routers/inspector.py`, `tests/test_api_inspector.py` | `api/schemas.py`, `src/wavemem/*`, `app/demo.py` |
| **Wave 1 · Swarm Agent 2 (Backend Benchmarks)** | `api/services/benchmarks.py`, `api/routers/benchmarks.py`, `tests/test_api_benchmarks.py` | `api/schemas.py`, `outputs/kaggle_phase*_v3/*.csv` |
| **Wave 1 · Swarm Agent 3 (Frontend 60fps Canvas)** | `frontend/src/lib/colormap.ts`, `frontend/src/features/canvas/*` | `frontend/src/types/api.ts`, `frontend/src/styles/tokens.css`, `frontend/src/components/*` |
| **Wave 1 · Swarm Agent 4 (Frontend Inspector)** | `frontend/src/features/inspector/*` | `frontend/src/types/api.ts`, `frontend/src/lib/api.ts`, `frontend/src/styles/tokens.css`, `frontend/src/lib/echarts.ts`, `frontend/src/components/*` |
| **Wave 1 · Swarm Agent 5 (Frontend Benchmarks)** | `frontend/src/features/benchmarks/*` | `frontend/src/types/api.ts`, `frontend/src/lib/api.ts`, `frontend/src/styles/tokens.css`, `frontend/src/lib/echarts.ts`, `frontend/src/components/*` |
| **Wave 2 — Main Agent (Integration & E2E)** | `api/main.py`, `frontend/src/App.tsx`, `frontend/src/main.tsx`, `scripts/dev_workbench.ps1` | All Wave 1 modules |
| **Gate 3 — Main Agent + `impeccable`** | `DESIGN.md`, `.impeccable/design.json`, targeted polish edits across `frontend/src/` | Live app (`:5173` + `:8000`) |

*(Note: `app/demo.py`, `tests/test_demo_app.py`, and `src/wavemem/*` are **read-only** throughout the entire plan.)*

---

## Gate 0: Setup, Impeccable Product/World Lock & Frozen Contracts (Sequential)

**Owner:** Main Agent + `impeccable` skill  
**Goal:** Establish durable product context, lock the `Operate`-mode visual system and design tokens, and freeze all Python/TypeScript API contracts before spawning Swarm agents.

### Task 0.1 — Install Backend & Frontend Dependencies
1. Install FastAPI and HTTPX into the existing `.venv` (note: `uvicorn`, `python-multipart`, and `pytest` are already present):
   ```powershell
   uv pip install --python .\.venv\Scripts\python.exe fastapi httpx
   ```
   *(Fallback if `uv` is not on PATH: `.\.venv\Scripts\pip.exe install fastapi httpx`.)*
2. Add `fastapi>=0.115.0` and `uvicorn>=0.32.0` (and `python-multipart>=0.0.12`) to `requirements.txt` so local installs remain reproducible.
3. Scaffold `frontend/` with Vite + React + TypeScript (Node `v24.14.0` / npm `11.11.0` verified):
   ```powershell
   npm create vite@latest frontend -- --template react-ts
   npm --prefix frontend install echarts lucide-react tailwindcss @tailwindcss/vite
   npm --prefix frontend install -D vitest @testing-library/react @testing-library/jest-dom jsdom
   ```
4. Configure `frontend/vite.config.ts`:
   - Enable `@tailwindcss/vite`.
   - Proxy `/api` and `/assets` to `http://127.0.0.1:8000`.
   - Configure Vitest (`environment: 'jsdom'`, `setupFiles: './src/test-setup.ts'`).
5. Add npm scripts in `frontend/package.json`: `"dev"`, `"build"`, `"typecheck": "tsc --noEmit"`, `"test": "vitest run"`.

### Task 0.2 — Run `$impeccable init`
- Invoke `$impeccable init` to capture durable product truth in `PRODUCT.md`:
  - **Platform:** `web`
  - **Stack:** Vite + React 19 + TypeScript + Tailwind CSS v4 + ECharts + local FastAPI over PyTorch `wavemem`
  - **Users & Context:** Machine Vision researchers, thesis/project evaluators, and QA engineers inspecting industrial defect localization locally on CPU/GPU.
  - **Evidence on Hand:** 35 local v3 5-shot checkpoints (`outputs/kaggle_phase{1,2,3}_v3`), verified ablation/robustness/Pareto CSVs, bundled test images (`sample_test_images/`).
  - **Constraints:** Local-only `localhost`, zero fabricated metrics, keep `app/demo.py` untouched.

### Task 0.3 — Run Impeccable Visual-World Selection (`Operate` Mode) & Lock Tokens
- Follow Impeccable's `new-work` flow in **`Operate` mode** (code-first):
  - Run `concept-seed --scope direction --mode operate` and present the visual decision page so the user chooses (or steers/re-rolls) the visual world for the workbench.
  - Record the surface brief and Direction Contract via `impeccable surface-brief write` (never paste direction contract text into source code or comments).
  - Author `frontend/src/styles/tokens.css` (surface layers, borders, ink hierarchy, semantic verdict colors for Normal/Anomaly/Warning, tabular-numeral monospace stack, spacing/radius scale) and `frontend/src/styles/index.css`.
  - Author shared, consistent `Operate`-mode primitives in `frontend/src/components/`:
    - `Button.tsx` (primary/secondary/ghost, default/hover/focus/disabled/loading)
    - `SegmentedControl.tsx` (accessible radiogroup/tabs)
    - `SliderControl.tsx` (label + tabular numeric readout + smooth input)
    - `Card.tsx` & `Skeleton.tsx` (fixed-dimension loading placeholders for zero CLS)
    - `StatusBadge.tsx` (verdict & device badges)

### Task 0.4 — Freeze Shared Contracts (`api/schemas.py`, `frontend/src/types/api.ts`, `frontend/src/lib/api.ts`, `frontend/src/lib/echarts.ts`)
1. Write `api/schemas.py` with Pydantic v2 models matching Section 3 of the design spec:
   - `HealthResponse`, `SubbandGates`, `CategoryMetrics`, `CategoryEntry`, `DatasetCatalog`, `CatalogResponse`
   - `BundledSample`, `SamplesResponse`, `DemoSampleItem`, `DemoSamplesResponse`
   - `Float32MapPayload` (`width`, `height`, `min_val`, `max_val`, `data_b64`)
   - `InspectDemoRequest`, `InspectResponse`
   - `CheckpointUploadResponse`, `EnrollResponse`
   - `AblationRow`, `RobustnessRow`, `ParetoRow`, `CategoryBenchmarkRow`
   - `StressMode` `Literal["clean", "gamma_dark", "gamma_bright", "vignette", "gaussian_low", "gaussian_high", "impulse_low", "impulse_high", "mixed_lighting_noise"]`
2. Write `frontend/src/types/api.ts` mirroring every model in `api/schemas.py` 1:1, plus the frozen `LocalizationCanvasProps` interface (and a minimal typed stub at `frontend/src/features/canvas/LocalizationCanvas.tsx` that Swarm Agent 3 replaces in Wave 1 so Swarm Agent 4 typechecks independently in parallel):
   ```ts
   export interface LocalizationCanvasProps {
     queryPngB64: string;
     pixelMap: Float32MapPayload;
     spatialMap: Float32MapPayload;
     freqMap: Float32MapPayload | null;
     threshold: number;
     opacity: number;
     showBinaryMask: boolean;
     queryLabel: string;
     stressMode: StressMode;
   }
   ```
3. Write `frontend/src/lib/api.ts` with typed `fetch` wrappers for every endpoint in `api/schemas.py`, `AbortSignal` support, and structured `ApiError` parsing (`detail` message from FastAPI) so Swarm Agents 4 and 5 can build and mock against it concurrently with zero race conditions.
4. Write `frontend/src/lib/echarts.ts` using explicit `echarts/core` tree-shaken imports (`BarChart`, `LineChart`, `ScatterChart`, `GridComponent`, `TooltipComponent`, `LegendComponent`, `CanvasRenderer`) and a lightweight React `<EChartBox>` wrapper with `ResizeObserver` cleanup.

### Gate 0 Exit Check
- `PRODUCT.md` and surface brief exist.
- `.\.venv\Scripts\python.exe -c "import api.schemas; print('schemas ok')"` succeeds.
- `npm --prefix frontend run typecheck` succeeds with zero errors.

---

## Wave 1: Parallel Swarm Build (5 Independent Agent Tracks)

**Owner:** `swarm` skill dispatching **5 agents in parallel**.  
Each agent MUST read the spec + Gate 0 contracts, write ONLY within its exclusive file paths, and pass its verification command before returning.

---

### Swarm Agent 1 — Backend Inspector Core & Inference Service
- **Exclusive files:** `api/services/__init__.py`, `api/services/catalog.py`, `api/services/inference.py`, `api/routers/__init__.py`, `api/routers/inspector.py`, `tests/test_api_inspector.py`
- **Implementation details:**
  1. `api/services/catalog.py`:
     - Port v3 checkpoint discovery from `app/demo.py` (`V3_DATASET_SPECS` for `mvtec`, `mvtec2`, `visa`), returning static URLs (`/assets/v3/<key>/<filename>`) instead of filesystem paths.
     - Scan `sample_test_images/` and `sample_test_images/live_enrollment_leather/`, assigning stable allowlisted `sample_id` keys (e.g., `bottle_defect`, `bottle_good`, `leather_ref_1`, `leather_test_defect`) with category hints (`bottle`, `carpet`, `hazelnut`, `tile`, `wood`, `leather`), ground-truth tag (`GOOD` / `DEFECT` / `REF`), and `/assets/samples/...` URLs. Never accept raw client paths.
  2. `api/services/inference.py`:
     - Thread-safe bounded LRU caches (`threading.Lock` + `OrderedDict`):
       - `v3_detector_cache` (max 4 loaded `WaveMemFSAD` checkpoints)
       - `demo_detector_cache` (max 6 built-in demo detectors)
       - `session_detector_cache` (max 8 uploaded `.pt` / live-enrolled sessions keyed by `uuid4` `session_id`)
     - Helper `encode_float32_map(tensor_hw: torch.Tensor) -> Float32MapPayload`: converts to contiguous little-endian `<f4` bytes + base64, computes exact `min_val`/`max_val`.
     - Helper `encode_rgb_png_b64(tensor_chw: torch.Tensor) -> str`: lossless PNG base64 of stressed RGB image.
     - Helper `run_inspection(detector, query_tensor, stress_mode, query_label) -> InspectResponse`: calls `apply_stress_corruption(..., seed=42)` and `detector.predict(...)`, serializing all metrics and float32 maps.
     - Validate uploaded image bytes via PIL (`HTTPException(400)` on corrupt images) and `.pt` files via temp-file `WaveMemFSAD.load` with guaranteed `unlink(missing_ok=True)`.
  3. `api/routers/inspector.py`:
     - Implement sync `def` FastAPI routes (so PyTorch CPU work runs in FastAPI's worker threadpool without blocking the event loop):
       - `GET /api/health`
       - `GET /api/catalog`
       - `GET /api/samples`
       - `GET /api/demo/samples`
       - `POST /api/inspect/v3`
       - `POST /api/inspect/demo`
       - `POST /api/checkpoint/upload`
       - `POST /api/enroll` (supports either 1–5 uploaded files OR `preset="leather"` loading the 3 `live_enrollment_leather/ref_normal_*.png` files)
       - `POST /api/inspect/session`
  4. `tests/test_api_inspector.py`:
     - Test `/api/health`, `/api/catalog`, `/api/samples`, `/api/demo/samples`, `/api/inspect/demo` (using `backbone="mock"` for fast <2s test runs), `/api/enroll` (`preset="leather"`, `backbone="mock"`) + `/api/inspect/session`, invalid image upload → 400, unknown `sample_id` / `session_id` → 404.
- **Verification command:**
  ```powershell
  .\.venv\Scripts\pytest tests\test_api_inspector.py -v
  ```

---

### Swarm Agent 2 — Backend Benchmark CSV Aggregator
- **Exclusive files:** `api/services/benchmarks.py`, `api/routers/benchmarks.py`, `tests/test_api_benchmarks.py`
- **Implementation details:**
  1. `api/services/benchmarks.py`:
     - Cached (`functools.lru_cache`) CSV readers for verified v3 outputs:
       - Ablations: `outputs/kaggle_phase1_v3/phase1a_summary.csv`, `outputs/kaggle_phase2_v3/phase2_mvtec2_summary.csv`, `outputs/kaggle_phase3_v3/phase3_visa_summary.csv`
       - Robustness: `outputs/kaggle_phase1_v3/phase1b_robustness_summary.csv`
       - Pareto: `outputs/kaggle_phase1_v3/phase1c_pareto_summary.csv`, `outputs/kaggle_phase2_v3/phase2_pareto_summary.csv`
       - Per-category 5-shot details: `outputs/kaggle_phase{1,2,3}_v3/outputs/phase{1,2,3}_demo_assets/results_detailed.csv` (merging `strip_url` and `gates_url` if the PNG exists).
     - Graceful handling if any CSV is missing (skip missing file, return available rows, never throw 500).
     - Convert `NaN` values cleanly to `None` / finite floats so JSON serialization never fails.
  2. `api/routers/benchmarks.py`:
     - `GET /api/benchmarks/ablations` (optional query filters `dataset`, `k_shots`)
     - `GET /api/benchmarks/robustness`
     - `GET /api/benchmarks/pareto` (optional query filter `dataset`)
     - `GET /api/benchmarks/categories` (optional query filter `dataset`)
  3. `tests/test_api_benchmarks.py`:
     - Assert non-empty rows for all 3 datasets (`mvtec`, `mvtec2`, `visa`), verify all 6 presets exist in ablations (`full_wavemem`, `spatial_only`, `raw_dwt`, `analytical_gate`, `mrfag_kcenter`, `patchcore_wrn50`), verify all 6 corruptions in robustness, verify `coreset_ratio` range `[0.05..1.0]` in Pareto, and verify 35 total categories with 7 `gate_*` weights in `/api/benchmarks/categories`.
- **Verification command:**
  ```powershell
  .\.venv\Scripts\pytest tests\test_api_benchmarks.py -v
  ```

---

### Swarm Agent 3 — Frontend 60fps `<canvas>` Localization Workbench
- **Exclusive files:** `frontend/src/lib/colormap.ts`, `frontend/src/features/canvas/*` (e.g., `canvasMath.ts`, `LocalizationCanvas.tsx`, `QuadCanvasView.tsx`, `SplitWipeView.tsx`, `PixelProbeHud.tsx`, `__tests__/colormap.test.ts`, `__tests__/canvasMath.test.ts`)
- **Implementation details:**
  1. `frontend/src/lib/colormap.ts`:
     - Exact 256-entry Matplotlib `inferno` RGB `Uint8Array` LUT computed once at module load.
     - `decodeFloat32Map(payload: Float32MapPayload): Float32Array` (base64 → `ArrayBuffer` → `Float32Array`, endian-safe).
     - `renderHeatmapToImageData(...)` and `renderFusedOverlayToImageData(...)` matching `src/wavemem/visualization.py` (`normalize_map` + `alpha` blend + optional binary contour/mask highlight for `z >= threshold`).
  2. `frontend/src/features/canvas/canvasMath.ts`:
     - Pure math utilities for synchronized zoom/pan (`1x`–`8x`, clamped viewport bounds), screen-to-image pixel coordinate mapping, and `samplePixelProbe(x, y, maps, threshold)`.
  3. `frontend/src/features/canvas/LocalizationCanvas.tsx`:
     - Implements the frozen `LocalizationCanvasProps` contract.
     - View toggle: **4-Panel Quad** (`Query Input` | `Spatial Backbone` | `Gated Wavelet (MR-FAG)` | `Fused Overlay`) and **Focus + Split-Wipe** (draggable vertical divider revealing Query RGB left vs. Fused Overlay/Mask right).
     - **Performance critical:** Keep pan/zoom transform, split-wipe offset, and pointer probe position in `useRef`, repaint via `requestAnimationFrame` (zero React tree re-renders while scrubbing sliders, dragging wipe, zooming, or hovering!).
     - Keyboard & accessible controls: zoom `+` / `-` / `Reset 1:1`, keyboard-adjustable split-wipe handle (`aria-label`, arrow keys), and crisp `PixelProbeHud` displaying `(x, y)`, fused/spatial/wavelet z-scores in `tabular-nums`, and `ABOVE THRESHOLD` indicator.
  4. Unit tests: `colormap.test.ts` (round-trip Float32 base64 decode, min/max normalization, inferno LUT bounds) and `canvasMath.test.ts` (zoom clamping, pixel coordinate projection, threshold probe verdict).
- **Verification command:**
  ```powershell
  npm --prefix frontend run typecheck; npm --prefix frontend run test -- src/features/canvas src/lib/colormap
  ```

---

### Swarm Agent 4 — Frontend Inspector Workbench
- **Exclusive files:** `frontend/src/features/inspector/*` (e.g., `InspectorWorkbench.tsx`, `ControlRail.tsx`, `SampleTray.tsx`, `KpiStrip.tsx`, `MrfagGateChart.tsx`, `V3BenchmarkStripDrawer.tsx`, `__tests__/InspectorWorkbench.test.tsx`)
- **Implementation details:**
  1. `frontend/src/features/inspector/InspectorWorkbench.tsx`:
     - Accepts optional `initialTarget?: { datasetKey: string; category: string }` prop so clicking **"Load in Inspector"** from the Benchmark Explorer seamlessly selects that v3 checkpoint.
     - On mount, fetches `/api/catalog` and `/api/samples` in parallel (`Promise.all`), defaulting to `Trained v3 checkpoints` (if checkpoints exist) or `Built-in demo`.
     - Manages all 4 inspection modes (`v3`, `demo`, `upload`, `enroll`), active `session_id`, stress selector (`9` modes), and client-only `threshold` (`2.0`), `opacity` (`0.50`), and `showBinaryMask` (`false`) state.
     - Cancels stale `/api/inspect/*` requests with `AbortController` whenever inputs change.
  2. `ControlRail.tsx` & `SampleTray.tsx`:
     - Mode-specific controls matching every option in `app/demo.py`, plus drag-and-drop file upload zones with clear file validation feedback.
     - 1-click **Sample Tray** showing bundled `sample_test_images/` thumbnails with `GOOD`/`DEFECT` badges (prioritizing samples matching the selected v3 category) + 1-click **"Load Leather 3-Shot Preset"** button in `Live Enroll` mode.
  3. `KpiStrip.tsx`:
     - 4 fixed-height cards (`Anomaly Score (z)`, `Inspection Verdict`, `Memory Footprint`, `Inference Latency`). Verdict and delta recompute **synchronously on the client** as the user drags the threshold slider (no backend call).
  4. `MrfagGateChart.tsx`:
     - Uses `frontend/src/lib/echarts.ts` (`<EChartBox>`) to render the 7-band MR-FAG weights (`LL2`, `LH2`, `HL2`, `HH2`, `LH1`, `HL1`, `HH1`), visually distinguishing `LL2` (approx), Level-2 coarse (`LH2/HL2/HH2`), and Level-1 micro-defect (`LH1/HL1/HH1`) bands, with peak-band summary caption.
     - In `v3 Checkpoints` mode, displays the category's v3 benchmark KPIs (`Image AUROC`, `Pixel AUROC`, `AU-PRO@0.05`, `Memory`) and an expandable viewer for the pre-rendered localization strip image (`strip_url`).
  5. Component tests mocking `frontend/src/lib/api.ts`: verify instant client-side verdict flip when changing threshold slider, mode switching across all 4 modes, and error banner rendering on failed upload.
- **Verification command:**
  ```powershell
  npm --prefix frontend run typecheck; npm --prefix frontend run test -- src/features/inspector
  ```

---

### Swarm Agent 5 — Frontend Benchmark Explorer
- **Exclusive files:** `frontend/src/features/benchmarks/*` (e.g., `BenchmarkExplorer.tsx`, `AblationChart.tsx`, `RobustnessChart.tsx`, `ParetoChart.tsx`, `CategoryResultsTable.tsx`, `__tests__/BenchmarkExplorer.test.tsx`)
- **Implementation details:**
  1. `BenchmarkExplorer.tsx` (default export for `React.lazy`):
     - Accepts `onInspectCategory(datasetKey: string, category: string): void`.
     - Fetches `/api/benchmarks/ablations`, `/robustness`, `/pareto`, and `/categories` concurrently via `Promise.all` on mount with skeleton placeholders matching final card/chart heights.
     - Global filter bar: Dataset (`MVTec AD v1` / `MVTec AD 2` / `VisA`), K-shots (`1` / `2` / `5`), Metric (`image_auroc` / `pixel_auroc` / `aupro_030` / `aupro_005`).
  2. `AblationChart.tsx`:
     - Interactive ECharts grouped bar chart comparing all 6 presets (`full_wavemem` highlighted vs `spatial_only`, `raw_dwt`, `analytical_gate`, `mrfag_kcenter`, `patchcore_wrn50`) with mean ± std, FPS, and memory MB in tooltips.
  3. `RobustnessChart.tsx`:
     - Multi-series ECharts comparison across all 6 stress conditions on MVTec AD v1 (`K=5`), clearly contrasting `full_wavemem`, `spatial_only`, `raw_dwt`, and `analytical_gate`.
  4. `ParetoChart.tsx`:
     - Interactive metric vs. Memory Bank Footprint (MB) curve comparing `WaveMem SE-Coreset (full_wavemem)` vs. `Standard k-Center (mrfag_kcenter)` across `coreset_ratio ∈ {5%, 10%, 15%, 25%, 50%, 100%}` with dataset toggle (`MVTec AD v1` / `MVTec AD 2`) and FPS tooltips.
  5. `CategoryResultsTable.tsx`:
     - Searchable, sortable table across all 35 v3 categories showing Dataset, Category, Image AUROC, Pixel AUROC, AU-PRO@0.05, Memory MB, dominant wavelet band + mini 7-band sparkbar, and a **"Inspect →"** action button invoking `onInspectCategory(row.dataset, row.category)`.
  6. Component tests mocking benchmark API responses: verify dataset/metric switching, table sorting/filtering, and **"Inspect →"** callback invocation.
- **Verification command:**
  ```powershell
  npm --prefix frontend run typecheck; npm --prefix frontend run test -- src/features/benchmarks
  ```

---

## Wave 2: Integration, Dev Launcher & End-to-End Verification (Sequential)

**Owner:** Main Agent  
**Exclusive files:** `api/main.py`, `frontend/src/App.tsx`, `frontend/src/main.tsx`, `scripts/dev_workbench.ps1`

### Task 2.1 — Wire FastAPI Entrypoint (`api/main.py`)
- Create FastAPI app (`title="WaveMem-FSAD Workbench API"`), configure localhost CORS (`http://localhost:5173`, `http://127.0.0.1:5173`).
- Mount read-only static directories conditionally if present:
  - `/assets/samples` → `sample_test_images`
  - `/assets/v3/mvtec` → `outputs/kaggle_phase1_v3/outputs/phase1_demo_assets/visuals/full_wavemem`
  - `/assets/v3/mvtec2` → `outputs/kaggle_phase2_v3/outputs/phase2_demo_assets/visuals/full_wavemem`
  - `/assets/v3/visa` → `outputs/kaggle_phase3_v3/outputs/phase3_demo_assets/visuals/full_wavemem`
- Register `inspector.router` and `benchmarks.router`.

### Task 2.2 — Wire React Shell (`frontend/src/App.tsx` & `main.tsx`)
- Top navigation bar (`WaveMem-FSAD`, view switch `Inspector Workbench` | `Benchmark Explorer`, live `/api/health` badge showing device + v3 checkpoint count).
- Lazy-load `BenchmarkExplorer` via `React.lazy(() => import('./features/benchmarks/BenchmarkExplorer'))` inside `<Suspense>` with fixed-height skeleton fallback.
- Wire `onInspectCategory(datasetKey, category)` from Benchmark Explorer to switch to `Inspector Workbench` with that checkpoint pre-selected.
- Wrap views in a clean React `ErrorBoundary` with retry action.

### Task 2.3 — Create Local Dev Launcher (`scripts/dev_workbench.ps1`)
- PowerShell 5.1-compatible script that starts:
  1. `.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload`
  2. `npm --prefix frontend run dev`
- Prints both URLs (`http://localhost:5173` and `http://127.0.0.1:8000/docs`) and handles clean shutdown of child jobs on exit.

### Task 2.4 — Full Automated & Live Smoke Verification Gate
Run and confirm **all** pass with zero errors:
```powershell
# 1. Full Python test suite (ML core + Streamlit fallback + new FastAPI routes)
.\.venv\Scripts\pytest -v

# 2. Frontend TypeScript check, Vitest unit/component suite, and production bundle
npm --prefix frontend run typecheck
npm --prefix frontend run test
npm --prefix frontend run build
```
Then boot FastAPI + Vite locally and verify end-to-end in a real browser:
- `GET /api/health`, `/api/catalog`, `/api/benchmarks/ablations` return HTTP 200.
- Load `MVTec AD v1 / bottle` checkpoint + click `bottle_DEFECT_broken_large.png` in sample tray → verify 4-panel canvas renders, dragging threshold slider updates verdict & binary mask with zero network requests, split-wipe drags smoothly, pixel hover shows live z-scores.
- Switch to `Live Enroll` → click **"Load Leather 3-Shot Preset"** (`mock` backbone for quick smoke test, then `DINOv2` if desired) → inspect `test_DEFECT_cut.png`.
- Switch to `Benchmark Explorer` → verify all 3 charts + 35-row table load and clicking **"Inspect →"** jumps back to Inspector with the selected category active.

---

## Gate 3: Impeccable Finish Review, `DESIGN.md` & Polish Loop (Sequential)

**Owner:** Main Agent + `impeccable` skill (with Vite dev server + FastAPI running)

1. **Viewport Capture & Mechanical Detector:**
   - Run Impeccable first-viewport capture at desktop (`1440×900`) and narrow/mobile widths, verifying zero overflow, zero clipped controls, and all interactive states (quad view, split-wipe, live enrollment loading skeleton, error banner, Benchmark Explorer).
   - Run `C:\Users\vihaa\.agents\skills\impeccable\scripts\impeccable.cmd detect --json --changed` and fix any mechanical findings.
2. **Finish Reviewer & `DESIGN.md` Generation:**
   - Spawn `impeccable-finish-reviewer` on the captured viewports and direction contract; apply any material fixes in a single batch and re-verify.
   - Spawn `impeccable-documenter` to write `DESIGN.md` and `.impeccable/design.json` from the built React system.
3. **Final Craft & Production-Readiness Passes:**
   - **`$impeccable critique`** — UX hierarchy, control density, visual scanability across Inspector and Benchmarks.
   - **`$impeccable audit`** — accessibility (keyboard slider/wipe support, focus rings, contrast), responsiveness, bundle size (`vite build` chunk check).
   - **`$impeccable harden`** — verify graceful handling of slow CPU DINOv2 calibration, invalid uploads, missing v3 asset directories, and rapid stress-mode switching.
   - **`$impeccable polish`** — resolve all remaining P0/P1 items from critique/audit.
   - *(Optional)* **`$impeccable live`** — open interactive browser variant mode so the user can point-and-click tweak any component live over Vite HMR.
4. **Files to Commit When Complete:**
   - `api/`, `frontend/`, `scripts/dev_workbench.ps1`, `tests/test_api_*.py`, `requirements.txt`
   - Impeccable durable artifacts: `PRODUCT.md`, `DESIGN.md`, `.impeccable/config.json`, `.impeccable/surfaces/`, `.impeccable/design.json`, `.impeccable/live/config.json` (do **not** commit `.impeccable/mocks/`, `.impeccable/review/`, or `frontend/node_modules/`).

