---
version: 1
slug: "frontend-src-app-tsx"
primary_target: "frontend/src/App.tsx"
related_targets: ["frontend/src/features/inspector/InspectorWorkbench.tsx","frontend/src/features/benchmarks/BenchmarkExplorer.tsx"]
---

# WaveMem-FSAD Workbench Surface Brief

## Scope & Visitor Mode
- Primary targets: `frontend/src/App.tsx`, `frontend/src/features/inspector/InspectorWorkbench.tsx`, `frontend/src/features/benchmarks/BenchmarkExplorer.tsx`
- Visitor mode: `operate` (code-led)
- Audience: Machine Vision researchers, thesis evaluators, and QA engineers inspecting industrial defects locally on CPU/GPU.
- Job: Run 1-click anomaly inspections across 4 modes, scrub display thresholds/masks/split-wipe at 60fps with zero backend round-trips, and explore verified v3 cross-dataset benchmarks.

## Direction contract
- THESIS: Every industrial defect inspection reads as a calibrated optical-metrology plate — cool slate-paper workspace anchored by a deep cobalt shell and crisp hairline registration rules, refusing soft consumer-SaaS cards and glowing dark-neon AI dashboards.
- OWN-WORLD: Deep cobalt header (`#162235`), matte white inspection plates (`#FFFFFF`) over cool slate ground (`#F3F5F8`), cobalt primary accent (`#2251A8`), hairline steel borders (`#D5DCE6` / `#CBD5E1`), semantic Normal (`#0F7A5A`), Anomaly (`#C4322B`), and Warning (`#B45309`) tokens, single clean UI sans paired with crisp `tabular-nums` monospace readouts, fixed `rem` scale.
- STORY: Researchers confirm compute readiness and checkpoint count immediately, pick a sample or enroll live references in one click, inspect spatial vs. MR-FAG wavelet vs. fused z-scores live with zero latency, and trace verified v3 benchmark numbers back to inspectable checkpoints.
- FIRST VIEWPORT: Compact 52px deep-cobalt top bar (brand, Inspector Workbench / Benchmark Explorer switcher, live health pill), 300px collapsible left control rail (4 mode tabs, dataset/category/stress selectors, 0ms display sliders, sample tray), and main stage with 4 fixed-height KPI cards above the synchronized 4-panel quad or split-wipe `<canvas>` plates and 7-band MR-FAG chart below.
- FORM: Swiss Optical Atlas, candidate 7 of 7 grounded directions (rolled assignment), seed:44805d5bc512d1ed.
- FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance

## Raised Disciplines & Constraints
- From Split-Flap Concourse (declined): fixed-cell `tabular-nums` discipline across KPIs, pixel probe HUD, and sortable table columns.
- From Crouwel Grid Specimen (competitive): pixel-grid registration framing around the 4 localization canvas plates.
- From Circle Event Catalog (declined): compact 1-click sample thumbnail tray linked directly to the active inspection plate.
- From Emigre Bitmap Specimen (declined): crisp nearest-neighbor pixel rendering option at high zoom levels.
- Keep `app/demo.py`, `tests/test_demo_app.py`, and `src/wavemem/*` strictly untouched.
