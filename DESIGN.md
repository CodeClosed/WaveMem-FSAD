---
name: WaveMem-FSAD Workbench
description: Swiss Optical Atlas design system for local industrial defect inspection and benchmark exploration.
colors:
  surface-shell: "#162235"
  surface-shell-deep: "#0e1726"
  surface-shell-hover: "#21324d"
  surface-shell-border: "#2a3b56"
  surface-ground: "#f3f5f8"
  surface-plate: "#ffffff"
  surface-subtle: "#edf1f6"
  surface-inset: "#f8fafc"
  border-hairline: "#d5dce6"
  border-strong: "#b8c4d4"
  border-registration: "#94a3b8"
  ink-primary: "#111827"
  ink-secondary: "#334155"
  ink-muted: "#526074"
  ink-on-shell: "#f8fafc"
  ink-on-shell-muted: "#b9c6da"
  accent-primary: "#2251a8"
  accent-primary-hover: "#1b4188"
  accent-primary-soft: "#e8effc"
  status-normal: "#0f7a5a"
  status-normal-soft: "#e6f4ef"
  status-normal-border: "#9ad1bf"
  status-anomaly: "#c4322b"
  status-anomaly-soft: "#fbeae9"
  status-anomaly-border: "#eab3b0"
  status-warning: "#a14b07"
  status-warning-soft: "#fef3e6"
  status-warning-border: "#f0c99d"
  series-wavemem: "#2251a8"
  series-spatial: "#475569"
  series-raw-dwt: "#0f7a5a"
  series-analytical: "#a14b07"
  series-kcenter: "#7c3aed"
  series-patchcore: "#b91c1c"
typography:
  title:
    fontFamily: "Segoe UI, ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "0.9375rem"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-0.015em"
  body:
    fontFamily: "Segoe UI, ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.45
    letterSpacing: "0em"
  label:
    fontFamily: "Segoe UI, ui-sans-serif, system-ui, -apple-system, sans-serif"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.35
    letterSpacing: "0em"
  kpi-value:
    fontFamily: "Cascadia Mono, ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "1.5rem"
    fontWeight: 600
    lineHeight: 1.15
    letterSpacing: "-0.02em"
    fontFeature: "tabular-nums"
  mono-data:
    fontFamily: "Cascadia Mono, ui-monospace, SFMono-Regular, Consolas, monospace"
    fontSize: "0.75rem"
    fontWeight: 500
    lineHeight: 1.35
    fontFeature: "tabular-nums"
rounded:
  sm: "4px"
  md: "6px"
  lg: "8px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "20px"
components:
  button-primary:
    backgroundColor: "{colors.accent-primary}"
    textColor: "{colors.surface-plate}"
    rounded: "{rounded.sm}"
    padding: "0 14px"
    height: "36px"
  button-primary-hover:
    backgroundColor: "{colors.accent-primary-hover}"
  button-secondary:
    backgroundColor: "{colors.surface-plate}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.sm}"
    padding: "0 14px"
    height: "36px"
  card-plate:
    backgroundColor: "{colors.surface-plate}"
    rounded: "{rounded.md}"
    padding: "16px"
  badge-normal:
    backgroundColor: "{colors.status-normal-soft}"
    textColor: "{colors.status-normal}"
    rounded: "{rounded.sm}"
    padding: "2px 8px"
  badge-anomaly:
    backgroundColor: "{colors.status-anomaly-soft}"
    textColor: "{colors.status-anomaly}"
    rounded: "{rounded.sm}"
    padding: "2px 8px"
  topbar-shell:
    backgroundColor: "{colors.surface-shell}"
    textColor: "{colors.ink-on-shell}"
    height: "52px"
---

## Overview

WaveMem-FSAD Workbench uses the **Swiss Optical Atlas** system in `Operate` mode. Every inspection screen reads like a calibrated metrology plate: a deep-cobalt top bar anchors global navigation and compute status, while cool slate-paper surfaces (`#f3f5f8`) frame matte white data plates (`#ffffff`) bounded by crisp 1px registration hairlines (`#d5dce6`). The aesthetic prioritizes scanability, zero layout shift, and faithful color accuracy for Matplotlib `inferno` anomaly maps.

## Colors

- **Shell & Surfaces:** Deep cobalt `#162235` (header, active light-tone segmented tabs) paired with `#0e1726` recessed pill/tab tracks. Main workspace uses cool slate `#f3f5f8`; cards and plates use `#ffffff`; inset panels and tracks use `#edf1f6` / `#f8fafc`.
- **Primary Accent:** Cobalt `#2251a8` (hover `#1b4188`, soft tint `#e8effc`) reserved for primary actions, active view tabs in the shell, slider fills, and `full_wavemem` benchmark series.
- **Semantic Verdict Tokens:** Normal `#0f7a5a` (`#e6f4ef` soft / `#9ad1bf` border), Anomaly `#c4322b` (`#fbeae9` soft / `#eab3b0` border), Warning `#a14b07` (`#fef3e6` soft / `#f0c99d` border). All meet WCAG AA contrast against white and their tinted badge grounds.
- **Data Series:** `full_wavemem` `#2251a8`, `spatial_only` `#475569`, `raw_dwt` `#0f7a5a`, `analytical_gate` `#a14b07`, `mrfag_kcenter` `#7c3aed`, `patchcore_wrn50` `#b91c1c`.
- **Heatmaps:** Exact 256-entry Matplotlib `inferno` RGB LUT precomputed client-side in `frontend/src/lib/colormap.ts`.

## Typography

A fixed `rem` scale serves dense desktop inspection without fluid-heading shrink inside rails:
- **UI Sans (`Segoe UI`, system sans):** Headings, navigation, buttons, labels, and explanatory copy (local-first, zero external CDN dependency).
- **Monospace (`Cascadia Mono`, `Consolas`, `ui-monospace`):** Strictly reserved for quantitative measurements, z-scores, pixel coordinates, AUROC/memory metrics, and subband labels, always with `font-variant-numeric: tabular-nums` (`.tabular-nums-mono`) so live scrubbing never shifts adjacent columns.

## Layout

- **Top Navigation Bar:** Sticky `min-h-[52px]` deep-cobalt bar with brand mark, primary view switcher (`Inspector Workbench` | `Benchmark Explorer`), and live compute/checkpoint pill (`CUDA` / `CPU · 35 v3 ckpt`).
- **Inspector Workbench:** 300px collapsible left control rail (collapses behind a disclosure toggle on narrow viewports) flanking the main stage: 4 fixed-height (`84px`) KPI cards, synchronized 4-panel quad or split-wipe `<canvas>` stage, MR-FAG 7-band ECharts panel, expandable v3 benchmark reference strip, and 1-click sample tray.
- **Benchmark Explorer:** Lazy-loaded view with fixed-height skeleton placeholders matching final chart and table dimensions, global Dataset / K-shots / Metric segmented filter bar, 3 ECharts panels (Ablations, Robustness, Pareto), and a searchable, sortable 35-row per-category table.
- **Measurement Grid:** `.plate-grid-bg` is scoped strictly behind `<canvas>` inspection plates to provide visual pixel-registration framing.

## Elevation & Depth

Flat registration hierarchy — borders declare containment once (`1px solid var(--border-hairline)` on `.registration-frame`), with no ambient card shadows or glowing edges. Focus rings use a crisp `2px solid #2251a8` outline (`offset: 2px`) or `0 0 0 3px rgba(34, 81, 168, 0.35)` on range inputs. Popovers/floating HUDs reserve `--shadow-popover: 0 6px 20px rgba(17, 24, 39, 0.12)`.

## Shapes

Restrained rectilinear radii: `4px` (`--radius-sm`) for buttons, badges, segmented controls, and plate headers; `6px` (`--radius-md`) for `.registration-frame` cards and panels; `8px` (`--radius-lg`) for larger overlays. Range thumbs and pills are circular/fully rounded only where native control affordance expects it.

## Components

- `Button`: Variants `primary`, `secondary`, `ghost`, `danger`; sizes `sm` (`32px`) and `md` (`36px`); supports `loading` spinner and disabled state.
- `SegmentedControl`: Accessible `role="tablist"` with `light` and `shell` tones, optional `2`/`3`/`4` equal grid columns.
- `SliderControl`: Native accessible `<input type="range">` styled via `.wm-slider` with dynamic cobalt fill track and right-aligned `.tabular-nums-mono` readout.
- `Card` & `Skeleton`: Fixed-height `.registration-frame` containers paired with matching `animate-pulse` skeletons to keep `CLS = 0`.
- `StatusBadge`: Semantic bordered status chip (`normal`, `anomaly`, `warning`, `info`, `neutral`, `shell`) with optional `mono` prop.
- `LocalizationCanvas`: Synchronized 4-panel quad and keyboard-accessible Split-Wipe (`role="separator"`, Arrow keys ±2%/±10%), wheel zoom (`1×–8×`), drag pan, nearest-neighbor toggle, and imperative `PixelProbeHud` with zero React re-renders during scrubbing.

## Do's and Don'ts

- **Do** keep all numeric readouts, coordinates, and table columns in `.tabular-nums-mono` right-aligned where tabular.
- **Do** use `lucide-react` icons consistently and match skeleton heights to loaded components.
- **Do** route threshold, opacity, binary mask, zoom/pan, and split-wipe updates purely on the client with zero backend round-trips.
- **Don't** add eyebrow/kicker labels above headings, gradient text, decorative glowing borders, or one-sided colored stripe bars on rounded cards.
- **Don't** apply `.plate-grid-bg` outside actual canvas/measurement surfaces.
- **Don't** fabricate benchmark metrics or modify `app/demo.py` or `src/wavemem/*`.
