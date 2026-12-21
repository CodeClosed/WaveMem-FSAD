# WaveMem-FSAD — Project Report & User Guide

**Wavelet-Gated Memory-Efficient Few-Shot Anomaly Detection**  
*BCSE417P Machine Vision Project — Combining Topic #6 (Memory-Efficient Few-Shot Anomaly Detection) & Topic #18 (Multi-Resolution Frequency Attention for Noise-Robust Industrial Anomaly Detection)*

---

## Table of Contents

1. [What Is This Project?](#1-what-is-this-project)
2. [System Architecture (How It Works)](#2-system-architecture-how-it-works)
3. [What Is the Novelty?](#3-what-is-the-novelty)
4. [Benefits Over Existing Systems (Real v3 Benchmark Results)](#4-benefits-over-existing-systems-real-v3-benchmark-results)
5. [What Kind of Images Does It Work Upon? (And Where to Download Them)](#5-what-kind-of-images-does-it-work-upon-and-where-to-download-them)
6. [How to Use It (Step-by-Step Guide)](#6-how-to-use-it-step-by-step-guide)

---

## 1. What Is This Project?

**WaveMem-FSAD** is a lightweight, real-time industrial **visual defect detection system**. Given only **1, 2, or 5 normal (defect-free) photos** of a product or surface, it learns what "normal" looks like in **~1.4 seconds**, stores a tiny **1.78 MB** memory bank per category, and then inspects new images at **56–92 FPS** (on a Kaggle T4 GPU) to output:

- A **normal vs. anomaly verdict** (z-score calibrated)
- A **pixel-level defect heatmap** showing *exactly where* the scratch, crack, cut, stain, or missing component is
- An **interpretable wavelet attention chart** showing *which spatial frequencies* the system trusted most for that product

### Why Does This Problem Matter?

Traditional factory inspection systems face three practical bottlenecks:

1. **Too little defect data:** New manufacturing lines rarely have hundreds of labeled defect photos — often only a handful of clean reference parts exist.
2. **Harsh lighting & camera noise:** Dim lighting, shadows/vignetting, and high-ISO sensor noise confuse vision models into flagging clean parts as defective or missing tiny hairline cracks.
3. **Heavy memory footprints:** Memory-bank methods like PatchCore store thousands of full-precision patch vectors per product line, consuming far more RAM and slowing down edge deployment across dozens of SKUs.

WaveMem-FSAD solves all three at once without needing *any* defect images during calibration.

### Real-World Use Cases

- Glass, bottle, and packaging inspection (cracks, chips, broken seals)
- Textured surfaces (carpet, fabric, leather, wood, ceramic tiles, brushed metal)
- Electronics & PCB inspection (missing components, solder defects, trace scratches)
- Pharmaceutical & food quality control (capsules, pills, vials, rice, walnuts, jelly)

---

## 2. System Architecture (How It Works)

WaveMem-FSAD uses a **dual-stream architecture** that combines high-level semantic vision features with illumination-normalized multi-resolution wavelet frequency features, gated by a tiny self-supervised attention module and compressed into an FP16 memory bank.

```mermaid
flowchart LR
    I["Input Image (RGB, 448×448)"] --> S1["Stream 1: Frozen DINOv2 ViT-S/14<br/>Layers {4, 8, 12} -> L2 norm -> Center -> 3×3 Pool"]
    I --> S2["Stream 2: 2-Level 2D DWT (YCbCr)<br/>Haar/db2 conv2d -> 7 Sub-Bands (LL2..HH1)"]

    S2 --> U["Patch-Aligned Stats (U)<br/>mean|x|, std, max|x| -> N × 7 × 9"]
    U --> G["MR-FAG v3 (~19.4K params)<br/>MAD-Prior Anchored Self-Supervised Gate<br/>Calibrated on K normal shots + lighting/noise views"]

    S1 --> M["SE-Coreset FP16 Memory Bank<br/>Spectral Negentropy × HF Saliency<br/>1.78 MB / category (K=5, r=0.15)"]
    G --> M

    M --> K["Z-Score Calibrated Dual-Metric k-NN<br/>Spatial Cosine + Gated Frequency Euclidean"]
    K --> O["Outputs:<br/>• Pixel Anomaly Heatmap<br/>• Image Anomaly Score (z)<br/>• 7-Band Gate Weights"]
```

### Stage-by-Stage Breakdown

| Stage | Module / File | What It Does |
|---|---|---|
| **Stream 1 — Spatial Semantics** | [`src/wavemem/backbone.py`](../src/wavemem/backbone.py) | Extracts patch tokens from blocks `{4, 8, 12}` of frozen `vit_small_patch14_dinov2.lvd142m` (`32 × 32 = 1024` patches at `448 × 448`). Each layer is L2-normalized, concatenated (`1152-d`), instance-centered to reduce brightness bias, `3×3` spatially pooled for shift tolerance, and L2-normalized again. |
| **Stream 2 — Wavelet Frequency** | [`src/wavemem/wavelet.py`](../src/wavemem/wavelet.py) | Converts RGB to **YCbCr** (separating brightness `Y` from color `Cb, Cr`) and runs a pure-PyTorch 2-level 2D **Haar** (or `db2`) DWT via depthwise `conv2d`. Produces **7 sub-bands**: coarse/medium `{LL2, LH2, HL2, HH2}` and fine micro-defect `{LH1, HL1, HH1}`. Applies local contrast normalization to `LL2` and luminance-envelope normalization to high-frequency bands to suppress smooth lighting drift. Pools `mean|x|`, `std`, and `max|x|` per channel into a `63-d` (`7 × 9`) descriptor per patch. |
| **Module 1 — MR-FAG v3 Gate** | [`src/wavemem/frequency_gate.py`](../src/wavemem/frequency_gate.py) | A compact **`19,445`-parameter** Multi-Resolution Frequency Attention Gate. Applies soft energy-preserving compression (`3 * asinh(z / 3)`) and multiplies the 7 sub-bands directly by learned global + spatially adaptive weights `G ∈ (0.10, 0.90)`. Initialized from a closed-form **MAD reliability prior** and calibrated using *only* the $K$ normal support images under synthetic lighting & noise perturbations (~**1.42 s** mean / **1.34 s** median per category on T4). |
| **Module 2 — SE-Coreset Memory** | [`src/wavemem/memory_bank.py`](../src/wavemem/memory_bank.py) | Compresses support patches using greedy k-center weighted by **Spectral Negentropy × HF Saliency** (`(1 - H_spec) × HF_energy`). Stores retained `(F_spa, F_freq)` in **FP16**. At $K=5, r=0.15$ (`768` patches), the entire memory bank is only **`1.78 MB`**. |
| **Dual-Metric k-NN Scoring** | [`src/wavemem/detector.py`](../src/wavemem/detector.py) | Scores each test patch using **cosine distance** on spatial DINOv2 vectors and **Euclidean distance** on gated wavelet vectors, z-score calibrated against leave-one-out support statistics and fused with an adaptive weight `α ∈ [0.15, 0.45]`. Gaussian smoothing produces the pixel heatmap; the top-1% patch mean gives the image anomaly score. |

---

## 3. What Is the Novelty?

WaveMem-FSAD introduces **three tightly integrated innovations** that distinguish it from standard PatchCore and naive frequency-fusion baselines:

1. **Illumination-Normalized Direct-Gated Wavelets (Zero Projection Distortion):**  
   Instead of projecting wavelet descriptors through an unconstrained MLP (which blurs sharp Euclidean defect distances), **MR-FAG v3** gates the clean, `asinh`-compressed `63-d` YCbCr sub-bands directly in `(0.10, 0.90)`. It cancels smooth multiplicative lighting shifts while keeping 1–2 px cracks intact.

2. **MAD-Prior Anchored Self-Supervised Few-Shot Calibration (Zero Defect Bias):**  
   Many frequency-attention papers train on synthetic defect cutouts (CutPaste, Perlin noise), baking shape assumptions into the model. WaveMem-FSAD calibrates MR-FAG solely on the $K \in \{1, 2, 5\}$ *normal* support shots under **lighting and sensor-noise views only** (gamma, contrast, vignette, Gaussian/impulse noise), anchored at step 0 to a closed-form Median Absolute Deviation (MAD) stability prior.

3. **Spectral-Negentropy Guided FP16 Coreset Compression:**  
   Standard k-center coreset spends memory budget on redundant flat backgrounds or gets tricked by high-variance isotropic white noise. **SE-Coreset** scores patches by `(1 - H_spec) × HF_energy`: flat backgrounds and pure white noise both have low priority, while sharp directional edges and fine normal texture boundaries are retained in a **1.78 MB FP16 bank**.

---

## 4. Benefits Over Existing Systems (Real v3 Benchmark Results)

All three benchmark phases were executed on Kaggle GPU T4 using the exact same v3 codebase across **35 industrial categories** (`15` MVTec AD v1 + `8` MVTec AD 2 Public + `12` VisA), with `3` random seeds per category (`K ∈ {1, 2, 5}`).

### 4.1 Cross-Dataset Comparison (`K = 5`, Clean, Coreset Ratio `r = 0.15`)

| Dataset | Method | Image AUROC | Pixel AUROC | AU-PRO@0.30 | AU-PRO@0.05 | Memory (MB) | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| **MVTec AD v1** (15 classes) | `patchcore_wrn50` | 92.5% | 96.0% | 90.3% | 69.5% | 6.00 | 55.0 |
| | **`full_wavemem` (Ours)** | **91.4%** | 95.9% | 87.9% | 66.0% | **1.78** | 56.1 |
| | `spatial_only` | 91.2% | 93.6% | 84.3% | 63.2% | 1.69 | 112.8 |
| | `analytical_gate` | 91.2% | **96.3%** | 88.5% | **66.4%** | 1.78 | 56.8 |
| | `mrfag_kcenter` | 90.8% | **96.4%** | **88.7%** | 66.0% | 1.78 | 56.5 |
| | `raw_dwt` | 90.4% | 96.2% | 88.1% | 65.7% | 1.78 | 56.9 |
| **MVTec AD 2** (8 classes) | `patchcore_wrn50` | 68.5% | 85.3% | 46.8% | 21.8% | 6.00 | 56.1 |
| | **`full_wavemem` (Ours)** | **64.9%** | 82.0% | 40.0% | 14.7% | **1.78** | 57.2 |
| | `spatial_only` | 64.5% | 82.7% | 42.6% | 15.5% | 1.69 | 114.1 |
| | `analytical_gate` | 63.8% | **84.1%** | **45.2%** | **16.1%** | 1.78 | 57.5 |
| | `raw_dwt` | 61.6% | 84.1% | 44.7% | 15.9% | 1.78 | 57.7 |
| | `mrfag_kcenter` | 61.1% | 82.4% | 41.5% | 15.4% | 1.78 | 57.0 |
| **VisA** (12 classes) | `patchcore_wrn50` | 84.4% | 96.8% | 83.7% | 57.8% | 6.00 | 57.4 |
| | **`full_wavemem` (Ours)** | **74.6%** | 93.8% | 73.0% | **38.8%** | **1.78** | 57.7 |
| | `analytical_gate` | 72.6% | **94.5%** | **73.4%** | 37.9% | 1.78 | 58.3 |
| | `mrfag_kcenter` | 71.7% | 93.3% | 70.9% | 36.1% | 1.78 | 57.6 |
| | `raw_dwt` | 71.4% | 93.5% | 70.1% | 34.5% | 1.78 | 58.6 |
| | `spatial_only` | 69.5% | 83.5% | 44.5% | 22.0% | 1.69 | 115.3 |

### 4.2 Key Advantages Summary

- **3.37× smaller memory footprint than PatchCore (WRN-50):** `1.78 MB` vs `6.00 MB` per category at `r = 0.15` (and only `0.36 MB` at 1-shot!), making multi-SKU edge deployment dramatically cheaper.
- **Best compact Image AUROC across ALL three datasets:** At `K = 5`, `full_wavemem` beats every other compact (`≤ 1.78 MB`) method on MVTec AD v1 (**91.4%**), MVTec AD 2 (**64.9%**), and VisA (**74.6%**).
- **Huge localization boost over DINOv2 `spatial_only`:** Adding MR-FAG wavelets boosts VisA localization by **+10.3% Pixel AUROC**, **+28.5% AU-PRO@0.30**, and **+16.8% AU-PRO@0.05** (and MVTec AD v1 by **+2.3% P-AUROC / +3.6% AU-PRO@0.30 / +2.9% AU-PRO@0.05**).
- **Dramatic robustness rescue over raw & analytical wavelets:** On MVTec AD v1 under `mixed_lighting_noise` (`K = 5`, seed 0):
  - **`full_wavemem`:** **71.6%** I-AUROC / **77.0%** P-AUROC / **24.4%** AU-PRO@0.05
  - `analytical_gate`: 58.8% / 63.3% / 6.8% (**+12.8% I-AUROC, +17.6% AU-PRO@0.05 gain!**)
  - `raw_dwt`: 58.0% / 61.0% / 7.1% (**+13.5% I-AUROC, +17.3% AU-PRO@0.05 gain!**)
  - Under `gaussian_high`: **84.2%** vs 77.9% `raw_dwt`; under `vignette`: **79.5%** I-AUROC (best of *all* methods, beating even `spatial_only` at 77.3%).
- **Scalable Pareto frontier:** Raising `coreset_ratio` to `0.50` (`5.93 MB`, `29 FPS`) lifts `full_wavemem` to **92.5%** I-AUROC on MVTec AD v1 (matching `patchcore_wrn50` at the same memory!) and **68.8%** on MVTec AD 2 (exceeding `patchcore_wrn50`'s 68.5%). At `r = 1.0` (`11.87 MB`), MVTec AD 2 reaches **69.3%**.
- **Fast, training-free-like calibration:** Average enrollment time is **1.42 seconds per category** (median **1.34 s**) on a free T4 GPU — zero hours of backpropagation.

### 4.3 Honest Trade-Offs & Limitations

To give an accurate engineering picture:
- **`patchcore_wrn50` at 6.00 MB** still leads on raw clean accuracy (especially VisA at 84.4% vs 74.6% and MVTec AD 2 AU-PRO@0.05 at 21.8% vs 14.7%) because WideResNet-50 captures dense mid-level CNN textures at 3.37× larger memory.
- **Extreme global sensor noise vs. `spatial_only`:** Under pure severe global noise (`gaussian_high`, `impulse_high`, `mixed_lighting_noise`), frozen DINOv2 `spatial_only` remains more immune to high-frequency pixel corruption than any wavelet branch, highlighting the classic trade-off between fine-crack sensitivity and high-frequency noise immunity.
- **Inference speed:** `spatial_only` runs ~2× faster (`113–115 FPS` vs `56–58 FPS`) because it skips the DWT + second k-NN pass, though **56+ FPS** is already well above real-time factory line speeds (typically 15–30 FPS).

### 4.4 Generated Visualizations

All publication-ready charts (300 DPI `.png` and vector `.pdf`) are saved in [`outputs/paper_assets/figures/`](../outputs/paper_assets/figures):

![Cross-dataset ablation comparison](../outputs/paper_assets/figures/fig1_cross_dataset_ablation.png)
![Few-shot scaling curves](../outputs/paper_assets/figures/fig2_few_shot_scaling.png)
![Illumination and sensor-noise stress test](../outputs/paper_assets/figures/fig3_robustness_stress.png)
![Dual-dataset memory-accuracy-speed Pareto frontier](../outputs/paper_assets/figures/fig4_dual_memory_pareto.png)
![Learned 7-band MR-FAG gate weights across 35 categories](../outputs/paper_assets/figures/fig5_learned_subband_gates.png)

*(Ready-to-paste `booktabs` LaTeX tables are also available in [`outputs/paper_assets/tables/`](../outputs/paper_assets/tables).)*

---

## 5. What Kind of Images Does It Work Upon? (And Where to Download Them)

### 5.1 Supported Image Formats & Types

- **File formats:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff` (automatically converted to RGB and resized to `448 × 448` for checkpoints, or `224 / 336 / 448` in Live enrollment).
- **Best-suited subjects:**
  - Single centered industrial objects on uniform backgrounds (`bottle`, `hazelnut`, `metal_nut`, `pill`, `capsule`, `can`, `vial`, `candle`)
  - Uniform or repeating surface textures (`carpet`, `leather`, `wood`, `tile`, `grid`, `fabric`, `brushed_metal`)
  - Flat electronic assemblies (`pcb1`–`pcb4`, `sheet_metal`)

### 5.2 Important Rule: Framing & Domain Matching

- **In `Trained v3 checkpoints` mode:** Each `.pt` checkpoint was calibrated on **5 studio-framed normal images** from its exact benchmark category. Upload a matching category image with similar framing, scale, and background — random web photos with different backgrounds or camera angles will look out-of-distribution and trigger high anomaly scores everywhere.
- **In `Live enrollment` mode:** You can inspect **any custom real-world object or surface**! Simply take **3–5 normal photos** from roughly the same angle and distance (e.g., a coin, mug rim, fabric swatch, keycap, leaf, cardboard box, or circuit board), enroll them, and then test a new photo with a scratch, smudge, pen mark, tear, or foreign speck.

### 5.3 Pre-Downloaded Images Ready Right Now (`sample_test_images/`)

We already downloaded and verified **15 authentic MVTec AD images** into [`sample_test_images/`](../sample_test_images) for instant testing:

**For `Trained v3 checkpoints` mode (`MVTec AD v1`):**

| Category | Normal Image (expect low z-score) | Defective Image (expect high z-score + localized heatmap) |
|---|---|---|
| `bottle` | [`bottle_GOOD.png`](../sample_test_images/bottle_GOOD.png) | [`bottle_DEFECT_broken_large.png`](../sample_test_images/bottle_DEFECT_broken_large.png) |
| `carpet` | [`carpet_GOOD.png`](../sample_test_images/carpet_GOOD.png) | [`carpet_DEFECT_cut.png`](../sample_test_images/carpet_DEFECT_cut.png) |
| `hazelnut` | [`hazelnut_GOOD.png`](../sample_test_images/hazelnut_GOOD.png) | [`hazelnut_DEFECT_crack.png`](../sample_test_images/hazelnut_DEFECT_crack.png) |
| `tile` | [`tile_GOOD.png`](../sample_test_images/tile_GOOD.png) | [`tile_DEFECT_crack.png`](../sample_test_images/tile_DEFECT_crack.png) |
| `wood` | [`wood_GOOD.png`](../sample_test_images/wood_GOOD.png) | [`wood_DEFECT_scratch.png`](../sample_test_images/wood_DEFECT_scratch.png) |

**For `Live enrollment` mode (`leather`):**
Located in [`sample_test_images/live_enrollment_leather/`](../sample_test_images/live_enrollment_leather):
- Upload as **normal references (all 3):** `ref_normal_1.png`, `ref_normal_2.png`, `ref_normal_3.png`
- Test with: `test_GOOD.png` vs. `test_DEFECT_cut.png`

### 5.4 Downloading More Images From the Web

You can pull additional test images anytime from the official open benchmark datasets on Kaggle (using the `.venv` Kaggle CLI already configured on this machine) or their official sites:

- **MVTec AD v1 (15 categories):** `ipythonx/mvtec-ad` on Kaggle, or https://www.mvtec.com/company/research/datasets/mvtec-ad
- **MVTec AD 2 (8 categories, unseen lighting):** `zaidenthiha/mvtec-ad-2-dataset` on Kaggle, or https://www.mvtec.com/company/research/datasets/mvtec-ad-2
- **VisA (12 categories, complex PCBs & multi-object):** `ess1004/visa-anomaly-detection` on Kaggle

Example command to download one extra image (e.g., a cracked cable) without downloading the entire 5 GB dataset:

```powershell
.\.venv\Scripts\kaggle.exe datasets download ipythonx/mvtec-ad `
  -f cable/test/bent_wire/000.png -p sample_test_images/extra
```

---

## 6. How to Use It (Step-by-Step Guide)

### 6.1 Quick Start

```powershell
# 1. Activate the project virtual environment
.\.venv\Scripts\activate

# 2. Run the full test suite (15 unit + end-to-end + Streamlit UI tests)
pytest -v

# 3. Launch the interactive Streamlit defect inspector
streamlit run app/demo.py
```

Open **`http://localhost:8501`** in your browser.

### 6.2 Using the Streamlit Inspector (`app/demo.py`)

The sidebar exposes four inspection modes and three real-time controls:

| Mode | What It Does | Best For |
|---|---|---|
| **Trained v3 checkpoints** *(default)* | Auto-discovers all **35 local v3 `.pt` checkpoints** (`15` MVTec AD v1, `8` MVTec AD 2, `12` VisA). Shows benchmark KPIs, pre-rendered localization strip, interactive 7-band MR-FAG gate chart, and lazily loads the checkpoint when you upload a test image. | Exploring real benchmark results & running live inference on matching category photos. |
| **Built-in demo** | Generates synthetic `brushed_metal` and `woven_grid` test images (normal under lighting shift + scratched defects) and calibrates instantly on CPU (`mock` or DINOv2). | Instant zero-upload testing of thresholds, opacity, and stress corruptions. |
| **Upload checkpoint (.pt)** | Lets you upload any custom exported WaveMem-FSAD `.pt` checkpoint + test image. | Sharing or testing checkpoints trained on another machine/Kaggle. |
| **Live enrollment** | Accepts **1–5 normal photos** of any custom object, calibrates MR-FAG + FP16 SE-Coreset on the spot, and inspects uploaded test photos. | Demoing on your own camera photos or new factory parts. |

**Sidebar Controls:**
- **Test-time lighting and noise stress:** Inject `gamma_dark`, `gamma_bright`, `vignette`, `gaussian_low`, `gaussian_high`, `impulse_low`, or `mixed_lighting_noise` live during inference.
- **Anomaly score threshold (z-score):** Drag between `0.0` and `8.0` (default `2.0`) to toggle the `Normal` / `Anomaly detected` verdict and thresholded defect mask.
- **Heatmap overlay opacity:** Adjust blending strength (`0.1`–`0.9`).

### 6.3 Re-Running Benchmarks or Regenerating Paper Assets

```powershell
# Regenerate all 5 figures (.png + .pdf) and 4 LaTeX tables (.tex)
.\.venv\Scripts\python.exe scripts/generate_paper_assets.py

# Run a custom benchmark via CLI (e.g., local synthetic sanity check)
.\.venv\Scripts\python.exe scripts/run_benchmark.py `
  --dataset synthetic --presets spatial_only,full_wavemem `
  --k-shots 1,5 --seeds 0 --image-size 224 --output-dir outputs/local_check
```

### 6.4 Project Directory Map

```text
MV_project/
├── app/demo.py                        # Interactive Streamlit defect inspector (35 v3 checkpoints)
├── configs/default.yaml               # Default v3 hyperparameters (DINOv2, Haar DWT, MR-FAG, SE-Coreset)
├── docs/
│   └── WAVEMEM_FSAD_PROJECT_REPORT.md # This project report & user guide
├── notebooks/                         # Kaggle GPU T4 benchmark notebook
├── outputs/
│   ├── kaggle_phase1_v3/              # Phase 1: MVTec AD v1 (15 classes, ablations, robustness, Pareto)
│   ├── kaggle_phase2_v3/              # Phase 2: MVTec AD 2 Public (8 classes, ablations, Pareto)
│   ├── kaggle_phase3_v3/              # Phase 3: VisA (12 classes, ablations)
│   └── paper_assets/
│       ├── figures/                   # 5 unified cross-phase figures (.png + .pdf)
│       └── tables/                    # 4 booktabs LaTeX tables (.tex)
├── sample_test_images/                # 15 pre-downloaded authentic MVTec AD images for demo testing
├── scripts/
│   ├── generate_paper_assets.py       # Builds all unified figures & LaTeX tables from v3 CSVs
│   ├── run_benchmark.py               # Unified benchmark runner (MVTec v1/v2, VisA, synthetic)
│   └── export_paper_figures.py        # Per-run quick figure exporter
├── src/wavemem/                       # Core package (backbone, wavelet, gate, memory bank, detector, metrics)
└── tests/                             # 15 pytest tests covering math, modules, e2e, and Streamlit UI
```
