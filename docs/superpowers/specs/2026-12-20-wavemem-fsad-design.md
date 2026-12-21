# WaveMem-FSAD: Wavelet-Gated Memory-Efficient Few-Shot Anomaly Detection

**Date:** 2026-12-20
**Course / Research Basis:** BCSE417P Machine Vision — Blending Topic #6 (*Memory-Efficient Few-Shot Anomaly Detection*) and Topic #18 (*Multi-Resolution Frequency Attention for Noise-Robust Industrial Anomaly Detection*)
**Target Compute:** Kaggle Free Tier (T4 / P100, 16 GB VRAM, 30 hr/week), with fast local CPU testing and CPU-compatible interactive demo.

---

## 1. Research Objective & Core Hypothesis

Existing few-shot industrial anomaly detection methods (e.g., PatchCore, AnomalyDINO) build spatial patch memory banks from frozen pretrained encoders. While strong on clean, well-lit benchmarks (MVTec AD v1), they suffer two key failures exposed by newer industrial benchmarks like **MVTec AD 2** (which includes unseen lighting shifts, reflective/transparent objects, and microscopic border defects):

1. **Illumination and Sensor-Noise Drift:** Global brightness/gamma/vignette changes distort spatial patch distances, while naive concatenation of wavelet high-frequency sub-bands amplifies camera sensor noise and benign micro-texture clutter.
2. **Inefficient Memory Allocation:** Unweighted greedy k-center coreset subsampling wastes memory budget on redundant flat background regions while dropping rare high-frequency edges and fine structural boundaries.

**Core Hypothesis:** Coupling a frozen foundation spatial encoder (**DINOv2**) with a **self-supervised Multi-Resolution Frequency Attention Gate (MR-FAG)** calibrated solely on $K \in \{1, 2, 5\}$ normal reference images under lighting and noise perturbations, followed by **Spectral-Entropy Guided Coreset Compression (SE-Coreset)**, improves few-shot anomaly localization (especially strict $\text{AU-PRO}_{0.05}$) under illumination shifts and sensor noise while reducing memory-bank size by 75%–90%.

---

## 2. Model Architecture & Mathematical Formulation

### 2.1 End-to-End Pipeline

```text
Input Image I in R^{3 x H x W} (default H=W=448; 224 for fast CPU tests)
   |
   +--> [Stream 1: Frozen Spatial Backbone (timm DINOv2 ViT-S/14)]
   |       Layers {4, 8, 12} -> per-layer L2 norm -> concat -> instance centering
   |       -> optional 3x3 local neighborhood pooling -> F_spa in R^{N x D_s}
   |
   +--> [Stream 2: Pure-PyTorch 2-Level 2D DWT on YCbCr]
           7 sub-bands: {LL2, LH2, HL2, HH2, LH1, HL1, HH1}
           Local-contrast normalization on LL2
           Patch-aligned pooling (mean|x|, std, max|x|) -> U in R^{N x 7 x 9}
                                                              |
           [MR-FAG: Self-Supervised Frequency Gate (~25K params)] <--+
            Calibrated on K normal shots + lighting/noise views
                                  |
                                  v
                           F_freq in R^{N x D_f} (D_f = 112)
                                  |
   (F_spa, F_freq) --> [SE-Coreset Compact Memory Bank (FP16)]
                                  |
                                  v
            Z-Score Calibrated Dual-Metric k-NN Scoring
                                  |
                                  v
            Pixel Anomaly Map (H x W) + Image Anomaly Score
```

### 2.2 Stream 1 — Frozen Spatial Semantic Representation

* **Default Backbone:** `vit_small_patch14_dinov2.lvd142m` via `timm` (patch size 14; at $448 \times 448$, patch grid is $h \times w = 32 \times 32$, $N = 1024$). Switchable to `vit_base_patch14_dinov2.lvd142m` or `wide_resnet50_2` for backbone ablations.
* **Multi-Layer Extraction:** Extract intermediate and deep tokens from blocks $\{4, 8, 12\}$ (1-indexed) to preserve both fine local geometry and high-level semantic structure.
* **Normalization:** Each layer's patch token is L2-normalized individually, concatenated into $D_s = 3 \times 384 = 1152$, instance-centered across spatial locations to reduce global brightness offset, optionally aggregated with $3 \times 3$ spatial average pooling (stride 1, padding 1) for mild shift tolerance, and L2-normalized again.

### 2.3 Stream 2 — Multi-Resolution 2D Wavelet Frequency Representation

* **Color Space:** Convert RGB to YCbCr so luminance (`Y`, where illumination drift concentrates) is decoupled from chrominance (`Cb`, `Cr`, where stain/color defects appear).
* **Pure-PyTorch Differentiable 2D DWT:** Fixed depthwise `conv2d` separable filters implementing **Haar** (default) and **Daubechies-2 (`db2`)** wavelets on GPU/CPU with zero external wavelet library overhead.
* **2-Level Decomposition:** Produces $M = 7$ sub-bands:
  * Level 2 (coarse structure & medium texture): `LL2`, `LH2`, `HL2`, `HH2`
  * Level 1 (micro-cracks, hairline scratches, sensor noise): `LH1`, `HL1`, `HH1`
* **LL2 Illumination Decoupling:** Apply per-channel local contrast normalization (subtract local $5 \times 5$ mean and divide by local std $+\, \epsilon$) to `LL2` so uniform brightness/gamma shifts do not saturate low-frequency descriptors.
* **Patch-Aligned Descriptor Pooling:** Each sub-band is pooled to the exact spatial patch grid $(h \times w)$ using three statistics per YCbCr channel:
  1. Mean absolute amplitude $\operatorname{mean}(|x|)$ (band energy),
  2. Standard deviation $\operatorname{std}(x)$ (local texture irregularity),
  3. Maximum absolute peak $\max(|x|)$ (preserves 1–2 px pinpoint defects lost by average pooling).
  This produces $U \in \mathbb{R}^{N \times 7 \times 9}$ (standardized per sub-band using support-set statistics).

### 2.4 Module 1 (Topic #18) — Self-Supervised Multi-Resolution Frequency Attention Gate (MR-FAG)

* **Architecture (~25K parameters):**
  * Shared per-sub-band projection $\phi_m: \mathbb{R}^{9} \to \mathbb{R}^{16}$ (Linear + LayerNorm + GELU) producing $Z \in \mathbb{R}^{N \times 7 \times 16}$.
  * **Global Sub-Band Reliability Branch:** Learnable category-level logits $w_{\text{glob}} \in \mathbb{R}^{7}$ combined with spatially pooled context produce base sub-band reliability weights.
  * **Spatial Sub-Band Gate Branch:** Lightweight 2-layer MLP over flattened patch sub-band energies predicts spatially adaptive gates $G \in (0, 1)^{N \times 7}$ via sigmoid modulation:
    $$\tilde{Z}_{i,m} = G_{i,m} \cdot Z_{i,m}, \qquad f_{\text{freq}}(i) = \operatorname{L2Norm}\!\Big(\operatorname{Concat}_{m=1}^{7} \tilde{Z}_{i,m}\Big) \in \mathbb{R}^{112}$$
* **Self-Supervised Few-Shot Calibration (Zero Synthetic Defect Bias):**
  * Given only the $K$ normal support images $\mathcal{S} = \{I_1, \dots, I_K\}$, construct perturbed normal views $\hat{I}$ via domain-shift and sensor perturbations only: random gamma ($\gamma \in [0.55, 1.75]$), contrast jitter, smooth non-uniform radial/linear illumination vignette, Gaussian noise ($\sigma \in [0.0, 0.05]$), and sparse impulse noise ($p \in [0.0, 0.02]$).
  * Optimize MR-FAG for $T = 50$ steps with AdamW ($\text{lr} = 3 \times 10^{-3}$, weight decay $10^{-4}$; ~3–5 seconds per category on Kaggle T4) using:
    $$\mathcal{L} = \mathcal{L}_{\text{inv}} + \lambda_{\text{var}} \mathcal{L}_{\text{var}} + \lambda_{\text{cons}} \mathcal{L}_{\text{cons}} + \lambda_{\text{gate}} \mathcal{L}_{\text{gate}}$$
    1. **Perturbation Invariance ($\mathcal{L}_{\text{inv}}$):** $1 - \frac{1}{N}\sum_{i=1}^{N} \langle f_{\text{freq}}(I)_i, f_{\text{freq}}(\hat{I})_i \rangle$, suppressing noise-corrupted and lighting-sensitive sub-bands.
    2. **Anti-Collapse Variance Hinge ($\mathcal{L}_{\text{var}}$):** VICReg-style spatial variance hinge $\frac{1}{D_f}\sum_{d=1}^{D_f} \max(0, \gamma_v - \operatorname{std}_i(f_{\text{freq}}(I)_{i,d}))$ with $\gamma_v = 0.08$, preventing trivial constant outputs.
    3. **Spatial-Frequency Structural Consistency ($\mathcal{L}_{\text{cons}}$):** Samples random patch pairs $(i, j)$ on clean normal images and minimizes MSE between spatial cosine similarity $\langle f_{\text{spa}}(i), f_{\text{spa}}(j) \rangle$ and gated frequency cosine similarity $\langle f_{\text{freq}}(i), f_{\text{freq}}(j) \rangle$, anchoring frequency embeddings to true part geometry.
    4. **Gate Activity Regularizer ($\mathcal{L}_{\text{gate}}$):** Gentle L2 pull of mean gate mass toward target activation $\tau_g = 0.5$ so the gate neither collapses to $0$ nor saturates to $1$.
* **Analytical Ablation Variant (`AnalyticalMADGate`):** Non-learned statistical baseline weighting sub-bands inversely by cross-perturbation variance and Donoho-Johnstone MAD noise floor, included in the same interface for Table 2 ablation.

### 2.5 Module 2 (Topic #6) — Spectral-Entropy Guided Compact Memory Bank (SE-Coreset)

* **Spectral Entropy Weight:** For each normal support patch $i$, compute normalized energy distribution across the 7 gated sub-bands $p_{i,m} = \|\tilde{Z}_{i,m}\|_2^2 / (\sum_{m'=1}^7 \|\tilde{Z}_{i,m'}\|_2^2 + \epsilon)$ and normalized Shannon entropy:
  $$H_{\text{spec}}(i) = -\frac{1}{\ln 7} \sum_{m=1}^{7} p_{i,m} \ln(p_{i,m} + \epsilon) \in [0, 1]$$
* **Joint Spatial–Spectral Greedy Coreset Selection:**
  * Target bank size $B = \min\big(B_{\max},\, \max(B_{\min},\, \lfloor r \cdot K \cdot N \rfloor)\big)$ (default ratio $r = 0.15$, $B_{\min} = 128$, $B_{\max} = 1024$).
  * Initialize with the patch maximizing $H_{\text{spec}}(i)$.
  * Iteratively select the next patch maximizing:
    $$s(i) = d_{\min}^{\text{joint}}(i, \mathcal{M}) \cdot \big(1 + \lambda_H \cdot H_{\text{spec}}(i)\big)$$
    where $d_{\min}^{\text{joint}}$ is cosine distance to the currently selected set in concatenated normalized $[f_{\text{spa}}; f_{\text{freq}}]$ space and $\lambda_H = 0.5$.
  * Store retained $(F_{\text{spa}}^{\mathcal{M}}, F_{\text{freq}}^{\mathcal{M}})$ in **FP16**. At $B = 768$ patches, storage is $\approx 1.9\text{ MB}$ per category.

### 2.6 Z-Score Calibrated Dual-Metric Inference

* **Support-Set Calibration Stats ($\mu_{\text{spa}}, \sigma_{\text{spa}}, \mu_{\text{freq}}, \sigma_{\text{freq}}$):**
  * For $K \ge 2$: Leave-one-image-out k-NN cosine distances on the $K$ normal support images against the other $K - 1$ images' patches.
  * For $K = 1$: Nearest-neighbor distances between mildly perturbed normal views and clean support patches (explicitly masking the same spatial patch index $i = j$ to prevent zero self-distance), floored at $\sigma_{\min} = 10^{-4}$.
* **Test Scoring:**
  * For each test patch $i$, compute mean cosine distance to its top-$k$ nearest neighbors ($k = 3$) in $F_{\text{spa}}^{\mathcal{M}}$ and $F_{\text{freq}}^{\mathcal{M}}$ using chunked `torch.cdist` / cosine similarity in FP32.
  * Z-score normalize both maps:
    $$\hat{A}_{\text{spa}}(i) = \frac{A_{\text{spa}}(i) - \mu_{\text{spa}}}{\max(\sigma_{\text{spa}}, \sigma_{\min})}, \qquad \hat{A}_{\text{freq}}(i) = \frac{A_{\text{freq}}(i) - \mu_{\text{freq}}}{\max(\sigma_{\text{freq}}, \sigma_{\min})}$$
  * Fuse via $A(i) = (1 - \alpha)\hat{A}_{\text{spa}}(i) + \alpha \hat{A}_{\text{freq}}(i)$ (default $\alpha = 0.35$).
  * **Pixel Anomaly Map:** Reshape $A$ to $(h, w)$, bilinear upsample to $(H, W)$, apply separable Gaussian smoothing ($\sigma = 4.0$).
  * **Image Anomaly Score:** Mean of top-$q\%$ highest patch scores ($q = 1\%$, min 3 patches) to avoid single-pixel noise spikes while remaining sensitive to tiny defects.

---

## 3. Software Architecture & Module Interfaces

```text
d:\projects\MV_project/
├── configs/
│   ├── default.yaml                     # Base WaveMem-FSAD hyperparameters
│   └── ablations.yaml                   # Named ablation presets (spatial_only, raw_dwt, analytical_gate, kcenter, full)
├── src/wavemem/
│   ├── __init__.py
│   ├── config.py                        # WaveMemConfig dataclasses + YAML serialization
│   ├── backbone.py                      # FrozenSpatialBackbone (timm DINOv2 / WideResNet-50 + MockBackbone for unit tests)
│   ├── wavelet.py                       # MultiResWaveletExtractor (YCbCr, 2-level Haar/db2 DWT, LL2 LCN, patch stats)
│   ├── perturbations.py                 # IlluminationNoisePerturber (calibration augmentations & test stress corruptions)
│   ├── frequency_gate.py                # MultiResFrequencyGate (MR-FAG), calibrate_gate(), AnalyticalMADGate, IdentityWaveletGate
│   ├── memory_bank.py                   # SpectralEntropyMemoryBank (SE-Coreset, standard k-center, random, FP16, chunked k-NN)
│   ├── detector.py                      # WaveMemFSAD orchestrator: fit(), predict(), save(), load()
│   ├── datasets.py                      # Unified dataset adapters: MVTecADDataset, MVTecAD2Dataset, VisADataset + FewShotSampler
│   ├── metrics.py                       # compute_image_auroc, compute_pixel_auroc, compute_aupro (0.30 & 0.05), memory_mb, fps
│   └── visualization.py                 # Heatmap overlays, sub-band gate charts, Pareto curves
├── scripts/
│   ├── run_benchmark.py                 # CLI runner -> per-class & summary CSV, JSON, LaTeX table snippets, optional checkpoints
│   └── export_paper_figures.py          # Publication-ready matplotlib figures from saved benchmark artifacts
├── notebooks/
│   └── kaggle_wavemem_benchmark.ipynb   # Ready-to-run Kaggle T4 notebook (phased datasets + zip results & checkpoints)
├── app/
│   └── demo.py                          # Interactive Streamlit app (load .pt checkpoint OR live 1-5 shot enrollment)
├── tests/
│   ├── test_wavelet.py
│   ├── test_frequency_gate.py
│   ├── test_memory_bank.py
│   ├── test_detector_e2e.py
│   └── test_metrics.py
└── requirements.txt
```

### Module Responsibility & Boundary Rules

* `backbone.py` returns `(N, D_s)` spatial tensors and grid `(h, w)`; knows nothing about wavelets or memory banks.
* `wavelet.py` takes RGB `[0, 1]` image batch `(B, 3, H, W)` and target grid `(h, w)` and returns `(B, N, 7, 9)`; pure PyTorch, zero external wavelet dependencies.
* `frequency_gate.py` maps `(B, N, 7, 9)` to `(F_freq, gates)` where `gates` has shape `(B, N, 7)` for interpretability and demo visualization; supports switching between `learned` (MR-FAG), `analytical` (MAD gate), and `raw` (ungated projection) via config.
* `memory_bank.py` encapsulates coreset selection (`se_coreset`, `kcenter`, `random`, `full`), FP16 storage, memory-footprint accounting (`memory_mb()`), and chunked k-NN querying.
* `detector.py` composes all units cleanly behind `fit(support_images)`, `predict(query_images) -> PredictionResult`, `save(path)`, and `load(path)`.

---

## 4. Phased Evaluation, Ablation Plan & Verification

### 4.1 Phased Kaggle Dataset Strategy

1. **Phase 1 — MVTec AD v1 (15 classes):** 1-click Kaggle dataset attach; validate full pipeline across $K \in \{1, 2, 5\}$ shots and 3 fixed seeds (`0, 1, 2`), plus controlled test-time corruption stress tests.
2. **Phase 2 — MVTec AD 2 (8 classes, headline benchmark):** Evaluate on `test_public` with Image AUROC, Pixel AUROC, and strict $\text{AU-PRO}_{0.05}$, and optionally export official submission anomaly maps for `benchmark.mvtec.com` (`test_private` & `test_private_mixed`).
3. **Phase 3 — VisA (12 classes):** Multi-object generalization across $K \in \{1, 2, 5\}$ shots.

### 4.2 Planned Paper Tables & Figures

* **Table 1 (Main Benchmark):** WaveMem-FSAD vs. Spatial-Only DINOv2 (AnomalyDINO-style), PatchCore (WideResNet-50), and published few-shot baselines (WinCLIP) across 1/2/5-shot on MVTec AD v1, MVTec AD 2, and VisA.
* **Table 2 (Component Ablations):**
  1. `spatial_only`: DINOv2 + k-center coreset
  2. `raw_dwt`: DINOv2 + ungated 2-level DWT + k-center
  3. `analytical_gate`: DINOv2 + Analytical MAD Gate + k-center
  4. `mrfag_kcenter`: DINOv2 + MR-FAG + standard k-center
  5. `full_wavemem`: DINOv2 + MR-FAG + SE-Coreset (Full Model)
* **Table 3 (Noise & Illumination Robustness):** Performance drop ($\Delta \text{AU-PRO}_{0.05}$ and $\Delta \text{AUROC}$) under gamma shifts ($\gamma \in \{0.5, 1.8\}$ + vignette), Gaussian noise ($\sigma \in \{0.03, 0.06\}$), and impulse noise ($p \in \{0.02, 0.05\}$).
* **Figure — Memory Pareto Curve:** Coreset ratio sweep $\{5\%, 10\%, 15\%, 25\%, 50\%, 100\%\}$ comparing `SE-Coreset` vs. standard k-center (MB vs. $\text{AU-PRO}_{0.05}$).
* **Qualitative Figures & Demo Visuals:** Side-by-side RGB, Ground Truth, Spatial Map, Gated Frequency Map, Fused Map, and per-category 7-sub-band learned gate weights.

### 4.3 Verification & Safeguards

* **Local CPU Test Suite (`pytest`):**
  * Verifies exact DWT shapes, YCbCr conversion, and LL2 illumination-invariance properties.
  * Verifies MR-FAG calibration loss decreases without collapsing gate std/mean to 0 or 1.
  * Verifies SE-Coreset respects budget caps, FP16 memory reporting, and prioritizes high-entropy edge patches over uniform background patches.
  * Verifies exact `AU-PRO` (0.30 and 0.05) and `AUROC` scores on known synthetic ground truth masks.
  * Runs an end-to-end 1-shot and 5-shot test on synthetic textured images with brightness-shifted normal test samples vs. brightness-shifted hairline-scratched defect samples, asserting defect images score strictly higher and localization peaks on the scratch, plus checkpoint `save()`/`load()` exact score parity.
* **Kaggle T4 Resource Budget:** Chunked distance computation (chunk size 1024) + FP16 bank keeps peak VRAM <3 GB (safe inside 16 GB T4).