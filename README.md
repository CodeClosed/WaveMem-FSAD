# WaveMem-FSAD

**Wavelet-Gated Memory-Efficient Few-Shot Anomaly Detection**  
*BCSE417P Machine Vision Research Project — Blending Topic #6 (Memory-Efficient Few-Shot Anomaly Detection) & Topic #18 (Multi-Resolution Frequency Attention for Noise-Robust Industrial Anomaly Detection).*

---

## Key Contributions

1. **Illumination-Normalized 2-Level 2D DWT (`src/wavemem/wavelet.py`):** Pure-PyTorch GPU `conv2d` Haar/`db2` wavelet decomposition on YCbCr with local contrast normalization on `LL2` and luminance-envelope ratio normalization on high-frequency sub-bands (`LH`, `HL`, `HH`), cancelling smooth multiplicative illumination shifts while preserving hairline cracks.
2. **Self-Supervised Multi-Resolution Frequency Attention Gate (`MR-FAG`, `src/wavemem/frequency_gate.py`):** Compact (~22K-parameter) residual sub-band attention gate calibrated in seconds per category using *only* the $K \in \{1, 2, 5\}$ normal support images under lighting and sensor-noise perturbations (zero synthetic-defect shape bias).
3. **Spectral-Entropy Guided Compact Memory Bank (`SE-Coreset`, `src/wavemem/memory_bank.py`):** Joint spatial-spectral greedy coreset subsampling stored in FP16 (<2 MB/category) with z-score calibrated dual-metric k-NN scoring (cosine distance on frozen DINOv2 semantics + Euclidean distance on gated wavelet energy).

---

## Quick Start (Local CPU)

```powershell
# 1. Activate environment (already created with uv)
.\.venv\Scripts\activate

# 2. Run full unit + end-to-end test suite
pytest -v

# 3. Launch the interactive defect inspector demo
streamlit run app/demo.py
```

---

## Running Paper Benchmarks on Kaggle (Free T4 GPU)

Upload this repository as a private Kaggle Dataset (e.g., `wavemem-fsad-code`) and open [`notebooks/kaggle_wavemem_benchmark.ipynb`](notebooks/kaggle_wavemem_benchmark.ipynb) on Kaggle with **GPU T4** enabled.

Or run directly via CLI:

```bash
# Phase 1: MVTec AD v1 full ablation matrix (1/2/5-shot x 3 seeds)
python scripts/run_benchmark.py \
  --dataset mvtec \
  --data-root /kaggle/input/mvtec-ad \
  --presets all_ablations \
  --k-shots 1,2,5 \
  --seeds 0,1,2 \
  --save-checkpoints --save-visuals \
  --output-dir outputs/phase1_mvtec_v1

# Phase 2: MVTec AD 2 (headline unseen-lighting & strict AU-PRO@0.05 benchmark)
python scripts/run_benchmark.py \
  --dataset mvtec2 \
  --data-root /kaggle/input/mvtec-ad-2 \
  --split-variant test_public \
  --presets all_ablations \
  --k-shots 1,2,5 --seeds 0,1,2 \
  --output-dir outputs/phase2_mvtec_ad2

# Phase 3: VisA generalization benchmark
python scripts/run_benchmark.py \
  --dataset visa \
  --data-root /kaggle/input/visa-dataset \
  --presets all_ablations \
  --k-shots 1,2,5 --seeds 0,1,2 \
  --output-dir outputs/phase3_visa
```

Each run automatically exports:
- `results_detailed.csv` (per-category metrics + learned 7-band gate weights)
- `results_summary.csv` & `results_summary.json` (mean ± std across seeds/categories)
- `paper_table.tex` (ready-to-paste LaTeX `booktabs` table)
- Compact `~2 MB` `.pt` checkpoints (load directly inside `app/demo.py` on CPU!)