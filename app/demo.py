from __future__ import annotations

import io
from pathlib import Path
import tempfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch

from wavemem.config import WaveMemConfig
from wavemem.datasets import load_category_split, materialize_images, sample_few_shot
from wavemem.detector import PredictionResult, WaveMemFSAD, pil_to_tensor
from wavemem.perturbations import apply_stress_corruption
from wavemem.visualization import normalize_map, overlay_heatmap
from wavemem.wavelet import SUBBAND_NAMES

st.set_page_config(
    page_title="WaveMem-FSAD defect inspector",
    page_icon=":material/troubleshoot:",
    layout="wide",
)

# Initialize session state cleanly in one place
st.session_state.setdefault("live_detector", None)
st.session_state.setdefault("live_detector_meta", "")
st.session_state.setdefault("ckpt_detector", None)
st.session_state.setdefault("ckpt_detector_name", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V3_DATASET_SPECS: dict[str, dict[str, Path | str]] = {
    "MVTec AD v1": {
        "key": "mvtec",
        "assets_dir": PROJECT_ROOT / "outputs" / "kaggle_phase1_v3" / "outputs" / "phase1_demo_assets",
    },
    "MVTec AD 2": {
        "key": "mvtec2",
        "assets_dir": PROJECT_ROOT / "outputs" / "kaggle_phase2_v3" / "outputs" / "phase2_demo_assets",
    },
    "VisA": {
        "key": "visa",
        "assets_dir": PROJECT_ROOT / "outputs" / "kaggle_phase3_v3" / "outputs" / "phase3_demo_assets",
    },
}


def _tensor_to_uint8_rgb(tensor_chw: torch.Tensor) -> np.ndarray:
    arr = tensor_chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def _heatmap_to_uint8(amap: np.ndarray) -> np.ndarray:
    norm = normalize_map(amap)
    rgb = plt.get_cmap("inferno")(norm)[..., :3]
    return (np.clip(rgb, 0.0, 1.0) * 255.0).round().astype(np.uint8)


@st.cache_data(max_entries=1)
def discover_v3_checkpoints() -> dict[str, dict[str, dict[str, object]]]:
    catalog: dict[str, dict[str, dict[str, object]]] = {}
    for label, spec in V3_DATASET_SPECS.items():
        assets_dir = Path(spec["assets_dir"])
        ds_key = str(spec["key"])
        ckpt_dir = assets_dir / "checkpoints" / "full_wavemem"
        vis_dir = assets_dir / "visuals" / "full_wavemem"
        csv_path = assets_dir / "results_detailed.csv"
        if not ckpt_dir.exists():
            continue

        metrics_by_cat: dict[str, dict[str, object]] = {}
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            for row in df.to_dict(orient="records"):
                metrics_by_cat[str(row["category"])] = row

        ds_entries: dict[str, dict[str, object]] = {}
        for ckpt_path in sorted(ckpt_dir.glob(f"{ds_key}_*_k5_s0.pt")):
            prefix = f"{ds_key}_"
            suffix = "_k5_s0.pt"
            cat_name = ckpt_path.name[len(prefix) : -len(suffix)]
            strip_path = vis_dir / f"{ds_key}_{cat_name}_k5_s0_strip.png"
            gates_path = vis_dir / f"{ds_key}_{cat_name}_k5_s0_gates.png"
            ds_entries[cat_name] = {
                "ckpt_path": str(ckpt_path),
                "strip_path": str(strip_path) if strip_path.exists() else "",
                "gates_path": str(gates_path) if gates_path.exists() else "",
                "metrics": metrics_by_cat.get(cat_name, {}),
            }

        if ds_entries:
            catalog[label] = ds_entries
    return catalog


@st.cache_resource(max_entries=4)
def load_checkpoint_cached(ckpt_path: str) -> WaveMemFSAD:
    return WaveMemFSAD.load(ckpt_path, device="auto")


@st.cache_resource(max_entries=6)
def build_demo_detector(category: str, backbone_name: str, k_shots: int) -> tuple[WaveMemFSAD, dict]:
    image_size = 224
    cfg = WaveMemConfig.from_yaml("configs/default.yaml").with_overrides(
        {
            "seed": 0,
            "image_size": image_size,
            "device": "auto",
            "backbone": {
                "name": backbone_name,
                "pretrained": backbone_name != "mock",
            },
            "gate": {"calibration_steps": 30, "views_per_step": 3},
            "memory": {"coreset_ratio": 0.20, "min_patches": 48, "max_patches": 512},
        }
    )
    train_samples, _ = load_category_split("synthetic", ".", category, image_size=image_size)
    support = materialize_images(sample_few_shot(train_samples, k_shots=k_shots, seed=0), image_size)
    det = WaveMemFSAD(cfg)
    info = det.fit(support)
    return det, info


@st.cache_data(max_entries=4)
def get_demo_test_samples(category: str, image_size: int = 224) -> list[tuple[str, np.ndarray, int]]:
    _, test_samples = load_category_split("synthetic", ".", category, image_size=image_size)
    out = []
    for idx, sample in enumerate(test_samples):
        tag = "Defective (scratch)" if sample.label == 1 else "Normal (lighting shift)"
        assert sample.image_tensor is not None
        out.append((f"Sample {idx + 1}: {tag}", sample.image_tensor.numpy(), sample.label))
    return out


v3_catalog = discover_v3_checkpoints()
total_v3_cats = sum(len(v) for v in v3_catalog.values())

mode_options = []
if v3_catalog:
    mode_options.append("Trained v3 checkpoints")
mode_options.extend(["Built-in demo", "Upload checkpoint (.pt)", "Live enrollment"])
default_mode = mode_options[0]

st.title("WaveMem-FSAD defect inspector")
st.caption(
    "Wavelet-gated memory-efficient few-shot anomaly detection (frozen DINOv2 ViT-S/14 + self-supervised MR-FAG + FP16 SE-Coreset)."
)

with st.sidebar:
    st.subheader("Inspector controls")
    mode = st.segmented_control(
        "Inspection mode",
        options=mode_options,
        default=default_mode,
        key="inspector_mode",
    )
    if mode is None:
        mode = default_mode

    if v3_catalog:
        st.caption(f"Discovered {total_v3_cats} local v3 checkpoints across {len(v3_catalog)} benchmark datasets.")

    stress_mode = st.selectbox(
        "Test-time lighting and noise stress",
        options=[
            "clean",
            "gamma_dark",
            "gamma_bright",
            "vignette",
            "gaussian_low",
            "gaussian_high",
            "impulse_low",
            "mixed_lighting_noise",
        ],
        index=0,
        key="stress_mode",
        help="Simulate harsh camera lighting or sensor noise during live inference.",
    )
    score_threshold = st.slider(
        "Anomaly score threshold (z-score)",
        min_value=0.0,
        max_value=8.0,
        value=2.0,
        step=0.1,
        key="score_threshold",
    )
    overlay_alpha = st.slider(
        "Heatmap overlay opacity",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        key="overlay_alpha",
    )

detector: WaveMemFSAD | None = None
query_tensor: torch.Tensor | None = None
query_label_note = ""

if mode == "Trained v3 checkpoints":
    with st.container(border=True):
        c_ds, c_cat = st.columns([1.2, 1.0], vertical_alignment="bottom")
        ds_names = list(v3_catalog.keys())
        with c_ds:
            selected_ds = st.segmented_control(
                "Benchmark dataset",
                options=ds_names,
                default=ds_names[0],
                key="v3_dataset",
            )
            if selected_ds is None:
                selected_ds = ds_names[0]
        cat_names = list(v3_catalog[selected_ds].keys())
        with c_cat:
            selected_cat = st.selectbox(
                "Category (5-shot, seed 0)",
                options=cat_names,
                index=0,
                key=f"v3_category_{selected_ds}",
            )

        entry = v3_catalog[selected_ds][selected_cat]
        metrics = entry["metrics"] if isinstance(entry["metrics"], dict) else {}
        if metrics:
            i_auroc = float(metrics["image_auroc"]) * 100.0
            p_auroc = float(metrics["pixel_auroc"]) * 100.0
            aupro05 = float(metrics["aupro_005"]) * 100.0
            mem_mb = float(metrics["memory_mb"])
            patches = int(metrics.get("retained_patches", 0))
            st.caption(f"Benchmark metrics for **{selected_ds} / {selected_cat}** (`full_wavemem`, K=5, seed 0)")
            v3_kpis = st.grid(4)
            v3_kpis.metric("Image AUROC", f"{i_auroc:.1f}%", border=True, height="stretch")
            v3_kpis.metric("Pixel AUROC", f"{p_auroc:.1f}%", border=True, height="stretch")
            v3_kpis.metric("AU-PRO@0.05", f"{aupro05:.1f}%", border=True, height="stretch")
            v3_kpis.metric(
                "Memory footprint",
                f"{mem_mb:.2f} MB",
                f"{patches} FP16 patches",
                border=True,
                height="stretch",
            )

        strip_path = str(entry["strip_path"])
        if strip_path:
            st.subheader("Pre-rendered benchmark localization strip")
            st.image(
                strip_path,
                caption=f"{selected_ds} / {selected_cat} qualitative localization (K=5, seed 0)",
                alt=f"Qualitative anomaly localization strip for {selected_ds} {selected_cat} showing input image, ground truth mask, spatial anomaly map, gated wavelet map, and fused overlay",
                width="stretch",
            )

        if metrics and all(f"gate_{b}" in metrics for b in SUBBAND_NAMES):
            gate_df = pd.DataFrame(
                {
                    "Sub-band": list(SUBBAND_NAMES),
                    "Gate weight": [round(float(metrics[f"gate_{b}"]), 4) for b in SUBBAND_NAMES],
                }
            )
            top_band = str(gate_df.loc[gate_df["Gate weight"].idxmax(), "Sub-band"])
            with st.container(border=True):
                st.subheader("Learned MR-FAG sub-band attention weights")
                st.caption(
                    f"Category-specific frequency gate weights from v3 calibration (strongest weight on {top_band})."
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": gate_df},
                        "xAxis": {"type": "category", "name": "Wavelet sub-band"},
                        "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Gate weight"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Gate weight",
                                "encode": {"x": "Sub-band", "y": "Gate weight"},
                                "label": {"show": True, "position": "top"},
                            }
                        ],
                    },
                    height=280,
                    alt=f"Learned 7-band MR-FAG gate weights for {selected_ds} {selected_cat}, peaking on {top_band}",
                )

        st.subheader("Run live inference on a test image")
        v3_upload = st.file_uploader(
            f"Upload a {selected_cat} image to run the saved checkpoint on CPU/GPU",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            key="v3_query_uploader",
        )
        if v3_upload is not None:
            with st.spinner(f"Loading checkpoint for {selected_ds} / {selected_cat}..."):
                detector = load_checkpoint_cached(str(entry["ckpt_path"]))
            pil_img = Image.open(io.BytesIO(v3_upload.getvalue()))
            query_tensor = pil_to_tensor(pil_img, detector.cfg.image_size)
            query_label_note = f"{selected_ds} / {selected_cat} — {v3_upload.name}"
        else:
            st.info(
                "Upload any test image above to lazily load this category's compact 1.78 MB checkpoint and run live inspection with the sidebar stress controls.",
                title="Checkpoint ready on demand",
                icon=":material/memory:",
            )

elif mode == "Built-in demo":
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4, vertical_alignment="bottom")
        with c1:
            category = st.selectbox(
                "Surface category",
                options=["brushed_metal", "woven_grid"],
                key="demo_category",
            )
        with c2:
            backbone_choice = st.selectbox(
                "Backbone",
                options=["mock", "vit_small_patch14_dinov2.lvd142m"],
                format_func=lambda x: "Fast CPU mock (instant)" if x == "mock" else "Pretrained DINOv2 ViT-S/14",
                key="demo_backbone",
            )
        with c3:
            k_shots = st.segmented_control(
                "Support shots (K)",
                options=[1, 2, 5],
                default=5,
                key="demo_kshots",
            )
            if k_shots is None:
                k_shots = 5
        with c4:
            demo_items = get_demo_test_samples(category, image_size=224)
            selected_name = st.selectbox(
                "Sample query image",
                options=[x[0] for x in demo_items],
                index=min(6, len(demo_items) - 1),
                key="demo_sample_name",
            )

    with st.spinner("Calibrating MR-FAG gate and building SE-Coreset memory bank..."):
        detector, _ = build_demo_detector(category, backbone_choice, int(k_shots))

    picked = next(x for x in demo_items if x[0] == selected_name)
    query_tensor = torch.from_numpy(picked[1]).unsqueeze(0)
    query_label_note = picked[0]

elif mode == "Upload checkpoint (.pt)":
    with st.container(border=True):
        col_ckpt, col_img = st.columns(2)
        with col_ckpt:
            ckpt_file = st.file_uploader(
                "Upload saved WaveMem-FSAD checkpoint (.pt)",
                type=["pt", "pth"],
                key="ckpt_uploader",
            )
            if ckpt_file is not None and ckpt_file.name != st.session_state["ckpt_detector_name"]:
                with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
                    tmp.write(ckpt_file.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    st.session_state["ckpt_detector"] = WaveMemFSAD.load(tmp_path, device="auto")
                    st.session_state["ckpt_detector_name"] = ckpt_file.name
                    st.success(f"Loaded checkpoint `{ckpt_file.name}`.", icon=":material/check_circle:")
                finally:
                    tmp_path.unlink(missing_ok=True)
        with col_img:
            query_upload = st.file_uploader(
                "Upload test image to inspect",
                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                key="ckpt_query_uploader",
            )

    detector = st.session_state["ckpt_detector"]
    if detector is not None and query_upload is not None:
        pil_img = Image.open(io.BytesIO(query_upload.getvalue()))
        query_tensor = pil_to_tensor(pil_img, detector.cfg.image_size)
        query_label_note = query_upload.name
    elif detector is None:
        st.info(
            "Upload a compact .pt checkpoint exported from Kaggle (or switch to Trained v3 checkpoints / Built-in demo / Live enrollment).",
            title="Waiting for checkpoint",
            icon=":material/upload_file:",
        )

else:  # Live enrollment
    with st.container(border=True):
        st.subheader("Enroll 1 to 5 normal reference images")
        col_ref, col_cfg = st.columns([2, 1])
        with col_ref:
            ref_files = st.file_uploader(
                "Upload normal (defect-free) reference images",
                type=["png", "jpg", "jpeg", "bmp"],
                accept_multiple_files=True,
                key="live_ref_uploader",
            )
            test_file = st.file_uploader(
                "Upload test image to inspect",
                type=["png", "jpg", "jpeg", "bmp"],
                key="live_test_uploader",
            )
        with col_cfg:
            live_backbone = st.selectbox(
                "Enrollment backbone",
                options=["vit_small_patch14_dinov2.lvd142m", "mock"],
                format_func=lambda x: "Pretrained DINOv2 ViT-S/14" if x != "mock" else "Fast CPU mock",
                key="live_backbone",
            )
            live_img_size = st.selectbox("Image resolution", options=[224, 336, 448], index=0, key="live_img_size")
            enroll_clicked = st.button(
                "Calibrate and build memory bank",
                icon=":material/memory:",
                type="primary",
                width="stretch",
                key="enroll_btn",
            )

        if enroll_clicked:
            if not ref_files:
                st.error("Upload at least 1 normal reference image before calibrating.")
            else:
                support_tensors = [
                    pil_to_tensor(Image.open(io.BytesIO(f.getvalue())), int(live_img_size))
                    for f in ref_files[:5]
                ]
                support_batch = torch.cat(support_tensors, dim=0)
                cfg = WaveMemConfig.from_yaml("configs/default.yaml").with_overrides(
                    {
                        "image_size": int(live_img_size),
                        "backbone": {"name": live_backbone, "pretrained": live_backbone != "mock"},
                        "gate": {"calibration_steps": 35, "views_per_step": 3},
                    }
                )
                with st.spinner("Calibrating MR-FAG and compressing SE-Coreset memory bank..."):
                    det = WaveMemFSAD(cfg)
                    det.fit(support_batch)
                st.session_state["live_detector"] = det
                st.session_state["live_detector_meta"] = f"{len(support_tensors)}-shot ({live_backbone})"
                st.success(
                    f"Memory bank built from {len(support_tensors)} normal image(s) "
                    f"({det.memory.memory_mb():.2f} MB in FP16).",
                    icon=":material/check_circle:",
                )

    detector = st.session_state["live_detector"]
    if detector is not None and test_file is not None:
        pil_img = Image.open(io.BytesIO(test_file.getvalue()))
        query_tensor = pil_to_tensor(pil_img, detector.cfg.image_size)
        query_label_note = test_file.name
    elif detector is None:
        st.info(
            "Upload 1 to 5 defect-free photos and click Calibrate and build memory bank to inspect a custom product live.",
            title="Ready for live enrollment",
            icon=":material/photo_camera:",
        )

if detector is not None and query_tensor is not None:
    stressed_query = apply_stress_corruption(query_tensor, stress_mode, seed=42)
    result: PredictionResult = detector.predict(stressed_query)

    score = float(result.image_scores[0].item())
    is_defect = score >= score_threshold
    verdict_text = "Anomaly detected" if is_defect else "Normal"
    verdict_delta = (
        f"+{score - score_threshold:.2f} over threshold"
        if is_defect
        else f"{score - score_threshold:.2f} below threshold"
    )

    kpi_grid = st.grid(4)
    kpi_grid.metric("Anomaly score (z)", f"{score:.2f}", verdict_delta, border=True, height="stretch")
    kpi_grid.metric("Inspection verdict", verdict_text, f"Threshold {score_threshold:.1f}", border=True, height="stretch")
    kpi_grid.metric(
        "Memory bank footprint",
        f"{detector.memory.memory_mb():.2f} MB",
        f"{int(detector.memory_stats.get('retained_patches', 0))} FP16 patches",
        border=True,
        height="stretch",
    )
    kpi_grid.metric(
        "Inference latency",
        f"{result.inference_ms:.1f} ms",
        f"Stress: {stress_mode}",
        border=True,
        height="stretch",
    )

    rgb_float = stressed_query[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    rgb_u8 = _tensor_to_uint8_rgb(stressed_query[0])
    spatial_u8 = _heatmap_to_uint8(result.spatial_maps[0].numpy())
    fused_overlay_u8 = (
        overlay_heatmap(rgb_float, result.pixel_maps[0].numpy(), alpha=float(overlay_alpha)) * 255.0
    ).round().astype(np.uint8)
    binary_mask_u8 = ((result.pixel_maps[0].numpy() >= score_threshold).astype(np.uint8) * 255)

    st.subheader("Live visual anomaly localization")
    st.caption(f"Inspecting: {query_label_note} | Stress perturbation: {stress_mode}")
    img_cols = st.columns(4, border=True)
    with img_cols[0]:
        st.image(
            rgb_u8,
            caption="Query input",
            alt=f"Input product image for {query_label_note} under {stress_mode} illumination and noise condition",
            width="stretch",
        )
    with img_cols[1]:
        st.image(
            spatial_u8,
            caption="Spatial anomaly map (backbone)",
            alt="Spatial backbone anomaly intensity heatmap highlighting structural deviation",
            width="stretch",
        )
    with img_cols[2]:
        if result.freq_maps is not None:
            freq_u8 = _heatmap_to_uint8(result.freq_maps[0].numpy())
            st.image(
                freq_u8,
                caption="Gated wavelet map (MR-FAG)",
                alt="Gated multi-resolution wavelet frequency anomaly intensity heatmap",
                width="stretch",
            )
        else:
            st.image(
                binary_mask_u8,
                caption="Thresholded defect mask",
                alt="Binary defect mask highlighting pixels above the selected anomaly threshold",
                width="stretch",
            )
    with img_cols[3]:
        st.image(
            fused_overlay_u8,
            caption="Fused WaveMem-FSAD overlay",
            alt=f"Fused anomaly heatmap overlay showing {verdict_text.lower()} with z-score {score:.2f}",
            width="stretch",
        )

    if detector.gate is not None and mode != "Trained v3 checkpoints":
        with st.container(border=True):
            st.subheader("Multi-resolution wavelet attention gates (MR-FAG)")
            st.caption(
                "Adaptive sub-band weights learned during self-supervised few-shot calibration (Level-2 coarse bands vs Level-1 micro-defect bands)."
            )
            gate_df = pd.DataFrame(
                {
                    "Sub-band": list(SUBBAND_NAMES),
                    "Gate weight": [round(float(result.mean_subband_gates.get(b, 0.0)), 4) for b in SUBBAND_NAMES],
                }
            )
            top_band = str(gate_df.loc[gate_df["Gate weight"].idxmax(), "Sub-band"])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": gate_df},
                    "xAxis": {"type": "category", "name": "Wavelet sub-band"},
                    "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Gate weight"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Gate weight",
                            "encode": {"x": "Sub-band", "y": "Gate weight"},
                            "label": {"show": True, "position": "top"},
                        }
                    ],
                },
                height=300,
                alt=f"Learned wavelet sub-band gate weights across 7 bands, highest on {top_band}",
            )
