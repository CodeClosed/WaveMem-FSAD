from pathlib import Path
import numpy as np
import torch

from wavemem.config import WaveMemConfig, load_ablation_config
from wavemem.datasets import load_category_split, materialize_images, materialize_masks, sample_few_shot
from wavemem.detector import WaveMemFSAD
from wavemem.metrics import compute_all_metrics


def _fast_mock_config(preset: str | None = None) -> WaveMemConfig:
    if preset is not None:
        cfg = load_ablation_config(preset)
    else:
        cfg = WaveMemConfig.from_yaml("configs/default.yaml")
    return cfg.with_overrides(
        {
            "image_size": 192,
            "device": "cpu",
            "backbone": {"name": "mock", "pretrained": False},
            "gate": {"calibration_steps": 20, "views_per_step": 2},
            "memory": {"coreset_ratio": 0.25, "min_patches": 32, "max_patches": 256},
        }
    )


def test_detector_e2e_1shot_and_5shot_synthetic(tmp_path: Path):
    train_samples, test_samples = load_category_split("synthetic", ".", "brushed_metal", image_size=192)
    test_imgs = materialize_images(test_samples, 192)
    test_masks = materialize_masks(test_samples, 192).numpy()
    labels = np.array([s.label for s in test_samples], dtype=np.int32)

    for k_shots in (1, 5):
        cfg = _fast_mock_config()
        det = WaveMemFSAD(cfg)
        support_imgs = materialize_images(sample_few_shot(train_samples, k_shots, seed=0), 192)
        fit_info = det.fit(support_imgs)
        assert fit_info["memory_stats"]["memory_mb"] < 5.0

        pred = det.predict(test_imgs)
        assert pred.pixel_maps.shape == (len(test_samples), 192, 192)
        assert pred.image_scores.shape == (len(test_samples),)

        metrics = compute_all_metrics(
            labels,
            pred.image_scores.numpy(),
            test_masks,
            pred.pixel_maps.numpy(),
            det.memory.memory_mb(),
            pred.inference_ms,
        )
        assert metrics["image_auroc"] >= 0.90, f"k={k_shots} image_auroc={metrics['image_auroc']}"
        assert metrics["pixel_auroc"] >= 0.85, f"k={k_shots} pixel_auroc={metrics['pixel_auroc']}"

    # Checkpoint save & load exact parity
    ckpt_path = tmp_path / "wavemem_test.pt"
    det.save(ckpt_path)
    assert ckpt_path.exists() and ckpt_path.stat().st_size < 2 * 1024 * 1024
    reloaded = WaveMemFSAD.load(ckpt_path, device="cpu")
    pred_after = reloaded.predict(test_imgs[:2])
    assert torch.allclose(pred.image_scores[:2], pred_after.image_scores, atol=1e-4)
    assert torch.allclose(pred.pixel_maps[:2], pred_after.pixel_maps, atol=1e-4)


def test_all_ablation_presets_run_cleanly():
    train_samples, test_samples = load_category_split("synthetic", ".", "woven_grid", image_size=192)
    support = materialize_images(train_samples[:2], 192)
    queries = materialize_images(test_samples[:4], 192)

    for preset in ("spatial_only", "raw_dwt", "analytical_gate", "mrfag_kcenter", "full_wavemem"):
        cfg = _fast_mock_config(preset)
        det = WaveMemFSAD(cfg)
        det.fit(support)
        pred = det.predict(queries)
        assert pred.pixel_maps.shape == (4, 192, 192)
        assert torch.isfinite(pred.pixel_maps).all()
        assert torch.isfinite(pred.image_scores).all()