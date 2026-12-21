from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F


def _resize_for_eval(
    masks: np.ndarray, anomaly_maps: np.ndarray, eval_size: int | None
) -> tuple[np.ndarray, np.ndarray]:
    if eval_size is None or eval_size <= 0:
        return masks, anomaly_maps
    if masks.shape[-2] == eval_size and masks.shape[-1] == eval_size:
        return masks, anomaly_maps
    m_t = torch.from_numpy((masks > 0).astype(np.float32)).unsqueeze(1)
    a_t = torch.from_numpy(anomaly_maps.astype(np.float32)).unsqueeze(1)
    m_r = (F.interpolate(m_t, size=(eval_size, eval_size), mode="nearest").squeeze(1).numpy() > 0.5).astype(np.uint8)
    a_r = F.interpolate(a_t, size=(eval_size, eval_size), mode="bilinear", align_corners=False).squeeze(1).numpy()
    return m_r, a_r


def compute_image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int32).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_pixel_auroc(masks: np.ndarray, anomaly_maps: np.ndarray) -> float:
    gt = (np.asarray(masks) > 0).astype(np.uint8).ravel()
    preds = np.asarray(anomaly_maps, dtype=np.float64).ravel()
    if np.unique(gt).size < 2:
        return float("nan")
    return float(roc_auc_score(gt, preds))


def compute_aupro_multi(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limits: tuple[float, ...] = (0.30, 0.05),
    num_thresholds: int = 200,
) -> dict[float, float]:
    """Compute AU-PRO for multiple FPR limits in a single background/region sort pass."""
    gt_bin = (np.asarray(masks) > 0).astype(np.uint8)
    scores = np.asarray(anomaly_maps, dtype=np.float64)
    if gt_bin.shape != scores.shape:
        raise ValueError(f"Mask shape {gt_bin.shape} != anomaly map shape {scores.shape}")

    bg_scores = scores[gt_bin == 0]
    fg_scores = scores[gt_bin > 0]
    if bg_scores.size == 0 or fg_scores.size == 0:
        return {lim: float("nan") for lim in fpr_limits}

    region_scores: list[np.ndarray] = []
    for idx in range(gt_bin.shape[0]):
        if gt_bin[idx].sum() == 0:
            continue
        labeled, n_comp = cc_label(gt_bin[idx])
        for comp_id in range(1, n_comp + 1):
            region_scores.append(np.sort(scores[idx][labeled == comp_id]))

    if not region_scores:
        return {lim: float("nan") for lim in fpr_limits}

    bg_sorted = np.sort(bg_scores)
    fg_sorted = np.sort(fg_scores)
    n_bg = bg_sorted.size
    n_fg = fg_sorted.size

    max_lim = max(fpr_limits)
    min_lim = min(fpr_limits)
    # Dense grid in [0, min_lim] plus full [0, max_lim] for sharp accuracy at both 0.05 and 0.30
    fpr_grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, min_lim, num_thresholds // 2),
                np.linspace(0.0, max_lim, num_thresholds),
            ]
        )
    )
    bg_idx = np.clip(np.floor((1.0 - fpr_grid) * (n_bg - 1)).astype(np.int64), 0, n_bg - 1)
    fg_idx = np.clip(np.linspace(0, n_fg - 1, min(64, n_fg)).astype(np.int64), 0, n_fg - 1)

    eps = max(1e-7, (float(scores.max()) - float(scores.min())) * 1e-6)
    thresholds = np.unique(
        np.concatenate([[scores.max() + eps, bg_sorted[-1] + eps], fg_sorted[fg_idx], bg_sorted[bg_idx]])
    )
    thresholds = thresholds[::-1]

    pos = np.searchsorted(bg_sorted, thresholds, side="left")
    fprs = (n_bg - pos) / float(n_bg)

    pros = np.zeros_like(thresholds, dtype=np.float64)
    for reg_sorted in region_scores:
        reg_pos = np.searchsorted(reg_sorted, thresholds, side="left")
        pros += (reg_sorted.size - reg_pos) / float(reg_sorted.size)
    pros /= float(len(region_scores))

    order = np.lexsort((pros, fprs))
    fprs_s = fprs[order]
    pros_s = pros[order]
    unique_fprs, inv = np.unique(fprs_s, return_inverse=True)
    max_pros = np.zeros_like(unique_fprs, dtype=np.float64)
    np.maximum.at(max_pros, inv, pros_s)

    trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    results: dict[float, float] = {}
    for lim in fpr_limits:
        valid = unique_fprs <= lim
        fprs_v = unique_fprs[valid]
        pros_v = max_pros[valid]
        if fprs_v.size == 0:
            results[lim] = 0.0
            continue
        if fprs_v[-1] < lim:
            pro_at_limit = float(np.interp(lim, unique_fprs, max_pros))
            fprs_v = np.append(fprs_v, lim)
            pros_v = np.append(pros_v, pro_at_limit)
        if fprs_v[0] > 0.0:
            fprs_v = np.insert(fprs_v, 0, 0.0)
            pros_v = np.insert(pros_v, 0, pros_v[0])
        area = float(trapz_fn(pros_v, fprs_v))
        results[lim] = float(np.clip(area / lim, 0.0, 1.0))
    return results


def compute_aupro(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = 0.30,
    num_thresholds: int = 200,
) -> float:
    return compute_aupro_multi(masks, anomaly_maps, fpr_limits=(fpr_limit,), num_thresholds=num_thresholds)[fpr_limit]


def compute_all_metrics(
    labels: np.ndarray,
    image_scores: np.ndarray,
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    memory_mb: float,
    total_inference_ms: float,
    eval_size: int | None = 256,
) -> dict[str, float]:
    n_imgs = max(1, len(labels))
    fps = float(n_imgs / max(total_inference_ms / 1000.0, 1e-6))
    eval_masks, eval_maps = _resize_for_eval(masks, anomaly_maps, eval_size=eval_size)
    aupro = compute_aupro_multi(eval_masks, eval_maps, fpr_limits=(0.30, 0.05))
    return {
        "image_auroc": compute_image_auroc(labels, image_scores),
        "pixel_auroc": compute_pixel_auroc(eval_masks, eval_maps),
        "aupro_030": aupro[0.30],
        "aupro_005": aupro[0.05],
        "memory_mb": float(memory_mb),
        "fps": fps,
    }