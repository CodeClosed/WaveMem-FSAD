import numpy as np

from wavemem.metrics import compute_all_metrics, compute_aupro, compute_image_auroc, compute_pixel_auroc


def test_metrics_perfect_and_inverted():
    masks = np.zeros((4, 64, 64), dtype=np.uint8)
    masks[2, 20:30, 20:30] = 1
    masks[3, 10:18, 40:48] = 1
    masks[3, 45:52, 12:20] = 1

    perfect_maps = masks.astype(np.float64) * 5.0 + 0.1
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 4.9, 5.0])

    assert compute_image_auroc(labels, scores) == 1.0
    assert compute_pixel_auroc(masks, perfect_maps) == 1.0
    assert compute_aupro(masks, perfect_maps, fpr_limit=0.30) > 0.99
    assert compute_aupro(masks, perfect_maps, fpr_limit=0.05) > 0.99

    inverted_maps = 1.0 - masks.astype(np.float64)
    assert compute_pixel_auroc(masks, inverted_maps) == 0.0
    assert compute_aupro(masks, inverted_maps, fpr_limit=0.05) < 0.05

    summary = compute_all_metrics(labels, scores, masks, perfect_maps, memory_mb=1.8, total_inference_ms=200.0)
    assert summary["fps"] == 20.0
    assert summary["memory_mb"] == 1.8

def test_visa_index_mask_and_multi_aupro(tmp_path):
    from wavemem.datasets import load_mask_tensor
    from wavemem.metrics import compute_aupro_multi
    from PIL import Image

    arr = np.zeros((32, 32), dtype=np.uint8)
    arr[8:16, 8:16] = 1
    arr[20:24, 20:24] = 2
    p = tmp_path / "visa_mask.png"
    Image.fromarray(arr).save(p)
    loaded = load_mask_tensor(p, 32).numpy()
    assert loaded.sum() == (8 * 8 + 4 * 4)
    assert set(np.unique(loaded).tolist()) == {0, 1}

    masks = loaded[None, :, :]
    maps = loaded[None, :, :].astype(np.float64) * 3.0 + 0.1
    res = compute_aupro_multi(masks, maps, fpr_limits=(0.30, 0.05))
    assert res[0.30] > 0.99 and res[0.05] > 0.99
