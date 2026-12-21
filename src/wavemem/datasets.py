from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import random
from typing import Iterable
import numpy as np
from PIL import Image
import torch

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class AnomalySample:
    image_path: Path | None
    mask_path: Path | None
    label: int  # 0 = normal, 1 = anomalous, -1 = unlabeled private split
    defect_type: str
    image_tensor: torch.Tensor | None = None
    mask_tensor: torch.Tensor | None = None


def load_image_tensor(path: Path, image_size: int) -> torch.Tensor:
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def load_mask_tensor(path: Path | None, image_size: int) -> torch.Tensor:
    if path is None or not path.exists():
        return torch.zeros((image_size, image_size), dtype=torch.uint8)
    with Image.open(path) as img:
        gray = img.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
        raw = np.asarray(gray, dtype=np.uint8)
        # Supports both {0, 255} binary masks (MVTec AD v1/v2) and {0, 1, 2...} index masks (VisA)
        thresh = 0 if int(raw.max()) <= 10 else 127
        arr = (raw > thresh).astype(np.uint8)
    return torch.from_numpy(arr)


def _iter_images(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _find_mask(gt_dir: Path, img_path: Path) -> Path | None:
    if not gt_dir.exists():
        return None
    for cand in (
        gt_dir / f"{img_path.stem}_mask.png",
        gt_dir / f"{img_path.stem}_mask.tiff",
        gt_dir / f"{img_path.stem}.png",
        gt_dir / f"{img_path.stem}.tif",
    ):
        if cand.exists():
            return cand
    return None


def sample_few_shot(samples: list[AnomalySample], k_shots: int, seed: int = 0) -> list[AnomalySample]:
    if k_shots <= 0 or k_shots >= len(samples):
        return list(samples)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(samples)), k_shots))
    return [samples[i] for i in indices]


def list_categories(dataset_name: str, root: str | Path) -> list[str]:
    root_path = Path(root)
    name = dataset_name.lower()
    if name == "synthetic":
        return ["brushed_metal", "woven_grid"]
    if not root_path.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root_path}")
    cats = []
    for child in sorted(root_path.iterdir()):
        if child.is_dir() and ((child / "train").exists() or (child / "Data").exists()):
            cats.append(child.name)
    return cats


def load_category_split(
    dataset_name: str,
    root: str | Path,
    category: str,
    split_variant: str = "default",
    image_size: int = 448,
) -> tuple[list[AnomalySample], list[AnomalySample]]:
    name = dataset_name.lower()
    if name == "synthetic":
        return _build_synthetic_category(category, image_size=image_size)
    if name in ("mvtec", "mvtec_ad", "mvtec_v1"):
        return _load_mvtec_v1(Path(root) / category)
    if name in ("mvtec2", "mvtec_ad_2", "mvtec_ad2"):
        return _load_mvtec_ad2(Path(root) / category, split_variant=split_variant)
    if name == "visa":
        return _load_visa(Path(root), category)
    raise ValueError(f"Unsupported dataset '{dataset_name}'. Use mvtec, mvtec2, visa, or synthetic.")


def _load_mvtec_v1(cat_dir: Path) -> tuple[list[AnomalySample], list[AnomalySample]]:
    train_good = [AnomalySample(p, None, 0, "good") for p in _iter_images(cat_dir / "train" / "good")]
    test_samples: list[AnomalySample] = []
    test_root = cat_dir / "test"
    gt_root = cat_dir / "ground_truth"
    for defect_dir in sorted(d for d in test_root.iterdir() if d.is_dir()):
        defect = defect_dir.name
        is_anom = 0 if defect == "good" else 1
        for img_path in _iter_images(defect_dir):
            mask_path = _find_mask(gt_root / defect, img_path) if is_anom else None
            test_samples.append(AnomalySample(img_path, mask_path, is_anom, defect))
    return train_good, test_samples


def _load_mvtec_ad2(cat_dir: Path, split_variant: str = "test_public") -> tuple[list[AnomalySample], list[AnomalySample]]:
    split = "test_public" if split_variant == "default" else split_variant
    train_good = [AnomalySample(p, None, 0, "good") for p in _iter_images(cat_dir / "train" / "good")]
    test_dir = cat_dir / split
    test_samples: list[AnomalySample] = []

    if (test_dir / "good").exists() or (test_dir / "bad").exists():
        gt_bad = test_dir / "ground_truth" / "bad"
        for img_path in _iter_images(test_dir / "good"):
            test_samples.append(AnomalySample(img_path, None, 0, "good"))
        for img_path in _iter_images(test_dir / "bad"):
            mask_path = _find_mask(gt_bad, img_path)
            test_samples.append(AnomalySample(img_path, mask_path, 1, "bad"))
    else:
        for img_path in _iter_images(test_dir):
            test_samples.append(AnomalySample(img_path, None, -1, split))
    return train_good, test_samples


def _load_visa(root: Path, category: str) -> tuple[list[AnomalySample], list[AnomalySample]]:
    cat_dir = root / category
    # Layout 1: MVTec-converted VisA directory
    if (cat_dir / "train" / "good").exists() and (cat_dir / "test").exists():
        return _load_mvtec_v1(cat_dir)

    # Layout 2: Official Amazon VisA CSV split_csv/1cls.csv
    csv_candidates = [root / "split_csv" / "1cls.csv", *list(root.glob("**/1cls.csv"))]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is not None:
        train_good: list[AnomalySample] = []
        test_samples: list[AnomalySample] = []
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["object"] != category:
                    continue
                img_path = root / row["image"]
                mask_rel = row.get("mask", "").strip()
                mask_path = (root / mask_rel) if mask_rel else None
                label = 0 if row["label"].lower() == "normal" else 1
                sample = AnomalySample(img_path, mask_path, label, row["label"].lower())
                if row["split"].lower() == "train" and label == 0:
                    train_good.append(sample)
                elif row["split"].lower() == "test":
                    test_samples.append(sample)
        if train_good and test_samples:
            return train_good, test_samples

    # Layout 3: Direct Amazon VisA Data/Images/{Normal,Anomaly} + Data/Masks/Anomaly
    norm_dir = cat_dir / "Data" / "Images" / "Normal"
    anom_dir = cat_dir / "Data" / "Images" / "Anomaly"
    mask_dir = cat_dir / "Data" / "Masks" / "Anomaly"
    if norm_dir.exists() and anom_dir.exists():
        norm_imgs = _iter_images(norm_dir)
        anom_imgs = _iter_images(anom_dir)
        # Standard 90/10 deterministic normal split matching VisA 1cls protocol
        rng = random.Random(42)
        idxs = list(range(len(norm_imgs)))
        rng.shuffle(idxs)
        n_test_norm = max(10, int(round(0.10 * len(norm_imgs))))
        test_norm_set = set(idxs[:n_test_norm])

        train_good = [
            AnomalySample(p, None, 0, "normal")
            for i, p in enumerate(norm_imgs)
            if i not in test_norm_set
        ]
        test_samples = [
            AnomalySample(p, None, 0, "normal")
            for i, p in enumerate(norm_imgs)
            if i in test_norm_set
        ]
        for p in anom_imgs:
            mask_path = _find_mask(mask_dir, p)
            test_samples.append(AnomalySample(p, mask_path, 1, "anomaly"))
        return train_good, test_samples

    raise FileNotFoundError(
        f"VisA category '{category}' not found in MVTec, CSV, or Data/Images layout under {root}."
    )


def _build_synthetic_category(
    category: str, image_size: int = 224
) -> tuple[list[AnomalySample], list[AnomalySample]]:
    rng = np.random.default_rng(7 if category == "brushed_metal" else 19)
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32) / image_size

    def make_normal(brightness: float = 1.0, phase: float = 0.0) -> torch.Tensor:
        if category == "brushed_metal":
            base = 0.52 + 0.07 * np.sin(2.0 * np.pi * (xx * 18.0 + phase))
            grain = rng.normal(0.0, 0.015, size=(image_size, image_size)).astype(np.float32)
            r = np.clip((base + grain) * brightness, 0.0, 1.0)
            g = np.clip((base * 0.98 + grain) * brightness, 0.0, 1.0)
            b = np.clip((base * 1.02 + grain) * brightness, 0.0, 1.0)
        else:
            grid = 0.48 + 0.09 * np.sin(2.0 * np.pi * (xx * 12.0 + phase)) * np.cos(2.0 * np.pi * (yy * 12.0))
            grain = rng.normal(0.0, 0.015, size=(image_size, image_size)).astype(np.float32)
            r = np.clip((grid + grain) * brightness, 0.0, 1.0)
            g = np.clip((grid * 0.96 + grain) * brightness, 0.0, 1.0)
            b = np.clip((grid * 0.92 + grain) * brightness, 0.0, 1.0)
        return torch.from_numpy(np.stack([r, g, b], axis=0))

    train_samples = [
        AnomalySample(None, None, 0, "good", image_tensor=make_normal(1.0 + 0.03 * i, phase=0.05 * i))
        for i in range(6)
    ]

    test_samples: list[AnomalySample] = []
    for i, bright in enumerate([0.75, 0.9, 1.0, 1.15, 1.25, 0.82]):
        test_samples.append(
            AnomalySample(
                None, None, 0, "good",
                image_tensor=make_normal(bright, phase=0.04 * i),
                mask_tensor=torch.zeros((image_size, image_size), dtype=torch.uint8),
            )
        )

    for i, bright in enumerate([0.8, 1.0, 1.2, 0.85, 1.1, 0.95]):
        img = make_normal(bright, phase=0.03 * i).clone()
        mask = torch.zeros((image_size, image_size), dtype=torch.uint8)
        cx = int(image_size * (0.28 + 0.08 * i))
        cy = int(image_size * (0.30 + 0.07 * (i % 3)))
        length = max(24, image_size // 6)
        thickness = max(2, image_size // 96)
        for step in range(length):
            px = min(image_size - thickness - 1, cx + step)
            py = min(image_size - thickness - 1, cy + step // 2)
            img[:, py : py + thickness, px : px + thickness] = 0.05 if i % 2 == 0 else 0.97
            mask[py : py + thickness, px : px + thickness] = 1
        test_samples.append(AnomalySample(None, None, 1, "scratch", image_tensor=img, mask_tensor=mask))
    return train_samples, test_samples


def materialize_images(samples: Iterable[AnomalySample], image_size: int) -> torch.Tensor:
    tensors = []
    for s in samples:
        if s.image_tensor is not None:
            t = s.image_tensor
            if t.shape[-2:] != (image_size, image_size):
                t = torch.nn.functional.interpolate(
                    t.unsqueeze(0), size=(image_size, image_size), mode="bilinear", align_corners=False
                ).squeeze(0)
            tensors.append(t)
        elif s.image_path is not None:
            tensors.append(load_image_tensor(s.image_path, image_size))
        else:
            raise ValueError("AnomalySample has neither image_tensor nor image_path.")
    return torch.stack(tensors, dim=0)


def materialize_masks(samples: Iterable[AnomalySample], image_size: int) -> torch.Tensor:
    masks = []
    for s in samples:
        if s.mask_tensor is not None:
            m = s.mask_tensor
            if m.shape[-2:] != (image_size, image_size):
                m = torch.nn.functional.interpolate(
                    m.unsqueeze(0).unsqueeze(0).float(), size=(image_size, image_size), mode="nearest"
                ).squeeze(0).squeeze(0).to(torch.uint8)
            masks.append(m)
        else:
            masks.append(load_mask_tensor(s.mask_path, image_size))
    return torch.stack(masks, dim=0)