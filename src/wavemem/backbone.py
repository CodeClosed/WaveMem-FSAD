from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from wavemem.config import BackboneConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _DeterministicMockBackbone(nn.Module):
    """Fast deterministic multi-scale conv patch backbone for CPU unit tests."""

    def __init__(self, patch_size: int = 16, embed_dim: int = 48) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        gen = torch.Generator().manual_seed(12345)
        self.stem = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.mid = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False)
        self.deep = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.stem.weight.copy_(torch.randn(self.stem.weight.shape, generator=gen) * 0.15)
            self.mid.weight.copy_(torch.randn(self.mid.weight.shape, generator=gen) * 0.15)
            self.deep.weight.copy_(torch.randn(self.deep.weight.shape, generator=gen) * 0.15)

    def forward_layers(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True).clamp(min=0.05))
        f1 = F.gelu(self.stem(x))
        f2 = F.gelu(self.mid(f1)) + f1
        f3 = F.gelu(self.deep(f2)) + f2
        return [f1, f2, f3]


class FrozenSpatialBackbone(nn.Module):
    """Frozen multi-layer spatial patch extractor supporting timm ViTs (DINOv2), CNNs, and mock."""

    def __init__(self, cfg: BackboneConfig, image_size: int = 448) -> None:
        super().__init__()
        self.cfg = cfg
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1))

        self.kind: str = "mock"
        self._out_dim: int = 0

        if cfg.name.lower() == "mock":
            self.kind = "mock"
            self.model = _DeterministicMockBackbone(patch_size=16, embed_dim=48)
            self._out_dim = 48 * 3
        else:
            import timm

            if "vit" in cfg.name.lower() or "dino" in cfg.name.lower():
                self.kind = "vit"
                create_kwargs = {
                    "pretrained": cfg.pretrained,
                    "num_classes": 0,
                    "dynamic_img_size": True,
                }
                try:
                    self.model = timm.create_model(cfg.name, **create_kwargs)
                except TypeError:
                    create_kwargs.pop("dynamic_img_size", None)
                    create_kwargs["img_size"] = image_size
                    self.model = timm.create_model(cfg.name, **create_kwargs)
                embed_dim = int(getattr(self.model, "embed_dim", getattr(self.model, "num_features", 384)))
                self._out_dim = embed_dim * len(cfg.layers)
            else:
                self.kind = "cnn"
                self.model = timm.create_model(
                    cfg.name,
                    pretrained=cfg.pretrained,
                    features_only=True,
                    out_indices=tuple(cfg.layers),
                )
                channels = self.model.feature_info.channels()
                self._out_dim = int(sum(channels))

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def out_dim(self) -> int:
        return self._out_dim

    def train(self, mode: bool = True) -> "FrozenSpatialBackbone":
        # Always keep frozen backbone in eval mode (no BN/dropout drift)
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def _extract_raw_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.kind == "mock":
            return self.model.forward_layers(x)

        if self.kind == "vit":
            # Convert 1-indexed layer indices in config (e.g. [4, 8, 12]) to 0-indexed block indices
            num_blocks = len(self.model.blocks)
            zero_indices = [min(max(idx - 1, 0), num_blocks - 1) for idx in self.cfg.layers]
            if hasattr(self.model, "forward_intermediates"):
                maps = self.model.forward_intermediates(
                    x,
                    indices=zero_indices,
                    return_prefix_tokens=False,
                    output_fmt="NCHW",
                    intermediates_only=True,
                )
                return list(maps)
            # Manual fallback for older timm versions
            feats: list[torch.Tensor] = []
            tokens = self.model.patch_embed(x)
            tokens = self.model._pos_embed(tokens)
            tokens = self.model.patch_drop(tokens)
            tokens = self.model.norm_pre(tokens)
            prefix = getattr(self.model, "num_prefix_tokens", 1)
            for block_idx, blk in enumerate(self.model.blocks):
                tokens = blk(tokens)
                if block_idx in zero_indices:
                    patch_tokens = tokens[:, prefix:, :]
                    b, n, c = patch_tokens.shape
                    side = int(math.isqrt(n))
                    feats.append(patch_tokens.transpose(1, 2).reshape(b, c, side, side))
            return feats

        # CNN features_only
        return list(self.model(x))

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """Return spatial patch features (B, N, D_s) and spatial grid (h, w)."""
        x = (images - self.mean) / self.std
        if x.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                layer_maps = [m.float() for m in self._extract_raw_maps(x)]
        else:
            layer_maps = self._extract_raw_maps(x)

        target_h = max(m.shape[-2] for m in layer_maps)
        target_w = max(m.shape[-1] for m in layer_maps)
        aligned: list[torch.Tensor] = []
        for m in layer_maps:
            if m.shape[-2:] != (target_h, target_w):
                m = F.interpolate(m, size=(target_h, target_w), mode="bilinear", align_corners=False)
            m = F.normalize(m, p=2, dim=1, eps=1e-6)
            aligned.append(m)

        fused = torch.cat(aligned, dim=1)  # (B, D_s, h, w)
        if self.cfg.instance_center:
            fused = fused - fused.mean(dim=(2, 3), keepdim=True)

        k = int(self.cfg.spatial_pool_kernel)
        if k > 1:
            pad = k // 2
            fused = F.avg_pool2d(F.pad(fused, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)

        fused = F.normalize(fused, p=2, dim=1, eps=1e-6)
        b, d, h, w = fused.shape
        tokens = fused.permute(0, 2, 3, 1).reshape(b, h * w, d)
        return tokens, (h, w)