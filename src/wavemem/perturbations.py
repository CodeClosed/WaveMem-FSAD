from __future__ import annotations

import math
import torch


def _rand_uniform(low: float, high: float, shape: tuple[int, ...], device: torch.device, generator: torch.Generator | None) -> torch.Tensor:
    u = torch.rand(shape, device=device, generator=generator)
    return low + (high - low) * u


def apply_vignette(images: torch.Tensor, strength: torch.Tensor, cx: torch.Tensor, cy: torch.Tensor) -> torch.Tensor:
    """Apply smooth non-uniform spatial illumination field to (B, 3, H, W) images in [0, 1]."""
    b, _, h, w = images.shape
    device = images.device
    ys = torch.linspace(-1.0, 1.0, h, device=device).view(1, 1, h, 1)
    xs = torch.linspace(-1.0, 1.0, w, device=device).view(1, 1, 1, w)
    dist_sq = (xs - cx.view(b, 1, 1, 1)) ** 2 + (ys - cy.view(b, 1, 1, 1)) ** 2
    field = torch.clamp(1.0 + strength.view(b, 1, 1, 1) * (dist_sq - 0.5), min=0.35, max=1.65)
    return torch.clamp(images * field, 0.0, 1.0)


def apply_impulse_noise(images: torch.Tensor, prob: float | torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Apply salt-and-pepper impulse noise to (B, 3, H, W) tensor."""
    b, _, h, w = images.shape
    device = images.device
    if isinstance(prob, (int, float)):
        if prob <= 0.0:
            return images
        p = torch.full((b, 1, 1, 1), float(prob), device=device)
    else:
        p = prob.view(b, 1, 1, 1).to(device)
    u = torch.rand((b, 1, h, w), device=device, generator=generator)
    out = images.clone()
    salt_mask = (u < (p * 0.5)).expand_as(out)
    pepper_mask = ((u >= (p * 0.5)) & (u < p)).expand_as(out)
    out[salt_mask] = 1.0
    out[pepper_mask] = 0.0
    return out


class IlluminationNoisePerturber:
    """Generates illumination and sensor-noise perturbations without synthetic defect bias."""

    def __init__(
        self,
        gamma_range: tuple[float, float] = (0.55, 1.75),
        contrast_range: tuple[float, float] = (0.75, 1.30),
        vignette_range: tuple[float, float] = (-0.40, 0.40),
        gaussian_std_max: float = 0.05,
        impulse_prob_max: float = 0.02,
    ) -> None:
        self.gamma_range = gamma_range
        self.contrast_range = contrast_range
        self.vignette_range = vignette_range
        self.gaussian_std_max = gaussian_std_max
        self.impulse_prob_max = impulse_prob_max

    def sample_calibration_views(
        self,
        images: torch.Tensor,
        num_views: int = 4,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (clean_repeated, perturbed) pairs of shape (B * num_views, 3, H, W)."""
        clean_rep = images.repeat_interleave(num_views, dim=0)
        b_tot = clean_rep.shape[0]
        device = clean_rep.device

        # 1. Gamma & contrast shift
        gamma = _rand_uniform(self.gamma_range[0], self.gamma_range[1], (b_tot, 1, 1, 1), device, generator)
        contrast = _rand_uniform(self.contrast_range[0], self.contrast_range[1], (b_tot, 1, 1, 1), device, generator)
        x = torch.clamp(clean_rep, 1e-4, 1.0).pow(gamma)
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = torch.clamp((x - mean) * contrast + mean, 0.0, 1.0)

        # 2. Smooth non-uniform vignette lighting
        strength = _rand_uniform(self.vignette_range[0], self.vignette_range[1], (b_tot,), device, generator)
        cx = _rand_uniform(-0.6, 0.6, (b_tot,), device, generator)
        cy = _rand_uniform(-0.6, 0.6, (b_tot,), device, generator)
        x = apply_vignette(x, strength, cx, cy)

        # 3. Gaussian sensor noise
        sigma = _rand_uniform(0.0, self.gaussian_std_max, (b_tot, 1, 1, 1), device, generator)
        noise = torch.randn(x.shape, device=device, generator=generator) * sigma
        x = torch.clamp(x + noise, 0.0, 1.0)

        # 4. Sparse impulse noise (applied to half of views)
        p = _rand_uniform(0.0, self.impulse_prob_max, (b_tot,), device, generator)
        apply_mask = (torch.rand((b_tot,), device=device, generator=generator) > 0.5).float()
        x = apply_impulse_noise(x, p * apply_mask, generator=generator)
        return clean_rep, x


def apply_stress_corruption(
    images: torch.Tensor,
    corruption: str,
    seed: int = 42,
) -> torch.Tensor:
    """Deterministic test-time corruptions for Table 3 robustness evaluation."""
    name = corruption.lower()
    if name in ("clean", "none"):
        return images
    b = images.shape[0]
    device = images.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if name == "gamma_dark":
        return torch.clamp(images, 1e-4, 1.0).pow(1.8)
    if name == "gamma_bright":
        return torch.clamp(images, 1e-4, 1.0).pow(0.55)
    if name == "vignette":
        strength = torch.full((b,), -0.55, device=device)
        cx = torch.full((b,), 0.25, device=device)
        cy = torch.full((b,), -0.25, device=device)
        return apply_vignette(images, strength, cx, cy)
    if name == "gaussian_low":
        return torch.clamp(images + torch.randn(images.shape, device=device, generator=gen) * 0.03, 0.0, 1.0)
    if name == "gaussian_high":
        return torch.clamp(images + torch.randn(images.shape, device=device, generator=gen) * 0.06, 0.0, 1.0)
    if name == "impulse_low":
        return apply_impulse_noise(images, 0.02, generator=gen)
    if name == "impulse_high":
        return apply_impulse_noise(images, 0.05, generator=gen)
    if name == "mixed_lighting_noise":
        x = torch.clamp(images, 1e-4, 1.0).pow(1.5)
        strength = torch.full((b,), -0.45, device=device)
        cx = torch.full((b,), -0.3, device=device)
        cy = torch.full((b,), 0.3, device=device)
        x = apply_vignette(x, strength, cx, cy)
        x = torch.clamp(x + torch.randn(x.shape, device=device, generator=gen) * 0.035, 0.0, 1.0)
        return apply_impulse_noise(x, 0.015, generator=gen)
    raise ValueError(f"Unknown corruption '{corruption}'")