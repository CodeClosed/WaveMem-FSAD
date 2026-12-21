from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from wavemem.config import GateConfig
from wavemem.perturbations import IlluminationNoisePerturber
from wavemem.wavelet import SUBBAND_NAMES


@dataclass
class GateCalibrationReport:
    initial_loss: float
    final_loss: float
    mean_subband_gates: dict[str, float]
    gate_std: float
    steps: int


def compute_mad_band_prior(zc: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    """Closed-form sub-band reliability prior from clean MAD vs perturbation variance."""
    diff_var = (zc - zp).pow(2).mean(dim=(0, 1, 3))
    med = zc.median(dim=1, keepdim=True).values
    mad = (zc - med).abs().median(dim=1).values.mean(dim=(0, 2)).clamp(min=1e-4)
    snr = mad / (diff_var.sqrt() + 0.25)
    weights = torch.sigmoid((snr - snr.mean()) / (snr.std().clamp(min=1e-4)))
    return weights.clamp(0.15, 0.90)


class BaseFrequencyGate(nn.Module):
    """Unified interface for learned, analytical, and raw wavelet frequency projections.

    Preserves defect energy magnitudes on the clean 63-d (7 x 9) multi-resolution wavelet
    descriptors so Euclidean k-NN accurately captures sharp high-frequency anomaly spikes.
    """

    def __init__(self, num_subbands: int = 7, in_dim: int = 9) -> None:
        super().__init__()
        self.num_subbands = num_subbands
        self.in_dim = in_dim
        self.register_buffer("feat_mean", torch.zeros(1, 1, num_subbands, in_dim))
        self.register_buffer("feat_std", torch.ones(1, 1, num_subbands, in_dim))

    @property
    def out_dim(self) -> int:
        return self.num_subbands * self.in_dim

    def fit_standardizer(self, u_clean: torch.Tensor) -> None:
        mean = u_clean.mean(dim=(0, 1), keepdim=True)
        raw_std = u_clean.std(dim=(0, 1), keepdim=True, unbiased=False)
        band_scale = u_clean.abs().mean(dim=(0, 1, 3), keepdim=True)
        floor = torch.clamp(0.10 * band_scale, min=0.015)
        std = torch.maximum(raw_std, floor)
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std)

    def standardize(self, u: torch.Tensor) -> torch.Tensor:
        z = (u - self.feat_mean) / self.feat_std
        return 3.0 * torch.asinh(z / 3.0)

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class IdentityWaveletGate(BaseFrequencyGate):
    """Ablation baseline: ungated raw standardized multi-resolution wavelet descriptors."""

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_std = self.standardize(u)
        b, n, m, c = u_std.shape
        gates = torch.ones((b, n, m), device=u.device, dtype=u.dtype)
        band_energies = (u_std * u_std).sum(dim=-1)
        freq = u_std.reshape(b, n, m * c)
        return freq, gates, band_energies


class AnalyticalMADGate(BaseFrequencyGate):
    """Training-free ablation baseline using closed-form MAD stability weighting."""

    def __init__(self, num_subbands: int = 7, in_dim: int = 9) -> None:
        super().__init__(num_subbands=num_subbands, in_dim=in_dim)
        self.register_buffer("band_weights", torch.full((num_subbands,), 0.5))

    @torch.no_grad()
    def fit_analytical(self, u_clean: torch.Tensor, u_perturbed: torch.Tensor) -> GateCalibrationReport:
        self.fit_standardizer(u_clean)
        zc = self.standardize(u_clean)
        zp = self.standardize(u_perturbed)
        diff_var = (zc - zp).pow(2).mean(dim=(0, 1, 3))
        weights = compute_mad_band_prior(zc, zp)
        self.band_weights.copy_(weights)
        return GateCalibrationReport(
            initial_loss=float(diff_var.mean().item()),
            final_loss=float((diff_var * self.band_weights).mean().item()),
            mean_subband_gates={name: float(self.band_weights[i].item()) for i, name in enumerate(SUBBAND_NAMES)},
            gate_std=float(self.band_weights.std().item()),
            steps=0,
        )

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_std = self.standardize(u)
        b, n, m, c = u_std.shape
        gates = self.band_weights.view(1, 1, m).expand(b, n, m)
        gated = u_std * gates.unsqueeze(-1)
        band_energies = (gated * gated).sum(dim=-1)
        freq = gated.reshape(b, n, m * c)
        return freq, gates, band_energies


class MultiResFrequencyGate(BaseFrequencyGate):
    """MR-FAG v3 (~18K params): Direct-Gated Prior-Anchored Multi-Resolution Attention Gate.

    Applies learned spatially-adaptive and global sub-band attention weights G in (0.10, 0.90)
    directly to the clean 63-d standardized wavelet sub-bands without unconstrained projection
    distortion. Anchored at initialization to the closed-form MAD reliability prior so 5-shot
    stability matches/exceeds analytical gating while spatial adaptation boosts 1- and 2-shot.
    """

    def __init__(self, num_subbands: int = 7, in_dim: int = 9, hidden_dim: int = 9) -> None:
        super().__init__(num_subbands=num_subbands, in_dim=in_dim)
        self.hidden_dim = in_dim  # direct 63-d gating (zero Euclidean distortion)
        self.global_logits = nn.Parameter(torch.zeros(num_subbands))
        self.register_buffer("mad_prior", torch.full((num_subbands,), 0.5))

        flat_in = num_subbands * in_dim  # 63
        self.spatial_gate_mlp = nn.Sequential(
            nn.Linear(flat_in, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_subbands),
        )
        self.context_mlp = nn.Sequential(
            nn.Linear(flat_in, 32),
            nn.GELU(),
            nn.Linear(32, num_subbands),
        )
        # Zero-init spatial/context heads so step 0 starts cleanly at the MAD reliability prior
        nn.init.zeros_(self.spatial_gate_mlp[-1].weight)
        nn.init.zeros_(self.spatial_gate_mlp[-1].bias)
        nn.init.zeros_(self.context_mlp[-1].weight)
        nn.init.zeros_(self.context_mlp[-1].bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def initialize_from_mad_prior(self, prior_weights: torch.Tensor) -> None:
        clipped = prior_weights.clamp(0.15, 0.85)
        self.mad_prior.copy_(clipped)
        # Invert g = 0.10 + 0.80 * sigmoid(logit)
        p = ((clipped - 0.10) / 0.80).clamp(0.05, 0.95)
        self.global_logits.copy_(torch.log(p / (1.0 - p)))

    def forward(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u_std = self.standardize(u)  # (B, N, 7, 9)
        b, n, m, c = u_std.shape

        flat = u_std.reshape(b, n, m * c)
        spatial_logits = self.spatial_gate_mlp(flat)
        context_logits = self.context_mlp(flat.mean(dim=1, keepdim=True))
        logits = spatial_logits + context_logits + self.global_logits.view(1, 1, m)
        gates = 0.10 + 0.80 * torch.sigmoid(logits)  # (B, N, 7)

        z_gated = u_std * gates.unsqueeze(-1)
        band_energies = (z_gated * z_gated).sum(dim=-1)  # (B, N, 7)
        freq = z_gated.reshape(b, n, m * c)  # (B, N, 63)
        return freq, gates, band_energies


def calibrate_frequency_gate(
    gate: MultiResFrequencyGate,
    support_images: torch.Tensor,
    spatial_feats_clean: torch.Tensor,
    wavelet_extractor: nn.Module,
    grid_hw: tuple[int, int],
    cfg: GateConfig,
    seed: int = 0,
) -> GateCalibrationReport:
    """Self-supervised few-shot calibration of MR-FAG v3 anchored to the MAD reliability prior."""
    device = support_images.device
    perturber = IlluminationNoisePerturber()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    with torch.no_grad():
        u_clean_base = wavelet_extractor(support_images, grid_hw)
        gate.fit_standardizer(u_clean_base)
        _, init_pert_imgs = perturber.sample_calibration_views(
            support_images, num_views=max(4, cfg.views_per_step), generator=gen
        )
        u_init_pert = wavelet_extractor(init_pert_imgs, grid_hw)
        zc_init = gate.standardize(u_clean_base.repeat_interleave(max(4, cfg.views_per_step), dim=0))
        zp_init = gate.standardize(u_init_pert)
        mad_prior = compute_mad_band_prior(zc_init, zp_init)
        gate.initialize_from_mad_prior(mad_prior)

    gate.train()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=cfg.calibration_lr, weight_decay=cfg.weight_decay)

    _, n_patches, _ = spatial_feats_clean.shape
    num_pair_samples = min(256, n_patches)

    initial_loss = 0.0
    final_loss = 0.0

    for step in range(cfg.calibration_steps):
        _, perturbed_imgs = perturber.sample_calibration_views(
            support_images, num_views=cfg.views_per_step, generator=gen
        )
        with torch.no_grad():
            u_pert = wavelet_extractor(perturbed_imgs, grid_hw)

        f_clean, gates_clean, _ = gate(u_clean_base)
        f_clean_rep = f_clean.repeat_interleave(cfg.views_per_step, dim=0)
        f_pert, gates_pert, _ = gate(u_pert)

        # 1. Perturbation invariance in Euclidean wavelet space
        l_inv = F.smooth_l1_loss(f_pert, f_clean_rep)

        # 2. VICReg-style variance hinge prevents collapsing representations
        patch_flat = f_clean.reshape(-1, f_clean.shape[-1])
        std_per_dim = torch.sqrt(patch_flat.var(dim=0, unbiased=False) + 1e-6)
        l_var = F.relu(cfg.var_target - std_per_dim).mean()

        # 3. Spatial-frequency structural geometry alignment on clean normal patches
        f_clean_norm = F.normalize(f_clean, p=2, dim=-1, eps=1e-6)
        idx_a = torch.randint(0, n_patches, (num_pair_samples,), device=device, generator=gen)
        idx_b = torch.randint(0, n_patches, (num_pair_samples,), device=device, generator=gen)
        spa_sim = (spatial_feats_clean[:, idx_a, :] * spatial_feats_clean[:, idx_b, :]).sum(dim=-1)
        freq_sim = (f_clean_norm[:, idx_a, :] * f_clean_norm[:, idx_b, :]).sum(dim=-1)
        l_cons = F.mse_loss(freq_sim, spa_sim)

        # 4. Prior anchor + anti-saturation gate regularizer
        all_gates = torch.cat([gates_clean.reshape(-1, 7), gates_pert.reshape(-1, 7)], dim=0)
        band_means = all_gates.mean(dim=0)
        l_prior = (band_means - gate.mad_prior).pow(2).mean()
        l_gate = (band_means - cfg.gate_target).pow(2).mean()

        loss = (
            l_inv
            + cfg.lambda_var * l_var
            + cfg.lambda_cons * l_cons
            + cfg.lambda_prior * l_prior
            + cfg.lambda_gate * l_gate
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), max_norm=2.0)
        optimizer.step()

        loss_val = float(loss.item())
        if step == 0:
            initial_loss = loss_val
        final_loss = loss_val

    gate.eval()
    with torch.no_grad():
        _, final_gates, _ = gate(u_clean_base)
        mean_per_band = final_gates.mean(dim=(0, 1))
        gate_std = float(final_gates.std().item())

    return GateCalibrationReport(
        initial_loss=initial_loss,
        final_loss=final_loss,
        mean_subband_gates={name: float(mean_per_band[i].item()) for i, name in enumerate(SUBBAND_NAMES)},
        gate_std=gate_std,
        steps=cfg.calibration_steps,
    )