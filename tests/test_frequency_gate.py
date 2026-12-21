import torch

from wavemem.backbone import FrozenSpatialBackbone
from wavemem.config import BackboneConfig, GateConfig, WaveletConfig
from wavemem.frequency_gate import (
    AnalyticalMADGate,
    IdentityWaveletGate,
    MultiResFrequencyGate,
    calibrate_frequency_gate,
)
from wavemem.perturbations import IlluminationNoisePerturber
from wavemem.wavelet import MultiResWaveletExtractor


def test_mrfag_param_budget_and_calibration():
    torch.manual_seed(0)
    gate = MultiResFrequencyGate(hidden_dim=16)
    n_params = gate.count_parameters()
    assert 10_000 < n_params < 35_000

    backbone = FrozenSpatialBackbone(BackboneConfig(name="mock", pretrained=False), image_size=128)
    wavelet = MultiResWaveletExtractor(WaveletConfig())

    yy, xx = torch.meshgrid(torch.linspace(0, 1, 128), torch.linspace(0, 1, 128), indexing="ij")
    pattern = 0.5 + 0.2 * torch.sin(20 * xx) * torch.cos(14 * yy)
    support = pattern.unsqueeze(0).repeat(3, 1, 1).unsqueeze(0).repeat(2, 1, 1, 1)
    support = (support + 0.02 * torch.randn_like(support)).clamp(0, 1)

    spa, grid_hw = backbone(support)
    cfg = GateConfig(calibration_steps=25, views_per_step=2)
    report = calibrate_frequency_gate(gate, support, spa, wavelet, grid_hw, cfg, seed=0)

    assert report.final_loss < report.initial_loss
    mean_vals = list(report.mean_subband_gates.values())
    assert all(0.05 < v < 0.95 for v in mean_vals), f"Gate collapsed: {report.mean_subband_gates}"

    u = wavelet(support, grid_hw)
    freq, gates, energies = gate(u)
    assert freq.shape == (2, grid_hw[0] * grid_hw[1], 63)
    assert gates.shape == (2, grid_hw[0] * grid_hw[1], 7)
    assert energies.shape == (2, grid_hw[0] * grid_hw[1], 7)
    assert torch.all((gates > 0) & (gates < 1))


def test_analytical_and_identity_gates():
    torch.manual_seed(2)
    wavelet = MultiResWaveletExtractor(WaveletConfig())
    imgs = torch.rand(2, 3, 128, 128)
    clean_rep, pert = IlluminationNoisePerturber().sample_calibration_views(imgs, num_views=2)
    u_c = wavelet(clean_rep, (8, 8))
    u_p = wavelet(pert, (8, 8))

    ag = AnalyticalMADGate()
    rep = ag.fit_analytical(u_c, u_p)
    assert len(rep.mean_subband_gates) == 7
    f_a, g_a, _ = ag(u_c)
    assert f_a.shape == (4, 64, 63)
    assert torch.all((g_a >= 0.1) & (g_a <= 0.95))

    ig = IdentityWaveletGate()
    ig.fit_standardizer(u_c)
    f_i, g_i, _ = ig(u_c)
    assert f_i.shape == (4, 64, 63)
    assert torch.allclose(g_i, torch.ones_like(g_i))