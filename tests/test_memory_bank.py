import torch

from wavemem.config import MemoryConfig
from wavemem.memory_bank import SpectralEntropyMemoryBank, compute_spectral_entropy


def test_spectral_entropy_bounds():
    uniform = torch.ones(4, 7)
    peaked = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    h_u = compute_spectral_entropy(uniform)
    h_p = compute_spectral_entropy(peaked)
    assert torch.allclose(h_u, torch.ones_like(h_u), atol=1e-4)
    assert h_p.item() < 1e-4


def test_se_coreset_compression_and_fp16():
    torch.manual_seed(0)
    spa = torch.randn(500, 128)
    freq = torch.randn(500, 64)
    energies = torch.rand(500, 7)

    bank_fp16 = SpectralEntropyMemoryBank(MemoryConfig(strategy="se_coreset", coreset_ratio=0.2, min_patches=50, fp16=True))
    stats16 = bank_fp16.build(spa, freq, energies, seed=0)
    assert int(stats16["retained_patches"]) == 100

    bank_fp32 = SpectralEntropyMemoryBank(MemoryConfig(strategy="se_coreset", coreset_ratio=0.2, min_patches=50, fp16=False))
    stats32 = bank_fp32.build(spa, freq, energies, seed=0)
    assert abs(stats16["memory_mb"] * 2.0 - stats32["memory_mb"]) < 1e-5

    # Exact bank patch should have near-zero top-1 distance
    bank_fp32.cfg.knn_k = 1
    d_spa, d_freq = bank_fp32.query(bank_fp32.spatial_bank[:5], bank_fp32.freq_bank[:5])
    assert d_spa.max().item() < 1e-4
    assert d_freq is not None and d_freq.max().item() < 1e-4


def test_all_memory_strategies_run():
    torch.manual_seed(3)
    spa = torch.randn(200, 64)
    freq = torch.randn(200, 32)
    energies = torch.rand(200, 7)
    for strat in ("se_coreset", "kcenter", "random", "full"):
        bank = SpectralEntropyMemoryBank(MemoryConfig(strategy=strat, coreset_ratio=0.25, min_patches=32))
        stats = bank.build(spa, freq, energies)
        assert stats["retained_patches"] >= 32
        d_s, d_f = bank.query(spa[:10], freq[:10])
        assert d_s.shape == (10,) and d_f is not None and d_f.shape == (10,)

def test_structural_saliency_prefers_edges_over_white_noise():
    from wavemem.memory_bank import compute_structural_saliency

    # Patch 0: flat isotropic white noise across all 7 bands (high entropy -> low saliency)
    # Patch 1: strong directional vertical edge concentrated in HL1/HL2 (high negentropy + high HF -> high saliency)
    energies = torch.tensor([
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [0.05, 0.05, 3.0, 0.05, 0.05, 4.0, 0.05],
    ])
    sal = compute_structural_saliency(energies)
    assert sal[1].item() > sal[0].item() + 0.4
