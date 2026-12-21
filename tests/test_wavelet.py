import torch

from wavemem.config import WaveletConfig
from wavemem.wavelet import DWT2D, MultiResWaveletExtractor, local_contrast_normalize, rgb_to_ycbcr


def test_haar_dwt_parseval_energy_conservation():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 64)
    dwt = DWT2D("haar")
    ll, lh, hl, hh = dwt(x)
    assert ll.shape == (2, 3, 32, 32)
    e_in = (x * x).sum()
    e_out = (ll * ll + lh * lh + hl * hl + hh * hh).sum()
    assert torch.allclose(e_in, e_out, rtol=1e-4, atol=1e-4)


def test_db2_dwt_shape_and_finite():
    x = torch.rand(1, 3, 224, 224)
    ext = MultiResWaveletExtractor(WaveletConfig(wavelet_type="db2"))
    out = ext(x, grid_hw=(16, 16))
    assert out.shape == (1, 256, 7, 9)
    assert torch.isfinite(out).all()


def test_ll2_local_contrast_norm_illumination_invariance():
    torch.manual_seed(1)
    base = torch.rand(1, 3, 64, 64) * 0.4 + 0.2
    bright = base * 1.45 + 0.12
    n1 = local_contrast_normalize(base, kernel_size=5, eps=1e-6)
    n2 = local_contrast_normalize(bright, kernel_size=5, eps=1e-6)
    # Positive affine transformation should remain nearly invariant after LCN
    assert torch.allclose(n1, n2, atol=2e-2)


def test_ycbcr_and_multires_extractor_448():
    x = torch.rand(2, 3, 448, 448)
    ycc = rgb_to_ycbcr(x)
    assert ycc.shape == x.shape
    ext = MultiResWaveletExtractor(WaveletConfig(wavelet_type="haar", levels=2, use_ycbcr=True))
    u = ext(x, grid_hw=(32, 32))
    assert u.shape == (2, 1024, 7, 9)
    assert torch.isfinite(u).all()