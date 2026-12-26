import numpy as np
import torch
from scipy import ndimage
from skimage.metrics import structural_similarity as sk_ssim

from kla_restore import NAFSR, degrade, warp_old_geometry, zoom_t
from kla_restore.losses import ssim_sk


def test_zoom_matrix_equals_scipy():
    x = np.random.RandomState(0).rand(256, 256).astype(np.float32)
    ref = ndimage.zoom(x.astype(np.float64), 0.5, order=3)
    out = zoom_t(torch.from_numpy(x)[None, None])[0, 0].numpy()
    assert np.abs(out - ref).max() < 1e-4


def test_ssim_equals_skimage():
    rs = np.random.RandomState(1)
    a = rs.rand(2, 1, 64, 64).astype(np.float32)
    b = np.clip(a + 0.1 * rs.randn(*a.shape), 0, 1).astype(np.float32)
    mine = ssim_sk(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    ref = [sk_ssim(b[i, 0].astype(np.float64), a[i, 0].astype(np.float64), data_range=1.0) for i in range(2)]
    assert np.abs(mine - np.array(ref)).max() < 1e-4


def test_warp_commutes_with_flips():
    x = torch.rand(1, 1, 256, 256)
    assert (warp_old_geometry(torch.flip(x, [-1])) - torch.flip(warp_old_geometry(x), [-1])).abs().max() < 1e-3
    assert (warp_old_geometry(x.transpose(-1, -2)) - warp_old_geometry(x).transpose(-1, -2)).abs().max() < 1e-3


def test_model_shapes():
    for arch in ('warp', 'two', 'plain'):
        m = NAFSR(arch, width=8, enc_blks=(1, 1, 1), mid_blks=1, dec_blks=(1, 1, 1)).eval()
        assert m(torch.rand(2, 1, 128, 128)).shape == (2, 1, 256, 256)


def test_degrade_statistics():
    gt = torch.ones(4, 1, 256, 256)
    y = degrade(gt, 0.2, generator=torch.Generator().manual_seed(0))
    assert y.shape == (4, 1, 128, 128)
    assert abs(float(y[..., 8:-8, 8:-8].mean()) - 1) < 0.01
