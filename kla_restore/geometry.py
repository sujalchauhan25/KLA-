"""Degradation operator and resampling geometry.

The dataset's noisy inputs were made as  noisy = scipy.ndimage.zoom(clean * speckle, 0.5, order=3).
That zoom is linear and separable, so it equals  A @ x @ A.T  for one fixed matrix A.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

_A_NP = {}
_A_DEV = {}
_WARP = {}


def zoom_matrix(n_hr: int = 256) -> np.ndarray:
    """(n_hr/2, n_hr) matrix A with  A @ x @ A.T == scipy.ndimage.zoom(x, 0.5, order=3)."""
    if n_hr not in _A_NP:
        _A_NP[n_hr] = ndimage.zoom(np.eye(n_hr), (0.5, 1.0), order=3)
    return _A_NP[n_hr]


def zoom_t(x: torch.Tensor) -> torch.Tensor:
    """Exact zoom(x, 0.5, order=3) for a batch (B, C, H, W) -> (B, C, H/2, W/2). Square images."""
    key = (x.shape[-1], x.device, x.dtype)
    if key not in _A_DEV:
        _A_DEV[key] = torch.tensor(zoom_matrix(x.shape[-1]), dtype=x.dtype, device=x.device)
    A = _A_DEV[key]
    return A @ x @ A.T


def up_old(y: torch.Tensor) -> torch.Tensor:
    """2x bicubic in the 'old' geometry (align_corners=False), consistent with PixelShuffle."""
    return F.interpolate(y, scale_factor=2, mode='bicubic', align_corners=False)


def up_true(y: torch.Tensor) -> torch.Tensor:
    """2x bicubic in the true (corner-aligned) geometry of the dataset."""
    return F.interpolate(y, size=(2 * y.shape[-2], 2 * y.shape[-1]), mode='bicubic', align_corners=True)


def warp_old_geometry(x: torch.Tensor) -> torch.Tensor:
    """Resample an output made in the old geometry onto the true target grid.

    Old geometry: output pixel p <-> input coordinate (p + 0.5)/2 - 0.5.
    True geometry: target pixel P <-> input coordinate P (h-1)/(2h-1).
    Equal when p = P * 2(h-1)/(2h-1) + 0.5   (P * 254/255 + 0.5 for 128 -> 256).
    """
    H, W = x.shape[-2:]
    key = (H, W, x.device, x.dtype)
    if key not in _WARP:
        def axis(n):
            h = n // 2
            p = torch.arange(n, dtype=torch.float64) * 2 * (h - 1) / (2 * h - 1) + 0.5
            return (p / (n - 1) * 2 - 1).to(x.dtype)
        gy, gx = torch.meshgrid(axis(H), axis(W), indexing='ij')
        _WARP[key] = torch.stack([gx, gy], -1)[None].to(x.device)
    grid = _WARP[key].expand(x.shape[0], -1, -1, -1)
    return F.grid_sample(x, grid, mode='bicubic', padding_mode='border', align_corners=True)


def d4(x: torch.Tensor, k: int) -> torch.Tensor:
    """k in 0..7: the 8 symmetries of a square (4 rotations x optional mirror)."""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


def d4_inv(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, -(k % 4), dims=(-2, -1))


def degrade(gt: torch.Tensor, speckle_std, generator=None) -> torch.Tensor:
    """Synthetic noisy input from clean (B,1,H,W): zoom(gt * gamma speckle). speckle_std: float or (B,) tensor."""
    std = torch.as_tensor(speckle_std, dtype=gt.dtype, device=gt.device).reshape(-1, 1, 1, 1)
    alpha = (1 / std ** 2).expand(gt.shape[0], *gt.shape[1:]).contiguous()
    if generator is None:
        speckle = torch.distributions.Gamma(alpha, alpha).sample()
    else:   # torch.distributions has no generator argument: use torch._standard_gamma
        speckle = torch._standard_gamma(alpha, generator=generator) / alpha
    return zoom_t(gt * speckle)
