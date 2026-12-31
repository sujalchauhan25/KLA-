"""GSDRNet (Grayscale Speckle Denoising and Restoration Network): a NAFNet U-Net for
2x speckle-denoising super-resolution, with a geometry-correct output warp.

`NAFSR` is the original class name and is kept as an alias so existing weights and notebooks keep working.
"""
import torch
import torch.nn as nn

from .geometry import up_old, up_true, warp_old_geometry


class LayerNorm2d(nn.Module):
    """Normalises each pixel's channel vector (as in NAFNet)."""
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        return nn.functional.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), self.weight, self.bias,
                                        self.eps).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)      # depthwise 3x3
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))  # simplified channel attention
        self.conv3 = nn.Conv2d(c, c, 1)
        self.conv4, self.conv5 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.sg = SimpleGate()
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, inp):
        x = self.sg(self.conv2(self.conv1(self.norm1(inp))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma


class NAFSR(nn.Module):
    """arch: 'warp' (recommended) | 'two' (denoise at LR, then upsample + refine) | 'plain' (old geometry)."""

    def __init__(self, arch='warp', width=48, enc_blks=(2, 2, 4), mid_blks=8, dec_blks=(2, 2, 2), refine_ch=32):
        super().__init__()
        assert arch in ('warp', 'two', 'plain'), arch
        self.arch = arch
        self.intro = nn.Conv2d(1, width, 3, padding=1)
        self.encoders, self.downs, self.ups, self.decoders = (nn.ModuleList() for _ in range(4))
        c = width
        for n in enc_blks:
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, stride=2))
            c *= 2
        self.middle = nn.Sequential(*[NAFBlock(c) for _ in range(mid_blks)])
        for n in dec_blks:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
        if arch == 'two':
            self.lr_head = nn.Conv2d(width, 1, 3, padding=1)
            self.reduce = nn.Conv2d(width, refine_ch // 2, 1)
            self.refine = nn.Sequential(
                nn.Conv2d(1 + refine_ch // 2, refine_ch, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(refine_ch, refine_ch, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(refine_ch, 1, 3, padding=1))
        else:
            self.head = nn.Sequential(
                nn.Conv2d(width, width * 4, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(width, width, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(width, 1, 3, padding=1))
        self.multiple = 2 ** len(enc_blks)       # input H, W must be divisible by this

    def features(self, y):
        x = self.intro(y)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for up, dec, s in zip(self.ups, self.decoders, skips[::-1]):
            x = dec(up(x) + s)
        return x

    def forward(self, y, return_parts=False):
        x = self.features(y)
        if self.arch == 'two':
            clean_lr = y + self.lr_head(x)
            base = up_true(clean_lr)
            corr = self.refine(torch.cat([base, up_true(self.reduce(x))], 1))
            extra = clean_lr
        else:
            base, corr, extra = up_old(y), self.head(x), None
            if self.arch == 'warp':          # warp is linear: warping each part == warping the sum
                base, corr = warp_old_geometry(base), warp_old_geometry(corr)
        out = base + corr
        if return_parts:
            return out, base, corr, extra
        if self.arch == 'two' and self.training:
            return out, extra
        return out


GSDRNet = NAFSR


def build_model(cfg: dict) -> NAFSR:
    return NAFSR(cfg.get('arch', 'warp'), cfg.get('width', 48), tuple(cfg.get('enc_blks', (2, 2, 4))),
                 cfg.get('mid_blks', 8), tuple(cfg.get('dec_blks', (2, 2, 2))))
