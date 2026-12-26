"""Inference: load a trained model and restore noisy 128 px images to clean 256 px ones."""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import d4, d4_inv
from .model import build_model


def predict(model, y, tta=False, stretch=False, amp=False, input_clip=(-0.1, 2.0)):
    """Batch (B,1,h,w) on the model's device -> (B,1,2h,2w) in [0, 1]."""
    y = y.clamp(*input_clip)
    ks = range(8) if tta else [0]
    acc = 0
    with torch.no_grad():
        for k in ks:
            with torch.autocast(y.device.type, enabled=amp):
                o = model(d4(y, k)).float()
            acc = acc + d4_inv(o, k)
    out = acc / len(ks)
    if stretch:
        lo = out.amin(dim=(1, 2, 3), keepdim=True)
        hi = out.amax(dim=(1, 2, 3), keepdim=True)
        out = (out - lo) / (hi - lo).clamp(min=1e-6)
    return out.clamp(0, 1)


class Restorer:
    """Restorer('model_dir')  where model_dir holds model.pth (EMA weights) and config.json."""

    def __init__(self, model_dir, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        cfg = json.load(open(os.path.join(model_dir, 'config.json')))
        self.cfg = cfg
        self.model = build_model(cfg).to(self.device).eval()
        state = torch.load(os.path.join(model_dir, 'model.pth'), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.tta = bool(cfg.get('tta', False))
        self.stretch = bool(cfg.get('stretch', False))

    def __call__(self, noisy: np.ndarray, tta=None) -> np.ndarray:
        """noisy: 2-D float array (ideally 128x128, values ~[0, 1.3]). Returns a 2x larger float32 array."""
        a = np.asarray(noisy, dtype=np.float32)
        if a.ndim != 2:
            raise ValueError(f"expected a 2-D grayscale array, got shape {a.shape}")
        h, w = a.shape
        m = self.model.multiple
        ph, pw = (-h) % m, (-w) % m
        y = torch.from_numpy(a)[None, None].to(self.device)
        if ph or pw:   # reflect-pad to a multiple of 8; the geometry is exact only for unpadded inputs
            y = F.pad(y, (0, pw, 0, ph), mode='reflect')
        out = predict(self.model, y, self.tta if tta is None else tta, self.stretch,
                      amp=self.device.type == 'cuda', input_clip=tuple(self.cfg.get('input_clip', (-0.1, 2.0))))
        return out[0, 0, :2 * h, :2 * w].cpu().numpy()
