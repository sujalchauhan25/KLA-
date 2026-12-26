"""Finding the data, the fixed split, loading, noise calibration and the GPU batcher."""
import json
import math
import os
import random

import numpy as np
import torch

from .geometry import d4, degrade, zoom_t


def find_data(root):
    """Return (train_gt_dir, train_noisy_dir, test_noisy_dir or None), found by folder name."""
    gt = noisy = test = None
    for r, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != '__MACOSX']
        if '__MACOSX' in r or not any(f.endswith('.npy') and not f.startswith('._') for f in files):
            continue
        name, parent = os.path.basename(r), os.path.basename(os.path.dirname(r))
        if name == 'GT':
            gt = r
        elif name == 'NoisyLR':
            if 'test' in parent.lower():
                test = r
            else:
                noisy = r
    if gt is None or noisy is None:
        raise FileNotFoundError(f"No GT / NoisyLR folders with .npy files under {root}")
    return gt, noisy, test


def npy_list(d):
    return sorted(f for f in os.listdir(d) if f.endswith('.npy') and not f.startswith('._'))


def make_split(files, fractions=(0.8, 0.1, 0.1), seed=2026, path=None):
    """Seeded split; identical to the study notebooks. Reuses `path` if it matches."""
    files = sorted(files)
    if path and os.path.exists(path):
        s = json.load(open(path))
        if s.get('seed') == seed and s.get('fractions') == list(fractions) \
                and sorted(s['train'] + s['val'] + s['test']) == files:
            return s
    shuffled = list(files)
    random.Random(seed).shuffle(shuffled)
    n_tr, n_va = int(round(len(files) * fractions[0])), int(round(len(files) * fractions[1]))
    s = {'seed': seed, 'fractions': list(fractions), 'train': sorted(shuffled[:n_tr]),
         'val': sorted(shuffled[n_tr:n_tr + n_va]), 'test': sorted(shuffled[n_tr + n_va:])}
    if path:
        json.dump(s, open(path, 'w'), indent=1)
    return s


def load_set(files, gt_dir, noisy_dir):
    """(gt (N,1,256,256), real noisy (N,1,128,128), clean_lr = zoom(gt) (N,1,128,128)) as float32 CPU tensors."""
    gt = torch.from_numpy(np.stack([np.load(os.path.join(gt_dir, f)).astype(np.float32) for f in files]))[:, None]
    lr = torch.from_numpy(np.stack([np.load(os.path.join(noisy_dir, f)).astype(np.float32) for f in files]))[:, None]
    return gt, lr, zoom_t(gt)


def calibrate_speckle(gt, lr, clean, n=400, seed=0):
    """Estimate the per-image speckle std at 256 px. Returns (p5, median, p95, report dict)."""
    idx = torch.from_numpy(np.random.RandomState(seed).choice(len(gt), min(n, len(gt)), replace=False))
    G, L, C = gt[idx], lr[idx], clean[idx]
    gen = torch.Generator().manual_seed(seed)
    unit = zoom_t(G * (1 + torch.randn(G.shape, generator=gen)))       # unit-std speckle on the same images
    ok = C > 0.3
    inner = (Ellipsis, slice(4, -4), slice(4, -4))
    q_real, q_unit = L / C.clamp(min=1e-6) - 1, unit / C.clamp(min=1e-6) - 1
    sig = [float(q_real[i][inner][ok[i][inner]].std() / q_unit[i][inner][ok[i][inner]].std())
           for i in range(len(G)) if ok[i][inner].sum() > 500]
    p5, p50, p95 = (float(v) for v in np.percentile(sig, [5, 50, 95]))
    mse = {name: float(((op - L)[inner] ** 2).mean()) for name, op in
           [('2x2 average', torch.nn.functional.avg_pool2d(G, 2)), ('zoom(order=3)', C)]}
    return p5, p50, p95, {'n_images': len(sig), 'resize_mse': mse}


class GPUBatcher:
    """Batches built on the device: D4 augmentation + exact synthetic speckle for a share of samples."""

    def __init__(self, data, batch_size, device, augment=False, shuffle=False, drop_last=False,
                 synthetic_ratio=0.5, speckle_std=(0.16, 0.217), input_clip=(-0.1, 2.0)):
        self.gt, self.lr, self.clean = (a.to(device) for a in data)
        self.bs, self.device = batch_size, device
        self.augment, self.shuffle, self.drop_last = augment, shuffle, drop_last
        self.ratio, self.std, self.clip = synthetic_ratio, tuple(speckle_std), tuple(input_clip)

    def __len__(self):
        n = len(self.gt)
        return n // self.bs if self.drop_last else math.ceil(n / self.bs)

    def __iter__(self):
        n, dev = len(self.gt), self.device
        order = torch.randperm(n, device=dev) if self.shuffle else torch.arange(n, device=dev)
        for b in range(len(self)):
            ix = order[b * self.bs:(b + 1) * self.bs]
            gt, y, clean = self.gt[ix], self.lr[ix], self.clean[ix]
            if self.augment:
                B = len(ix)
                ks = torch.randint(0, 8, (B,))
                for k in range(1, 8):
                    sel = (ks == k).nonzero().flatten().to(dev)
                    if len(sel):
                        gt[sel], y[sel], clean[sel] = d4(gt[sel], k), d4(y[sel], k), d4(clean[sel], k)
                syn = torch.rand(B, device=dev) < self.ratio
                if syn.any():
                    lo, hi = self.std
                    std = lo + (hi - lo) * torch.rand(int(syn.sum()), device=dev)
                    y[syn] = degrade(gt[syn], std)
            yield y.clamp(*self.clip), gt, clean
