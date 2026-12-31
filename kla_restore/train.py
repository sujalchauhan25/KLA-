"""Training entry point.

    python -m kla_restore.train --data /kaggle/input --out /kaggle/working
    python -m kla_restore.train --data ... --out ... --set quick_run=true batch_size=16

Writes to --out:
    best_<run>.pth, last_<run>.pth       checkpoints (EMA best / full state for resuming)
    export/model.pth, export/config.json what the app and Hugging Face need
    results.json, results_table.md       test scores (paste the table into the README)
    history.json, training_curves.png, test_examples.png
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy import ndimage
from skimage.metrics import structural_similarity as sk_ssim

from .data import GPUBatcher, calibrate_speckle, find_data, load_set, make_split, npy_list
from .geometry import up_old, up_true
from .infer import predict
from .losses import criterion, metrics
from .model import build_model

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', 'default.yaml')


def load_config(path=None, overrides=None):
    cfg = yaml.safe_load(open(path or DEFAULT_CONFIG))
    for k, v in (overrides or {}).items():
        cfg[k] = yaml.safe_load(v) if isinstance(v, str) else v
    return cfg


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.decay, self.steps = decay, 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))
        torch._foreach_lerp_(list(self.m.parameters()), [p.detach() for p in model.parameters()], 1 - d)


def _log(msg):
    print(msg, flush=True)


def run(cfg, data_root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    run_name = cfg['run_name']
    best_path = os.path.join(out_dir, f'best_{run_name}.pth')
    last_path = os.path.join(out_dir, f'last_{run_name}.pth')
    torch.manual_seed(42); np.random.seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dev, amp, n_gpus = device.type, device.type == 'cuda', torch.cuda.device_count()
    if dev == 'cpu' and not cfg['allow_cpu']:
        raise RuntimeError("No GPU found. On Kaggle: Settings -> Accelerator -> GPU T4 x2 (or set allow_cpu=true).")
    torch.backends.cudnn.benchmark = True
    sync = torch.cuda.synchronize if dev == 'cuda' else (lambda: None)
    _log(f"torch {torch.__version__} | device {device} | GPUs {n_gpus}")

    # ---------------- data ----------------
    gt_dir, noisy_dir, _ = find_data(data_root)
    files = npy_list(noisy_dir)
    assert files == npy_list(gt_dir), "NoisyLR and GT file names don't match"
    split = make_split(files, tuple(cfg['split']), cfg['split_seed'], os.path.join(out_dir, 'splits.json'))
    if cfg['quick_run']:
        split = {k: (v[:{'train': 256, 'val': 64, 'test': 64}[k]] if k in ('train', 'val', 'test') else v)
                 for k, v in split.items()}
    data = {k: load_set(split[k], gt_dir, noisy_dir) for k in ('train', 'val', 'test')}
    _log("pairs: " + ", ".join(f"{k} {len(v[0])}" for k, v in data.items()))

    p5, p50, p95, rep = calibrate_speckle(*data['train'])
    _log(f"resize check (MSE vs real noisy): {rep['resize_mse']}")
    _log(f"speckle std at 256 px: 5% {p5:.3f} | median {p50:.3f} | 95% {p95:.3f}")
    if cfg['auto_calibrate']:
        cfg['speckle_std'] = [round(p5, 3), round(p95, 3)]
        _log(f"auto_calibrate -> speckle_std {cfg['speckle_std']}")

    bkw = dict(synthetic_ratio=cfg['synthetic_ratio'], speckle_std=cfg['speckle_std'], input_clip=cfg['input_clip'])
    train_b = GPUBatcher(data['train'], cfg['batch_size'], device, augment=True, shuffle=True, drop_last=True, **bkw)
    val_b = GPUBatcher(data['val'], 16, device, **bkw)
    assert len(train_b) > 0, "fewer training images than one batch: lower batch_size"

    # ---------------- model ----------------
    mem = torch.channels_last if (cfg['channels_last'] and dev == 'cuda') else torch.contiguous_format
    net = build_model(cfg).to(device).to(memory_format=mem)
    model = nn.DataParallel(net) if n_gpus > 1 else net
    n_params = sum(p.numel() for p in net.parameters())
    _log(f"GSDRNet ({cfg['arch']}): {n_params/1e6:.2f}M parameters")
    lkw = dict(w_l1=cfg['w_l1'], w_ssim=cfg['w_ssim'], w_aux=cfg['w_aux'])

    def make_opt():
        return torch.optim.AdamW(net.parameters(), lr=cfg['lr'], betas=tuple(cfg['betas']),
                                 weight_decay=cfg['weight_decay'])

    def step_fn(opt, scaler, y, gt, clean):
        with torch.autocast(dev, enabled=amp):
            out = model(y.contiguous(memory_format=mem))
        loss, parts = criterion(out, gt, clean, **lkw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        return loss.detach(), parts

    @torch.no_grad()
    def evaluate(m):
        m.eval()
        ss, pp = [], []
        for y, gt, _ in val_b:
            with torch.autocast(dev, enabled=amp):
                out = m(y.contiguous(memory_format=mem))
            s, p = metrics(out, gt)
            ss.append(s); pp.append(p)
        return float(torch.cat(ss).mean()), float(torch.cat(pp).mean())

    # ---------------- timing probe -> epochs ----------------
    init = copy.deepcopy(net.state_dict())
    o_, s_ = make_opt(), torch.amp.GradScaler(dev, enabled=amp)
    times = []
    for i, (y, gt, clean) in enumerate(train_b):
        if i >= 6:
            break
        sync(); t0 = time.time(); step_fn(o_, s_, y, gt, clean); sync(); times.append(time.time() - t0)
    sync(); t0 = time.time(); evaluate(model); sync(); t_val = time.time() - t0
    net.load_state_dict(init); del o_, s_, init
    if dev == 'cuda':
        torch.cuda.empty_cache()
    t_epoch = float(np.mean(times[2:] if len(times) > 2 else times)) * len(train_b) + t_val
    epochs = 3 if cfg['quick_run'] else int(np.clip(cfg['time_budget_h'] * 3600 // t_epoch,
                                                     cfg['min_epochs'], cfg['max_epochs']))
    _log(f"~{t_epoch/60:.2f} min/epoch -> {epochs} epochs (~{epochs*t_epoch/3600:.1f} h)")

    # ---------------- training ----------------
    opt, scaler = make_opt(), torch.amp.GradScaler(dev, enabled=amp)
    ema = EMA(net, cfg['ema_decay'])
    history, best, start = [], {'ssim': -1.0, 'psnr': None, 'epoch': 0}, 0
    resume = cfg.get('resume_from') or (last_path if os.path.exists(last_path) else None)
    if resume:
        st = torch.load(resume, map_location=device, weights_only=False)
        net.load_state_dict(st['model']); ema.m.load_state_dict(st['ema']); ema.steps = st['ema_steps']
        opt.load_state_dict(st['opt']); scaler.load_state_dict(st['scaler'])
        history, best, start, epochs = st['history'], st['best'], st['epoch'], st['epochs']
        _log(f"resumed from {resume} at epoch {start}/{epochs}")
    spe = len(train_b)
    total, warm = epochs * spe, cfg['warmup_epochs'] * spe

    def lr_at(s):
        if s < warm:
            return cfg['lr'] * (s + 1) / warm
        t = min((s - warm) / max(1, total - warm), 1.0)
        return cfg['lr_min'] + (cfg['lr'] - cfg['lr_min']) * 0.5 * (1 + math.cos(math.pi * t))

    t_start, step = time.time(), start * spe
    for ep in range(start + 1, epochs + 1):
        t0 = time.time(); model.train(); tot, acc = 0.0, {}
        for y, gt, clean in train_b:
            for g in opt.param_groups:
                g['lr'] = lr_at(step)
            loss, parts = step_fn(opt, scaler, y, gt, clean)
            ema.update(net); step += 1
            tot += float(loss)
            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + float(v)
        v_ssim, v_psnr = evaluate(ema.m)
        history.append({'epoch': ep, 'loss': tot / spe, **{k: v / spe for k, v in acc.items()},
                        'val_ssim': v_ssim, 'val_psnr': v_psnr, 'lr': lr_at(step - 1)})
        mark = ''
        if v_ssim > best['ssim']:
            best = {'ssim': v_ssim, 'psnr': v_psnr, 'epoch': ep}
            torch.save(ema.m.state_dict(), best_path); mark = '  * best'
        torch.save({'model': net.state_dict(), 'ema': ema.m.state_dict(), 'ema_steps': ema.steps,
                    'opt': opt.state_dict(), 'scaler': scaler.state_dict(), 'history': history, 'best': best,
                    'epoch': ep, 'epochs': epochs, 'config': cfg}, last_path)
        extra = ' '.join(f"{k} {v/spe:.3f}" for k, v in acc.items())
        _log(f"ep {ep:03d}/{epochs} | {time.time()-t0:5.1f}s | loss {tot/spe:.4f} [{extra}] | "
             f"val SSIM {v_ssim:.4f} PSNR {v_psnr:.2f} | lr {lr_at(step-1):.1e}{mark}")
        if not cfg['quick_run'] and time.time() - t_start > cfg['time_budget_h'] * 3600 * 1.08:
            _log("time budget reached: stopping early (best checkpoint kept)")
            break
    json.dump(history, open(os.path.join(out_dir, 'history.json'), 'w'), indent=1)
    _log(f"best val SSIM {best['ssim']:.4f} | PSNR {best['psnr']:.2f} dB | epoch {best['epoch']}")

    # ---------------- evaluation ----------------
    best_net = build_model(cfg).to(device).to(memory_format=mem)
    best_net.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_net.eval()
    clip = tuple(cfg['input_clip'])

    def score(fn, split_data, use_skimage=False, bs=16):
        g_all, l_all, _ = split_data
        ss, pp, per = [], [], []
        for i in range(0, len(g_all), bs):
            pred = fn(l_all[i:i + bs]).float().cpu()
            g = g_all[i:i + bs]
            if use_skimage:
                for p_, g_ in zip(pred[:, 0].numpy(), g[:, 0].numpy()):
                    s = sk_ssim(g_.astype(np.float64), p_.astype(np.float64), data_range=1.0)
                    ss.append(s); per.append(s)
                    pp.append(10 * np.log10(1 / max(np.mean((p_ - g_) ** 2), 1e-12)))
            else:
                s, p = metrics(pred, g); ss += s.tolist(); pp += p.tolist()
        return float(np.mean(ss)), float(np.mean(pp)), per

    def model_fn(tta, stretch):
        return lambda y: predict(best_net, y.to(device), tta, stretch, amp=amp, input_clip=clip)

    options = {}
    for tta in (False, True):
        for stretch in (False, True):
            options[(tta, stretch)] = score(model_fn(tta, stretch), data['val'])[:2]
            _log(f"val | TTA {tta!s:5} | stretch {stretch!s:5} | SSIM {options[(tta, stretch)][0]:.4f}")
    tta_best, stretch_best = max(options, key=lambda k: options[k][0])
    _log(f"chosen on val: TTA {tta_best}, stretch {stretch_best}")

    def blur_bicubic(y):
        yb = torch.from_numpy(np.stack([ndimage.gaussian_filter(a[0].numpy(), 0.8) for a in y]))[:, None]
        return up_true(yb).clamp(0, 1)
    methods = {
        'bicubic (align_corners=False)': lambda y: up_old(y).clamp(0, 1),
        'bicubic (align_corners=True)': lambda y: up_true(y).clamp(0, 1),
        'blur 0.8 + bicubic': blur_bicubic,
        run_name: model_fn(False, False),
        f'{run_name} + val-chosen options': model_fn(tta_best, stretch_best),
    }
    results, per_image = {}, {}
    for name, fn in methods.items():
        s, p, per = score(fn, data['test'], use_skimage=True)
        results[name] = {'ssim': s, 'psnr': p}; per_image[name] = per
    _log(f"\nTEST ({len(data['test'][0])} images, skimage SSIM)")
    rows = ["| Method | SSIM | PSNR (dB) |", "|---|---|---|"]
    for k, v in results.items():
        _log(f"  {k:<40}{v['ssim']:.4f}  {v['psnr']:.2f}")
        rows.append(f"| {k} | {v['ssim']:.4f} | {v['psnr']:.2f} |")
    open(os.path.join(out_dir, 'results_table.md'), 'w').write('\n'.join(rows) + '\n')

    # ---------------- export for deployment ----------------
    exp_dir = os.path.join(out_dir, 'export')
    os.makedirs(exp_dir, exist_ok=True)
    cpu_state = {k: v.detach().float().cpu().contiguous() for k, v in best_net.state_dict().items()}
    torch.save(cpu_state, os.path.join(exp_dir, 'model.pth'))
    export_cfg = {k: cfg[k] for k in ('arch', 'width', 'enc_blks', 'mid_blks', 'dec_blks', 'input_clip')}
    export_cfg.update({'tta': tta_best, 'stretch': stretch_best, 'speckle_std': cfg['speckle_std']})
    json.dump(export_cfg, open(os.path.join(exp_dir, 'config.json'), 'w'), indent=1)
    summary = {'run': run_name, 'n_params': n_params, 'epochs_trained': len(history), 'best_val': best,
               'tta': tta_best, 'stretch': stretch_best, 'test': results, 'n_test': len(data['test'][0]),
               'config': cfg}
    json.dump(summary, open(os.path.join(out_dir, 'results.json'), 'w'), indent=1, default=str)
    open(os.path.join(exp_dir, 'results.json'), 'w').write(json.dumps(summary, indent=1, default=str))
    _log(f"exported {exp_dir}/model.pth + config.json")

    _figures(history, best, data['test'], per_image, run_name, best_net, device, amp, clip,
             tta_best, stretch_best, out_dir)
    return summary


def _figures(history, best, test, per_image, run_name, net, device, amp, clip, tta, stretch, out_dir):
    import matplotlib
    import matplotlib.pyplot as plt
    if not history:
        return
    ep = [h['epoch'] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(ep, [h['loss'] for h in history]); ax[0].set_title('training loss')
    ax[1].plot(ep, [h['val_ssim'] for h in history]); ax[1].axvline(best['epoch'], color='grey', ls='--')
    ax[1].set_title('val SSIM (EMA)')
    ax[2].plot(ep, [h['val_psnr'] for h in history], 'C1'); ax[2].set_title('val PSNR (dB)')
    for a in ax:
        a.set_xlabel('epoch')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'training_curves.png'), dpi=100)
    if matplotlib.get_backend().lower() != 'agg':
        plt.show()
    plt.close(fig)

    gt, lr, _ = test
    key = f'{run_name} + val-chosen options'
    order = np.argsort(per_image[key])
    picks = list(dict.fromkeys([int(order[-1]), int(order[len(order) // 2]), int(order[0])]))
    fig, axes = plt.subplots(len(picks), 4, figsize=(15, 3.8 * len(picks)), squeeze=False)
    for r, i in enumerate(picks):
        y = lr[i:i + 1]
        out = predict(net, y.to(device), tta, stretch, amp=amp, input_clip=clip)[0, 0].cpu().numpy()
        bic = up_true(y).clamp(0, 1)[0, 0].numpy()
        for c, (img, t) in enumerate([(y[0, 0].numpy(), 'noisy input (128 px)'),
                                      (bic, f"bicubic  SSIM {per_image['bicubic (align_corners=True)'][i]:.3f}"),
                                      (out, f"{run_name}  SSIM {per_image[key][i]:.3f}"),
                                      (gt[i, 0].numpy(), 'target (256 px)')]):
            axes[r, c].imshow(img, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            axes[r, c].set_title(t, fontsize=10); axes[r, c].axis('off')
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, 'test_examples.png'), dpi=90)
    if matplotlib.get_backend().lower() != 'agg':
        plt.show()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Train GSDRNet for speckle denoising + 2x super-resolution")
    ap.add_argument('--data', required=True, help="folder containing GT/ and NoisyLR/ (searched recursively)")
    ap.add_argument('--out', required=True, help="output folder")
    ap.add_argument('--config', default=None, help="YAML config (default: configs/default.yaml)")
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help="override config keys")
    a = ap.parse_args()
    overrides = dict(kv.split('=', 1) for kv in a.set)
    run(load_config(a.config, overrides), a.data, a.out)


if __name__ == '__main__':
    main()
