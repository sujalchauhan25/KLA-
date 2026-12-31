# GSDRNet results

All numbers come from the executed run in [`notebooks/gsdrnet_training_kaggle.ipynb`](../notebooks/gsdrnet_training_kaggle.ipynb)
(full per-epoch log: [`training_history.csv`](training_history.csv)).

## Held-out test set (320 images, seed-2026 split; skimage SSIM, PSNR in dB)

| Method | SSIM ↑ | PSNR ↑ |
|---|---:|---:|
| Bicubic, `align_corners=False` | 0.5278 | 22.68 |
| Bicubic, `align_corners=True` | 0.5386 | 22.93 |
| Gaussian blur (σ = 0.8) + bicubic | 0.6384 | 25.92 |
| GSDRNet | 0.7884 | 28.68 |
| **GSDRNet + 8× TTA** | **0.7905** | **28.78** |

## Training

| | |
|---|---|
| Epochs | 218 (time budget 8 h), 135.6 ± 1.3 s per epoch on 2× NVIDIA T4 |
| Best validation SSIM (EMA weights) | 0.7914 at epoch 141 (PSNR 28.79 dB) |
| Inference options chosen on validation | 8× TTA kept (0.7914 → 0.7936); stretch-to-[0,1] rejected (→ 0.7783) |
| Parameters / compute | 11,166,433 / 8.31 GMACs per 128×128 input |

## Ablations (small 0.11M-parameter model, 2,500 steps, 16 train / 5 real test pairs)

| Variant | SSIM | PSNR |
|---|---:|---:|
| Pixel-centre geometry (mean of 2 seeds) | 0.799 | 26.72 |
| Aligned bicubic shortcut | 0.613 | 25.84 |
| + coordinate channels | 0.781 | 26.93 |
| + log-intensity and folded-bicubic inputs | 0.754 | 26.82 |
| **Exact output warp** (mean of 2 seeds) | **0.811** | **27.09** |
| Two-stage (denoise at 128 px, then upsample) | 0.809 | 26.99 |
| Warp, real pairs only | 0.812 | 27.03 |
| Warp, synthetic with identified noise model (mean of 2 seeds) | 0.813 | 27.11 |
| Warp, 50% real + 50% synthetic | 0.812 | 27.06 |

## New photographs (exported from the Hugging Face demo)

Scores are computed from the demo's exported WebP images (8-bit, lossy), so they are approximate.

| Image | Bicubic SSIM / PSNR | GSDRNet SSIM / PSNR |
|---|---:|---:|
| Zebra | 0.803 / 21.0 dB | **0.886 / 23.8 dB** |
| Parrot | 0.429 / 21.9 dB | **0.804 / 27.8 dB** |
| Lincoln (old photograph, real-world noise) | no clean reference | qualitative only |
