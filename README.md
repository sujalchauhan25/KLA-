# Speckle denoising + 2× super-resolution

Restores a noisy 128×128 grayscale image to a clean 256×256 one, with a NAFNet U-Net whose output geometry matches how the data was made.

Built on the KLA AI Hack × IIT Hyderabad 2026 dataset (3,200 image pairs).

**Demo:** _coming soon (Hugging Face Space)_ · **Weights:** _coming soon (Hugging Face model)_

<!-- After training: replace the two lines above with links, and the results table below with results_table.md -->

## Results

> ⏳ Training pending. This table is filled from `results_table.md` after the Kaggle run.

| Method | SSIM | PSNR (dB) |
|---|---|---|
| Bicubic | – | – |
| Blur + bicubic | – | – |
| **NAFSR (warp)** | – | – |
| **NAFSR (warp) + TTA** | – | – |

Test split: 320 held-out pairs (seeded 80/10/10 split). SSIM is `skimage.metrics.structural_similarity(data_range=1)`.

## What makes it work

**1. Reverse-engineering the degradation.** Fitting 21 real pairs shows how the noisy inputs were made:

```
noisy_128 = scipy.ndimage.zoom(clean_256 × speckle, 0.5, order=3),   speckle ~ Gamma(mean 1, std 0.16–0.22)
```

- The resize is a corner-aligned cubic spline, not a 2×2 average. It had the lowest error of 21 resize methods tested.
- The speckle is applied *before* the resize. The noise is stronger at the image edges than in the centre, and neighbouring pixels correlate at −0.07. A simulation of this process reproduces both.

This gives an exact generator for unlimited fresh training pairs, computed on the GPU as a matrix product (`A @ x @ A.T`).

**2. Geometry-correct output.** The corner-aligned resize leaves a standard upsampling network misaligned by up to half a pixel near the borders. The obvious fix, an aligned bicubic shortcut, broke noise cancellation in testing (SSIM 0.80 → 0.61). Warping the network's output once, with the exact known mapping, fixed it instead (SSIM 0.799 → 0.811, PSNR +0.37 dB in a controlled ablation).

**3. Training matched to the metric.** The loss is L1 + (1 − SSIM), with SSIM implemented to equal skimage's exactly. Training also uses EMA weights, NAFNet's AdamW recipe with warmup + cosine, and 8× flip/rotate test-time averaging, kept only if it helps on validation.

## Project structure

```
kla_restore/          the package
  geometry.py         exact degradation (zoom as a matrix), output warp, D4 symmetries
  model.py            NAFSR: NAFNet U-Net + 'warp' / 'two' / 'plain' output heads
  losses.py           skimage-exact SSIM, loss, metrics
  data.py             data discovery, fixed split, noise calibration, GPU batcher
  train.py            training / evaluation / export  (python -m kla_restore.train)
  infer.py            Restorer: load weights, restore numpy arrays
configs/default.yaml  all hyperparameters
notebooks/
  kaggle_train.ipynb        thin notebook that runs training on Kaggle
  study_walkthrough.ipynb   self-contained, explained version with figures
space/                Gradio demo for Hugging Face Spaces
scripts/push_to_hub.py      upload weights (+ demo) to Hugging Face
tests/                quick checks (pytest)
```

## Usage

**Install**
```bash
git clone https://github.com/YOUR_USER/kla-speckle-sr && cd kla-speckle-sr
pip install -e .
```

**Train** (GPU recommended; data folder must contain `GT/` and `NoisyLR/` with `.npy` files)
```bash
python -m kla_restore.train --data /path/to/data --out runs/exp1
python -m kla_restore.train --data /path/to/data --out runs/quick --set quick_run=true
```
On Kaggle, use `notebooks/kaggle_train.ipynb`.

**Restore**
```python
import numpy as np
from kla_restore import Restorer
restore = Restorer('runs/exp1/export')          # folder with model.pth + config.json
clean = restore(np.load('noisy_128.npy'))       # -> (256, 256) float32 in [0, 1]
```

**Demo locally**
```bash
pip install gradio
MODEL_DIR=runs/exp1/export python space/app.py
```

**Publish to Hugging Face**
```bash
export HF_TOKEN=hf_...
python scripts/push_to_hub.py --export runs/exp1/export \
    --model-repo YOUR_USER/kla-speckle-sr --space-repo YOUR_USER/kla-speckle-sr-demo \
    --github https://github.com/YOUR_USER/kla-speckle-sr
```

## Limitations

- Trained for one specific degradation (speckle + corner-aligned 2× resize) on grayscale natural images. Other noise types or real photos won't be restored as well.
- The geometry correction is exact for unpadded inputs whose sides are divisible by 8. 128×128 is the trained size.

## License

MIT
