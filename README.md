# GSDRNet: Grayscale Speckle Denoising and Restoration Network

**GSDRNet** restores a noisy **128×128** grayscale image to a clean **256×256** one, removing speckle noise and upscaling 2× in a single network. It is a NAFNet U-Net with a *geometry-correct output warp*, trained on an *exactly identified* model of how the noisy images were made.

| | |
|---|---|
| 🚀 **Live demo** | [huggingface.co/spaces/sujalchauhan/kla-speckle-sr-demo](https://huggingface.co/spaces/sujalchauhan/kla-speckle-sr-demo) |
| 🧠 **Trained model** | [huggingface.co/sujalchauhan/kla-speckle-sr-model](https://huggingface.co/sujalchauhan/kla-speckle-sr-model) |
| 📓 **Kaggle training notebook (executed)** | KAGGLE_NOTEBOOK_URL · copy in [`notebooks/gsdrnet_training_kaggle.ipynb`](notebooks/gsdrnet_training_kaggle.ipynb) |
| 🗂️ **Dataset** | [kaggle.com/datasets/silentxor/train-foml](https://www.kaggle.com/datasets/silentxor/train-foml) |
| 📄 **Report and slides** | [`docs/report/GSDRNet_report.pdf`](docs/report/GSDRNet_report.pdf) · [`docs/report/GSDRNet_slides.pdf`](docs/report/GSDRNet_slides.pdf) |
| 📊 **All results** | [`results/RESULTS.md`](results/RESULTS.md) · per-epoch log [`results/training_history.csv`](results/training_history.csv) |

**Test set (320 held-out images): SSIM 0.7905 · PSNR 28.78 dB**, against 0.6384 / 25.92 dB for the best classical method (+0.152 SSIM, +2.86 dB).

![GSDRNet on new photographs](docs/images/demo_results.png)
*Results from the demo on photographs that are not in the dataset. Zebra and parrot were degraded with the training recipe, so they can be scored against the original. The old Lincoln photograph has real-world noise and no clean reference, so it is shown without scores.*

---

## Contents
1. [Problem](#1-problem)
2. [Results](#2-results)
3. [How the noisy images were made](#3-how-the-noisy-images-were-made)
4. [Architecture](#4-architecture)
5. [The half-pixel geometry problem and the exact warp](#5-the-half-pixel-geometry-problem-and-the-exact-warp)
6. [Training](#6-training)
7. [Ablations](#7-ablations)
8. [Why PSNR alone is not enough](#8-why-psnr-alone-is-not-enough)
9. [Repository structure](#9-repository-structure)
10. [Usage](#10-usage)
11. [Limitations](#11-limitations)
12. [References](#12-references)

---

## 1. Problem

Coherent imaging (radar, ultrasound, laser inspection) produces **speckle**: grain that *multiplies* the signal, so bright regions are the noisiest. Classical filters cannot tell grain from real texture and remove both. 2× upscaling is also ill-posed: 75% of the output pixels are not determined by the input. A learned image prior is therefore needed.

- **Input:** noisy grayscale image, 128 × 128, values ≈ [−0.003, 1.33]
- **Output:** clean grayscale image, 256 × 256, in [0, 1]
- **Metric:** mean SSIM (`skimage.metrics.structural_similarity`, 7×7 window, data range 1); PSNR also reported
- **Data:** 3,200 pairs (KLA AI Hack × IIT Hyderabad 2026), split with seed 2026 into **2,560 train / 320 validation / 320 test**. Validation is used for every decision; the test split is scored once.

```text
train-foml/train/
├── GT/        000000.npy …  clean 256×256 float32, min-max normalised to [0, 1]
└── NoisyLR/   000000.npy …  noisy 128×128 float32
```

## 2. Results

| Method (320 test images) | SSIM ↑ | PSNR (dB) ↑ |
|---|---:|---:|
| Bicubic, `align_corners=False` | 0.5278 | 22.68 |
| Bicubic, `align_corners=True` | 0.5386 | 22.93 |
| Gaussian blur (σ = 0.8) + bicubic | 0.6384 | 25.92 |
| GSDRNet | 0.7884 | 28.68 |
| **GSDRNet + 8× test-time augmentation** | **0.7905** | **28.78** |

- Best validation SSIM **0.7914** at epoch 141 of 218. The last 77 epochs change it by less than 0.001, so training converged.
- Inference options were chosen on validation only. 8× flip/rotation averaging was kept (+0.0022). Stretching outputs to [0, 1] was rejected (−0.013).
- Test (0.7905) is within 0.003 of validation (0.7936), so the validation-based choices did not overfit.

![Training curves](docs/images/training_curves.png)

Best and median test images (columns: noisy input, bicubic, GSDRNet, target):

![Test examples](docs/images/examples_best_median.png)

**Hardest test image (SSIM 0.27).** The *target* itself contains grain-like texture that is statistically similar to speckle. Without extra information no method can separate the two, and smoothing is the error-optimal answer (the perception–distortion trade-off, Blau & Michaeli 2018).

![Failure case](docs/images/example_worst.png)

**New photographs (from the demo).** Scores are approximate, computed from the demo's exported 8-bit WebP images.

| Image | Bicubic SSIM / PSNR | GSDRNet SSIM / PSNR |
|---|---:|---:|
| Zebra | 0.803 / 21.0 dB | **0.886 / 23.8 dB** |
| Parrot | 0.429 / 21.9 dB | **0.804 / 27.8 dB** |
| Lincoln (old photograph) | no reference | qualitative |

On the Lincoln portrait, whose noise is *not* our training degradation, GSDRNet removes most grain but smooths fine detail. This is expected for an out-of-distribution input.

## 3. How the noisy images were made

Instead of assuming a degradation, we **identified it** from real pairs:

```text
noisy = scipy.ndimage.zoom(clean × n, 0.5, order=3),   n ~ Gamma(shape L, rate L),  L = 1/σ²,  σ ∈ [0.16, 0.22] per image
```

![Degradation analysis](docs/images/degradation_analysis.png)

| Finding | Evidence |
|---|---|
| **(a) The resize is a corner-aligned cubic spline** (`zoom`), not a 2×2 average | Lowest error of all candidates (8.34e-3 vs 9.17e-3). Under `zoom`, the best sub-pixel shift is exactly 0 for every image. |
| **(b) Speckle is applied *before* the resize** | Noise is weaker in the image centre (0.153) than at the borders (0.173), and neighbours correlate at −0.069. A simulation of "noise before resize" reproduces both (−0.075); "after resize" predicts a flat profile and zero correlation. |
| **(c) Multiplicative** | Noise standard deviation grows linearly with brightness. |
| **(d) Gamma-distributed** | Skewness 0.281 (real) vs 0.270 (simulated gamma); a log-normal predicts about twice that. |

`zoom` is linear and separable, so `zoom(x) = A @ x @ A.T` for a fixed 128×256 matrix `A`. Fresh, exactly realistic training pairs are therefore generated on the GPU with two matrix products.

**Diagnosis.** Plain bicubic on the *noise-free* 128 px image already scores SSIM 0.897. The bottleneck is **denoising**, not upscaling.

## 4. Architecture

![GSDRNet architecture](docs/images/architecture.png)

$$\hat{x} = \mathcal{W}\big(\text{bicubic}(y) + f_\theta(y)\big)$$

GSDRNet predicts a **correction** to a bicubic upsampling (residual learning). A three-level **NAFNet U-Net** works at the input resolution (128 → 64 → 32 → 16 px), a **PixelShuffle** head upsamples to 256 px, and the sum is resampled once by the **exact warp** 𝒲 (Section 5).

- **U-Net:** the deep, low-resolution levels see wide context, which helps tell grain from texture; additive skip connections carry edges to the decoder.
- **PixelShuffle** instead of transposed convolutions, to avoid checkerboard artifacts.
- **No GAN:** a GAN optimises realism and may invent texture, which a fidelity metric like SSIM penalises.
- **No transformer:** too data- and compute-hungry for 2,560 images and a free GPU budget.

**NAFNet block** (Chen et al., 2022):

![NAFNet block](docs/images/nafblock.png)

| Component | What it does |
|---|---|
| LayerNorm | normalises each pixel's channel vector (independent of the batch) |
| Conv 1×1 (C → 2C) + depthwise Conv 3×3 | spatial mixing at low cost |
| **SimpleGate** | split channels into halves u₁, u₂ and return u₁ ⊙ u₂; nonlinear without an activation function |
| **Simplified channel attention** | rescale channels by a linear map of their global average, giving every block a view of the whole image |
| β, γ residual scales | initialised to 0, so every block starts as the identity and deep stacks train stably |

**Layer-by-layer (128×128 input)**

| Block | Layers | Output | Parameters |
|---|---|---|---:|
| intro | Conv 3×3, 1 → 48 | 48 × 128² | 480 |
| enc₁ | NAF × 2 | 48 × 128² | 35,424 |
| down₁ | Conv 2×2, stride 2 | 96 × 64² | 18,528 |
| enc₂ | NAF × 2 | 96 × 64² | 135,360 |
| down₂ | Conv 2×2, stride 2 | 192 × 32² | 73,920 |
| enc₃ | NAF × 4 | 192 × 32² | 1,057,536 |
| down₃ | Conv 2×2, stride 2 | 384 × 16² | 295,296 |
| middle | NAF × 8 | 384 × 16² | 8,358,912 |
| up₁ + dec₃₂ | Conv 1×1 + PixelShuffle, + skip, NAF × 2 | 192 × 32² | 823,680 |
| up₂ + dec₆₄ | Conv 1×1 + PixelShuffle, + skip, NAF × 2 | 96 × 64² | 209,088 |
| up₃ + dec₁₂₈ | Conv 1×1 + PixelShuffle, + skip, NAF × 2 | 48 × 128² | 53,856 |
| head | Conv 3×3, PixelShuffle, LeakyReLU, Conv 3×3, LeakyReLU, Conv 3×3 | 1 × 256² | 104,353 |
| shortcut | bicubic 2× (no parameters) | 1 × 256² | 0 |
| warp 𝒲 | bicubic `grid_sample` with a fixed grid | 1 × 256² | 0 |
| **Total** | **8.31 GMACs per image** | | **11,166,433** |

75% of the parameters sit in the eight 16×16 bottleneck blocks, where they are cheap to run. On CPU, one image takes about 0.14 s (2 threads, no TTA).

## 5. The half-pixel geometry problem and the exact warp

Standard upsampling and PixelShuffle align pixel **centres** (`align_corners=False`). The dataset's `zoom` aligns **corner** pixels (`align_corners=True`). The two disagree by up to half a pixel near the borders.

![Geometry](docs/images/geometry.png)

That shift alone limits the score. A *perfect* output shifted by 0.5 px is capped at 32.0 dB / SSIM 0.952:

![Shift sensitivity](docs/images/shift_sensitivity.png)

**The exact correction.** Output pixel *p* in the old geometry and target pixel *P* point to the same input coordinate when

$$\frac{p+0.5}{2}-0.5 = P\,\frac{h-1}{2h-1} \;\Rightarrow\; p = P\cdot\frac{254}{255}+0.5 \quad (h=128).$$

So 𝒲 reads the network's output at `P · 254/255 + 0.5` in each axis. It is fixed, linear, and commutes with flips and rotations, so test-time augmentation stays valid.

**Why the obvious fix fails.** Making the bicubic shortcut aligned instead **drops SSIM from 0.80 to 0.61**. A CNN cannot know its absolute position, so its correction stays in the old geometry. Denoising works by *cancellation*: the correction negates the noise in the shortcut. Misaligned, the residual becomes n(p) − n(p+δ), which is noisier than before. The fix is to keep the network internally consistent and apply the known warp once, outside it.

## 6. Training

$$\mathcal{L} = \lVert \hat{x} - x \rVert_1 + \big(1 - \mathrm{SSIM}_{7\times7}(\hat{x}, x)\big)$$

The SSIM term is implemented to equal `skimage`'s exactly (to within 1e-6, checked by a unit test), so training optimises the evaluation metric itself. L2 is avoided because it averages plausible answers into blur (Zhao et al., 2017).

| Setting | Value |
|---|---|
| Data | 50% real pairs + 50% **fresh synthetic** pairs from the identified model (new noise every step), all on the GPU |
| Augmentation | random flip/rotation per sample (8 symmetries of the square) |
| Optimiser | AdamW, lr 1e-3, β = (0.9, 0.9), no weight decay (NAFNet recipe) |
| Schedule | 3-epoch linear warmup, cosine decay to 1e-6 |
| Batch | 32 (80 steps per epoch) |
| EMA | decay 0.999; EMA weights used for validation and export |
| Stability | gradient clipping at 1.0, fp16 mixed precision |
| Length | 218 epochs (an 8 h budget), 135.6 ± 1.3 s per epoch on 2× NVIDIA T4 (Kaggle) |
| Selection | best validation SSIM (epoch 141) |

## 7. Ablations

Small controlled experiments: a 0.11M-parameter model, 2,500 steps, 16 training pairs and 5 real test pairs. The numbers are only meaningful relative to each other.

| Variant | SSIM | PSNR |
|---|---:|---:|
| Pixel-centre geometry (2 seeds) | 0.799 | 26.72 |
| Aligned bicubic shortcut | 0.613 | 25.84 |
| + coordinate channels (CoordConv) | 0.781 | 26.93 |
| + log-intensity and folded-bicubic inputs | 0.754 | 26.82 |
| **Exact output warp** (2 seeds) | **0.811** | **27.09** |
| Two-stage: denoise at 128 px, then upsample | 0.809 | 26.99 |
| Warp, real pairs only | 0.812 | 27.03 |
| Warp, synthetic from the identified model (2 seeds) | 0.813 | 27.11 |
| Warp, 50% real + 50% synthetic | 0.812 | 27.06 |

The warp beat the old geometry on **every** test image in both seeds.

## 8. Why PSNR alone is not enough

All six distortions below have **exactly 24.00 dB PSNR**, yet SSIM ranges from 0.43 to 0.95. An invisible 0.78-pixel shift costs as much PSNR as heavy blur (following Wang & Bovik, 2009).

![Equal PSNR](docs/images/equal_psnr.png)

The *implementation* of SSIM also matters: a global-statistics SSIM reports values above 0.9 for outputs like ours, so compare scores only when they are computed the same way.

## 9. Repository structure

```text
KLA-/
├── kla_restore/                  # the GSDRNet package
│   ├── geometry.py               # exact degradation (zoom as A x Aᵀ), output warp, D4 symmetries
│   ├── model.py                  # GSDRNet (class NAFSR, alias GSDRNet): 'warp' / 'two' / 'plain' heads
│   ├── losses.py                 # skimage-exact SSIM, L1 + SSIM loss, metrics
│   ├── data.py                   # data discovery, seeded split, noise calibration, GPU batcher
│   ├── train.py                  # training, evaluation, export (python -m kla_restore.train)
│   └── infer.py                  # Restorer: numpy in, numpy out
├── configs/default.yaml          # every hyperparameter
├── notebooks/
│   └── gsdrnet_training_kaggle.ipynb   # executed Kaggle run with all outputs
├── results/                      # RESULTS.md, training_history.csv, demo_scores.json
├── docs/images/                  # figures used in this README
├── docs/report/                  # final report (PDF) and slides (PDF)
├── space/                        # Gradio demo deployed on Hugging Face Spaces
├── scripts/push_to_hub.py        # upload weights and demo to Hugging Face
├── tests/test_core.py            # 5 checks (pytest)
├── pyproject.toml, requirements.txt, LICENSE
```

## 10. Usage

**Install**
```bash
git clone https://github.com/sujalchauhan25/KLA-.git
cd KLA-
pip install -e .
```

**Restore an image with the trained model**
```python
import numpy as np
from huggingface_hub import snapshot_download
from kla_restore import Restorer

restore = Restorer(snapshot_download("sujalchauhan/kla-speckle-sr-model"))
clean = restore(np.load("noisy_128.npy"))      # (256, 256) float32 in [0, 1]
```

**Train** (GPU recommended; the data folder must contain `GT/` and `NoisyLR/`)
```bash
python -m kla_restore.train --data /path/to/train-foml --out runs/gsdrnet
python -m kla_restore.train --data /path/to/train-foml --out runs/quick --set quick_run=true
```
On Kaggle, open [`notebooks/gsdrnet_training_kaggle.ipynb`](notebooks/gsdrnet_training_kaggle.ipynb), attach the dataset, choose **GPU T4 ×2** and use **Save & Run All**.

**Run the demo locally**
```bash
pip install -e ".[demo]"
MODEL_REPO=sujalchauhan/kla-speckle-sr-model python space/app.py
```

**Tests**
```bash
pip install pytest && pytest -q tests
```

## 11. Limitations

- Trained for one degradation (Section 3). Other noise types (e.g. real SAR or ultrasound, old photographs) are restored less well.
- The main model was trained once. The ablations use a small model and 5 images, so small differences are within run-to-run variation.
- The warp is exact for unpadded inputs whose sides are divisible by 8. 128×128 is the trained size.

## 12. References

1. L. Chen, X. Chu, X. Zhang, J. Sun. *Simple Baselines for Image Restoration (NAFNet).* ECCV 2022.
2. O. Ronneberger, P. Fischer, T. Brox. *U-Net.* MICCAI 2015.
3. W. Shi et al. *Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel CNN (PixelShuffle).* CVPR 2016.
4. K. Zhang et al. *Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising (DnCNN).* IEEE TIP 2017.
5. J. W. Goodman. *Some Fundamental Properties of Speckle.* JOSA 1976.
6. K. Zhang, J. Liang, L. Van Gool, R. Timofte. *Designing a Practical Degradation Model for Deep Blind Image Super-Resolution (BSRGAN).* ICCV 2021.
7. Y. Blau, T. Michaeli. *The Perception-Distortion Tradeoff.* CVPR 2018.
8. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM).* IEEE TIP 2004.
9. Z. Wang, A. C. Bovik. *Mean Squared Error: Love It or Leave It?* IEEE Signal Processing Magazine 2009.
10. H. Zhao, O. Gallo, I. Frosio, J. Kautz. *Loss Functions for Image Restoration with Neural Networks.* IEEE TCI 2017.
11. R. Liu et al. *An Intriguing Failing of CNNs and the CoordConv Solution.* NeurIPS 2018.

The full list (28 references) is in the project report.

## License

MIT © 2026 Sujal Chauhan
