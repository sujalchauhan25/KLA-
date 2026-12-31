---
title: GSDRNet - Speckle Denoising + 2x Super-Resolution
emoji: 🔍
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Removes speckle noise and upscales grayscale images 2x
---

# GSDRNet: Grayscale Speckle Denoising and Restoration Network

Demo of **GSDRNet**, a NAFNet U-Net (11.2M parameters) that turns a noisy 128×128 grayscale image into a clean 256×256 one.
On 320 held-out test images it reaches **SSIM 0.7905 / PSNR 28.78 dB** (bicubic: 0.5386 / 22.93 dB).

**Two modes**
- **Try it on any photo:** your photo is made grayscale, cropped, resized to 256 px, degraded exactly like the training data
  (`zoom(clean × gamma speckle, 0.5, order=3)`), restored, and scored against the original.
- **Restore a noisy image:** upload a noisy 128×128 array (`.npy`) or image; get the 256×256 restoration.

Code: https://github.com/sujalchauhan25/KLA- · Model: https://huggingface.co/sujalchauhan/kla-speckle-sr-model
