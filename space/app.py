"""Gradio demo for Hugging Face Spaces.

Weights come from a local folder (MODEL_DIR, default ./model) or are downloaded from the
Hugging Face model repo named in MODEL_REPO / space_config.json.
"""
import io
import json
import os
import sys
import tempfile

try:                                   # Hugging Face ZeroGPU; a no-op when run locally
    import spaces
    gpu = spaces.GPU(duration=60)
except ImportError:
    def gpu(fn):
        return fn

import gradio as gr
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as sk_ssim

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))          # running from the GitHub repo: package one level up
from kla_restore import Restorer, degrade          # noqa: E402
from kla_restore.geometry import up_true            # noqa: E402


def _model_dir():
    local = os.environ.get('MODEL_DIR', os.path.join(HERE, 'model'))
    if os.path.exists(os.path.join(local, 'model.pth')):
        return local
    repo = os.environ.get('MODEL_REPO')
    cfg_path = os.path.join(HERE, 'space_config.json')
    if not repo and os.path.exists(cfg_path):
        repo = json.load(open(cfg_path)).get('model_repo')
    if not repo:
        raise RuntimeError("No weights: put model.pth + config.json in ./model or set MODEL_REPO.")
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo, allow_patterns=['model.pth', 'config.json'])


RESTORER = Restorer(_model_dir(), device='cpu')


def _to_gray01(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert('L'), dtype=np.float32)
    return (a - a.min()) / max(a.max() - a.min(), 1e-6)


def _show(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8))


def _npy_file(a):
    f = tempfile.NamedTemporaryFile(delete=False, suffix='.npy')
    np.save(f, a.astype(np.float32)); f.close()
    return f.name

@gpu
def restore_upload(npy_file, image, tta):
    if npy_file is not None:
        noisy = np.load(npy_file if isinstance(npy_file, str) else npy_file.name).astype(np.float32)
        if noisy.ndim == 3:
            noisy = noisy.squeeze()
    elif image is not None:
        noisy = _to_gray01(image)
    else:
        raise gr.Error("Upload a .npy array or an image.")
    if max(noisy.shape) > 512:
        raise gr.Error("Please use an input of at most 512 px per side (the model was trained on 128 px).")
    out = RESTORER(noisy, tta=tta)
    bic = up_true(torch.from_numpy(noisy)[None, None]).clamp(0, 1)[0, 0].numpy()
    return _show(noisy), _show(bic), _show(out), _npy_file(out)

@gpu
def simulate(image, std, tta, seed):
    if image is None:
        raise gr.Error("Upload a photo.")
    img = image.convert('L')
    s = min(img.size)
    img = img.crop(((img.width - s) // 2, (img.height - s) // 2, (img.width + s) // 2, (img.height + s) // 2))
    clean = _to_gray01(img.resize((256, 256), Image.BICUBIC))
    g = torch.Generator().manual_seed(int(seed))
    noisy = degrade(torch.from_numpy(clean)[None, None], float(std), generator=g)[0, 0].numpy()
    out = RESTORER(noisy, tta=tta)
    bic = up_true(torch.from_numpy(noisy)[None, None]).clamp(0, 1)[0, 0].numpy()
    def sc(a):
        return f"SSIM {sk_ssim(clean, a, data_range=1.0):.3f} | PSNR {10*np.log10(1/np.mean((a-clean)**2)):.2f} dB"
    return _show(clean), _show(noisy), _show(bic), _show(out), f"bicubic: {sc(bic)}\nmodel:   {sc(out)}"


with gr.Blocks(title="GSDRNet: speckle denoising + 2x super-resolution") as demo:
    gr.Markdown("# GSDRNet: Grayscale Speckle Denoising and Restoration Network\n"
                "A NAFNet U-Net that turns a noisy 128×128 grayscale image into a clean 256×256 one. "
                "Inputs should look like the training data: speckle noise, made with "
                "`zoom(clean × gamma speckle, 0.5, order=3)`.")
    with gr.Tab("Try it on any photo"):
        gr.Markdown("Your photo is made grayscale, cropped to a square, resized to 256 px, degraded exactly like "
                    "the training data, then restored. The scores compare against your photo.")
        with gr.Row():
            inp = gr.Image(type='pil', label='your photo')
            with gr.Column():
                std = gr.Slider(0.10, 0.30, value=0.19, step=0.01, label='speckle strength (std at 256 px)')
                seed = gr.Number(value=0, precision=0, label='noise seed')
                tta1 = gr.Checkbox(value=False, label='8× flip/rotate averaging (slower)')
                go1 = gr.Button('Degrade and restore', variant='primary')
        with gr.Row():
            o_clean, o_noisy = gr.Image(label='original (256 px)'), gr.Image(label='noisy input (128 px)')
            o_bic, o_out = gr.Image(label='bicubic'), gr.Image(label='model output')
        scores = gr.Textbox(label='scores vs original', lines=2)
        go1.click(simulate, [inp, std, tta1, seed], [o_clean, o_noisy, o_bic, o_out, scores])
    with gr.Tab("Restore a noisy image"):
        gr.Markdown("Upload a noisy 128×128 array (`.npy`, float) or an image. The output is 256×256.")
        with gr.Row():
            f_npy = gr.File(label='noisy .npy', file_types=['.npy'])
            f_img = gr.Image(type='pil', label='or a noisy image')
            tta2 = gr.Checkbox(value=False, label='8× flip/rotate averaging (slower)')
        go2 = gr.Button('Restore', variant='primary')
        with gr.Row():
            r_in, r_bic, r_out = gr.Image(label='input'), gr.Image(label='bicubic'), gr.Image(label='model output')
        r_file = gr.File(label='download output (.npy)')
        go2.click(restore_upload, [f_npy, f_img, tta2], [r_in, r_bic, r_out, r_file])

if __name__ == '__main__':
    demo.launch()
