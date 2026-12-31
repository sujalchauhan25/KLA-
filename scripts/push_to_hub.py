"""Upload trained weights to a Hugging Face model repo and (optionally) the demo to a Space.

    export HF_TOKEN=hf_...            # a token with write access (huggingface.co/settings/tokens)
    python scripts/push_to_hub.py --export /kaggle/working/export \
        --model-repo sujalchauhan/kla-speckle-sr-model --space-repo sujalchauhan/kla-speckle-sr-demo \
        --github https://github.com/sujalchauhan25/KLA-
"""
import argparse
import json
import os
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def model_card(results, model_repo, github):
    test = results.get('test', {})
    rows = "\n".join(f"| {k} | {v['ssim']:.4f} | {v['psnr']:.2f} |" for k, v in test.items())
    return f"""---
license: mit
tags: [image-restoration, denoising, super-resolution, speckle, nafnet, pytorch]
pipeline_tag: image-to-image
---

# GSDRNet: Grayscale Speckle Denoising and Restoration Network

A NAFNet U-Net ({results.get('n_params', 0)/1e6:.2f}M parameters, arch `{results.get('config', {}).get('arch', 'warp')}`)
that restores a noisy 128×128 grayscale image to a clean 256×256 one.

- Code and training details: {github or 'see GitHub'}
- Degradation it is trained for: `zoom(clean × gamma speckle, 0.5, order=3)`

## Test results ({results.get('n_test', '?')} held-out images, skimage SSIM)

| Method | SSIM | PSNR (dB) |
|---|---|---|
{rows}

## Usage

```python
from huggingface_hub import snapshot_download
from kla_restore import Restorer          # pip install git+{github or 'https://github.com/sujalchauhan25/KLA-'}
restore = Restorer(snapshot_download("{model_repo}"))
clean_256 = restore(noisy_128)            # numpy float array in, numpy float array out
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export', required=True, help="folder with model.pth, config.json, results.json")
    ap.add_argument('--model-repo', required=True)
    ap.add_argument('--space-repo', default=None)
    ap.add_argument('--github', default='')
    ap.add_argument('--private', action='store_true')
    a = ap.parse_args()

    api = HfApi(token=os.environ.get('HF_TOKEN'))
    results = json.load(open(os.path.join(a.export, 'results.json')))

    api.create_repo(a.model_repo, repo_type='model', private=a.private, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        for f in ('model.pth', 'config.json', 'results.json'):
            shutil.copy(os.path.join(a.export, f), d)
        open(os.path.join(d, 'README.md'), 'w').write(model_card(results, a.model_repo, a.github))
        api.upload_folder(folder_path=d, repo_id=a.model_repo, repo_type='model',
                          commit_message=f"weights from run {results.get('run')}")
    print(f"model  -> https://huggingface.co/{a.model_repo}")

    if a.space_repo:
        api.create_repo(a.space_repo, repo_type='space', space_sdk='gradio', private=a.private, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            for f in ('app.py', 'requirements.txt'):
                shutil.copy(os.path.join(ROOT, 'space', f), d)
            readme = open(os.path.join(ROOT, 'space', 'README.md')).read()
            readme = readme.replace('GITHUB_URL', a.github or '-').replace(
                'MODEL_URL', f"https://huggingface.co/{a.model_repo}")
            open(os.path.join(d, 'README.md'), 'w').write(readme)
            shutil.copytree(os.path.join(ROOT, 'kla_restore'), os.path.join(d, 'kla_restore'),
                            ignore=shutil.ignore_patterns('__pycache__'))
            json.dump({'model_repo': a.model_repo}, open(os.path.join(d, 'space_config.json'), 'w'))
            api.upload_folder(folder_path=d, repo_id=a.space_repo, repo_type='space', commit_message='update demo')
        print(f"space  -> https://huggingface.co/spaces/{a.space_repo}")


if __name__ == '__main__':
    main()
