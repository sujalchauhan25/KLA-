# Speckle Denoising + 2× Super-Resolution

A deep learning project that restores noisy grayscale images by performing **speckle noise removal and 2× super-resolution** using a NAFNet-based U-Net architecture.

The model takes a noisy **128×128 grayscale image** as input and generates a cleaner **256×256 grayscale image**.

## Demo

**Try the model:** [Hugging Face Demo](https://huggingface.co/spaces/sujalchauhan/kla-speckle-sr-demo)

**Trained model:** [Hugging Face Model Repository](https://huggingface.co/sujalchauhan/kla-speckle-sr-model)

## Project Overview

Images affected by speckle noise can lose important structural details. Traditional interpolation methods can increase image resolution, but they cannot effectively remove noise or reconstruct lost details.

This project uses a deep learning model trained on paired noisy and clean images to learn both tasks simultaneously:

- Speckle noise reduction.
- 2× image super-resolution.
- Reconstruction of fine image structures.
- Grayscale image restoration.

## Model Architecture

The project uses a **NAFNet-based U-Net architecture (WARP configuration)** for image restoration.

**Input:** Noisy grayscale image (128 × 128)

**Output:** Restored grayscale image (256 × 256)

The model learns the mapping:

`Noisy Low-Resolution Image → Clean High-Resolution Image`

## Dataset

The model is trained using paired grayscale image data.

The dataset contains 3,200 paired samples stored as NumPy (`.npy`) arrays.

Dataset structure:

```text
train-foml/
└── train/
    ├── GT/
    │   ├── 000001.npy
    │   ├── 000002.npy
    │   └── ...
    │
    └── NoisyLR/
        ├── 000001.npy
        ├── 000002.npy
        └── ...
```

- `GT`: Ground-truth clean high-resolution images (256 × 256).
- `NoisyLR`: Corresponding noisy low-resolution images (128 × 128).

The dataset is split into training, validation, and testing subsets using an 80:10:10 split.

**Dataset:** [Kaggle - Train FOML](https://www.kaggle.com/datasets/silentxor/train-foml)

## Noise Generation

The noisy low-resolution images are generated from clean images using a degradation pipeline involving gamma adjustment, speckle noise, and downsampling.

The documented degradation operation includes:

```python
zoom(clean * gamma_speckle, 0.5, order=3)
```

The model is trained on data following this degradation process, so inputs resembling the training distribution are recommended.

## Results

The model is evaluated using two image-quality metrics:

- **SSIM (Structural Similarity Index):** Measures structural similarity between restored and ground-truth images.
- **PSNR (Peak Signal-to-Noise Ratio):** Measures reconstruction quality in terms of pixel-level error.

### Example test result

| Method | SSIM | PSNR |
|---|---:|---:|
| Bicubic interpolation | 0.501 | 21.61 dB |
| Proposed model | **0.838** | **26.41 dB** |

These values represent one example test, not the average performance across the entire test set.

### Why compare against Bicubic?

Bicubic interpolation is a conventional resizing technique used as a baseline. It enlarges the image but does not learn to remove speckle noise.

Comparing against bicubic helps demonstrate the improvement achieved through the trained restoration model.

## Web Application

A Gradio application is deployed on Hugging Face Spaces.

It provides two modes:

1. **Try it on any photo**
   - Upload an image.
   - Convert it to grayscale.
   - Apply the degradation pipeline.
   - Restore it using the trained model.
   - Compare the restored image with the original.

2. **Restore a noisy image**
   - Upload a noisy `.npy` array or image.
   - Apply the trained restoration model.
   - Generate a 256 × 256 restored output.

Additional options include speckle strength, random noise seed, and 8× flip/rotation test-time augmentation.

## Repository Structure

```text
KLA-/
│
├── kla_restore/
│   └── Model architecture and inference code
│
├── notebooks/
│   └── kaggle_train.ipynb
│
├── scripts/
│   └── push_to_hub.py
│
├── space/
│   ├── app.py
│   └── requirements.txt
│
└── README.md
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/sujalchauhan25/KLA-.git
cd KLA-
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r space/requirements.txt
```

### 4. Download the trained model

Download the model files from the [Hugging Face Model Repository](https://huggingface.co/sujalchauhan/kla-speckle-sr-model).

Follow the model repository's expected directory structure and configuration.

### 5. Launch the application

```bash
python space/app.py
```

## Training

Model training was performed using Kaggle notebooks.

Training notebook:

```text
notebooks/kaggle_train.ipynb
```

The notebook covers:

- Dataset loading and validation.
- Train/validation/test splitting.
- Model initialization.
- Training and validation.
- Evaluation using SSIM and PSNR.
- Model checkpoint export.
- Hugging Face model deployment.

The trained weights are hosted separately on Hugging Face.

## Technologies Used

- Python
- PyTorch
- NumPy
- SciPy
- Pillow
- Matplotlib
- Gradio
- Kaggle
- Hugging Face Spaces

## Future Improvements

- Evaluate performance across the complete test dataset.
- Experiment with different noise distributions.
- Improve reconstruction of fine image details.
- Optimize inference speed.
- Explore larger and more diverse training datasets.

## Author

**Sujal Chauhan**

B.Tech — Artificial Intelligence

GitHub: [@sujalchauhan25](https://github.com/sujalchauhan25)

---

*This project explores deep learning-based image restoration through the combination of speckle denoising and single-image super-resolution.*