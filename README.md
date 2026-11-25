# Warli Generative AI — Complete Project Documentation

> AI-powered Warli tribal art analysis and generation using Autoencoder, Variational Autoencoder (VAE), and Transformer models.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Environment Setup](#3-environment-setup)
4. [Model Architecture Deep-Dive](#4-model-architecture-deep-dive)
   - 4.1 [Autoencoder (AE)](#41-autoencoder-ae)
   - 4.2 [Variational Autoencoder (VAE)](#42-variational-autoencoder-vae)
   - 4.3 [Transformer](#43-transformer)
5. [Running the Application](#5-running-the-application)
6. [Application Features](#6-application-features)
7. [Evaluation Metrics Explained](#7-evaluation-metrics-explained)
8. [Real-World Use Cases](#8-real-world-use-cases)
9. [Model Comparison](#9-model-comparison)
10. [Troubleshooting](#10-troubleshooting)
11. [Dependencies](#11-dependencies)

---

## 1. Project Overview

**Warli art** is a form of tribal painting originating from the Warli tribe of Maharashtra, India. It uses simple geometric shapes — circles, triangles, and squares — to depict human figures, nature, and daily life in a distinctive white-on-dark background style.

This project applies three deep learning architectures to Warli art:

| Goal | Model Used |
|---|---|
| Compress and reconstruct Warli images | Autoencoder |
| Learn a probabilistic latent space and generate new art | Variational Autoencoder |
| Understand patch-level patterns and reconstruct via attention | Transformer |

All three models take a **256×256 RGB Warli image** as input and produce a **256×256 RGB reconstruction** as output. The interactive Streamlit dashboard lets you upload any Warli image, run all three models, compare their reconstructions, and analyse metrics side-by-side.

---

## 2. Repository Structure

```
Warli_GenAI/
│
├── app/
│   └── app.py                          ← Main Streamlit dashboard (run this)
│
├── models/
│   ├── warli_autoencoder.keras         ← Autoencoder (single .keras file)
│   ├── encoder.keras/                  ← VAE Encoder (folder format)
│   │   ├── config.json
│   │   ├── model.weights.h5
│   │   └── metadata.json
│   ├── decoder.keras/                  ← VAE Decoder (folder format)
│   │   ├── config.json
│   │   ├── model.weights.h5
│   │   └── metadata.json
│   └── warli_cct_best.keras/           ← Transformer (folder format)
│       ├── config.json
│       ├── model.weights.h5
│       └── metadata.json
│
├── dataset/
│   ├── warli_train/                    ← Training images (97 files)
│   └── test/                           ← Test images (4 files)
│
├── data/test/                          ← Additional test images
│
├── venv/                               ← Python virtual environment
├── requirements.txt                    ← Pinned dependencies
│
├── train_warli_autoencoder.py          ← AE training script
├── train_warli_skip_vae.py             ← VAE training script
├── train_warli_transformer.py          ← Transformer V1 training script
├── train_warli_transformer_v2.py       ← Transformer V2 training script
│
├── vae_layers.py                       ← Sampling layer definition
├── transformer_layers.py              ← PatchExtractor, PatchEmbedding, TransformerBlock
│
├── test_autoencoder.py                 ← Standalone AE inference test
├── test_vae.py                         ← Standalone VAE inference test
├── test_transformer.py                 ← Standalone Transformer inference test
└── README.md                           ← This file
```

---

## 3. Environment Setup

### 3.1 Prerequisites

- Python **3.11.x** (tested with 3.11.9)
- pip 26+
- Windows 10/11 (project developed and tested on Windows)
- ~3 GB free disk space (for TensorFlow + models)

### 3.2 Create the Virtual Environment

```powershell
# From the project root
cd d:\GEN-AI\Warli_GenAI

python -m venv venv
```

### 3.3 Activate the Environment

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1

# Windows CMD
.\venv\Scripts\activate.bat
```

### 3.4 Install Dependencies

```powershell
pip install -r requirements.txt
```

This installs:

```
tensorflow==2.17.0
streamlit==1.40.0
numpy==1.26.4
pandas==2.2.3
matplotlib==3.9.4
pillow==10.4.0
scikit-learn==1.5.2
scikit-image==0.24.0
opencv-python==4.10.0.84
h5py==3.11.0
```

Installation takes 5–15 minutes depending on internet speed (TensorFlow is ~600 MB).

### 3.5 Verify Installation

```powershell
.\venv\Scripts\python.exe -c "import tensorflow as tf; print('TF:', tf.__version__)"
# Expected: TF: 2.17.0
```

---

## 4. Model Architecture Deep-Dive

### 4.1 Autoencoder (AE)

#### What It Is

A deterministic convolutional neural network that learns to compress an image into a compact representation and then reconstruct it. It is the simplest of the three models — no randomness, no attention, just compression and decompression.

#### Architecture — U-Net Style Skip-Connection Autoencoder

```
Input Image  [1, 256, 256, 3]
      │
  ┌───▼───────────────────────────────────────────────┐
  │  ENCODER                                          │
  │                                                   │
  │  Conv2D(32, 3×3, stride=2) + BN + ReLU           │  → [1, 128, 128, 32]  ─── skip1
  │  Conv2D(64, 3×3, stride=2) + BN + ReLU           │  → [1,  64,  64, 64]  ─── skip2
  │  Conv2D(128, 3×3, stride=2) + BN + ReLU          │  → [1,  32,  32, 128] ─── skip3
  │  Conv2D(256, 3×3, stride=2) + BN + ReLU          │  → [1,  16,  16, 256] ─── skip4
  │  Conv2D(256, 3×3, stride=1) + BN + ReLU          │  → [1,  16,  16, 256]  BOTTLENECK
  └───────────────────────────────────────────────────┘
      │
  ┌───▼───────────────────────────────────────────────┐
  │  DECODER (with skip connections from encoder)     │
  │                                                   │
  │  ConvTranspose(256) + BN + Concat(skip4)         │  → [1,  32,  32, 512]
  │  ConvTranspose(128) + BN + Concat(skip3)         │  → [1,  64,  64, 256]
  │  ConvTranspose(64)  + BN + Concat(skip2)         │  → [1, 128, 128, 128]
  │  ConvTranspose(32)  + BN + Concat(skip1)         │  → [1, 256, 256,  64]
  │  Conv2D(3, sigmoid)                              │  → [1, 256, 256,   3]
  └───────────────────────────────────────────────────┘
      │
Output Image [1, 256, 256, 3]
```

**Key design choices:**
- **Skip connections** pass spatial details from encoder layers directly to corresponding decoder layers, preserving fine edge and texture information that would otherwise be lost in compression
- **Batch Normalization** after every convolution stabilises training and speeds convergence
- **Sigmoid activation** at the output clamps pixel values to [0, 1]
- **Loss function:** `0.7 × MSE + 0.3 × (1 − SSIM)` — combines pixel-level accuracy with structural similarity

#### Model File

| Property | Value |
|---|---|
| File | `models/warli_autoencoder.keras` |
| Format | Single Keras file |
| Input shape | `(None, 256, 256, 3)` |
| Output shape | `(None, 256, 256, 3)` |
| Parameters | ~37 million |
| Custom layers needed | None |

#### How Inference Works

```python
# 1. Load model
model = tf.keras.models.load_model("models/warli_autoencoder.keras", compile=False)

# 2. Preprocess image
image = Image.open("warli.jpg").convert("RGB").resize((256, 256))
x = np.array(image, dtype=np.float32) / 255.0      # normalize to [0, 1]
x = np.expand_dims(x, axis=0)                       # add batch dim → [1, 256, 256, 3]

# 3. Run inference
reconstruction = model.predict(x)                   # → [1, 256, 256, 3]
reconstruction = np.clip(reconstruction[0], 0, 1)   # clip output
```

---

### 4.2 Variational Autoencoder (VAE)

#### What It Is

The VAE extends the autoencoder idea with probability theory. Instead of learning a fixed compressed code, the encoder learns the **parameters of a probability distribution** (mean μ and variance σ²) over the latent space. This makes the latent space continuous and structured — you can sample from it to generate entirely new artwork.

#### Architecture — ResNet-style VAE with Spatial Latent

```
Input Image  [1, 256, 256, 3]
      │
  ┌───▼───────────────────────────────────────────────┐
  │  ENCODER (encoder.keras)                          │
  │                                                   │
  │  ResBlock(32)  + GroupNorm                       │  → [1, 256, 256, 32]
  │  ResBlock(64)  + GroupNorm + stride=2            │  → [1, 128, 128, 64]
  │  ResBlock(128) + GroupNorm + stride=2            │  → [1,  64,  64, 128]
  │  ResBlock(256) + GroupNorm + stride=2            │  → [1,  32,  32, 256]
  │  MultiHeadAttention (self-attention at 32×32)    │  → [1,  32,  32, 256]
  │  ResBlock(256) + GroupNorm + stride=2            │  → [1,  32,  32, 256]
  │                                                   │
  │  Conv2D(32, 1×1) → mean_logvar                  │  → [1,  32,  32,  32]
  └───────────────────────────────────────────────────┘
      │
      │  Split on channel axis (C=32 → 16 + 16)
      │
  z_mean    [1, 32, 32, 16]
  z_log_var [1, 32, 32, 16]
      │
  Reparameterization:  z = z_mean + exp(0.5 × z_log_var) × ε,  ε ~ N(0, I)
      │
      ▼
      z  [1, 32, 32, 16]
      │
  ┌───▼───────────────────────────────────────────────┐
  │  DECODER (decoder.keras)                          │
  │                                                   │
  │  ResBlock(256) + GroupNorm + upsample            │  → [1,  64,  64, 256]
  │  ResBlock(128) + GroupNorm + upsample            │  → [1, 128, 128, 128]
  │  ResBlock(64)  + GroupNorm + upsample            │  → [1, 256, 256,  64]
  │  ResBlock(32)  + GroupNorm                       │  → [1, 256, 256,  32]
  │  Conv2D(3, sigmoid)                              │  → [1, 256, 256,   3]
  └───────────────────────────────────────────────────┘
      │
Output Image [1, 256, 256, 3]
```

**Key design choices:**
- **GroupNormalization** instead of BatchNorm — more stable for small batch sizes, works better when features have different statistics
- **Self-attention at the bottleneck** (32×32 resolution) lets the encoder capture long-range spatial relationships — a figure on the left can influence the encoding of a figure on the right
- **Spatial latent** `[32, 32, 16]` instead of a flat vector — preserves spatial structure and allows higher-resolution generation
- **Reparameterization trick** makes the sampling operation differentiable so gradients flow through it during training
- **Loss:** `MSE + 0.5×MAE + 0.1×(1−SSIM) + β×KL` where KL = KL divergence between learned posterior and N(0,1) prior

#### The KL Divergence Term

```
KL = -0.5 × Σ(1 + log(σ²) − μ² − σ²)
```

This term forces the latent distribution to stay close to a standard normal, which:
- Prevents the encoder from using arbitrary, unstructured codes
- Makes interpolation between latent codes produce meaningful results
- Ensures that random samples from N(0,1) produce valid-looking images

#### Model Files

| Property | Encoder | Decoder |
|---|---|---|
| Folder | `models/encoder.keras/` | `models/decoder.keras/` |
| Input shape | `(None, 256, 256, 3)` | `(None, 32, 32, 16)` |
| Output shape | `(None, 32, 32, 32)` | `(None, 256, 256, 3)` |
| Parameters | ~3.5 million | ~3.9 million |
| Custom layers | `GroupNormalization` | `GroupNormalization` |

#### How Inference Works — Reconstruction

```python
# Load
enc = load_folder_model("models/encoder.keras", {"GroupNormalization": GroupNormalization})
dec = load_folder_model("models/decoder.keras", {"GroupNormalization": GroupNormalization})

# Preprocess
x = preprocess(image)  # [1, 256, 256, 3]

# Encode → split mean/logvar
mean_logvar = enc.predict(x)       # [1, 32, 32, 32]
z_mean    = mean_logvar[..., :16]  # [1, 32, 32, 16]
z_log_var = mean_logvar[..., 16:]  # [1, 32, 32, 16]

# Reparameterize
eps = np.random.normal(0, 1, z_mean.shape)
z   = z_mean + np.exp(0.5 * z_log_var) * eps

# Decode
reconstruction = dec.predict(z)    # [1, 256, 256, 3]
```

#### How Inference Works — Generation (New Art)

```python
# Encode a reference image to get a starting latent point
mean_logvar = enc.predict(x)
z_mean    = mean_logvar[..., :16]
z_log_var = mean_logvar[..., 16:]

# Sample a NEW random z near that point
eps = np.random.normal(0, 1, z_mean.shape)
z_new = z_mean + np.exp(0.5 * z_log_var) * eps

# Decode the new z → new artwork
new_image = dec.predict(z_new)
```

Each call with a different `eps` produces a different artwork that is stylistically consistent with Warli patterns but not a copy of any training image.

---

### 4.3 Transformer

#### What It Is

The Transformer processes the image as a sequence of small patches and uses **multi-head self-attention** to capture relationships between distant parts of the image. Unlike the AE and VAE which use convolutions (local operations), the Transformer sees the entire image globally from the first layer.

#### Architecture — Vision Transformer Autoencoder (ViT-AE)

```
Input Image  [1, 256, 256, 3]
      │
  ┌───▼─────────────────────────────────────────────────┐
  │  PATCH EXTRACTION (PatchExtractor)                  │
  │                                                     │
  │  Divide 256×256 image into 8×8 pixel patches       │
  │  32 × 32 grid = 1024 patches                       │
  │  Each patch: 8×8×3 = 192 values (flattened)        │
  └─────────────────────────────────────────────────────┘
      │  [1, 1024, 192]
  ┌───▼─────────────────────────────────────────────────┐
  │  PATCH EMBEDDING (PatchEmbedding)                   │
  │                                                     │
  │  Dense(192 → 256)  projection per patch            │
  │  + Learned positional embeddings (1024 positions)  │
  └─────────────────────────────────────────────────────┘
      │  [1, 1024, 256]
  ┌───▼─────────────────────────────────────────────────┐
  │  6 × TransformerBlock                               │
  │                                                     │
  │  Each block:                                        │
  │    LayerNorm → MultiHeadAttention(8 heads) → Add   │
  │    LayerNorm → MLP(256→1024→256, GELU) → Add       │
  └─────────────────────────────────────────────────────┘
      │  [1, 1024, 256]
  ┌───▼─────────────────────────────────────────────────┐
  │  FEATURE REFINEMENT                                 │
  │                                                     │
  │  LayerNorm (transformer_output_norm)               │
  │  Dense(256 → 256)  (feature_refinement)            │
  │  LayerNorm (feature_norm)                          │
  └─────────────────────────────────────────────────────┘
      │  [1, 1024, 256]  ← feature extraction point
  ┌───▼─────────────────────────────────────────────────┐
  │  RECONSTRUCTION HEAD                                │
  │                                                     │
  │  Dense(256 → 192, sigmoid)  per patch              │
  │  Lambda: patches_to_image                          │
  │    reshape [1, 1024, 192] → [1, 32, 32, 8, 8, 3]  │
  │    transpose → [1, 256, 256, 3]                    │
  └─────────────────────────────────────────────────────┘
      │
Output Image [1, 256, 256, 3]  AND  Feature Vector [1, 256]
```

**Key design choices:**
- **8×8 patches** (1024 patches total) — finer granularity than 16×16 patches, capturing more local detail while still enabling global attention
- **256-dimensional embedding** — each patch is projected to 256 dimensions, balancing capacity and efficiency
- **8 attention heads** — each head specialises in a different type of relationship (proximity, symmetry, contrast, etc.)
- **GELU activation** in MLP — smoother than ReLU, empirically better for transformer architectures
- **Positional embeddings are learned** (not sinusoidal) — the model learns what positions mean in the context of Warli art
- **Feature extraction layer** `feature_norm` outputs a 256-dim vector per patch — mean-pooled to get a global image descriptor

#### The Attention Mechanism

For each patch, attention computes how much it should "attend to" every other patch:

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) × V
```

In practice, a figure's head patch attends strongly to its body patches, and decorative border patches attend to other border patches. The model learns these spatial relationships from data, not from hand-coded rules.

#### Model File

| Property | Value |
|---|---|
| Folder | `models/warli_cct_best.keras/` |
| Model name | `warli_transformer_v2` |
| Input shape | `(None, 256, 256, 3)` |
| Output shape | `(None, 256, 256, 3)` |
| Parameters | ~3.6 million |
| Custom layers | `PatchExtractor`, `PatchEmbedding`, `TransformerBlock`, `patches_to_image` |

#### How Inference Works

```python
# Load
tr = load_folder_model("models/warli_cct_best.keras", {
    "PatchExtractor":   PatchExtractor,
    "PatchEmbedding":   PatchEmbedding,
    "TransformerBlock": TransformerBlock,
    "patches_to_image": patches_to_image,
})

# Preprocess
x = preprocess(image)  # [1, 256, 256, 3]

# Full reconstruction
reconstruction = tr.predict(x)   # [1, 256, 256, 3]

# Feature extraction (intermediate layer output)
feat_model = tf.keras.Model(inputs=tr.input, outputs=tr.get_layer("feature_norm").output)
token_features = feat_model.predict(x)   # [1, 1024, 256]  — one 256-dim vector per patch
feature_vector = np.mean(token_features, axis=1)  # [1, 256]  — mean-pooled global descriptor
```

---

## 5. Running the Application

### 5.1 Quick Start

```powershell
cd d:\GEN-AI\Warli_GenAI
.\venv\Scripts\python.exe -m streamlit run app\app.py --server.port 8501
```

Then open **http://localhost:8501** in your browser.

### 5.2 What Happens at Startup

1. Streamlit initialises the page layout and injects the dark dashboard CSS
2. All 4 model files are loaded from `models/` into memory (cached with `@st.cache_resource` — loaded only once per session)
3. Sidebar shows green dots next to each model once loaded
4. If any model fails to load, a red error is shown with the full traceback

### 5.3 Step-by-Step Usage

**Step 1 — Upload an image**
- Click "Browse files" or drag a `.jpg`, `.jpeg`, or `.png` file
- The image is automatically resized to 256×256 and normalised to [0, 1] for all models

**Step 2 — Run a model**
- Click the tab for the model you want (Autoencoder, VAE, or Transformer)
- Click the "Generate" or "Run" button
- Results appear below with side-by-side original vs. reconstruction

**Step 3 — Read the metrics**
- MSE, MAE, PSNR, SSIM, and Latency are shown as cards
- A quality badge (Excellent / Moderate / Low) is shown based on PSNR

**Step 4 — Compare models**
- All runs are logged in the Performance Dashboard tab
- Bar charts compare PSNR, SSIM, MSE, and latency across all models run so far

**Step 5 — Generate new art (VAE only)**
- After running VAE reconstruction at least once, go to "Generate New Artwork"
- Adjust the slider for number of samples (1–4)
- Each click generates a different artwork by sampling a new random ε

---

## 6. Application Features

### Autoencoder Tab
- One-click reconstruction of any uploaded Warli image
- 5 metric cards: MSE, MAE, PSNR, SSIM, Latency
- Reconstruction quality badge (Excellent / Moderate / Low)
- Saves output to `outputs/autoencoder/reconstruction.png`

### VAE Tab
- **Reconstruction mode:** encode → reparameterise → decode, with full metrics
- **Latent space diagnostics:** spatial latent shape, KL divergence, number of active dimensions
- **Generation mode:** sample a fresh z and generate a new artwork (1–4 samples)
- Saves each output to `outputs/vae/`

### Transformer Tab
- Full image reconstruction with metrics
- Feature extraction from the `feature_norm` layer
- 256-dimensional feature vector displayed as a line chart
- Feature quality stats: L2 norm, sparsity, standard deviation
- Saves feature vector to `outputs/transformer/features.npy`

### Performance Dashboard Tab
- Run history table with all models, timestamps, and metrics
- Side-by-side bar charts: PSNR, SSIM, MSE, latency
- Best model callout (highest PSNR this session)
- Metric definitions expander

### Model Information Tab
- Input/output shapes for all 4 models
- Parameter counts
- Bar chart comparing model sizes

---

## 7. Evaluation Metrics Explained

### MSE — Mean Squared Error

```
MSE = (1/N) × Σ (original_pixel - reconstructed_pixel)²
```

- Range: 0 to 1 (for normalised [0,1] images)
- **Lower is better**
- Penalises large errors heavily (squaring amplifies outliers)
- Typical good value: < 0.01

### MAE — Mean Absolute Error

```
MAE = (1/N) × Σ |original_pixel - reconstructed_pixel|
```

- Range: 0 to 1
- **Lower is better**
- More robust than MSE to outlier pixels
- Typical good value: < 0.05

### PSNR — Peak Signal-to-Noise Ratio

```
PSNR = 20 × log₁₀(MAX) - 10 × log₁₀(MSE)     [dB]
```

Where MAX = 1.0 for normalised images.

- Range: 0 to ∞ (higher = better)
- **Quality guide:**
  - ≥ 30 dB → Excellent (visually near-identical)
  - 20–30 dB → Moderate (visible but minor degradation)
  - < 20 dB → Low (noticeable artifacts)
- Industry standard for image compression evaluation

### SSIM — Structural Similarity Index

```
SSIM(x, y) = [luminance] × [contrast] × [structure]
           = (2μxμy + C1)(2σxy + C2) / (μx² + μy² + C1)(σx² + σy² + C2)
```

- Range: -1 to 1
- **1.0 means structurally identical**
- Measures luminance, contrast, and structure simultaneously
- Correlates better with human visual perception than MSE/PSNR alone
- Computed using scikit-image with channel-aware comparison

### KL Divergence (VAE only)

```
KL = -0.5 × mean(1 + log(σ²) - μ² - σ²)
```

- Measures how far the learned posterior is from the standard normal prior N(0,1)
- **Lower is more regularised** (latent space is more structured)
- Very high KL (> 10) suggests the model is storing too much information deterministically
- Very low KL (≈ 0) suggests posterior collapse (the encoder ignores the input)
- Healthy range: 0.1 – 5.0

### Latency

Wall-clock time (in milliseconds) for a single forward pass on the current hardware. Measured with `time.perf_counter()` for high precision. Includes only model inference time, not preprocessing or postprocessing.

---

## 8. Real-World Use Cases

### 8.1 Autoencoder Use Cases

#### Cultural Art Preservation & Restoration
Warli paintings stored as low-resolution scans or damaged photographs can be fed through the autoencoder to produce a cleaned, reconstructed version. The skip connections preserve fine line work and geometric patterns that compression would otherwise blur.

**Example workflow:**
1. Scan a physical Warli painting at any resolution
2. Resize to 256×256 and run through the AE
3. The reconstruction removes sensor noise and compression artifacts
4. Use the output as a cleaned master copy for archiving

#### Anomaly Detection for Art Authentication
Since the AE is trained only on genuine Warli art, it reconstructs authentic pieces well (low MSE) but fails to reconstruct non-Warli or forged pieces (high MSE). The reconstruction error becomes an authentication signal.

**Example workflow:**
1. Present a suspected forgery or non-Warli painting
2. If PSNR < 20 dB on reconstruction, the painting deviates significantly from the learned Warli distribution
3. Flag it for expert review

#### Compression for Digital Archives
The bottleneck of the AE (16×16×256 spatial features) is significantly smaller than the original image. This latent representation can be stored instead of the full image for space-efficient archiving.

#### Style Transfer Preprocessing
The AE latent representation can serve as a style-normalised input for downstream style transfer tasks — stripping non-Warli visual noise before applying Warli style to other images.

---

### 8.2 Variational Autoencoder Use Cases

#### Generative Art Creation
The VAE's continuous, structured latent space enables true creative generation. Artists can:
- Generate novel Warli compositions that never existed
- Interpolate smoothly between two Warli images to create transitional artworks
- Explore the latent space to find new aesthetic directions

**Example workflow:**
1. Upload two different Warli paintings (A and B)
2. Encode both to get z_A and z_B
3. Interpolate: z_lerp = (1-t)×z_A + t×z_B for t ∈ [0, 1]
4. Decode z_lerp at multiple t values to create a visual transition series

#### Data Augmentation for Warli Art Classifiers
Small training datasets are a common challenge for tribal art AI. The VAE can generate thousands of realistic synthetic Warli images to augment training data for downstream classifiers.

**Example workflow:**
1. Train VAE on 97 real Warli images
2. Sample 1000 random z vectors from N(0,1)
3. Decode all 1000 → synthetic Warli dataset
4. Use to train a Warli style classifier with better generalisation

#### Content-Aware Warli Wallpaper/Textile Generation
Textile designers can use the VAE to generate unique Warli-inspired patterns for fabric printing or digital wallpapers. Each generation call produces a unique, never-before-seen design.

#### Educational Tools for Tribal Art
Museums and educational platforms can use the VAE to create interactive exhibits where visitors generate their own Warli-style artwork, understanding the patterns through exploration.

#### Latent Space Exploration for Art Research
Researchers studying tribal art can analyse the structure of the learned latent space to understand what visual features define Warli art — which dimensions encode figure density, border patterns, animal motifs, etc.

---

### 8.3 Transformer Use Cases

#### Fine-Grained Pattern Recognition
The attention mechanism captures long-range relationships between patches. It can tell that a triangular figure in one corner is compositionally related to a matching figure on the opposite side — something convolution-based models miss.

**Use in cultural analysis:** Identify whether a painting follows traditional Warli compositional rules (central circular motif, symmetric figures, rhythmic repetition) purely from patch-level attention patterns.

#### Image Retrieval and Similarity Search
The 256-dimensional feature vector extracted from `feature_norm` is a compact semantic fingerprint of the Warli painting. This vector can power a similarity search engine:

**Example workflow:**
1. Extract 256-D feature vectors for all paintings in a museum collection
2. For a new painting, extract its feature vector
3. Find the top-K nearest neighbours using cosine similarity
4. Return visually similar paintings from the archive

```python
# Cosine similarity between two feature vectors
similarity = np.dot(feat_a, feat_b) / (np.linalg.norm(feat_a) * np.linalg.norm(feat_b))
```

#### Multi-Scale Style Analysis
The 1024 token feature map `[1024, 256]` (one 256-D vector per 8×8 patch) enables localised analysis:
- Which regions of the painting are most unique?
- Which patches deviate from the typical Warli style?
- Where are the most visually complex regions?

**Use case:** Automated provenance analysis — identifying whether a painting came from a particular village or artist school based on regional style differences captured in patch-level features.

#### Transfer Learning Base for Downstream Tasks
The Transformer's pre-trained weights can be used as a starting point for other Warli art tasks:
- **Warli art classification** — freeze the Transformer backbone, add a classification head
- **Region segmentation** — use patch features to segment figures, borders, and backgrounds
- **Caption generation** — connect to a language model using the global feature vector as a visual prompt

#### Reconstruction Quality Benchmarking
Since the Transformer reconstructs from scratch using global context (not memorising local patches), its reconstruction quality serves as a measure of how much global structure a painting contains. Paintings with strong compositional regularity (symmetric, repetitive patterns) are reconstructed better.

---

## 9. Model Comparison

### Architecture Comparison

| Property | Autoencoder | VAE | Transformer |
|---|---|---|---|
| Core mechanism | Convolution + Skip | Convolution + Attention + KL | Patch attention |
| Latent type | Deterministic spatial | Probabilistic spatial | Sequence tokens |
| Latent shape | 16×16×256 | 32×32×16 | 1024×256 |
| Parameters | ~37M | ~7.4M (enc+dec) | ~3.6M |
| Can generate new art | No | Yes | No |
| Captures global context | Partial (via skip) | Yes (attention in encoder) | Yes (all layers) |
| Custom layers needed | None | GroupNormalization | PatchExtractor, PatchEmbedding, TransformerBlock |
| Training loss | MSE + SSIM | MSE + MAE + SSIM + KL | MSE |

### When to Use Which Model

| Task | Best Model | Reason |
|---|---|---|
| Highest fidelity reconstruction | Autoencoder | 37M params, skip connections, trained specifically for reconstruction |
| Generating new Warli art | VAE | Probabilistic latent space enables sampling |
| Feature extraction for search | Transformer | 256-D semantic token features |
| Art authentication | Autoencoder | Highest reconstruction quality; outliers show up clearly |
| Data augmentation | VAE | Can generate many diverse samples |
| Style analysis | Transformer | Patch-level attention reveals compositional patterns |
| Running on low memory | VAE / Transformer | 3.5–3.9M params vs 37M for AE |

### Typical Performance on Warli Images

| Metric | Autoencoder | VAE | Transformer |
|---|---|---|---|
| PSNR | ~25–32 dB | ~22–28 dB | ~20–26 dB |
| SSIM | ~0.85–0.95 | ~0.75–0.90 | ~0.70–0.88 |
| Latency (CPU) | ~500–1500 ms | ~200–600 ms | ~300–800 ms |

*Values are approximate and depend on image content and hardware.*

---

## 10. Troubleshooting

### App does not start

```powershell
# Make sure you are in the project root
cd d:\GEN-AI\Warli_GenAI

# Use the venv Python explicitly
.\venv\Scripts\python.exe -m streamlit run app\app.py
```

### "Module not found" error

The system Python is being used instead of the venv Python. Always use the full path `.\venv\Scripts\python.exe` or activate the venv first.

### Model fails to load — "Missing model.weights.h5"

The folder structure is wrong. Each folder-format model must look exactly like this:

```
models/encoder.keras/
    config.json        ← required
    model.weights.h5   ← required
    metadata.json      ← optional but recommended
```

### "GroupNormalization not found" error

The VAE models use `GroupNormalization` which is defined inline in `app.py`. Make sure you are running `app/app.py` and not any other script.

### "patches_to_image not found" error

The Transformer uses `patches_to_image` as a registered Keras function inside a Lambda layer. It must be decorated with `@tf.keras.utils.register_keras_serializable(package="warli")` before the model is loaded. This is already handled in `app/app.py`.

### Black/blank reconstruction from VAE

This happens when the latent z is out-of-distribution. Make sure to run "VAE Reconstruction" before "Generate New Artwork" to warm up the encoder.

### Low PSNR (< 20 dB) on all models

This is expected for non-Warli images. All three models are trained only on Warli art. Non-Warli images will reconstruct poorly, which is by design.

### Slow inference

All models run on CPU (no GPU required). Typical inference times on a modern CPU:
- AE: 500 ms – 2 s
- VAE: 200 ms – 800 ms
- Transformer: 300 ms – 1.5 s

TensorFlow may print oneDNN warnings at startup — these are informational only and do not affect correctness.

---

## 11. Dependencies

| Package | Version | Purpose |
|---|---|---|
| tensorflow | 2.17.0 | Model loading and inference |
| streamlit | 1.40.0 | Web dashboard UI |
| numpy | 1.26.4 | Array operations, latent sampling |
| pandas | 2.2.3 | Performance log table in dashboard |
| matplotlib | 3.9.4 | Available for custom plots |
| pillow | 10.4.0 | Image loading, resizing, saving |
| scikit-learn | 1.5.2 | Utility ML tools |
| scikit-image | 0.24.0 | SSIM computation (structural_similarity) |
| opencv-python | 4.10.0.84 | Image processing utilities |
| h5py | 3.11.0 | Reading `.h5` weight files |

---

## Quick Reference — Run Commands

```powershell
# Create environment (once)
python -m venv venv

# Install dependencies (once)
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Run the app
.\venv\Scripts\python.exe -m streamlit run app\app.py --server.port 8501

# Open in browser
# http://localhost:8501
```

---

*Warli Generative AI — Autoencoder · Variational Autoencoder · Transformer*
*Built with TensorFlow 2.17 and Streamlit 1.40*
