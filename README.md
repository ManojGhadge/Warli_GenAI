# Warli Generative AI

> AI-powered Warli tribal art analysis, reconstruction, and generation using five deep learning architectures — Autoencoder, Variational Autoencoder, Transformer, Stable Diffusion + LoRA, and StyleGAN2.

**Live App:** https://ghadgem008-warli-genai.hf.space  
**GitHub:** https://github.com/ManojGhadge/Warli_GenAI

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Environment Setup](#3-environment-setup)
4. [All Five Models — Architecture, Use, Uniqueness](#4-all-five-models)
   - 4.1 [Autoencoder](#41-autoencoder)
   - 4.2 [Variational Autoencoder (VAE)](#42-variational-autoencoder-vae)
   - 4.3 [Transformer](#43-transformer)
   - 4.4 [Diffusion — Stable Diffusion + LoRA](#44-diffusion--stable-diffusion--lora)
   - 4.5 [StyleGAN2 (GAN)](#45-stylegan2-gan)
5. [AI Variation Generator](#5-ai-variation-generator)
6. [Running the Application](#6-running-the-application)
7. [Application Tabs](#7-application-tabs)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Model Comparison](#9-model-comparison)
10. [Dependencies](#10-dependencies)

---

## 1. Project Overview

**Warli art** is a tribal painting tradition originating from the Warli community of Maharashtra, India. It uses white geometric shapes — circles, triangles, squares — on a terracotta-brown background to depict human figures, animals, nature, and daily life.

This project applies five different generative AI architectures to Warli art, covering both **reconstruction** (understanding existing art) and **generation** (creating new art):

| Model | Type | Input | Output |
|---|---|---|---|
| Autoencoder | Reconstruction | Warli image | Cleaned reconstruction |
| VAE | Reconstruction + Generation | Warli image | Reconstruction / new art |
| Transformer | Reconstruction + Feature Extraction | Warli image | Reconstruction + 256-D features |
| Diffusion (SD+LoRA) | Text-to-Image Generation | Text prompt | 512×512 Warli painting |
| StyleGAN2 | Image Generation | Random noise | 256×256 Warli painting |

**What makes this project unique:**
> Five different generative AI paradigms — deterministic AE, probabilistic VAE, attention-based Transformer, iterative diffusion, adversarial GAN — all applied to the same culturally specific dataset. The comparison between architectures on a single meaningful domain is itself a contribution: we empirically demonstrate which architecture is best for restoration vs. generation vs. feature extraction on tribal art.

---

## 2. Repository Structure

```
Warli_GenAI/
│
├── app/
│   ├── app.py                        ← Main Streamlit dashboard (8 tabs)
│   └── download_models.py            ← Auto-downloads model weights from HF Hub
│
├── features/
│   └── vae_variation.py              ← AI Variation Generator logic
│
├── models/
│   ├── warli_autoencoder.keras       ← Autoencoder (single .keras file, 424 MB)
│   ├── encoder.keras/                ← VAE Encoder (config.json + model.weights.h5)
│   ├── decoder.keras/                ← VAE Decoder (config.json + model.weights.h5)
│   ├── warli_cct_best.keras/         ← Transformer (config.json + model.weights.h5)
│   ├── diffusion.keras/              ← Stable Diffusion LoRA weights (.safetensors)
│   └── gan/                          ← StyleGAN2-ADA checkpoint (.pkl)
│
├── stylegan2/                        ← StyleGAN2-ADA source (NVIDIA repo)
├── dataset/                          ← 97 Warli training images
│
├── train_warli_autoencoder.py        ← AE training script (reference)
├── train_warli_skip_vae.py           ← VAE training script (reference)
├── train_warli_transformer_v2.py     ← Transformer training script (reference)
├── transformer_layers.py             ← Custom Keras layers for Transformer
├── vae_layers.py                     ← Custom Sampling layer for VAE
│
├── requirements.txt                  ← All Python dependencies (pinned)
├── README.md                         ← This file
└── DEPLOYMENT.md                     ← Step-by-step HF Spaces deployment guide
```

---

## 3. Environment Setup

### Prerequisites
- Python **3.11.x**
- pip 26+
- Windows 10/11
- ~5 GB free disk space (TF + PyTorch + SD base model)

### Create and activate virtual environment

```powershell
cd d:\GEN-AI\Warli_GenAI
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install all dependencies

```powershell
pip install -r requirements.txt
```

### Run the app

```powershell
.\venv\Scripts\python.exe -m streamlit run app\app.py --server.port 8501
```

Open **http://localhost:8501**

---

## 4. All Five Models

---

### 4.1 Autoencoder

#### What it does
Compresses a Warli image to a compact spatial bottleneck (16×16×256) and reconstructs it. Deterministic — same input always gives the same output.

#### Architecture
U-Net style convolutional autoencoder with **skip connections**.

```
Input [1,256,256,3]
  │
  Encoder:
  Conv2D(32, stride=2) + BN + ReLU  → [1,128,128,32]  → skip1
  Conv2D(64, stride=2) + BN + ReLU  → [1,64,64,64]    → skip2
  Conv2D(128,stride=2) + BN + ReLU  → [1,32,32,128]   → skip3
  Conv2D(256,stride=2) + BN + ReLU  → [1,16,16,256]   → skip4
  Conv2D(256,stride=1) + BN + ReLU  → [1,16,16,256]   BOTTLENECK
  │
  Decoder:
  ConvTranspose(256) + Concat(skip4) → [1,32,32,512]
  ConvTranspose(128) + Concat(skip3) → [1,64,64,256]
  ConvTranspose(64)  + Concat(skip2) → [1,128,128,128]
  ConvTranspose(32)  + Concat(skip1) → [1,256,256,64]
  Conv2D(3, sigmoid)                 → [1,256,256,3]
```

| Property | Value |
|---|---|
| Parameters | ~37 million |
| Input / Output | 256×256×3 → 256×256×3 |
| Loss | 0.7 × MSE + 0.3 × (1 − SSIM) |
| Custom layers | None |
| File | `models/warli_autoencoder.keras` |

#### Real-world uses
- **Cultural heritage restoration** — Remove noise, fading, and scan artifacts from photographs of Warli paintings stored in museum archives
- **Art authentication** — The AE reconstructs authentic Warli art with low MSE. A forgery or non-Warli painting produces high MSE, flagging it for expert review
- **Digital compression** — Store the 16×16×256 latent code instead of the full image — 256× smaller representation for large-scale archives
- **Preprocessing pipeline** — Use AE reconstruction as a cleaned input to downstream classifiers or style transfer systems

#### Uniqueness
> The skip connections preserve geometric precision — the fine white line work and dot patterns that define Warli art are retained in reconstruction rather than blurred. With 37M parameters it has the highest reconstruction fidelity of all five models. Its reconstruction error is a reliable authentication metric because it was trained exclusively on Warli art.

---

### 4.2 Variational Autoencoder (VAE)

#### What it does
Learns a **probabilistic latent space** over Warli art. The encoder outputs a distribution (mean + variance) rather than a fixed code. This makes the latent space continuous — you can sample from it to generate new art.

#### Architecture
ResNet-style VAE with **GroupNormalization** and **self-attention at the bottleneck**.

```
Input [1,256,256,3]
  │
  Encoder:
  ResBlock(32) + GroupNorm              → [1,256,256,32]
  ResBlock(64) + GroupNorm + stride=2   → [1,128,128,64]
  ResBlock(128)+ GroupNorm + stride=2   → [1,64,64,128]
  ResBlock(256)+ GroupNorm + stride=2   → [1,32,32,256]
  MultiHeadAttention (self-attention)   → [1,32,32,256]
  Conv2D(32, 1×1) = mean_logvar        → [1,32,32,32]
  Split: z_mean [1,32,32,16] | z_log_var [1,32,32,16]
  │
  Reparameterization:
  z = z_mean + exp(0.5 × z_log_var) × ε,   ε ~ N(0,I)
  │
  Decoder:
  ResBlock(256)+ GroupNorm + upsample   → [1,64,64,256]
  ResBlock(128)+ GroupNorm + upsample   → [1,128,128,128]
  ResBlock(64) + GroupNorm + upsample   → [1,256,256,64]
  ResBlock(32) + GroupNorm              → [1,256,256,32]
  Conv2D(3, sigmoid)                    → [1,256,256,3]
```

| Property | Encoder | Decoder |
|---|---|---|
| Parameters | ~3.5M | ~3.9M |
| Input | 256×256×3 | 32×32×16 |
| Output | 32×32×32 (mean+logvar) | 256×256×3 |
| Loss | MSE + 0.5×MAE + 0.1×(1−SSIM) + β×KL | — |
| Custom layers | GroupNormalization | GroupNormalization |

**Reparameterization trick:**
```
z = z_mean + exp(0.5 × z_log_var) × ε
```
This makes random sampling differentiable — gradients flow through μ and σ during training, enabling end-to-end learning of the probabilistic latent space.

**KL Divergence term:**
```
KL = −0.5 × Σ(1 + log σ² − μ² − σ²)
```
Forces the latent distribution toward N(0,1), making the space smooth and interpolatable.

#### Real-world uses
- **New Warli art generation** — Sample random z → decode → novel painting that never existed, stylistically consistent with the training corpus
- **Data augmentation** — Generate thousands of synthetic Warli images to train downstream classifiers on a small 97-image dataset
- **Latent interpolation** — Encode two paintings, blend their z vectors, decode each step — creates a smooth visual transition between two artworks for research or exhibition
- **Textile and product design** — Generate unique Warli-inspired patterns for fabric printing, packaging, home décor on demand
- **Interactive museum exhibits** — Visitors generate their own unique Warli artwork by clicking a button; each result is different and authentically Warli

#### Uniqueness
> The spatial latent [32×32×16] preserves spatial structure unlike flat-vector VAEs — position information is maintained through the latent space, enabling spatially coherent generation. The self-attention at the bottleneck lets the encoder capture global compositional relationships before encoding. The dual capability (reconstruction + generation) from the same trained model makes it the most versatile model in the project.

---

### 4.3 Transformer

#### What it does
Splits the image into 1024 patches of 8×8 pixels and processes them with **multi-head self-attention** across all 1024 patches simultaneously. Produces both a reconstruction and a **256-dimensional semantic feature vector**.

#### Architecture
Vision Transformer Autoencoder (ViT-AE) — patch-based, attention-driven.

```
Input [1,256,256,3]
  │
  PatchExtractor: 8×8 patches → 1024 patches → [1,1024,192]
  PatchEmbedding: Dense(192→256) + Positional Embedding → [1,1024,256]
  │
  6 × TransformerBlock:
    LayerNorm → MultiHeadAttention(8 heads, key_dim=32) → Residual
    LayerNorm → MLP(GELU: 256→1024→256) → Residual
  │
  Feature refinement:
    LayerNorm (transformer_output_norm)
    Dense(256→256) (feature_refinement)
    LayerNorm (feature_norm)       ← FEATURE EXTRACTION POINT
  │
  Reconstruction head:
    Dense(256→192, sigmoid) per patch
    patches_to_image Lambda → [1,256,256,3]
```

| Property | Value |
|---|---|
| Parameters | ~3.6 million |
| Input / Output | 256×256×3 → 256×256×3 |
| Feature vector | [1, 256] after mean-pooling 1024 tokens |
| Custom layers | PatchExtractor, PatchEmbedding, TransformerBlock, patches_to_image |
| File | `models/warli_cct_best.keras/` |

#### Real-world uses
- **Semantic similarity search** — Extract 256-D feature vectors for every painting in a museum collection. Find visually similar artworks instantly using cosine similarity — far more accurate than keyword search
- **Compositional analysis** — Self-attention reveals which patches attend to which. A figure's head patch attends to its body; border patterns attend to other borders — identifying whether a painting follows traditional Warli compositional rules
- **Regional style identification** — Different Warli sub-communities paint slightly differently. The 256-D features distinguish regional styles automatically — useful for provenance research
- **Transfer learning base** — Freeze the Transformer backbone, add a classification head — builds a Warli art classifier without retraining from scratch
- **Anomaly detection** — Paintings where the Transformer reconstructs poorly (low PSNR) deviate from the learned Warli structure — potential forgeries or non-Warli pieces

#### Uniqueness
> Unlike AE and VAE which use convolutions (local receptive fields), the Transformer sees every patch relative to every other patch from the first layer. This global context allows it to detect compositional rules — the relationship between a figure on the left and a figure on the right — that convolution-based models fundamentally cannot capture. The 256-D feature vector is a compressed semantic fingerprint of the painting, enabling art retrieval applications not possible with pixel-level models.

---

### 4.4 Diffusion — Stable Diffusion + LoRA

#### What it does
Generates **512×512 Warli paintings from a text prompt**. Uses Stable Diffusion v1.5 (pre-trained on 400M image-text pairs) fine-tuned with a 6MB LoRA adapter on 77 Warli paintings. Activated by the trigger word `sks_warli`.

#### Architecture
Latent Diffusion Model with UNet denoiser + CLIP text encoder + LoRA adapters.

```
Text prompt: "sks_warli traditional warli folk art..."
  │
  CLIP Text Encoder → text embeddings [77, 768]
  │
  Random noise x_T ~ N(0,I) → latent [1,64,64,4]
  │
  20 × UNet denoising steps:
    x_t + text_embeddings + timestep_t
    → UNet (LoRA-adapted attention layers)
    → predicted noise
    → x_{t-1} = DDIM update
  │
  VAE Decoder → pixel space [1,512,512,3]
```

**LoRA (Low-Rank Adaptation):**
Instead of fine-tuning all 860M parameters of SD v1.5, LoRA adds small adapter matrices (rank=16) to the attention layers — only 6MB of new weights that inject the Warli style.

| Property | Value |
|---|---|
| Base model | runwayml/stable-diffusion-v1-5 |
| LoRA rank | 16 |
| Training steps | 800 |
| Output | 512×512×3 |
| Trigger word | `sks_warli` |
| File | `models/diffusion.keras/pytorch_lora_weights.safetensors` |

**How to use:**
```
sks_warli traditional indian warli folk art painting, white geometric stick figures on brown background
sks_warli warli dancing figures in circular formation, harvest festival
sks_warli horse and rider, warli tribal art
```

#### Real-world uses
- **On-demand custom art creation** — Type a description of any scene, get a unique 512×512 Warli painting — personalised wedding invitations, book illustrations, educational materials
- **Cultural preservation at scale** — Generate new Warli compositions in endangered styles, keeping the visual tradition alive even as human practitioners decline
- **Commercial product design** — Generate Warli patterns for sarees, packaging, home décor without hiring an artist for every variation
- **Educational content generation** — Create Warli illustrations for school textbooks on any topic — farming, festivals, wildlife — in authentic style
- **Text-guided style exploration** — The CLIP text encoder enables semantic control ("add more animals", "make it a harvest scene") not possible with any other model in this project

#### Uniqueness
> This is the only model in the project that understands language. CLIP provides semantic understanding; LoRA provides Warli-specific style. The combination — 400M-image pretrained SD + 6MB Warli LoRA — achieves state-of-the-art quality at 512×512 resolution with only 77 training images and 12 minutes of fine-tuning. The trigger word mechanism is the same technique used by commercial products like Dreambooth and LoRA on Civitai. Training with just 6MB of adapter weights instead of the full model is an example of parameter-efficient fine-tuning (PEFT) applied to cultural heritage preservation.

---

### 4.5 StyleGAN2 (GAN)

#### What it does
Generates **256×256 Warli paintings from a random 512-dimensional noise vector** in a single forward pass. No text, no input image — pure unconditional generation. Fine-tuned from FFHQ-256 pretrained weights via transfer learning.

#### Architecture
StyleGAN2-ADA Generator with mapping network + progressive synthesis network.

```
Random z ~ N(0,I)  [1, 512]
  │
  Mapping Network (8 FC layers):
  z [512] → W intermediate code [512]
  (Disentangles latent space — each direction controls one visual feature)
  │
  Synthesis Network (7 progressive resolution blocks):
  Const 4×4  → 8×8  → 16×16  → 32×32  → 64×64  → 128×128  → 256×256
  At each resolution: W injects style via AdaIN (Adaptive Instance Normalization)
  │
  Output [1, 256, 256, 3]
```

**Truncation trick:**
```
w_truncated = w_mean + ψ × (w - w_mean)
```
- ψ=0.5 → closer to average Warli style, more typical outputs
- ψ=1.0 → full latent space diversity, more experimental outputs

| Property | Value |
|---|---|
| Parameters | ~30M (generator) |
| z_dim | 512 |
| Output | 256×256×3 |
| c_dim | 0 (unconditional) |
| Transfer from | FFHQ-256 (face generation) |
| File | `models/gan/GAN_best_checkpoint.pkl` |
| Framework | PyTorch |

#### Real-world uses
- **Infinite unique designs** — 2^512 possible z vectors = effectively infinite unique 256×256 Warli paintings. Every seed produces a different output
- **Fastest generation** — Single forward pass, no iteration. On GPU: <1 second per image. The only model in the project capable of real-time generation
- **NFT and digital art platforms** — Generate verifiably unique Warli artworks for digital platforms; provenance can be tracked via seed
- **Fashion and textile design** — High-resolution Warli compositions directly usable as fabric print patterns or embroidery designs
- **Truncation-controlled creativity** — ψ=0.5 for safe, predictable compositions; ψ=1.0 for experimental variety. No other model offers this continuous quality-diversity dial

#### Uniqueness
> StyleGAN2 is the only purely visual generative model — no text, no input image. It learned the entire Warli visual distribution from raw pixels. The mapping network creates a disentangled W space where individual directions control specific visual properties (colour palette, figure density, composition style). Transfer learning from FFHQ-256 — a face generation model — to Warli art demonstrates that low-level visual features (edges, textures, shapes) transfer across completely different artistic domains. This is a core concept in modern deep learning: pre-trained feature representations are domain-agnostic at low levels.

---

## 5. AI Variation Generator

### What it does
A dedicated feature that uses the trained VAE to explore different representations of one uploaded artwork. The user uploads one Warli painting and generates 2–8 variations — different versions of the same painting that explore the VAE's learned latent neighbourhood.

### How it works
```
z = z_mean + scale × epsilon,   epsilon ~ N(0, I)
scale = 0.05 + (alpha − 0.1) / 0.9 × 0.35
```

1. VAE encoder runs **once** → z_mean [1,32,32,16]
2. For each variation: independently sample epsilon → perturb z_mean → decode
3. Scale is calibrated to the decoder's sensitivity range (measured: scale=0.3 → output MSE=0.035)

### Controls
| Setting | Range | Effect |
|---|---|---|
| Variations | 2, 4, 6, 8 | Number of images generated |
| α strength | 0.1 – 1.0 | Latent perturbation magnitude |
| α=0.3 | subtle | Minor texture/brightness variations |
| α=0.5 | moderate | Clear variations, identity preserved |
| α=0.7 | strong | Noticeable differences |

### Real-world use
- **Art exploration tool** — Artists can generate multiple interpretations of one painting to explore stylistic possibilities
- **Dataset expansion** — Generate diverse variations of scarce paintings for training downstream classifiers
- **Museum interactives** — Visitors generate personalised variations of a displayed Warli artwork

### Note on VAE posterior collapse
This VAE exhibits posterior collapse (z_log_var ≈ -8, std_dev ≈ 0.014). The decoder is insensitive to tiny perturbations but responds meaningfully at calibrated scales (0.1–0.4). The feature uses a calibrated scale mapped from the user slider rather than the collapsed std_dev, producing genuine latent-space variation.

---

## 6. Running the Application

```powershell
cd d:\GEN-AI\Warli_GenAI
.\venv\Scripts\python.exe -m streamlit run app\app.py --server.port 8501
```

**http://localhost:8501**

### Model loading at startup
All 5 models load sequentially at startup (cached with `@st.cache_resource`). Sidebar shows green status dots when each model is ready. Total startup time: ~30–60 seconds on CPU.

---

## 7. Application Tabs

| Tab | Model | Features |
|---|---|---|
| 🔄 Autoencoder | AE 37M | Upload → reconstruct → MSE/PSNR/SSIM/MAE metrics |
| ✨ VAE | VAE 7.4M | Reconstruct + generate new art + latent diagnostics |
| 🧠 Transformer | ViT 3.6M | Reconstruct + 256-D feature extraction + feature chart |
| 🌀 Diffusion | SD v1.5 + LoRA | Text prompt → 512×512 Warli art |
| 🎭 GAN | StyleGAN2 | Random seed → 256×256 Warli art + truncation control |
| 🎨 AI Variation Generator | VAE | Upload one image → 2–8 latent-space variations |
| 📊 Performance Dashboard | All | Run history, bar charts comparing all models |
| ℹ️ Model Information | All | Shapes, parameter counts, architecture notes |

---

## 8. Evaluation Metrics

| Metric | Formula | Range | Good Value |
|---|---|---|---|
| MSE | mean((original − recon)²) | 0→1 (lower=better) | < 0.01 |
| MAE | mean(\|original − recon\|) | 0→1 (lower=better) | < 0.05 |
| PSNR | 20·log₁₀(1) − 10·log₁₀(MSE) dB | higher=better | ≥ 30 dB = Excellent |
| SSIM | Luminance×Contrast×Structure | −1→1 (higher=better) | > 0.85 |
| KL Divergence | −0.5·Σ(1 + log σ² − μ² − σ²) | lower=regularised | 0.1–5.0 healthy |
| Latency | Wall-clock inference time | ms | model-dependent |

---

## 9. Model Comparison

| Property | AE | VAE | Transformer | Diffusion | GAN |
|---|---|---|---|---|---|
| Needs input image | ✅ Yes | ✅ Yes | ✅ Yes | ❌ No (text) | ❌ No (noise) |
| Can generate | ❌ No | ✅ Yes | ❌ No | ✅ Yes | ✅ Yes |
| Uses text prompt | ❌ | ❌ | ❌ | ✅ Yes | ❌ |
| Output resolution | 256×256 | 256×256 | 256×256 | 512×512 | 256×256 |
| Parameters | 37M | 7.4M | 3.6M | 860M (base) | ~30M |
| Framework | TensorFlow | TensorFlow | TensorFlow | PyTorch | PyTorch |
| Best for | Restoration | Generation + interpolation | Feature search | Text-guided art | Fast generation |
| Latency CPU | ~1–2s | ~0.5s | ~1s | ~5–10 min | ~1–3 min |

### Which model to use for which task

| Task | Best Model |
|---|---|
| Highest fidelity reconstruction | Autoencoder |
| Generate new Warli art (no prompt) | VAE or StyleGAN2 |
| Generate from text description | Diffusion |
| Similarity search / art retrieval | Transformer |
| Fastest single-image generation | StyleGAN2 |
| Data augmentation | VAE |
| Art authentication | Autoencoder |
| Explore variations of one painting | AI Variation Generator (VAE) |

---

## 10. Dependencies

```
tensorflow==2.17.0          # AE, VAE, Transformer inference
streamlit==1.40.0           # Web dashboard
numpy==1.26.4               # Array operations
pandas==2.2.3               # Performance log table
pyarrow==17.0.0             # Streamlit dataframe (NumPy 1.x compatible)
pillow==10.4.0              # Image loading/saving
scikit-image==0.24.0        # SSIM computation
h5py==3.11.0                # .h5 weight file reading
huggingface_hub>=0.26.2     # Model download from HF Hub
torch                       # GAN + Diffusion inference
torchvision                 # PyTorch image utilities
diffusers>=0.26.0           # Stable Diffusion pipeline
transformers>=4.38.0        # CLIP text encoder
accelerate>=0.27.0          # Diffusers acceleration
peft>=0.9.0                 # LoRA weight loading
safetensors>=0.4.0          # .safetensors weight format
scipy>=1.9.0                # Spatial smoothing in variation generator
```

---

*Warli Generative AI — Autoencoder · VAE · Transformer · Stable Diffusion + LoRA · StyleGAN2 · AI Variation Generator*  
*Built with TensorFlow 2.17 · PyTorch 2.x · Streamlit 1.40 · Diffusers · PEFT*
