# Warli Generative AI — Deployment Guide
## What We Built, How It Works, Why Things Happen

---

## Does It Work After You Switch Off Your Laptop?

**YES — 100% yes.**

The app runs on Hugging Face's servers, not your laptop. Your laptop has nothing
to do with it once deployed. You can:
- Switch off your laptop ✅
- Travel, sleep, attend your presentation ✅
- Open the app on a phone, tablet, or any computer ✅

The only URL you need is:
```
https://ghadgem008-warli-genai.hf.space
```

Bookmark it. That's it.

---

## How Long Does the Deployment Last?

**Forever — no expiry, no time limit, free.**

| Scenario | What happens |
|---|---|
| Nobody visits for < 48 hours | App stays running |
| Nobody visits for > 48 hours | App goes to "sleep" to save HF resources |
| Someone opens the URL after sleep | HF auto-wakes it — takes 3–5 min on first visit |
| You push new code | App rebuilds and restarts automatically |
| You switch off your laptop | Nothing changes — app keeps running |

The Space will exist as long as your HF account exists and you don't delete it.

---

## Architecture — What We Built and Why

```
┌─────────────────────────────────────────────────────────────────┐
│  YOUR LAPTOP (only needed for code changes)                     │
│  d:\GEN-AI\Warli_GenAI\                                         │
│  └── gradio_app/app.py  ← source code                          │
└──────────────────┬──────────────────────────────────────────────┘
                   │ git push (code only, no model files)
                   ▼
┌─────────────────────────────────────────────────────────────────┐
│  GITHUB (ManojGhadge/Warli_GenAI)                               │
│  Code backup + version history                                  │
│  Does NOT contain model weights (too large, gitignored)         │
└─────────────────────────────────────────────────────────────────┘
                   │ git push (code only)
                   ▼
┌─────────────────────────────────────────────────────────────────┐
│  HUGGING FACE SPACE (ghadgem008/warli-genai)                    │
│  SDK: Gradio | Hardware: ZeroGPU (free)                         │
│  Runs the live app at the public URL                            │
│                                                                 │
│  On startup:                                                    │
│    1. pip install requirements.txt                              │
│    2. app.py runs → download_models() called                    │
│    3. Models pulled from HF Hub model repo (below)             │
│    4. All 3 models loaded into RAM                             │
│    5. Gradio UI starts serving at port 7860                     │
└──────────────────┬──────────────────────────────────────────────┘
                   │ downloads model files at runtime
                   ▼
┌─────────────────────────────────────────────────────────────────┐
│  HUGGING FACE HUB MODEL REPO (ghadgem008/warli-genai-models)    │
│  Stores the large model weight files (495 MB total)             │
│                                                                 │
│  warli_autoencoder.keras      424 MB                           │
│  encoder/model.weights.h5      14 MB                           │
│  decoder/model.weights.h5      16 MB                           │
│  transformer/model.weights.h5  41 MB                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## Why We Separated Code and Models

GitHub has a **100 MB per file limit**. Our autoencoder alone is 424 MB.
Hugging Face Hub is designed for large ML files and stores them free
using Git LFS (Large File Storage). So:

- **GitHub** = code (small, < 1 MB total)
- **HF Hub model repo** = model weights (495 MB, stored with LFS)
- **HF Space** = running application (pulls both together at startup)

This is the standard industry pattern for ML deployment.

---

## What Each File Does

| File | Location | Purpose |
|---|---|---|
| `gradio_app/app.py` | Project + Space repo | Main application — all UI, model loading, inference logic |
| `gradio_app/requirements.txt` | Project + Space repo | Python packages to install (TF, Gradio, etc.) |
| `app/download_models.py` | Project repo | Downloads model weights from HF Hub at startup |
| `Dockerfile` | Project repo | Not used (ZeroGPU uses Gradio SDK, not Docker) |
| `.gitignore` | Project repo | Prevents model weights from being committed to GitHub |
| `models/*.gitkeep` | Project repo | Keeps empty model folders tracked in git |
| `models/*/config.json` | Project repo | Architecture blueprints (small, committed to git) |
| `models/*/model.weights.h5` | HF Hub only | Trained weights (large, never in git) |

---

## Why Reconstruction Takes Time or Aborts — Full Technical Explanation

### The hardware situation on ZeroGPU

Your Space is on **ZeroGPU** hardware. Here is exactly how ZeroGPU works:

```
ZeroGPU Hardware Pool (shared across ALL HF users globally)
        │
        ├── Space A (someone else's app)  ← using 1 GPU slot
        ├── Space B (someone else's app)  ← using 1 GPU slot
        ├── Space C (someone else's app)  ← using 1 GPU slot
        └── Your Space (warli-genai)      ← waiting for a slot
```

ZeroGPU does NOT give your Space a permanently allocated GPU. Instead:
- When a user clicks "Run", the Space **requests a GPU from the shared pool**
- If the pool is busy → your request **waits in a queue**
- If the queue wait exceeds the timeout limit → **request is aborted**
- If a GPU becomes available → **inference runs in 1–2 seconds**

This is why you see fast results sometimes and timeouts other times —
it depends entirely on how many other people are using ZeroGPU globally.

### Why TensorFlow runs on CPU anyway

Looking at the logs carefully:
```
Could not find cuda drivers on your machine, GPU will not be used.
CUDA_ERROR_NO_DEVICE: no CUDA-capable device is detected
```

TensorFlow detected **no CUDA device** at startup time. This happens because
on ZeroGPU, the GPU is only allocated **per request** (via the `@spaces.GPU`
decorator), not at startup. TensorFlow initialises at startup — before
any GPU is allocated — so it falls back to CPU for all operations.

**In practice, the app runs entirely on CPU** even though it's on ZeroGPU
hardware. This means:

| Resource | Reality |
|---|---|
| GPU | Not used (TF initialised before GPU was allocated) |
| CPU | Used for all inference |
| RAM | 16 GB available — plenty for our 495 MB of models |

### CPU inference times for our models

| Model | Expected time on HF CPU |
|---|---|
| Autoencoder (37M params) | 8–20 seconds |
| VAE (7.4M params) | 2–5 seconds |
| Transformer (3.6M params) | 3–8 seconds |

The autoencoder is slowest because it has 37M parameters — 5× more than
the other two. This is the trade-off for its superior reconstruction quality.

### Why aborts happen

Aborts happen when:
1. **ZeroGPU queue timeout** — the GPU request waited too long (most common)
2. **Container restart** — if the Space was sleeping and woke up mid-request
3. **Memory pressure** — unlikely with 16 GB RAM, but possible if many users hit it simultaneously

### How to avoid aborts for your presentation

1. **Wake the Space 10 minutes before** by opening the URL and running one test inference
2. **Keep the browser tab open** — an open connection keeps the Space "warm"
3. **Run VAE first** (fastest, 2–5 sec) — if that works, AE will too
4. **If it aborts** — just click Run again. Second attempt almost always succeeds
   because the container is already warm

---

## Deployment Steps We Took (Summary)

### Step 1 — HF Model Repository (ghadgem008/warli-genai-models)
Created a free public model repo on Hugging Face Hub. Uploaded all 4 model
weight files totalling 495 MB using the `huggingface_hub` Python library.
Purpose: permanent storage for large files that can't go in GitHub.

### Step 2 — Gradio App (gradio_app/app.py)
Rewrote the Streamlit app as a Gradio app because:
- HF Spaces Gradio SDK is free and natively supported
- Docker SDK required PRO account on this HF account
- Streamlit Community Cloud has only 2.7 GB RAM (not enough for TF + models)
- Gradio 6 is the current HF standard

The app has 4 tabs: Autoencoder, VAE, Transformer, About.
Each inference function is decorated with `@spaces.GPU` as required by ZeroGPU.

### Step 3 — Auto-download at startup (download_models.py)
Instead of storing model files in the Space repo (which would exceed HF's
10 MB per-file git limit), the app downloads them from the model repo
on first startup. Subsequent restarts skip download if files already exist.

### Step 4 — HF Space (ghadgem008/warli-genai)
Created a Gradio Space with ZeroGPU hardware (the only free option available
on this account — CPU Basic requires PRO to downgrade to after creation).
Pushed only `app.py` and `requirements.txt` — no model files.

### Step 5 — Requirements fix
HF Spaces forces `gradio==6.32.0`. Pinning an older Gradio version caused a
dependency conflict. Solution: removed `gradio` from `requirements.txt` and
let HF install its own version. All other packages remain pinned.

---

## How to Update the App in Future

```powershell
# 1. Make changes to gradio_app/app.py on your PC

# 2. Push to GitHub (backup)
cd d:\GEN-AI\Warli_GenAI
git add gradio_app/app.py
git commit -m "describe your change"
git push

# 3. Push to HF Space (triggers redeploy)
cd d:\GEN-AI\Warli_GenAI\warli-space-new
Copy-Item d:\GEN-AI\Warli_GenAI\gradio_app\app.py app.py -Force
git add app.py
git commit -m "describe your change"
git push
```

Space rebuilds in ~2 minutes (cached layers, only copies new app.py).

---

## Quick Reference

| Thing | URL / Command |
|---|---|
| **Live app** | https://ghadgem008-warli-genai.hf.space |
| **Space dashboard** | https://huggingface.co/spaces/ghadgem008/warli-genai |
| **Model files** | https://huggingface.co/ghadgem008/warli-genai-models |
| **GitHub repo** | https://github.com/ManojGhadge/Warli_GenAI |
| **Run locally** | `.\venv\Scripts\python.exe -m streamlit run app\app.py` |
| **Wake sleeping Space** | Open the app URL — it auto-wakes in 3–5 min |

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| Inference aborted | ZeroGPU queue timeout | Click Run again |
| Inference slow (8–20s) | Running on CPU (expected) | Normal — wait for it |
| Space sleeping | Idle > 48 hours | Open URL, wait 3–5 min to wake |
| Red error on startup | Model download failed | Check HF Hub repo is public |
| Build failed | requirements conflict | Check requirements.txt has no gradio pin |
