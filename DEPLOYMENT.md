# Warli Generative AI — Complete Deployment Guide
## GitHub + Hugging Face Spaces (Docker) — Step by Step

---

## Overview of What We Are Doing

```
Your PC
  │
  ├─ PART A ──► Push CODE to GitHub (no model weights)
  │
  └─ PART B ──► Upload MODEL FILES to Hugging Face Hub repo
                    │
                    └─ PART C ──► Create HF Space (Docker)
                                      │
                                      └── Space clones GitHub repo
                                          + downloads models from Hub
                                          + serves app at public URL
```

**Why split code and models?**
Model files total 495 MB. GitHub blocks files over 100 MB. Hugging Face Hub
is built for large model files and stores them for free with Git LFS. This
is the standard industry approach — code on GitHub, weights on HF Hub.

---

## What You Need Before Starting

- [ ] Git installed → check: `git --version` in PowerShell
- [ ] Python 3.11 installed (already have it)
- [ ] GitHub account → https://github.com/signup (free)
- [ ] Hugging Face account → https://huggingface.co/join (free)
- [ ] No credit card needed for either

---

## PART A — Push Code to GitHub

### A1. Create a GitHub Repository

1. Open https://github.com/new
2. Fill in:
   - **Repository name:** `Warli_GenAI`
   - **Description:** `AI-powered Warli tribal art analysis — Autoencoder, VAE, Transformer`
   - **Visibility:** Public (required so HF Space can clone it)
   - **Do NOT tick** "Add a README" — you already have one
   - **Do NOT tick** "Add .gitignore" — you already have one
3. Click **Create repository**
4. Copy the URL shown — it looks like:
   `https://github.com/YOUR_USERNAME/Warli_GenAI.git`

---

### A2. Configure Git (first time only)

Open PowerShell and run:

```powershell
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

---

### A3. Initialise and Push from Your Project

```powershell
cd d:\GEN-AI\Warli_GenAI

# Initialise git (already done, but safe to run again)
git init

# Stage all files (gitignore will automatically exclude model weights,
# venv, datasets — you can verify what's staged with: git status)
git add .

# Check what is staged — make sure NO .keras / .h5 / venv files appear
git status
```

You should see files like:
```
new file: .gitignore
new file: app/app.py
new file: app/download_models.py
new file: Dockerfile
new file: requirements.txt
new file: README.md
new file: DEPLOYMENT.md
new file: models/.gitkeep
new file: models/encoder.keras/.gitkeep
new file: models/encoder.keras/config.json
new file: models/encoder.keras/metadata.json
new file: models/decoder.keras/.gitkeep
new file: models/decoder.keras/config.json
new file: models/decoder.keras/metadata.json
new file: models/warli_cct_best.keras/.gitkeep
new file: models/warli_cct_best.keras/config.json
new file: models/warli_cct_best.keras/metadata.json
new file: transformer_layers.py
new file: vae_layers.py
```

**If you see any `.keras`, `.h5`, or `venv/` files — STOP.**
Run `git reset HEAD <filename>` to unstage them.

```powershell
# Make the first commit
git commit -m "Initial commit — Warli GenAI app"

# Rename the branch to main (GitHub standard)
git branch -M main

# Add GitHub as the remote
git remote add origin https://github.com/YOUR_USERNAME/Warli_GenAI.git

# Push to GitHub
git push -u origin main
```

GitHub will ask for your username and password.
> **Note on password:** GitHub no longer accepts your account password here.
> You need a **Personal Access Token (PAT)**:
> 1. Go to https://github.com/settings/tokens
> 2. Click **Generate new token (classic)**
> 3. Give it a name, set expiry to 30 days, tick **repo** scope
> 4. Copy the token — use it as the password when git asks

After push, open `https://github.com/YOUR_USERNAME/Warli_GenAI` and
confirm all files are there. ✅

---

## PART B — Upload Model Files to Hugging Face Hub

The model weights go to a separate HF model repository — not the Space.
This repo acts as your model storage. The deployed app downloads from here.

### B1. Create the Model Repository

1. Go to https://huggingface.co/new-model
2. Fill in:
   - **Model name:** `warli-genai-models`
   - **License:** MIT (or any)
   - **Visibility:** **Public** ← important, Space needs to read without auth
3. Click **Create model**

Your model repo URL: `https://huggingface.co/YOUR_HF_USERNAME/warli-genai-models`

---

### B2. Install the HF CLI and Login

```powershell
.\venv\Scripts\python.exe -m pip install huggingface_hub

# Login — it will open a browser or ask for a token
.\venv\Scripts\python.exe -m huggingface_hub.commands.huggingface_cli login
```

When asked for a token:
1. Go to https://huggingface.co/settings/tokens
2. Click **New token**
3. Name: `upload`, Role: **Write**
4. Copy the token and paste it into PowerShell

---

### B3. Upload Each Model File

Run these commands one at a time from your project root.
Each uploads one file to a path inside the HF model repo.

```powershell
cd d:\GEN-AI\Warli_GenAI

# 1. Autoencoder (424 MB — takes a few minutes)
.\venv\Scripts\python.exe -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(
    path_or_fileobj='models/warli_autoencoder.keras',
    path_in_repo='warli_autoencoder.keras',
    repo_id='YOUR_HF_USERNAME/warli-genai-models',
    repo_type='model'
)"

# 2. VAE Encoder (13.6 MB)
.\venv\Scripts\python.exe -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='models/encoder.keras/config.json',      path_in_repo='encoder/config.json',      repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
api.upload_file(path_or_fileobj='models/encoder.keras/model.weights.h5', path_in_repo='encoder/model.weights.h5', repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
api.upload_file(path_or_fileobj='models/encoder.keras/metadata.json',    path_in_repo='encoder/metadata.json',    repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
print('Encoder uploaded')
"

# 3. VAE Decoder (15 MB)
.\venv\Scripts\python.exe -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='models/decoder.keras/config.json',      path_in_repo='decoder/config.json',      repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
api.upload_file(path_or_fileobj='models/decoder.keras/model.weights.h5', path_in_repo='decoder/model.weights.h5', repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
api.upload_file(path_or_fileobj='models/decoder.keras/metadata.json',    path_in_repo='decoder/metadata.json',    repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
print('Decoder uploaded')
"

# 4. Transformer (41.4 MB)
.\venv\Scripts\python.exe -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(path_or_fileobj='models/warli_cct_best.keras/config.json',      path_in_repo='transformer/config.json',      repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
api.upload_file(path_or_fileobj='models/warli_cct_best.keras/model.weights.h5', path_in_repo='transformer/model.weights.h5', repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
api.upload_file(path_or_fileobj='models/warli_cct_best.keras/metadata.json',    path_in_repo='transformer/metadata.json',    repo_id='YOUR_HF_USERNAME/warli-genai-models', repo_type='model')
print('Transformer uploaded')
"
```

After all uploads, go to:
`https://huggingface.co/YOUR_HF_USERNAME/warli-genai-models/tree/main`

You should see this structure:
```
warli-genai-models/
├── warli_autoencoder.keras      (424 MB)
├── encoder/
│   ├── config.json
│   ├── model.weights.h5         (13.6 MB)
│   └── metadata.json
├── decoder/
│   ├── config.json
│   ├── model.weights.h5         (15 MB)
│   └── metadata.json
└── transformer/
    ├── config.json
    ├── model.weights.h5         (41.4 MB)
    └── metadata.json
```

✅ All 10 files present = you're ready for Part C.

---

### B4. Update the Repo ID in the App

Open `app/download_models.py` and change line 15:

```python
# BEFORE
HF_REPO_ID = "YOUR_HF_USERNAME/warli-genai-models"

# AFTER (example — use YOUR actual HF username)
HF_REPO_ID = "manoj123/warli-genai-models"
```

Then push this change to GitHub:

```powershell
cd d:\GEN-AI\Warli_GenAI
git add app/download_models.py
git commit -m "Set HF model repo ID for deployment"
git push
```

---

## PART C — Create the Hugging Face Space

### C1. Create the Space

1. Go to https://huggingface.co/new-space
2. Fill in:
   - **Space name:** `warli-genai`
   - **License:** MIT
   - **SDK:** **Docker** ← select this, NOT Streamlit
   - **Docker template:** Blank
   - **Space hardware:** CPU basic · 2 vCPU · 16 GB · **FREE**
   - **Visibility:** Public
3. Click **Create Space**

You now have an empty git repo at:
`https://huggingface.co/spaces/YOUR_HF_USERNAME/warli-genai`

---

### C2. Connect GitHub Repo to the Space

HF Spaces is itself a git repo. The easiest way is to push your code into it
directly. We will clone the Space, copy your files in, and push.

```powershell
# Go to your GEN-AI folder (parent of the project)
cd d:\GEN-AI

# Clone the Space repo (use your HF credentials)
git clone https://huggingface.co/spaces/YOUR_HF_USERNAME/warli-genai warli-space
# It will ask for HF username + token (same write token from B2)

cd warli-space
```

Now copy all required files from your project into the Space folder:

```powershell
# Copy the app folder
Copy-Item -Recurse -Force d:\GEN-AI\Warli_GenAI\app .

# Copy root-level files
Copy-Item d:\GEN-AI\Warli_GenAI\Dockerfile .
Copy-Item d:\GEN-AI\Warli_GenAI\requirements.txt .
Copy-Item d:\GEN-AI\Warli_GenAI\transformer_layers.py .
Copy-Item d:\GEN-AI\Warli_GenAI\vae_layers.py .
Copy-Item d:\GEN-AI\Warli_GenAI\README.md .

# Copy models folder (empty structure + config JSONs only, no weights)
Copy-Item -Recurse -Force d:\GEN-AI\Warli_GenAI\models .
```

Your Space folder should now look like:

```
warli-space/
├── Dockerfile
├── requirements.txt
├── README.md
├── transformer_layers.py
├── vae_layers.py
├── app/
│   ├── app.py
│   └── download_models.py
└── models/
    ├── .gitkeep
    ├── encoder.keras/
    │   ├── .gitkeep
    │   ├── config.json
    │   └── metadata.json
    ├── decoder.keras/
    │   ├── .gitkeep
    │   ├── config.json
    │   └── metadata.json
    └── warli_cct_best.keras/
        ├── .gitkeep
        ├── config.json
        └── metadata.json
```

> No `.keras` or `.h5` weight files here — they download at runtime.

---

### C3. Push to the Space

```powershell
cd d:\GEN-AI\warli-space

git add .
git commit -m "Deploy Warli GenAI app"
git push
```

This triggers the Docker build on Hugging Face automatically.

---

### C4. Watch the Build

1. Go to `https://huggingface.co/spaces/YOUR_HF_USERNAME/warli-genai`
2. Click the **Logs** tab (top right of the Space page)
3. Watch the build — it goes through these phases:

```
Phase 1 — Docker build (~5-10 min)
  ✓ FROM python:3.11-slim
  ✓ apt-get install system libs
  ✓ pip install -r requirements.txt  ← TF 2.17 download, takes ~5 min
  ✓ COPY app/ and other files

Phase 2 — Container starts
  ✓ Streamlit initialises
  ✓ download_models.py runs
  → Downloading warli_autoencoder.keras (424 MB) ...
  → Downloading encoder/model.weights.h5 ...
  → Downloading decoder/model.weights.h5 ...
  → Downloading transformer/model.weights.h5 ...
  ✓ All models downloaded to /app/models/

Phase 3 — App loads
  ✓ All 4 models loaded into memory
  ✓ Sidebar shows green dots
  ✓ App ready
```

Total wait: **10–20 minutes** on first deployment.

---

### C5. Your App is Live

Once the Space shows **Running** status (green dot top-left), your app URL is:

```
https://YOUR_HF_USERNAME-warli-genai.hf.space
```

Share this link — anyone can access it without an account.

---

## PART D — Future Code Updates

After deployment, any code change is a 2-step process:

```powershell
# 1. Push to GitHub (keeps your main repo updated)
cd d:\GEN-AI\Warli_GenAI
git add .
git commit -m "your change description"
git push

# 2. Push to HF Space (triggers redeploy)
cd d:\GEN-AI\warli-space
Copy-Item -Force d:\GEN-AI\Warli_GenAI\app\app.py app\app.py
git add .
git commit -m "your change description"
git push
```

> Models are cached in the container. Pushing code does not re-download models
> unless the container is fully rebuilt (which only happens on requirements.txt changes).

---

## Quick Reference — All Commands

### Push to GitHub
```powershell
cd d:\GEN-AI\Warli_GenAI
git add .
git commit -m "message"
git push
```

### Push to HF Space
```powershell
cd d:\GEN-AI\warli-space
# copy updated files from project
git add .
git commit -m "message"
git push
```

### Upload a new model version to HF Hub
```powershell
cd d:\GEN-AI\Warli_GenAI
.\venv\Scripts\python.exe -c "
from huggingface_hub import HfApi
HfApi().upload_file(
    path_or_fileobj='models/warli_autoencoder.keras',
    path_in_repo='warli_autoencoder.keras',
    repo_id='YOUR_HF_USERNAME/warli-genai-models',
    repo_type='model'
)"
```

---

## Troubleshooting

### Git push asks for password — token not working
Make sure you generated a **Classic Token** (not fine-grained) with **repo** scope.
Use it as the password, not your GitHub account password.

### HF Space build fails on pip install
Check the Logs tab. If it fails on `tensorflow`, it usually means a network
timeout — click **Restart Space** (top right, three-dot menu) to retry.

### App starts but models fail to download
- Verify `HF_REPO_ID` in `app/download_models.py` is your exact HF username
- Verify the model repo is **Public** (Settings tab of the model repo)
- Verify all 10 files are present in the Hub repo (B4 checklist)

### Space shows "Building" for over 30 minutes
Click the three-dot menu → **Restart Space**. First builds occasionally time out.

### App loads but all 4 sidebar dots are red
Open the Logs tab during app startup. The error message will tell you exactly
which model failed and why (usually a path mismatch or missing file).

### "No module named download_models"
Make sure `app/download_models.py` was copied into the Space repo and committed.

---

## Final Checklist Before Tomorrow

- [ ] `app/download_models.py` → `HF_REPO_ID` updated with your HF username
- [ ] All 10 model files uploaded to `YOUR_HF_USERNAME/warli-genai-models`
- [ ] Code pushed to GitHub `YOUR_USERNAME/Warli_GenAI`
- [ ] Code pushed to HF Space `YOUR_HF_USERNAME/warli-genai`
- [ ] Space build completed (green dot)
- [ ] Tested: upload image → run all 3 models → Performance Dashboard works
- [ ] Share the link: `https://YOUR_HF_USERNAME-warli-genai.hf.space`
