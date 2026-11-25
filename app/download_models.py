"""
Model download helper — fetches model files from Hugging Face Hub on first run.

Models are stored in a public HF repo so the deployed app can pull them
without shipping 495 MB inside the Docker image.
"""
import os
import sys

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# Hugging Face repository that will hold the model files.
# Create this repo once (see DEPLOYMENT.md) and upload the files listed below.
HF_REPO_ID = "ManojGhadge/warli-genai-models"

# Every file needed, with its target local path
MODEL_FILES = {
    "warli_autoencoder.keras":  "warli_autoencoder.keras",
    "encoder/config.json":        "encoder.keras/config.json",
    "encoder/model.weights.h5":   "encoder.keras/model.weights.h5",
    "encoder/metadata.json":      "encoder.keras/metadata.json",
    "decoder/config.json":        "decoder.keras/config.json",
    "decoder/model.weights.h5":   "decoder.keras/model.weights.h5",
    "decoder/metadata.json":      "decoder.keras/metadata.json",
    "transformer/config.json":        "warli_cct_best.keras/config.json",
    "transformer/model.weights.h5":   "warli_cct_best.keras/model.weights.h5",
    "transformer/metadata.json":      "warli_cct_best.keras/metadata.json",
}


def all_models_present() -> bool:
    """Check whether every required model file already exists locally."""
    for remote_name, local_rel in MODEL_FILES.items():
        if not os.path.exists(os.path.join(MODELS_DIR, local_rel)):
            return False
    return True


def download_all():
    """Download every missing model file from Hugging Face Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub not installed — run: pip install huggingface_hub")
        sys.exit(1)

    os.makedirs(MODELS_DIR, exist_ok=True)

    for remote_name, local_rel in MODEL_FILES.items():
        local_path = os.path.join(MODELS_DIR, local_rel)
        if os.path.exists(local_path):
            print(f"[skip] {local_rel} already present")
            continue

        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        print(f"[down] {remote_name} → models/{local_rel}")
        try:
            downloaded = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=remote_name,
                repo_type="model",
            )
            # Move the cached file to the expected local path
            import shutil
            shutil.copyfile(downloaded, local_path)
            print(f"[ ok ] {local_rel}")
        except Exception as e:
            print(f"[FAIL] {remote_name}: {e}")
            sys.exit(1)

    print("All models ready.")


if __name__ == "__main__":
    if all_models_present():
        print("All model files already present — nothing to download.")
    else:
        download_all()
