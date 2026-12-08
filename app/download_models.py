"""
Model download helper — fetches model files from Hugging Face Hub on first run.
"""
import os
import sys

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

HF_REPO_ID = "ghadgem008/warli-genai-models"

MODEL_FILES = {
    # Autoencoder
    "warli_autoencoder.keras":              "warli_autoencoder.keras",
    # VAE Encoder
    "encoder/config.json":                  "encoder.keras/config.json",
    "encoder/model.weights.h5":             "encoder.keras/model.weights.h5",
    "encoder/metadata.json":               "encoder.keras/metadata.json",
    # VAE Decoder
    "decoder/config.json":                  "decoder.keras/config.json",
    "decoder/model.weights.h5":             "decoder.keras/model.weights.h5",
    "decoder/metadata.json":               "decoder.keras/metadata.json",
    # Transformer
    "transformer/config.json":              "warli_cct_best.keras/config.json",
    "transformer/model.weights.h5":         "warli_cct_best.keras/model.weights.h5",
    "transformer/metadata.json":           "warli_cct_best.keras/metadata.json",
    # Diffusion LoRA
    "diffusion/pytorch_lora_weights.safetensors": "diffusion.keras/pytorch_lora_weights.safetensors",
    # GAN
    "gan/GAN_best_checkpoint.pkl":          "gan/GAN_best_checkpoint.pkl",
}


def all_models_present() -> bool:
    for local_rel in MODEL_FILES.values():
        if not os.path.exists(os.path.join(MODELS_DIR, local_rel)):
            return False
    return True


def download_all():
    try:
        from huggingface_hub import hf_hub_download
        import shutil
    except ImportError:
        print("huggingface_hub not installed")
        sys.exit(1)

    os.makedirs(MODELS_DIR, exist_ok=True)

    for remote_name, local_rel in MODEL_FILES.items():
        local_path = os.path.join(MODELS_DIR, local_rel)
        if os.path.exists(local_path):
            print(f"[skip] {local_rel}")
            continue

        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        print(f"[down] {remote_name}")
        try:
            downloaded = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=remote_name,
                repo_type="model",
            )
            shutil.copyfile(downloaded, local_path)
            print(f"[ ok ] {local_rel}")
        except Exception as e:
            print(f"[FAIL] {remote_name}: {e}")
            sys.exit(1)

    print("All models ready.")


if __name__ == "__main__":
    if all_models_present():
        print("All model files already present.")
    else:
        download_all()
