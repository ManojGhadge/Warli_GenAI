import os
import json
import tensorflow as tf


# =========================================================
# MODEL PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

AUTOENCODER_PATH = os.path.join(
    BASE_DIR, "models", "best_model.keras"
)

VAE_ENCODER_PATH = os.path.join(
    BASE_DIR, "models", "encoder.keras"
)

VAE_DECODER_PATH = os.path.join(
    BASE_DIR, "models", "decoder.keras"
)

TRANSFORMER_PATH = os.path.join(
    BASE_DIR, "models", "warli_cct_best.keras"
)


# =========================================================
# CHECK MODEL DIRECTORIES
# =========================================================

model_paths = {
    "Autoencoder": AUTOENCODER_PATH,
    "VAE Encoder": VAE_ENCODER_PATH,
    "VAE Decoder": VAE_DECODER_PATH,
    "Transformer": TRANSFORMER_PATH
}

print("=" * 70)
print("CHECKING MODEL FILES")
print("=" * 70)

for name, path in model_paths.items():

    print(f"\n{name}")
    print(f"Path: {path}")

    if os.path.isdir(path):

        print("Status: Directory found")

        files = os.listdir(path)

        for file in files:
            print(f"   - {file}")

    elif os.path.isfile(path):

        print("Status: File found")

    else:

        print("Status: NOT FOUND")


# =========================================================
# MODEL CONFIGURATION INSPECTION
# =========================================================

def inspect_model(name, path):

    config_path = os.path.join(path, "config.json")

    if not os.path.exists(config_path):
        print(f"\n{name}: config.json not found")
        return

    with open(config_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    config = data.get("config", {})

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print("Class:", data.get("class_name"))
    print("Module:", data.get("module"))

    layers = config.get("layers", [])

    print("Number of layers:", len(layers))

    if layers:

        first_layer = layers[0]

        first_config = first_layer.get("config", {})

        print(
            "Input layer:",
            first_config.get("name")
        )

        print(
            "Input shape:",
            first_config.get("batch_shape")
        )


# =========================================================
# INSPECT ALL MODELS
# =========================================================

for name, path in model_paths.items():

    if os.path.isdir(path):

        inspect_model(name, path)


print("\n" + "=" * 70)
print("MODEL INSPECTION COMPLETE")
print("=" * 70)