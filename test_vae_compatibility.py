import json
import zipfile
import os
import shutil
import tensorflow as tf

SOURCE_MODEL = "models/encoder.keras"
WORK_DIR = "models/encoder_fixed_package"
FIXED_MODEL = "models/encoder_fixed.keras"

print("=" * 60)
print("VAE ENCODER COMPATIBILITY TEST")
print("=" * 60)

print("TensorFlow:", tf.__version__)
print("Keras:", tf.keras.__version__)

# ---------------------------------------------------------
# Clean old temporary files
# ---------------------------------------------------------

if os.path.exists(WORK_DIR):
    shutil.rmtree(WORK_DIR)

if os.path.exists(FIXED_MODEL):
    os.remove(FIXED_MODEL)

os.makedirs(WORK_DIR)

# ---------------------------------------------------------
# Extract original .keras package
# ---------------------------------------------------------

print("\nExtracting encoder.keras...")

with zipfile.ZipFile(SOURCE_MODEL, "r") as z:
    z.extractall(WORK_DIR)

print("Extraction successful.")

# ---------------------------------------------------------
# Read config.json
# ---------------------------------------------------------

config_path = os.path.join(WORK_DIR, "config.json")

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)

print("config.json loaded.")

# ---------------------------------------------------------
# Remove unsupported quantization_config
# ---------------------------------------------------------

removed = 0


def clean_config(obj):

    global removed

    if isinstance(obj, dict):

        if "quantization_config" in obj:
            if obj["quantization_config"] is None:
                del obj["quantization_config"]
                removed += 1

        for key in list(obj.keys()):
            obj[key] = clean_config(obj[key])

    elif isinstance(obj, list):

        for i in range(len(obj)):
            obj[i] = clean_config(obj[i])

    return obj


config = clean_config(config)

print(
    "Removed quantization_config fields:",
    removed
)

# ---------------------------------------------------------
# Save modified config
# ---------------------------------------------------------

with open(
    config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )

print("Modified config saved.")

# ---------------------------------------------------------
# Create NEW .keras ZIP
# ---------------------------------------------------------

print("\nCreating fixed Keras model...")

with zipfile.ZipFile(
    FIXED_MODEL,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as z:

    for root, dirs, files in os.walk(WORK_DIR):

        for file in files:

            full_path = os.path.join(root, file)

            relative_path = os.path.relpath(
                full_path,
                WORK_DIR
            )

            z.write(
                full_path,
                relative_path
            )

print("Fixed model created:")
print(FIXED_MODEL)

# ---------------------------------------------------------
# Remove extracted temporary folder
# ---------------------------------------------------------

shutil.rmtree(WORK_DIR)

# ---------------------------------------------------------
# Check file exists
# ---------------------------------------------------------

print("\nChecking fixed model...")

print(
    "Exists:",
    os.path.exists(FIXED_MODEL)
)

print(
    "Size:",
    os.path.getsize(FIXED_MODEL),
    "bytes"
)

# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

print("\nLoading fixed encoder...")

from vae_layers import Sampling

encoder = tf.keras.models.load_model(
    FIXED_MODEL,
    custom_objects={
        "Sampling": Sampling
    },
    compile=False
)

print("\n" + "=" * 60)
print("SUCCESS!")
print("=" * 60)

print("\nEncoder loaded successfully.")

print("\nEncoder input:")
print(encoder.input_shape)

print("\nEncoder output:")
print(encoder.output_shape)

print("\nEncoder summary:")
encoder.summary()