import os
import json
import copy
import tensorflow as tf


# =========================================================
# PATHS
# =========================================================

MODEL_DIR = "models/best_model.keras"

CONFIG_PATH = os.path.join(
    MODEL_DIR,
    "config.json"
)

WEIGHTS_PATH = os.path.join(
    MODEL_DIR,
    "model.weights.h5"
)


# =========================================================
# LOAD CONFIGURATION
# =========================================================

print("Reading Autoencoder configuration...")

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config_data = json.load(f)

# Never modify the original config.json
clean_config = copy.deepcopy(config_data)


# =========================================================
# REMOVE INCOMPATIBLE FIELDS
# =========================================================

def remove_incompatible_fields(obj):

    if isinstance(obj, dict):

        # Keras 3.13 field not understood by Keras 3.10
        obj.pop("quantization_config", None)

        for value in obj.values():
            remove_incompatible_fields(value)

    elif isinstance(obj, list):

        for item in obj:
            remove_incompatible_fields(item)


remove_incompatible_fields(clean_config)


# =========================================================
# REMOVE TRAINING CONFIGURATION
# =========================================================

# We only need the trained architecture + weights for inference.
# The original loss_fn is not available on this laptop.

clean_config.pop("compile_config", None)


# =========================================================
# RECONSTRUCT MODEL
# =========================================================

print("Reconstructing Autoencoder architecture...")

model = tf.keras.models.model_from_json(
    json.dumps(clean_config)
)

print("Architecture reconstructed successfully.")


# =========================================================
# LOAD TRAINED WEIGHTS
# =========================================================

print("Loading trained weights...")

model.load_weights(
    WEIGHTS_PATH
)

print("Weights loaded successfully!")


# =========================================================
# MODEL INFORMATION
# =========================================================

print("\n" + "=" * 70)
print("AUTOENCODER INFORMATION")
print("=" * 70)

print("Model name   :", model.name)
print("Input shape  :", model.input_shape)
print("Output shape :", model.output_shape)
print("Parameters   :", model.count_params())

print("\nModel summary:")
model.summary()