import os
import json
import copy
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt


MODEL_DIR = "models/best_model.keras"
IMAGE_PATH = "dataset/test/test.jpg"
OUTPUT_DIR = "outputs/autoencoder"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================
# LOAD MODEL
# =========================================================

with open(
    os.path.join(MODEL_DIR, "config.json"),
    "r",
    encoding="utf-8"
) as f:
    config_data = json.load(f)

clean_config = copy.deepcopy(config_data)


def remove_incompatible_fields(obj):
    if isinstance(obj, dict):
        obj.pop("quantization_config", None)

        for value in obj.values():
            remove_incompatible_fields(value)

    elif isinstance(obj, list):
        for item in obj:
            remove_incompatible_fields(item)


remove_incompatible_fields(clean_config)

# Inference only — training configuration is not required
clean_config.pop("compile_config", None)


model = tf.keras.models.model_from_json(
    json.dumps(clean_config)
)

model.load_weights(
    os.path.join(MODEL_DIR, "model.weights.h5")
)

print("Autoencoder loaded successfully!")


# =========================================================
# LOAD IMAGE
# =========================================================

image = Image.open(IMAGE_PATH).convert("RGB")

image = image.resize((256, 256))

image_array = np.asarray(
    image,
    dtype=np.float32
)

# Normalize to [0,1]
image_array = image_array / 255.0

# Add batch dimension
input_image = np.expand_dims(
    image_array,
    axis=0
)

print("Input shape:", input_image.shape)


# =========================================================
# RECONSTRUCTION
# =========================================================

print("Generating reconstruction...")

reconstructed = model.predict(
    input_image,
    verbose=1
)

if isinstance(reconstructed, (list, tuple)):
    reconstructed = reconstructed[0]

reconstructed = np.asarray(
    reconstructed
)

reconstructed_image = reconstructed[0]

# Make sure values are valid image values
reconstructed_image = np.clip(
    reconstructed_image,
    0,
    1
)


# =========================================================
# SAVE RECONSTRUCTION
# =========================================================

output_path = os.path.join(
    OUTPUT_DIR,
    "reconstructed.png"
)

plt.imsave(
    output_path,
    reconstructed_image
)

print()
print("Original shape      :", input_image[0].shape)
print("Reconstructed shape :", reconstructed_image.shape)

print()
print("Reconstructed image saved to:")
print(output_path)


# =========================================================
# DISPLAY
# =========================================================

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(input_image[0])
plt.title("Original Warli Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(reconstructed_image)
plt.title("Autoencoder Reconstruction")
plt.axis("off")

plt.tight_layout()
plt.show()