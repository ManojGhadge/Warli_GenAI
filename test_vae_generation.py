import os
import json
import copy
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt


# =========================================================
# CUSTOM SAMPLING
# =========================================================

@tf.keras.utils.register_keras_serializable()
class Sampling(tf.keras.layers.Layer):

    def call(self, inputs):

        z_mean, z_log_var = inputs

        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]

        epsilon = tf.random.normal(
            shape=(batch, dim)
        )

        return z_mean + tf.exp(
            0.5 * z_log_var
        ) * epsilon


# =========================================================
# LOAD MODEL
# =========================================================

def load_model_compatible(model_dir):

    config_path = os.path.join(
        model_dir,
        "config.json"
    )

    weights_path = os.path.join(
        model_dir,
        "model.weights.h5"
    )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as f:

        config_data = json.load(f)

    clean_config = copy.deepcopy(config_data)

    def clean(obj):

        if isinstance(obj, dict):

            obj.pop(
                "quantization_config",
                None
            )

            for value in obj.values():
                clean(value)

        elif isinstance(obj, list):

            for item in obj:
                clean(item)

    clean(clean_config)

    clean_config.pop(
        "compile_config",
        None
    )

    model = tf.keras.models.model_from_json(
        json.dumps(clean_config),
        custom_objects={
            "Sampling": Sampling
        }
    )

    model.load_weights(
        weights_path
    )

    return model


# =========================================================
# LOAD VAE
# =========================================================

print("=" * 70)
print("WARLI VAE RANDOM GENERATION TEST")
print("=" * 70)

print("\nLoading encoder...")

encoder = load_model_compatible(
    "models/encoder.keras"
)

print("Encoder loaded.")

print("\nLoading decoder...")

decoder = load_model_compatible(
    "models/decoder.keras"
)

print("Decoder loaded.")


# =========================================================
# LOAD REAL WARLI IMAGE
# =========================================================

IMAGE_PATH = "dataset/test/test.jpg"

image = Image.open(
    IMAGE_PATH
).convert("RGB")

image = image.resize(
    (256, 256)
)

image_array = (
    np.asarray(
        image,
        dtype=np.float32
    ) / 255.0
)

input_image = np.expand_dims(
    image_array,
    axis=0
)


# =========================================================
# ENCODE
# =========================================================

print("\nEncoding reference Warli image...")

outputs = encoder.predict(
    input_image,
    verbose=0
)

z_mean = outputs[0]
z_log_var = outputs[1]

skip_a = outputs[3]
skip_b = outputs[4]

print("z_mean :", z_mean.shape)
print("skip A :", skip_a.shape)
print("skip B :", skip_b.shape)


# =========================================================
# OUTPUT DIRECTORY
# =========================================================

OUTPUT_DIR = "outputs/vae_generation"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =========================================================
# GENERATE 3 VARIATIONS
# =========================================================

generated_images = []

print("\nGenerating Warli variations...\n")

for i in range(3):

    print(
        f"Generating artwork {i + 1}..."
    )

    # Random latent vector around learned latent mean
    epsilon = np.random.normal(
        0,
        1,
        size=z_mean.shape
    ).astype(
        np.float32
    )

    z_random = (
        z_mean
        +
        np.exp(
            0.5 * z_log_var
        )
        *
        epsilon
    )

    # Decode using REAL spatial features
    generated = decoder.predict(
        [
            z_random,
            skip_a,
            skip_b
        ],
        verbose=0
    )

    generated_image = generated[0]

    # Clip to valid image range
    generated_image = np.clip(
        generated_image,
        0,
        1
    )

    generated_images.append(
        generated_image
    )

    # Statistics
    print(
        "  min  :",
        generated_image.min()
    )

    print(
        "  max  :",
        generated_image.max()
    )

    print(
        "  mean :",
        generated_image.mean()
    )

    print(
        "  std  :",
        generated_image.std()
    )

    # Save
    output_path = os.path.join(
        OUTPUT_DIR,
        f"generated_{i + 1}.png"
    )

    plt.imsave(
        output_path,
        generated_image
    )

    print(
        "  Saved:",
        output_path
    )

    print()


# =========================================================
# DISPLAY
# =========================================================

plt.figure(
    figsize=(15, 5)
)

for i, img in enumerate(
    generated_images
):

    plt.subplot(
        1,
        3,
        i + 1
    )

    plt.imshow(img)

    plt.title(
        f"Generated Warli {i + 1}"
    )

    plt.axis("off")


plt.tight_layout()

plt.show()


# =========================================================
# COMPLETE
# =========================================================

print("=" * 70)
print("WARLI VAE GENERATION COMPLETE")
print("=" * 70)

print(
    "Generated files:",
    OUTPUT_DIR
)