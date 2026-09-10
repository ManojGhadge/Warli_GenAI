import tensorflow as tf
import numpy as np
from PIL import Image
import os

from vae_layers import Sampling


# =========================================================
# LOAD MODELS
# =========================================================

print("=" * 60)
print("LOADING MODELS")
print("=" * 60)

encoder = tf.keras.models.load_model(
    "models/encoder_fixed.keras",
    custom_objects={"Sampling": Sampling},
    compile=False
)

decoder = tf.keras.models.load_model(
    "models/decoder_fixed.keras",
    compile=False
)

print("Encoder loaded")
print("Decoder loaded")


# =========================================================
# TEST IMAGES
# =========================================================

test_dir = "data/test"

images = [
    "test.jpg",
    "test1.jpg",
    "test2.jpg",
    "test3.jpg"
]


# =========================================================
# TEST
# =========================================================

for filename in images:

    path = os.path.join(test_dir, filename)

    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    image = Image.open(path).convert("RGB")
    image = image.resize((256, 256))

    x = np.array(image).astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)

    # Encoder
    z_mean, z_log_var, z = encoder(
        x,
        training=False
    )

    # Use deterministic latent vector
    reconstruction = decoder(
        z_mean,
        training=False
    )

    reconstruction = reconstruction.numpy()

    reconstruction = np.clip(
        reconstruction,
        0.0,
        1.0
    )

    # Metrics
    mse = np.mean(
        (x - reconstruction) ** 2
    )

    mae = np.mean(
        np.abs(x - reconstruction)
    )

    print("Input mean/std:",
          x.mean(),
          x.std())

    print("Z mean/std:",
          z_mean.numpy().mean(),
          z_mean.numpy().std())

    print("Reconstruction mean/std:",
          reconstruction.mean(),
          reconstruction.std())

    print("MSE:", mse)
    print("MAE:", mae)

    # Save
    output = (
        reconstruction[0] * 255
    ).astype("uint8")

    output_image = Image.fromarray(output)

    output_path = os.path.join(
        test_dir,
        "reconstructed_" + filename.replace(".jpg", ".png")
    )

    output_image.save(output_path)

    print("Saved:", output_path)


print("\n" + "=" * 60)
print("DONE")
print("=" * 60)