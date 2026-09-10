import tensorflow as tf
import numpy as np
from PIL import Image

from vae_layers import Sampling


# =========================================================
# SETTINGS
# =========================================================

IMAGE_PATH = "data/test/test.jpg"

ENCODER_PATH = "models/encoder_warli.keras"
DECODER_PATH = "models/decoder_warli.keras"

OUTPUT_MEAN = "data/test/reconstructed_mean.png"
OUTPUT_Z = "data/test/reconstructed_z.png"


# =========================================================
# LOAD ENCODER
# =========================================================

print("=" * 60)
print("LOADING ENCODER")
print("=" * 60)

encoder = tf.keras.models.load_model(
    ENCODER_PATH,
    custom_objects={"Sampling": Sampling},
    compile=False
)

print("Encoder loaded successfully!")


# =========================================================
# LOAD DECODER
# =========================================================

print("\n" + "=" * 60)
print("LOADING DECODER")
print("=" * 60)

decoder = tf.keras.models.load_model(
    DECODER_PATH,
    compile=False
)

print("Decoder loaded successfully!")


# =========================================================
# LOAD IMAGE
# =========================================================

print("\n" + "=" * 60)
print("LOADING IMAGE")
print("=" * 60)

image = Image.open(IMAGE_PATH).convert("RGB")

print("Original size:", image.size)


# =========================================================
# PREPROCESS
# =========================================================

image = image.resize((256, 256))

image_array = np.asarray(
    image,
    dtype=np.float32
) / 255.0

image_batch = np.expand_dims(
    image_array,
    axis=0
)

print("Input shape:", image_batch.shape)
print("Input min:", image_batch.min())
print("Input max:", image_batch.max())


# =========================================================
# ENCODER
# =========================================================

print("\n" + "=" * 60)
print("ENCODER")
print("=" * 60)

encoder_outputs = encoder(
    image_batch,
    training=False
)

print("Number of encoder outputs:", len(encoder_outputs))

z_mean = encoder_outputs[0]
z_log_var = encoder_outputs[1]

# Use z_mean for deterministic reconstruction
z = z_mean

print("z_mean shape:", z_mean.shape)
print("z_log_var shape:", z_log_var.shape)
print("z shape:", z.shape)

print("z_mean min:", tf.reduce_min(z_mean).numpy())
print("z_mean max:", tf.reduce_max(z_mean).numpy())
print("z_mean mean:", tf.reduce_mean(z_mean).numpy())
print("z_mean std:", tf.math.reduce_std(z_mean).numpy())

print("z_log_var mean:", tf.reduce_mean(z_log_var).numpy())
print("z_log_var std:", tf.math.reduce_std(z_log_var).numpy())

# =========================================================
# RECONSTRUCTION USING Z_MEAN
# =========================================================

print("\n" + "=" * 60)
print("DECODER USING Z_MEAN")
print("=" * 60)

reconstruction_mean = decoder(
    z_mean,
    training=False
)

print("Shape:", reconstruction_mean.shape)

print(
    "Range:",
    float(tf.reduce_min(reconstruction_mean)),
    "to",
    float(tf.reduce_max(reconstruction_mean))
)


# =========================================================
# RECONSTRUCTION USING Z
# =========================================================

print("\n" + "=" * 60)
print("DECODER USING Z")
print("=" * 60)

reconstruction_z = decoder(
    z,
    training=False
)

print("Shape:", reconstruction_z.shape)

print(
    "Range:",
    float(tf.reduce_min(reconstruction_z)),
    "to",
    float(tf.reduce_max(reconstruction_z))
)


# =========================================================
# SAVE FUNCTION
# =========================================================

def save_image(tensor, path):

    img = tensor.numpy()[0]

    img = np.clip(
        img,
        0.0,
        1.0
    )

    img = (
        img * 255.0
    ).astype(np.uint8)

    Image.fromarray(img).save(path)

    print("Saved:", path)


# =========================================================
# SAVE BOTH
# =========================================================

save_image(
    reconstruction_mean,
    OUTPUT_MEAN
)

save_image(
    reconstruction_z,
    OUTPUT_Z
)


# =========================================================
# FINAL
# =========================================================

print("\n" + "=" * 60)
print("VAE RECONSTRUCTION TEST COMPLETE")
print("=" * 60)