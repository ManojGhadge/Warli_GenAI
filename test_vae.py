<<<<<<< HEAD
import os
import json
import copy
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt


# =========================================================
# CUSTOM SAMPLING LAYER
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
# MODEL LOADER
# =========================================================

def load_compatible_model(model_dir):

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
# LOAD ENCODER AND DECODER
# =========================================================

print("Loading VAE Encoder...")

encoder = load_compatible_model(
    "models/encoder.keras"
=======
import tensorflow as tf

print("=" * 50)
print("Testing VAE Models")
print("=" * 50)

print("\nTensorFlow version:")
print(tf.__version__)

print("\nLoading encoder...")

encoder = tf.keras.models.load_model(
    "models/encoder.keras",
    compile=False
>>>>>>> 8cf259c76a06574556d011458bd2e9aafba0c0de
)

print("Encoder loaded successfully!")

<<<<<<< HEAD
print("Loading VAE Decoder...")

decoder = load_compatible_model(
    "models/decoder.keras"
=======
print("\nLoading decoder...")

decoder = tf.keras.models.load_model(
    "models/decoder.keras",
    compile=False
>>>>>>> 8cf259c76a06574556d011458bd2e9aafba0c0de
)

print("Decoder loaded successfully!")

<<<<<<< HEAD

# =========================================================
# LOAD IMAGE
# =========================================================

IMAGE_PATH = "dataset/test/test.jpg"

image = Image.open(
    IMAGE_PATH
).convert("RGB")

image = image.resize(
    (256, 256)
)

image_array = np.asarray(
    image,
    dtype=np.float32
)

image_array = image_array / 255.0

input_image = np.expand_dims(
    image_array,
    axis=0
)

print()
print("Input image shape:", input_image.shape)


# =========================================================
# ENCODE
# =========================================================

print()
print("Encoding image...")

encoder_outputs = encoder.predict(
    input_image,
    verbose=1
)

print()
print("Number of encoder outputs:",
      len(encoder_outputs))


# =========================================================
# EXTRACT VAE OUTPUTS
# =========================================================

z_mean = encoder_outputs[0]
z_log_var = encoder_outputs[1]
z = encoder_outputs[2]

feature_64 = encoder_outputs[3]
feature_32 = encoder_outputs[4]


print()
print("z_mean shape :", z_mean.shape)
print("z_log_var shape:", z_log_var.shape)
print("z shape      :", z.shape)

print("Feature 1    :", feature_64.shape)
print("Feature 2    :", feature_32.shape)


# =========================================================
# DECODE
# =========================================================

print()
print("Decoding latent representation...")

reconstructed = decoder.predict(
    [
        z,
        feature_64,
        feature_32
    ],
    verbose=1
)

reconstructed = np.asarray(
    reconstructed
)

reconstructed_image = reconstructed[0]

reconstructed_image = np.clip(
    reconstructed_image,
    0,
    1
)


# =========================================================
# SAVE OUTPUT
# =========================================================

OUTPUT_DIR = "outputs/vae"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

output_path = os.path.join(
    OUTPUT_DIR,
    "vae_reconstruction.png"
)

plt.imsave(
    output_path,
    reconstructed_image
)


# =========================================================
# CALCULATE RECONSTRUCTION ERROR
# =========================================================

mse = np.mean(
    (input_image[0] - reconstructed_image) ** 2
)

mae = np.mean(
    np.abs(
        input_image[0] - reconstructed_image
    )
)


print()
print("=" * 70)
print("VAE TEST COMPLETE")
print("=" * 70)

print("MSE :", mse)
print("MAE :", mae)

print()
print("Output saved to:")
print(output_path)


# =========================================================
# DISPLAY
# =========================================================

plt.figure(
    figsize=(10, 5)
)

plt.subplot(
    1,
    2,
    1
)

plt.imshow(
    input_image[0]
)

plt.title(
    "Original Warli Image"
)

plt.axis("off")


plt.subplot(
    1,
    2,
    2
)

plt.imshow(
    reconstructed_image
)

plt.title(
    "VAE Reconstruction"
)

plt.axis("off")


plt.tight_layout()

plt.show()
=======
print("\n" + "=" * 50)
print("ENCODER")
print("=" * 50)

encoder.summary()

print("\n" + "=" * 50)
print("DECODER")
print("=" * 50)

decoder.summary()
>>>>>>> 8cf259c76a06574556d011458bd2e9aafba0c0de
