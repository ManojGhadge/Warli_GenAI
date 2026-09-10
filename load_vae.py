import os
import json
import copy
import tensorflow as tf


# =========================================================
# CUSTOM VAE SAMPLING LAYER
# =========================================================

@tf.keras.utils.register_keras_serializable()
class Sampling(tf.keras.layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):

        z_mean, z_log_var = inputs

        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]

        epsilon = tf.random.normal(
            shape=(batch, dim)
        )

        return (
            z_mean
            + tf.exp(0.5 * z_log_var) * epsilon
        )


# =========================================================
# PATHS
# =========================================================

ENCODER_DIR = "models/encoder.keras"
DECODER_DIR = "models/decoder.keras"


# =========================================================
# LOAD KERAS 3.13 MODEL IN KERAS 3.10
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

    print("\nReading:", model_dir)

    # -----------------------------------------------------
    # Read configuration
    # -----------------------------------------------------

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as f:

        config_data = json.load(f)

    clean_config = copy.deepcopy(config_data)

    # -----------------------------------------------------
    # Remove Keras 3.13 fields unsupported by Keras 3.10
    # -----------------------------------------------------

    def remove_incompatible_fields(obj):

        if isinstance(obj, dict):

            obj.pop(
                "quantization_config",
                None
            )

            for value in obj.values():
                remove_incompatible_fields(value)

        elif isinstance(obj, list):

            for item in obj:
                remove_incompatible_fields(item)

    remove_incompatible_fields(clean_config)

    # -----------------------------------------------------
    # Remove compile configuration
    # -----------------------------------------------------

    clean_config.pop(
        "compile_config",
        None
    )

    # -----------------------------------------------------
    # Reconstruct model
    # -----------------------------------------------------

    model = tf.keras.models.model_from_json(
        json.dumps(clean_config),
        custom_objects={
            "Sampling": Sampling
        }
    )

    print("Architecture reconstructed successfully.")

    # -----------------------------------------------------
    # Load trained weights
    # -----------------------------------------------------

    model.load_weights(
        weights_path
    )

    print("Weights loaded successfully.")

    return model


# =========================================================
# LOAD VAE ENCODER
# =========================================================

print("=" * 70)
print("LOADING VAE ENCODER")
print("=" * 70)

encoder = load_compatible_model(
    ENCODER_DIR
)

print("\nVAE Encoder loaded successfully!")

print("Input shape :", encoder.input_shape)
print("Output shape:", encoder.output_shape)

print("\nEncoder summary:")

encoder.summary()


# =========================================================
# LOAD VAE DECODER
# =========================================================

print("\n" + "=" * 70)
print("LOADING VAE DECODER")
print("=" * 70)

decoder = load_compatible_model(
    DECODER_DIR
)

print("\nVAE Decoder loaded successfully!")

print("Input shape :", decoder.input_shape)
print("Output shape:", decoder.output_shape)

print("\nDecoder summary:")

decoder.summary()


# =========================================================
# FINAL CHECK
# =========================================================

print("\n" + "=" * 70)
print("VAE MODEL LOADING COMPLETE")
print("=" * 70)

print("Encoder input :", encoder.input_shape)
print("Encoder output:", encoder.output_shape)

print("Decoder input :", decoder.input_shape)
print("Decoder output:", decoder.output_shape)

print("\nVAE Encoder + Decoder are ready!")