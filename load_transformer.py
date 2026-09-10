import os
import json
import copy
import tensorflow as tf


# =========================================================
# CUSTOM LAYER: STOCHASTIC DEPTH
# =========================================================

@tf.keras.utils.register_keras_serializable()
class StochasticDepth(tf.keras.layers.Layer):

    def __init__(self, drop_prob=0.0, **kwargs):
        super().__init__(**kwargs)

        self.drop_prob = drop_prob

    def call(self, inputs, training=None):

        if not training or self.drop_prob == 0.0:
            return inputs

        keep_prob = 1.0 - self.drop_prob

        shape = (
            tf.shape(inputs)[0],
            1,
            1
        )

        random_tensor = (
            keep_prob +
            tf.random.uniform(shape)
        )

        binary_tensor = tf.floor(
            random_tensor
        )

        return (
            inputs / keep_prob
        ) * binary_tensor

    def get_config(self):

        config = super().get_config()

        config.update({
            "drop_prob": self.drop_prob
        })

        return config

# =========================================================
# CUSTOM LAYER: SEQPOOL
# =========================================================

@tf.keras.utils.register_keras_serializable()
class SeqPool(tf.keras.layers.Layer):

    def call(self, inputs):
        return tf.reduce_mean(
            inputs,
            axis=1
        )


# =========================================================
# PATHS
# =========================================================

MODEL_DIR = "models/warli_cct_best.keras"

CONFIG_PATH = os.path.join(
    MODEL_DIR,
    "config.json"
)

WEIGHTS_PATH = os.path.join(
    MODEL_DIR,
    "model.weights.h5"
)


# =========================================================
# READ CONFIG
# =========================================================

print("=" * 70)
print("LOADING WARLI CCT TRANSFORMER")
print("=" * 70)

print("\nReading Transformer configuration...")

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as f:

    config_data = json.load(f)


clean_config = copy.deepcopy(
    config_data
)


# =========================================================
# REMOVE KERAS 3.13 INCOMPATIBLE FIELDS
# =========================================================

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


remove_incompatible_fields(
    clean_config
)


# =========================================================
# REMOVE TRAINING CONFIGURATION
# =========================================================

clean_config.pop(
    "compile_config",
    None
)


# =========================================================
# RECONSTRUCT MODEL
# =========================================================

print("Reconstructing Transformer architecture...")

model = tf.keras.models.model_from_json(
    json.dumps(clean_config),
    custom_objects={
        "StochasticDepth": StochasticDepth,
        "SeqPool": SeqPool
    }
)

print(
    "Architecture reconstructed successfully."
)


# =========================================================
# LOAD TRAINED WEIGHTS
# =========================================================

print("Loading trained weights...")

model.load_weights(
    WEIGHTS_PATH
)

print(
    "Weights loaded successfully!"
)


# =========================================================
# MODEL INFORMATION
# =========================================================

print("\n" + "=" * 70)
print("TRANSFORMER INFORMATION")
print("=" * 70)

print("Model name   :", model.name)
print("Input shape  :", model.input_shape)
print("Output shape :", model.output_shape)

print(
    "Total params :",
    model.count_params()
)


# =========================================================
# SUMMARY
# =========================================================

print("\nTransformer summary:")

model.summary()


# =========================================================
# FINAL MESSAGE
# =========================================================

print("\n" + "=" * 70)
print("TRANSFORMER LOADING COMPLETE")
print("=" * 70)

print("Warli CCT Transformer is ready for inference!")