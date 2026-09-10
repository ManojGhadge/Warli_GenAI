import os
import json
import copy
import numpy as np
import tensorflow as tf
from PIL import Image


# =========================================================
# CUSTOM STOCHASTIC DEPTH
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

        binary_tensor = tf.floor(random_tensor)

        return (inputs / keep_prob) * binary_tensor

    def get_config(self):

        config = super().get_config()

        config.update({
            "drop_prob": self.drop_prob
        })

        return config


# =========================================================
# CUSTOM SEQPOOL
# =========================================================

@tf.keras.utils.register_keras_serializable()
class SeqPool(tf.keras.layers.Layer):

    def call(self, inputs):
        return tf.reduce_mean(inputs, axis=1)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "warli_cct_best.keras"
)

CONFIG_PATH = os.path.join(
    MODEL_DIR,
    "config.json"
)

WEIGHTS_PATH = os.path.join(
    MODEL_DIR,
    "model.weights.h5"
)

TEST_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "test"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "transformer"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =========================================================
# LOAD TRANSFORMER
# =========================================================

print("=" * 70)
print("WARLI CCT TRANSFORMER - FEATURE EXTRACTION")
print("=" * 70)

print("\nLoading Transformer configuration...")

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as f:

    config_data = json.load(f)


config = copy.deepcopy(config_data)


def clean_config(obj):

    if isinstance(obj, dict):

        obj.pop(
            "quantization_config",
            None
        )

        for value in obj.values():
            clean_config(value)

    elif isinstance(obj, list):

        for item in obj:
            clean_config(item)


clean_config(config)

config.pop(
    "compile_config",
    None
)


print("Reconstructing Transformer...")

model = tf.keras.models.model_from_json(
    json.dumps(config),
    custom_objects={
        "StochasticDepth": StochasticDepth,
        "SeqPool": SeqPool
    }
)

model.load_weights(
    WEIGHTS_PATH
)

print("Transformer loaded successfully!")


# =========================================================
# MODEL INFORMATION
# =========================================================

print("\n" + "=" * 70)
print("MODEL INFORMATION")
print("=" * 70)

print("Model name :", model.name)
print("Input      :", model.input_shape)
print("Output     :", model.output_shape)


# =========================================================
# FEATURE EXTRACTOR
# =========================================================

feature_layer = model.get_layer(
    "final_ln"
)

feature_model = tf.keras.Model(
    inputs=model.input,
    outputs=feature_layer.output
)

print(
    "\nFeature layer:",
    feature_layer.name
)


# =========================================================
# TEST IMAGES
# =========================================================

images = [
    "test.jpg",
    "test1.jpg",
    "test2.jpg",
    "test3.jpg"
]


# =========================================================
# EXTRACT FEATURES
# =========================================================

all_features = []


for image_name in images:

    image_path = os.path.join(
        TEST_DIR,
        image_name
    )

    if not os.path.exists(image_path):

        print(
            f"\nSkipping {image_name} - file not found"
        )

        continue


    print("\n" + "=" * 70)
    print("IMAGE:", image_name)
    print("=" * 70)


    # -----------------------------------------------------
    # LOAD IMAGE
    # -----------------------------------------------------

    image = Image.open(
        image_path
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


    print(
        "Input shape:",
        input_image.shape
    )


    # -----------------------------------------------------
    # TRANSFORMER FEATURES
    # -----------------------------------------------------

    token_features = feature_model.predict(
        input_image,
        verbose=0
    )


    print(
        "Token feature shape:",
        token_features.shape
    )


    # -----------------------------------------------------
    # GLOBAL TOKEN POOLING
    # -----------------------------------------------------

    feature_vector = np.mean(
        token_features,
        axis=1
    )


    print(
        "Feature vector shape:",
        feature_vector.shape
    )


    # -----------------------------------------------------
    # NORMALIZE
    # -----------------------------------------------------

    norm = np.linalg.norm(
        feature_vector,
        axis=1,
        keepdims=True
    )

    feature_vector = (
        feature_vector /
        (norm + 1e-8)
    )


    print(
        "Normalized feature shape:",
        feature_vector.shape
    )


    print(
        "Feature range:",
        float(feature_vector.min()),
        "to",
        float(feature_vector.max())
    )


    # -----------------------------------------------------
    # SAVE FEATURE
    # -----------------------------------------------------

    output_name = (
        os.path.splitext(image_name)[0]
        + "_features.npy"
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        output_name
    )


    np.save(
        output_path,
        feature_vector[0]
    )


    print(
        "Saved:",
        output_path
    )


    all_features.append(
        feature_vector[0]
    )


# =========================================================
# SAVE ALL FEATURES
# =========================================================

if len(all_features) > 0:

    all_features = np.asarray(
        all_features,
        dtype=np.float32
    )


    combined_path = os.path.join(
        OUTPUT_DIR,
        "warli_transformer_features.npy"
    )


    np.save(
        combined_path,
        all_features
    )


    print("\n" + "=" * 70)
    print("FEATURE EXTRACTION COMPLETE")
    print("=" * 70)


    print(
        "Number of images:",
        len(all_features)
    )


    print(
        "Feature matrix:",
        all_features.shape
    )


    print(
        "Saved:",
        combined_path
    )


else:

    print(
        "\nNo images were processed."
    )


print("\n" + "=" * 70)
print("WARLI TRANSFORMER READY")
print("=" * 70)