import os
import json
import zipfile
import shutil

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image


# ============================================================
# SETTINGS
# ============================================================

CLASSIFIER_PATH = "models/warli_vit_classifier.keras"
FIXED_PATH = "models/warli_classifier_fixed.keras"

IMAGE_PATH = "data/test/test.jpg"

IMAGE_SIZE = 224
NUM_CLASSES = 14


# ============================================================
# CUSTOM LAYER 1
# ============================================================

@tf.keras.utils.register_keras_serializable()
class PatchExtractor(layers.Layer):

    def __init__(self, patch_size=16, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):

        batch_size = tf.shape(images)[0]

        patches = tf.image.extract_patches(
            images=images,
            sizes=[
                1,
                self.patch_size,
                self.patch_size,
                1
            ],
            strides=[
                1,
                self.patch_size,
                self.patch_size,
                1
            ],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )

        patch_dims = patches.shape[-1]

        patches = tf.reshape(
            patches,
            [batch_size, -1, patch_dims]
        )

        return patches

    def get_config(self):

        config = super().get_config()

        config.update({
            "patch_size": self.patch_size
        })

        return config


# ============================================================
# CUSTOM LAYER 2
# ============================================================

@tf.keras.utils.register_keras_serializable()
class PatchEmbedding(layers.Layer):

    def __init__(
        self,
        num_patches,
        projection_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_patches = num_patches
        self.projection_dim = projection_dim

        self.projection = layers.Dense(
            projection_dim
        )

    def call(self, patches):

        return self.projection(patches)

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_patches": self.num_patches,
            "projection_dim": self.projection_dim
        })

        return config


# ============================================================
# CUSTOM LAYER 3
# ============================================================

@tf.keras.utils.register_keras_serializable()
class ClsToken(layers.Layer):

    def __init__(
        self,
        projection_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.projection_dim = projection_dim

    def build(self, input_shape):

        self.cls_token = self.add_weight(
            name="cls_token",
            shape=(1, 1, self.projection_dim),
            initializer="zeros",
            trainable=True
        )

        super().build(input_shape)

    def call(self, x):

        batch_size = tf.shape(x)[0]

        cls_tokens = tf.broadcast_to(
            self.cls_token,
            [batch_size, 1, self.projection_dim]
        )

        return tf.concat(
            [cls_tokens, x],
            axis=1
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "projection_dim": self.projection_dim
        })

        return config


# ============================================================
# CUSTOM LAYER 4
# ============================================================

@tf.keras.utils.register_keras_serializable()
class PositionalEmbedding(layers.Layer):

    def __init__(
        self,
        num_patches,
        projection_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_patches = num_patches
        self.projection_dim = projection_dim

    def build(self, input_shape):

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(
                1,
                self.num_patches + 1,
                self.projection_dim
            ),
            initializer="random_normal",
            trainable=True
        )

        super().build(input_shape)

    def call(self, x):

        return x + self.position_embedding

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_patches": self.num_patches,
            "projection_dim": self.projection_dim
        })

        return config


# ============================================================
# CUSTOM OBJECTS
# ============================================================

custom_objects = {

    "PatchExtractor": PatchExtractor,
    "PatchEmbedding": PatchEmbedding,
    "ClsToken": ClsToken,
    "PositionalEmbedding": PositionalEmbedding
}


# ============================================================
# REMOVE QUANTIZATION_CONFIG
# ============================================================

print("=" * 60)
print("PREPARING CLASSIFIER")
print("=" * 60)

source_dir = CLASSIFIER_PATH
fixed_dir = "models/classifier_fixed_package"

if os.path.exists(fixed_dir):
    shutil.rmtree(fixed_dir)

os.makedirs(fixed_dir)


# Copy metadata
shutil.copy(
    os.path.join(source_dir, "metadata.json"),
    os.path.join(fixed_dir, "metadata.json")
)


# Load config
config_path = os.path.join(
    source_dir,
    "config.json"
)

with open(config_path, "r", encoding="utf-8") as f:
    config = json.load(f)


# ------------------------------------------------------------
# Recursively remove quantization_config
# ------------------------------------------------------------

removed = 0


def remove_quantization(obj):

    global removed

    if isinstance(obj, dict):

        if "quantization_config" in obj:

            del obj["quantization_config"]
            removed += 1

        for value in obj.values():

            remove_quantization(value)

    elif isinstance(obj, list):

        for item in obj:

            remove_quantization(item)


remove_quantization(config)


print(
    "Removed quantization_config fields:",
    removed
)


# Save fixed config

fixed_config_path = os.path.join(
    fixed_dir,
    "config.json"
)

with open(
    fixed_config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2
    )


# Copy weights

shutil.copy(
    os.path.join(
        source_dir,
        "model.weights.h5"
    ),
    os.path.join(
        fixed_dir,
        "model.weights.h5"
    )
)


# ============================================================
# CREATE .KERAS PACKAGE
# ============================================================

print()
print("Creating fixed .keras file...")


if os.path.exists(FIXED_PATH):

    os.remove(FIXED_PATH)


with zipfile.ZipFile(
    FIXED_PATH,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    z.write(
        os.path.join(
            fixed_dir,
            "metadata.json"
        ),
        "metadata.json"
    )

    z.write(
        os.path.join(
            fixed_dir,
            "config.json"
        ),
        "config.json"
    )

    z.write(
        os.path.join(
            fixed_dir,
            "model.weights.h5"
        ),
        "model.weights.h5"
    )


print("Fixed classifier created:")
print(FIXED_PATH)


# ============================================================
# LOAD CLASSIFIER
# ============================================================

print()
print("=" * 60)
print("LOADING CLASSIFIER")
print("=" * 60)

model = keras.models.load_model(
    FIXED_PATH,
    custom_objects=custom_objects,
    safe_mode=False,
    compile=False
)


print()
print("Classifier loaded successfully!")


# ============================================================
# MODEL SUMMARY
# ============================================================

print()
print("=" * 60)
print("MODEL SUMMARY")
print("=" * 60)

model.summary()


# ============================================================
# LOAD IMAGE
# ============================================================

print()
print("=" * 60)
print("LOADING IMAGE")
print("=" * 60)

if not os.path.exists(IMAGE_PATH):

    print()
    print("ERROR:")
    print("Image not found:")
    print(IMAGE_PATH)

    print()
    print("Put your JPEG image inside:")
    print("data/test/")

    raise SystemExit


image = Image.open(
    IMAGE_PATH
).convert("RGB")


print(
    "Original image size:",
    image.size
)


# ============================================================
# PREPROCESS IMAGE
# ============================================================

image = image.resize(
    (IMAGE_SIZE, IMAGE_SIZE)
)

image_array = np.array(
    image,
    dtype=np.float32
)

image_array = image_array / 255.0

image_array = np.expand_dims(
    image_array,
    axis=0
)


print(
    "Input shape:",
    image_array.shape
)

print(
    "Input range:",
    image_array.min(),
    "to",
    image_array.max()
)


# ============================================================
# PREDICTION
# ============================================================

print()
print("=" * 60)
print("PREDICTION")
print("=" * 60)


predictions = model.predict(
    image_array,
    verbose=0
)


print(
    "Prediction shape:",
    predictions.shape
)


# ============================================================
# DISPLAY TOP PREDICTIONS
# ============================================================

class_names = [
    "Class_1",
    "Class_2",
    "Class_3",
    "Class_4",
    "Class_5",
    "Class_6",
    "Class_7",
    "Class_8",
    "Class_9",
    "Class_10",
    "Class_11",
    "Class_12",
    "Class_13",
    "Class_14"
]


probabilities = predictions[0]

sorted_indices = np.argsort(
    probabilities
)[::-1]


print()

for rank, index in enumerate(
    sorted_indices[:5],
    start=1
):

    print(
        f"{rank}. "
        f"{class_names[index]} "
        f"= "
        f"{probabilities[index] * 100:.2f}%"
    )


# ============================================================
# FINAL RESULT
# ============================================================

best_index = np.argmax(
    probabilities
)

best_class = class_names[
    best_index
]

confidence = probabilities[
    best_index
] * 100


print()
print("=" * 60)
print("FINAL RESULT")
print("=" * 60)

print(
    "Predicted class:",
    best_class
)

print(
    f"Confidence: {confidence:.2f}%"
)

print()
print("SUCCESS")
