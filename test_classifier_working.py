import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/warli_classifier_working.keras"
IMAGE_PATH = "data/test/test3.jpg"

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
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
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
# CUSTOM LAYER 5
# ============================================================

@tf.keras.utils.register_keras_serializable()
class ExtractClsToken(layers.Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, x):
        return x[:, 0, :]

    def get_config(self):
        return super().get_config()


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING WORKING WARLI CLASSIFIER")
print("=" * 60)

custom_objects = {
    "PatchExtractor": PatchExtractor,
    "PatchEmbedding": PatchEmbedding,
    "ClsToken": ClsToken,
    "PositionalEmbedding": PositionalEmbedding,
    "ExtractClsToken": ExtractClsToken
}

model = keras.models.load_model(
    MODEL_PATH,
    custom_objects=custom_objects,
    compile=False
)

print("Model loaded successfully!")


# ============================================================
# LOAD IMAGE
# ============================================================

print("\n" + "=" * 60)
print("LOADING IMAGE")
print("=" * 60)

image = Image.open(IMAGE_PATH).convert("RGB")

print("Original image size:", image.size)

image = image.resize(
    (IMAGE_SIZE, IMAGE_SIZE)
)

image_array = np.asarray(
    image,
    dtype=np.float32
) / 255.0

image_array = np.expand_dims(
    image_array,
    axis=0
)

print("Input shape:", image_array.shape)
print("Input minimum:", image_array.min())
print("Input maximum:", image_array.max())


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("PREDICTION")
print("=" * 60)

prediction = model.predict(
    image_array,
    verbose=0
)

predicted_class = int(
    np.argmax(prediction[0])
)

confidence = float(
    prediction[0][predicted_class]
)

print("Prediction shape:", prediction.shape)
print("Prediction sum:", prediction[0].sum())

print()
print("Predicted class:", predicted_class)
print("Confidence:", confidence)


# ============================================================
# ALL PROBABILITIES
# ============================================================

print("\n" + "=" * 60)
print("ALL CLASS PROBABILITIES")
print("=" * 60)

for i, probability in enumerate(prediction[0]):

    print(
        f"Class {i:2d} : "
        f"{probability:.6f}"
    )


print("\n" + "=" * 60)
print("CLASSIFICATION TEST COMPLETE")
print("=" * 60)