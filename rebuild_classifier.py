import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# SETTINGS
# ============================================================

WEIGHTS_PATH = "models/warli_vit_classifier.keras/model.weights.h5"
OUTPUT_PATH = "models/warli_classifier_working.keras"

IMAGE_SIZE = 224
PATCH_SIZE = 16
NUM_PATCHES = 196
PROJECTION_DIM = 64
NUM_HEADS = 4
NUM_CLASSES = 14


# ============================================================
# CUSTOM LAYERS
# ============================================================

@keras.utils.register_keras_serializable()
class PatchExtractor(layers.Layer):

    def __init__(self, patch_size=16, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):

        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )

        batch_size = tf.shape(images)[0]
        patch_dims = tf.shape(patches)[-1]

        return tf.reshape(
            patches,
            [batch_size, -1, patch_dims]
        )

    def get_config(self):
        config = super().get_config()
        config.update({
            "patch_size": self.patch_size
        })
        return config


@keras.utils.register_keras_serializable()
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


@keras.utils.register_keras_serializable()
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

@keras.utils.register_keras_serializable()
class ExtractClsToken(layers.Layer):

    def call(self, x):
        return x[:, 0, :]


# ============================================================
# BUILD CLASSIFIER
# ============================================================

def build_classifier():

    inputs = keras.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        name="vit_input"
    )

    # --------------------------------------------------------
    # PATCH EXTRACTION
    # --------------------------------------------------------

    x = PatchExtractor(
        patch_size=PATCH_SIZE,
        name="patch_extractor"
    )(inputs)

    # --------------------------------------------------------
    # PATCH EMBEDDING
    # --------------------------------------------------------

    x = PatchEmbedding(
        num_patches=NUM_PATCHES,
        projection_dim=PROJECTION_DIM,
        name="patch_embedding"
    )(x)

    # --------------------------------------------------------
    # CLS TOKEN
    # --------------------------------------------------------

    x = ClsToken(
        projection_dim=PROJECTION_DIM,
        name="cls_token"
    )(x)

    # --------------------------------------------------------
    # POSITIONAL EMBEDDING
    # --------------------------------------------------------

    x = PositionalEmbedding(
        num_patches=NUM_PATCHES,
        projection_dim=PROJECTION_DIM,
        name="positional_embedding"
    )(x)

    # ========================================================
    # BLOCK 1
    # ========================================================

    y = layers.LayerNormalization(
        axis=-1,
        name="block1_ln1"
    )(x)

    y = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=16,
        name="block1_mhsa"
    )(y, y)

    x = layers.Add(
        name="block1_residual1"
    )([x, y])

    y = layers.LayerNormalization(
        axis=-1,
        name="block1_ln2"
    )(x)

    y = layers.Dense(
        128,
        activation="gelu",
        name="dense_2"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_1"
    )(y)

    y = layers.Dense(
        64,
        activation="gelu",
        name="dense_3"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_2"
    )(y)

    y = layers.Dense(
        64,
        activation="linear",
        name="block1_mlp_proj"
    )(y)

    x = layers.Add(
        name="block1_residual2"
    )([x, y])

    # ========================================================
    # BLOCK 2
    # ========================================================

    y = layers.LayerNormalization(
        axis=-1,
        name="block2_ln1"
    )(x)

    y = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=16,
        name="block2_mhsa"
    )(y, y)

    x = layers.Add(
        name="block2_residual1"
    )([x, y])

    y = layers.LayerNormalization(
        axis=-1,
        name="block2_ln2"
    )(x)

    y = layers.Dense(
        128,
        activation="gelu",
        name="dense_4"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_4"
    )(y)

    y = layers.Dense(
        64,
        activation="gelu",
        name="dense_5"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_5"
    )(y)

    y = layers.Dense(
        64,
        activation="linear",
        name="block2_mlp_proj"
    )(y)

    x = layers.Add(
        name="block2_residual2"
    )([x, y])

    # ========================================================
    # BLOCK 3
    # ========================================================

    y = layers.LayerNormalization(
        axis=-1,
        name="block3_ln1"
    )(x)

    y = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=16,
        name="block3_mhsa"
    )(y, y)

    x = layers.Add(
        name="block3_residual1"
    )([x, y])

    y = layers.LayerNormalization(
        axis=-1,
        name="block3_ln2"
    )(x)

    y = layers.Dense(
        128,
        activation="gelu",
        name="dense_6"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_7"
    )(y)

    y = layers.Dense(
        64,
        activation="gelu",
        name="dense_7"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_8"
    )(y)

    y = layers.Dense(
        64,
        activation="linear",
        name="block3_mlp_proj"
    )(y)

    x = layers.Add(
        name="block3_residual2"
    )([x, y])

    # ========================================================
    # BLOCK 4
    # ========================================================

    y = layers.LayerNormalization(
        axis=-1,
        name="block4_ln1"
    )(x)

    y = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=16,
        name="block4_mhsa"
    )(y, y)

    x = layers.Add(
        name="block4_residual1"
    )([x, y])

    y = layers.LayerNormalization(
        axis=-1,
        name="block4_ln2"
    )(x)

    y = layers.Dense(
        128,
        activation="gelu",
        name="dense_8"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_10"
    )(y)

    y = layers.Dense(
        64,
        activation="gelu",
        name="dense_9"
    )(y)

    y = layers.Dropout(
        0.1,
        name="dropout_11"
    )(y)

    y = layers.Dense(
        64,
        activation="linear",
        name="block4_mlp_proj"
    )(y)

    x = layers.Add(
        name="block4_residual2"
    )([x, y])

    # ========================================================
    # CLASSIFIER HEAD
    # ========================================================

    x = layers.LayerNormalization(
        axis=-1,
        name="final_layernorm"
    )(x)

    x = ExtractClsToken(
        name="extract_cls_token"
    )(x)

    x = layers.Dense(
        128,
        activation="gelu",
        name="pre_classifier_dense"
    )(x)

    x = layers.Dropout(
        0.1,
        name="dropout_12"
    )(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classification_head"
    )(x)

    return keras.Model(
        inputs,
        outputs,
        name="warli_vit_classifier"
    )


# ============================================================
# MAIN
# ============================================================

print("=" * 60)
print("REBUILDING WARLI CLASSIFIER")
print("=" * 60)

print("TensorFlow:", tf.__version__)
print("Keras:", keras.__version__)

print()
print("Building model...")

model = build_classifier()

print("Model built successfully.")

print()
print("Model parameters:")
model.summary()

print()
print("=" * 60)
print("LOADING EXISTING WEIGHTS")
print("=" * 60)

print("Weights:", WEIGHTS_PATH)

print("Loading weights manually...")

import h5py

with h5py.File(WEIGHTS_PATH, "r") as f:

    layers_group = f["layers"]

    loaded = 0
    skipped = []

    for layer in model.layers:

        # Keras H5 uses internal layer names, not necessarily
        # the explicit model layer names.
        if layer.name not in layers_group:
            skipped.append(layer.name)
            continue

        group = layers_group[layer.name]

        if "vars" not in group:
            skipped.append(layer.name)
            continue

        vars_group = group["vars"]

        model_weights = layer.weights

        if len(model_weights) != len(vars_group):
            print(
                f"SKIP: {layer.name} | "
                f"model vars={len(model_weights)} | "
                f"H5 vars={len(vars_group)}"
            )
            skipped.append(layer.name)
            continue

        for i, weight in enumerate(model_weights):

            value = vars_group[str(i)][:]

            if tuple(weight.shape) != tuple(value.shape):
                print(
                    f"SHAPE MISMATCH: {layer.name} "
                    f"{weight.shape} != {value.shape}"
                )
                skipped.append(layer.name)
                break

            weight.assign(value)

        else:
            loaded += 1
            print(f"Loaded: {layer.name}")

print()
print("============================================")
print("MANUAL WEIGHT LOADING COMPLETE")
print("============================================")
print("Layers loaded:", loaded)
print("Layers skipped:", skipped)

print()
print("=" * 60)
print("SAVING WORKING MODEL")
print("=" * 60)

model.save(OUTPUT_PATH)

print()
print("SUCCESS!")
print("Saved:")
print(OUTPUT_PATH)

print()
print("=" * 60)
print("TESTING MODEL")
print("=" * 60)

dummy = tf.random.uniform(
    (1, IMAGE_SIZE, IMAGE_SIZE, 3),
    0,
    1
)

prediction = model.predict(
    dummy,
    verbose=0
)

print("Prediction shape:", prediction.shape)
print("Prediction sum:", float(tf.reduce_sum(prediction)))
print("Predicted class:", int(tf.argmax(prediction[0])))

print()
print("CLASSIFIER IS WORKING!")