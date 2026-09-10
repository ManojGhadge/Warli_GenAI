import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =========================================================
# PATCH EXTRACTOR
# =========================================================

@tf.keras.utils.register_keras_serializable(package="warli")
class PatchExtractor(layers.Layer):

    def __init__(self, patch_size, **kwargs):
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
            rates=[
                1,
                1,
                1,
                1
            ],
            padding="VALID"
        )

        patch_dims = tf.shape(patches)[-1]

        patches = tf.reshape(
            patches,
            [
                batch_size,
                -1,
                patch_dims
            ]
        )

        return patches

    def get_config(self):

        config = super().get_config()

        config.update({
            "patch_size": self.patch_size
        })

        return config


# =========================================================
# PATCH EMBEDDING
# =========================================================

@tf.keras.utils.register_keras_serializable(package="warli")
class PatchEmbedding(layers.Layer):

    def __init__(
        self,
        num_patches,
        embed_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_patches = num_patches
        self.embed_dim = embed_dim

        self.projection = layers.Dense(
            embed_dim
        )

        self.position_embedding = layers.Embedding(
            input_dim=num_patches,
            output_dim=embed_dim
        )

    def call(self, patches):

        positions = tf.range(
            start=0,
            limit=self.num_patches,
            delta=1
        )

        projected = self.projection(
            patches
        )

        position_encoded = self.position_embedding(
            positions
        )

        return projected + position_encoded

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_patches": self.num_patches,
            "embed_dim": self.embed_dim
        })

        return config


# =========================================================
# TRANSFORMER BLOCK
# =========================================================

@tf.keras.utils.register_keras_serializable(package="warli")
class TransformerBlock(layers.Layer):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout=0.1,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout

        self.norm1 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            dropout=dropout
        )

        self.dropout1 = layers.Dropout(
            dropout
        )

        self.norm2 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.mlp = keras.Sequential([
            layers.Dense(
                mlp_dim,
                activation=tf.nn.gelu
            ),
            layers.Dropout(
                dropout
            ),
            layers.Dense(
                embed_dim
            ),
            layers.Dropout(
                dropout
            )
        ])

    def call(
        self,
        x,
        training=False
    ):

        normalized = self.norm1(x)

        attention_output = self.attention(
            normalized,
            normalized,
            training=training
        )

        x = x + self.dropout1(
            attention_output,
            training=training
        )

        normalized = self.norm2(x)

        mlp_output = self.mlp(
            normalized,
            training=training
        )

        x = x + mlp_output

        return x

    def get_config(self):

        config = super().get_config()

        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim,
            "dropout": self.dropout_rate
        })

        return config


# =========================================================
# PATCHES TO IMAGE
# =========================================================

def patches_to_image(patches):

    batch_size = tf.shape(patches)[0]

    num_patches_per_side = 32
    patch_size = 8
    channels = 3

    images = tf.reshape(
        patches,
        [
            batch_size,
            num_patches_per_side,
            num_patches_per_side,
            patch_size,
            patch_size,
            channels
        ]
    )

    images = tf.transpose(
        images,
        [0, 1, 3, 2, 4, 5]
    )

    images = tf.reshape(
        images,
        [
            batch_size,
            256,
            256,
            channels
        ]
    )

    return images