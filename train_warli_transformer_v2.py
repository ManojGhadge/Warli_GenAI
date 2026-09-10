import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# =========================================================
# CONFIGURATION
# =========================================================

IMG_SIZE = 256
CHANNELS = 3

PATCH_SIZE = 8
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

EMBED_DIM = 256
NUM_HEADS = 8
TRANSFORMER_LAYERS = 6
MLP_DIM = 512
DROPOUT = 0.1

BATCH_SIZE = 4
EPOCHS = 80
LEARNING_RATE = 1e-4

VALIDATION_SPLIT = 0.15

MODEL_DIR = "models"

DATA_DIR = r"C:\Users\DELL\Downloads\archive (1)\warli painting"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "warli_transformer_v2.keras"
)

BEST_WEIGHTS_PATH = os.path.join(
    MODEL_DIR,
    "warli_transformer_v2_best.weights.h5"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR,
    "warli_transformer_v2_history.npy"
)

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


print("=" * 70)
print("WARLI TRANSFORMER V2")
print("=" * 70)


# =========================================================
# DATASET
# =========================================================

print()
print("Loading Warli images...")

image_paths = []

for root, dirs, files in os.walk(DATA_DIR):

    for file in files:

        if file.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".webp"
            )
        ):

            image_paths.append(
                os.path.join(
                    root,
                    file
                )
            )


print(
    "Images found:",
    len(image_paths)
)


if len(image_paths) == 0:

    raise RuntimeError(
        f"No images found in: {DATA_DIR}"
    )


# =========================================================
# SHUFFLE FILES
# =========================================================

rng = np.random.default_rng(42)

rng.shuffle(
    image_paths
)


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

num_images = len(image_paths)

num_validation = max(
    1,
    int(num_images * VALIDATION_SPLIT)
)

validation_paths = image_paths[
    :num_validation
]

training_paths = image_paths[
    num_validation:
]


print()
print("Training images:",
      len(training_paths))

print("Validation images:",
      len(validation_paths))


# =========================================================
# IMAGE LOADER
# =========================================================

def load_image(path):

    image = tf.io.read_file(
        path
    )

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape(
        [None, None, 3]
    )

    image = tf.image.resize(
        image,
        (IMG_SIZE, IMG_SIZE),
        method="bilinear"
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    return image, image


# =========================================================
# DATASET CREATION FUNCTION
# =========================================================

def create_dataset(
    paths,
    shuffle=False
):

    ds = tf.data.Dataset.from_tensor_slices(
        paths
    )

    if shuffle:

        ds = ds.shuffle(
            len(paths),
            reshuffle_each_iteration=True
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    ds = ds.batch(
        BATCH_SIZE
    )

    ds = ds.prefetch(
        tf.data.AUTOTUNE
    )

    return ds


# =========================================================
# CREATE DATASETS
# =========================================================

train_dataset = create_dataset(
    training_paths,
    shuffle=True
)

validation_dataset = create_dataset(
    validation_paths,
    shuffle=False
)


print()
print("Datasets ready.")


# =========================================================
# PATCH EXTRACTION
# =========================================================

class PatchExtractor(
    layers.Layer
):

    def __init__(
        self,
        patch_size,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.patch_size = patch_size


    def call(
        self,
        images
    ):

        batch_size = tf.shape(
            images
        )[0]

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

        patch_dims = tf.shape(
            patches
        )[-1]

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

        config.update(
            {
                "patch_size":
                    self.patch_size
            }
        )

        return config


# =========================================================
# PATCH EMBEDDING
# =========================================================

class PatchEmbedding(
    layers.Layer
):

    def __init__(
        self,
        num_patches,
        embed_dim,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.num_patches = num_patches
        self.embed_dim = embed_dim

        self.projection = layers.Dense(
            embed_dim
        )

        self.position_embedding = layers.Embedding(
            input_dim=num_patches,
            output_dim=embed_dim
        )


    def call(
        self,
        patches
    ):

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

        return (
            projected
            +
            position_encoded
        )


    def get_config(self):

        config = super().get_config()

        config.update(
            {
                "num_patches":
                    self.num_patches,

                "embed_dim":
                    self.embed_dim
            }
        )

        return config


# =========================================================
# TRANSFORMER BLOCK
# =========================================================

class TransformerBlock(
    layers.Layer
):

    def __init__(
        self,
        embed_dim,
        num_heads,
        mlp_dim,
        dropout=0.1,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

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

        self.mlp = keras.Sequential(

            [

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

            ]
        )


    def call(
        self,
        x,
        training=False
    ):

        # -----------------------------------------
        # SELF ATTENTION
        # -----------------------------------------

        normalized = self.norm1(
            x
        )

        attention_output = self.attention(

            normalized,
            normalized,

            training=training
        )

        x = (
            x
            +
            self.dropout1(
                attention_output,
                training=training
            )
        )


        # -----------------------------------------
        # MLP
        # -----------------------------------------

        normalized = self.norm2(
            x
        )

        mlp_output = self.mlp(
            normalized,
            training=training
        )

        x = (
            x
            +
            mlp_output
        )

        return x


    def get_config(self):

        config = super().get_config()

        config.update(
            {
                "embed_dim":
                    self.embed_dim,

                "num_heads":
                    self.num_heads,

                "mlp_dim":
                    self.mlp_dim,

                "dropout":
                    self.dropout_rate
            }
        )

        return config


# =========================================================
# PATCHES -> IMAGE
# =========================================================

def patches_to_image(
    patches
):

    batch_size = tf.shape(
        patches
    )[0]

    grid_size = (
        IMG_SIZE //
        PATCH_SIZE
    )

    patches = tf.reshape(

        patches,

        [
            batch_size,

            grid_size,
            grid_size,

            PATCH_SIZE,
            PATCH_SIZE,

            CHANNELS
        ]
    )

    # -----------------------------------------
    # Rearrange:
    #
    # [row, col, patch_row, patch_col]
    #
    # -> [row, patch_row, col, patch_col]
    # -----------------------------------------

    patches = tf.transpose(

        patches,

        [
            0,
            1,
            3,
            2,
            4,
            5
        ]
    )

    image = tf.reshape(

        patches,

        [
            batch_size,
            IMG_SIZE,
            IMG_SIZE,
            CHANNELS
        ]
    )

    return image


# =========================================================
# TRANSFORMER AUTOENCODER
# =========================================================

inputs = keras.Input(

    shape=(
        IMG_SIZE,
        IMG_SIZE,
        CHANNELS
    ),

    name="image"
)


# =========================================================
# PATCH EXTRACTION
# =========================================================

patches = PatchExtractor(

    PATCH_SIZE,

    name="patch_extractor"

)(inputs)


# =========================================================
# PATCH EMBEDDING
# =========================================================

x = PatchEmbedding(

    NUM_PATCHES,

    EMBED_DIM,

    name="patch_embedding"

)(patches)


# =========================================================
# TRANSFORMER ENCODER
# =========================================================

for i in range(
    TRANSFORMER_LAYERS
):

    x = TransformerBlock(

        EMBED_DIM,

        NUM_HEADS,

        MLP_DIM,

        DROPOUT,

        name=f"transformer_block_{i + 1}"

    )(x)


# =========================================================
# FINAL NORMALIZATION
# =========================================================

x = layers.LayerNormalization(

    epsilon=1e-6,

    name="transformer_output_norm"

)(x)


# =========================================================
# FEATURE REFINEMENT
# =========================================================

x = layers.Dense(

    EMBED_DIM,

    activation=tf.nn.gelu,

    name="feature_refinement"

)(x)


x = layers.LayerNormalization(

    epsilon=1e-6,

    name="feature_norm"

)(x)


# =========================================================
# PATCH RECONSTRUCTION
# =========================================================

x = layers.Dense(

    PATCH_SIZE
    * PATCH_SIZE
    * CHANNELS,

    activation="sigmoid",

    name="patch_reconstruction"

)(x)


# =========================================================
# PATCHES TO IMAGE
# =========================================================

outputs = layers.Lambda(

    patches_to_image,

    name="reconstruct_image"

)(x)


# =========================================================
# BUILD MODEL
# =========================================================

transformer = keras.Model(

    inputs,

    outputs,

    name="warli_transformer_v2"

)


# =========================================================
# BUILD / SANITY CHECK
# =========================================================

dummy = tf.zeros(

    (
        1,
        IMG_SIZE,
        IMG_SIZE,
        CHANNELS
    )
)

dummy_output = transformer(
    dummy
)


print()
print("=" * 70)
print("TRANSFORMER V2 MODEL")
print("=" * 70)

print(
    "Input:",
    dummy.shape
)

print(
    "Output:",
    dummy_output.shape
)

print(
    "Number of patches:",
    NUM_PATCHES
)

print(
    "Patch size:",
    PATCH_SIZE
)

print(
    "Embedding dimension:",
    EMBED_DIM
)

print(
    "Attention heads:",
    NUM_HEADS
)

print(
    "Transformer layers:",
    TRANSFORMER_LAYERS
)


transformer.summary()


# =========================================================
# COMPILE
# =========================================================

transformer.compile(

    optimizer=keras.optimizers.Adam(

        learning_rate=LEARNING_RATE
    ),

    loss="mse",

    metrics=[

        keras.metrics.MeanSquaredError(
            name="mse"
        ),

        keras.metrics.MeanAbsoluteError(
            name="mae"
        )

    ]
)


# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    keras.callbacks.ModelCheckpoint(

        BEST_WEIGHTS_PATH,

        monitor="val_loss",

        save_best_only=True,

        save_weights_only=True,

        verbose=1
    ),


    keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        verbose=1
    ),


    keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=12,

        restore_best_weights=True,

        verbose=1
    )

]


# =========================================================
# TRAINING
# =========================================================

print()
print("=" * 70)
print("STARTING TRANSFORMER V2 TRAINING")
print("=" * 70)


history = transformer.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=EPOCHS,

    callbacks=callbacks
)


# =========================================================
# SAVE FINAL MODEL
# =========================================================

print()
print("=" * 70)
print("SAVING TRANSFORMER V2")
print("=" * 70)


transformer.save(
    MODEL_PATH
)


print()
print("Transformer V2 saved:")
print(
    MODEL_PATH
)


# =========================================================
# SAVE HISTORY
# =========================================================

np.save(

    HISTORY_PATH,

    history.history
)


print()
print("History saved:")
print(
    HISTORY_PATH
)


# =========================================================
# FINAL SANITY CHECK
# =========================================================

print()
print("=" * 70)
print("TRANSFORMER V2 SANITY CHECK")
print("=" * 70)


test_batch = next(
    iter(validation_dataset)
)

test_images = test_batch[0]


test_output = transformer(

    test_images,

    training=False
)


test_mse = tf.reduce_mean(

    tf.square(

        test_images
        -
        test_output
    )
)


test_mae = tf.reduce_mean(

    tf.abs(

        test_images
        -
        test_output
    )
)


print(
    "Input shape:",
    test_images.shape
)


print(
    "Output shape:",
    test_output.shape
)


print(
    "Input range:",

    float(
        tf.reduce_min(
            test_images
        )
    ),

    float(
        tf.reduce_max(
            test_images
        )
    )
)


print(
    "Output range:",

    float(
        tf.reduce_min(
            test_output
        )
    ),

    float(
        tf.reduce_max(
            test_output
        )
    )
)


print(
    "MSE:",
    float(test_mse)
)


print(
    "MAE:",
    float(test_mae)
)


print()
print("=" * 70)
print("TRANSFORMER V2 TRAINING COMPLETE")
print("=" * 70)


print()
print("Saved files:")

print(
    MODEL_PATH
)

print(
    BEST_WEIGHTS_PATH
)

print(
    HISTORY_PATH
)

print()
print("=" * 70)