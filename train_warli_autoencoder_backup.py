import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# =========================================================
# CONFIG
# =========================================================

IMG_SIZE = 256
CHANNELS = 3
LATENT_DIM = 128
BATCH_SIZE = 4
EPOCHS = 80

MODEL_DIR = "models"
DATA_DIR = r"C:\Users\DELL\Downloads\archive (1)\warli painting"

os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 70)
print("WARLI AUTOENCODER")
print("=" * 70)


# =========================================================
# FIND IMAGES
# =========================================================

print()
print("Loading Warli images...")

image_paths = []

for root, dirs, files in os.walk(DATA_DIR):

    for file in files:

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        ):

            image_paths.append(
                os.path.join(root, file)
            )

image_paths = sorted(image_paths)

print("Images found:", len(image_paths))

if len(image_paths) < 2:
    raise RuntimeError(
        f"Not enough images found in: {DATA_DIR}"
    )


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

import random

random.seed(42)

random.shuffle(image_paths)

val_size = max(
    1,
    int(len(image_paths) * 0.10)
)

val_paths = image_paths[:val_size]

train_paths = image_paths[val_size:]

print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))


# =========================================================
# IMAGE LOADER
# =========================================================

def load_image(path):

    image = tf.io.read_file(path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    return image, image


# =========================================================
# CREATE DATASET
# =========================================================

train_dataset = tf.data.Dataset.from_tensor_slices(
    train_paths
)

train_dataset = train_dataset.shuffle(
    len(train_paths),
    reshuffle_each_iteration=True
)

train_dataset = train_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

train_dataset = train_dataset.batch(
    BATCH_SIZE
)

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


val_dataset = tf.data.Dataset.from_tensor_slices(
    val_paths
)

val_dataset = val_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

val_dataset = val_dataset.batch(
    BATCH_SIZE
)

val_dataset = val_dataset.prefetch(
    tf.data.AUTOTUNE
)


print(
    "Training batch:",
    next(iter(train_dataset))[0].shape
)

print(
    "Validation batch:",
    next(iter(val_dataset))[0].shape
)


# =========================================================
# ENCODER
# =========================================================

encoder_input = keras.Input(
    shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
    name="encoder_input"
)

x = layers.Conv2D(
    32,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(encoder_input)

x = layers.Conv2D(
    64,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(x)

x = layers.Conv2D(
    128,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(x)

x = layers.Conv2D(
    256,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(x)

x = layers.Flatten()(x)

latent = layers.Dense(
    LATENT_DIM,
    activation=None,
    name="latent"
)(x)

encoder = keras.Model(
    encoder_input,
    latent,
    name="warli_autoencoder_encoder"
)


# =========================================================
# DECODER
# =========================================================

decoder_input = keras.Input(
    shape=(LATENT_DIM,),
    name="decoder_input"
)

x = layers.Dense(
    16 * 16 * 256,
    activation="relu"
)(decoder_input)

x = layers.Reshape(
    (16, 16, 256)
)(x)

x = layers.Conv2DTranspose(
    128,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(x)

x = layers.Conv2DTranspose(
    64,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(x)

x = layers.Conv2DTranspose(
    32,
    3,
    strides=2,
    padding="same",
    activation="relu"
)(x)

decoder_output = layers.Conv2DTranspose(
    3,
    3,
    strides=2,
    padding="same",
    activation="sigmoid",
    name="reconstruction"
)(x)

decoder = keras.Model(
    decoder_input,
    decoder_output,
    name="warli_autoencoder_decoder"
)


# =========================================================
# FULL AUTOENCODER
# =========================================================

ae_input = keras.Input(
    shape=(IMG_SIZE, IMG_SIZE, CHANNELS),
    name="ae_input"
)

z = encoder(ae_input)

ae_output = decoder(z)

autoencoder = keras.Model(
    ae_input,
    ae_output,
    name="warli_autoencoder"
)


# =========================================================
# BUILD MODELS
# =========================================================

dummy = tf.zeros(
    (1, IMG_SIZE, IMG_SIZE, CHANNELS)
)

_ = encoder(dummy)

_ = decoder(
    tf.zeros((1, LATENT_DIM))
)

_ = autoencoder(dummy)


# =========================================================
# MODEL SUMMARY
# =========================================================

print()
print("=" * 70)
print("ENCODER")
print("=" * 70)

encoder.summary()

print()
print("=" * 70)
print("DECODER")
print("=" * 70)

decoder.summary()

print()
print("=" * 70)
print("AUTOENCODER")
print("=" * 70)

autoencoder.summary()


# =========================================================
# COMPILE
# =========================================================

autoencoder.compile(

    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4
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

checkpoint_path = os.path.join(
    MODEL_DIR,
    "warli_autoencoder_best.weights.h5"
)

callbacks = [

    keras.callbacks.ModelCheckpoint(

        checkpoint_path,

        monitor="val_loss",

        save_best_only=True,

        save_weights_only=True,

        verbose=1
    ),

    keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=12,

        restore_best_weights=True,

        verbose=1
    ),

    keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=5,

        min_lr=1e-6,

        verbose=1
    )
]


# =========================================================
# TRAINING
# =========================================================

print()
print("=" * 70)
print("STARTING AUTOENCODER TRAINING")
print("=" * 70)

history = autoencoder.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    callbacks=callbacks
)


# =========================================================
# FINAL VALIDATION
# =========================================================

print()
print("=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

results = autoencoder.evaluate(
    val_dataset,
    verbose=1,
    return_dict=True
)

print()
print("Validation MSE:",
      results["mse"])

print("Validation MAE:",
      results["mae"])


# =========================================================
# SAVE MODELS
# =========================================================

print()
print("=" * 70)
print("SAVING AUTOENCODER")
print("=" * 70)


encoder.save(
    os.path.join(
        MODEL_DIR,
        "encoder_warli_autoencoder.keras"
    )
)

decoder.save(
    os.path.join(
        MODEL_DIR,
        "decoder_warli_autoencoder.keras"
    )
)

autoencoder.save(
    os.path.join(
        MODEL_DIR,
        "warli_autoencoder.keras"
    )
)    


print()
print("Encoder saved:")
print(
    "models/encoder_warli_autoencoder.keras"
)

print()
print("Decoder saved:")
print(
    "models/decoder_warli_autoencoder.keras"
)

print()
print("Full Autoencoder saved:")
print(
    "models/warli_autoencoder.keras"
)

print()
print("=" * 70)
print("AUTOENCODER TRAINING COMPLETE")
print("=" * 70)
