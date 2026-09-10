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

BATCH_SIZE = 4
EPOCHS = 100

LEARNING_RATE = 1e-4

VAL_SPLIT = 0.15
SEED = 42

MODEL_DIR = "models"

DATA_DIR = r"C:\Users\DELL\Downloads\archive (1)\warli painting"

os.makedirs(MODEL_DIR, exist_ok=True)


print("=" * 70)
print("WARLI SKIP AUTOENCODER")
print("=" * 70)


# =========================================================
# GPU / CPU INFORMATION
# =========================================================

print()
print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:", gpus)
else:
    print("GPU not detected - using CPU")


# =========================================================
# DATASET
# =========================================================

print()
print("Loading Warli images...")
print("Dataset directory:")
print(DATA_DIR)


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
                os.path.join(root, file)
            )


image_paths = sorted(image_paths)


print()
print("Images found:", len(image_paths))


if len(image_paths) == 0:

    raise RuntimeError(
        f"No images found in:\n{DATA_DIR}"
    )


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

rng = np.random.default_rng(SEED)

rng.shuffle(image_paths)


num_images = len(image_paths)

num_val = max(
    1,
    int(num_images * VAL_SPLIT)
)

num_train = num_images - num_val


train_paths = image_paths[:num_train]

val_paths = image_paths[num_train:]


print()
print("Training images:", len(train_paths))
print("Validation images:", len(val_paths))


# =========================================================
# IMAGE LOADING FUNCTION
# =========================================================

def load_image(path):

    image = tf.io.read_file(path)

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
    )

    image = image / 255.0

    # Autoencoder target = input
    return image, image


# =========================================================
# TRAIN DATASET
# =========================================================

train_dataset = tf.data.Dataset.from_tensor_slices(
    train_paths
)


train_dataset = train_dataset.shuffle(
    len(train_paths),
    seed=SEED,
    reshuffle_each_iteration=True
)


train_dataset = train_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


train_dataset = train_dataset.batch(
    BATCH_SIZE,
    drop_remainder=False
)


train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


# =========================================================
# VALIDATION DATASET
# =========================================================

val_dataset = tf.data.Dataset.from_tensor_slices(
    val_paths
)


val_dataset = val_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)


val_dataset = val_dataset.batch(
    BATCH_SIZE,
    drop_remainder=False
)


val_dataset = val_dataset.prefetch(
    tf.data.AUTOTUNE
)


# =========================================================
# CHECK DATASET
# =========================================================

sample_batch = next(
    iter(train_dataset)
)


print()
print("Training batch shape:")
print(sample_batch[0].shape)


print()
print("Pixel range:")
print(
    float(tf.reduce_min(sample_batch[0])),
    float(tf.reduce_max(sample_batch[0]))
)


# =========================================================
# SKIP AUTOENCODER ENCODER
# =========================================================

encoder_input = keras.Input(
    shape=(
        IMG_SIZE,
        IMG_SIZE,
        CHANNELS
    ),
    name="encoder_input"
)


# ---------------------------------------------------------
# 256 -> 128
# ---------------------------------------------------------

x1 = layers.Conv2D(
    32,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="enc_conv1"
)(encoder_input)

x1 = layers.BatchNormalization(
    name="enc_bn1"
)(x1)


# ---------------------------------------------------------
# 128 -> 64
# ---------------------------------------------------------

x2 = layers.Conv2D(
    64,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="enc_conv2"
)(x1)

x2 = layers.BatchNormalization(
    name="enc_bn2"
)(x2)


# ---------------------------------------------------------
# 64 -> 32
# ---------------------------------------------------------

x3 = layers.Conv2D(
    128,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="enc_conv3"
)(x2)

x3 = layers.BatchNormalization(
    name="enc_bn3"
)(x3)


# ---------------------------------------------------------
# 32 -> 16
# ---------------------------------------------------------

x4 = layers.Conv2D(
    256,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="enc_conv4"
)(x3)

x4 = layers.BatchNormalization(
    name="enc_bn4"
)(x4)


# =========================================================
# BOTTLENECK
# =========================================================

latent = layers.Conv2D(
    256,
    kernel_size=3,
    strides=1,
    padding="same",
    activation="relu",
    name="latent"
)(x4)


latent = layers.BatchNormalization(
    name="latent_bn"
)(latent)


# =========================================================
# DECODER
# =========================================================

# ---------------------------------------------------------
# 16 -> 32
# ---------------------------------------------------------

y = layers.Conv2DTranspose(
    128,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="dec_conv1"
)(latent)

y = layers.BatchNormalization(
    name="dec_bn1"
)(y)


# ---------------------------------------------------------
# SKIP CONNECTION 1
# ---------------------------------------------------------

y = layers.Concatenate(
    name="skip1"
)([y, x3])


y = layers.Conv2D(
    128,
    kernel_size=3,
    padding="same",
    activation="relu",
    name="dec_refine1"
)(y)

y = layers.BatchNormalization(
    name="dec_refine_bn1"
)(y)


# ---------------------------------------------------------
# 32 -> 64
# ---------------------------------------------------------

y = layers.Conv2DTranspose(
    64,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="dec_conv2"
)(y)

y = layers.BatchNormalization(
    name="dec_bn2"
)(y)


# ---------------------------------------------------------
# SKIP CONNECTION 2
# ---------------------------------------------------------

y = layers.Concatenate(
    name="skip2"
)([y, x2])


y = layers.Conv2D(
    64,
    kernel_size=3,
    padding="same",
    activation="relu",
    name="dec_refine2"
)(y)

y = layers.BatchNormalization(
    name="dec_refine_bn2"
)(y)


# ---------------------------------------------------------
# 64 -> 128
# ---------------------------------------------------------

y = layers.Conv2DTranspose(
    32,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="dec_conv3"
)(y)

y = layers.BatchNormalization(
    name="dec_bn3"
)(y)


# ---------------------------------------------------------
# SKIP CONNECTION 3
# ---------------------------------------------------------

y = layers.Concatenate(
    name="skip3"
)([y, x1])


y = layers.Conv2D(
    32,
    kernel_size=3,
    padding="same",
    activation="relu",
    name="dec_refine3"
)(y)

y = layers.BatchNormalization(
    name="dec_refine_bn3"
)(y)


# ---------------------------------------------------------
# 128 -> 256
# ---------------------------------------------------------

y = layers.Conv2DTranspose(
    16,
    kernel_size=3,
    strides=2,
    padding="same",
    activation="relu",
    name="dec_conv4"
)(y)

y = layers.BatchNormalization(
    name="dec_bn4"
)(y)


# =========================================================
# FINAL REFINEMENT
# =========================================================

y = layers.Conv2D(
    16,
    kernel_size=3,
    padding="same",
    activation="relu",
    name="final_refine"
)(y)


# =========================================================
# OUTPUT
# =========================================================

decoder_output = layers.Conv2D(
    CHANNELS,
    kernel_size=3,
    padding="same",
    activation="sigmoid",
    name="reconstruction"
)(y)


# =========================================================
# FULL SKIP AUTOENCODER
# =========================================================

autoencoder = keras.Model(
    encoder_input,
    decoder_output,
    name="warli_skip_autoencoder"
)


# =========================================================
# BUILD MODEL
# =========================================================

dummy = tf.zeros(
    (
        1,
        IMG_SIZE,
        IMG_SIZE,
        CHANNELS
    )
)


_ = autoencoder(dummy)


print()
print("=" * 70)
print("MODEL SUMMARY")
print("=" * 70)

autoencoder.summary()


# =========================================================
# RECONSTRUCTION LOSS
# =========================================================
#
# MSE gives pixel accuracy.
#
# SSIM helps preserve:
# - edges
# - lines
# - shapes
# - structural details
#
# This is useful for Warli paintings.
# =========================================================

def reconstruction_loss(
    y_true,
    y_pred
):

    mse = tf.reduce_mean(
        tf.square(
            y_true - y_pred
        )
    )

    ssim = tf.reduce_mean(
        1.0 - tf.image.ssim(
            y_true,
            y_pred,
            max_val=1.0
        )
    )

    loss = (
        0.7 * mse
        +
        0.3 * ssim
    )

    return loss


# =========================================================
# COMPILE
# =========================================================

autoencoder.compile(

    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss=reconstruction_loss,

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
# CALLBACK PATHS
# =========================================================

best_weights_path = os.path.join(
    MODEL_DIR,
    "warli_skip_autoencoder_best.weights.h5"
)


# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    keras.callbacks.ModelCheckpoint(

        best_weights_path,

        monitor="val_loss",

        save_best_only=True,

        save_weights_only=True,

        mode="min",

        verbose=1
    ),


    keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=15,

        restore_best_weights=True,

        mode="min",

        verbose=1
    ),


    keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.5,

        patience=6,

        min_lr=1e-6,

        mode="min",

        verbose=1
    )
]


# =========================================================
# TRAINING
# =========================================================

print()
print("=" * 70)
print("STARTING SKIP AUTOENCODER TRAINING")
print("=" * 70)

print()
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Latent feature maps: 16 x 16 x 256")


history = autoencoder.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    callbacks=callbacks,

    verbose=1
)


# =========================================================
# RESTORE BEST WEIGHTS
# =========================================================

print()
print("=" * 70)
print("RESTORING BEST WEIGHTS")
print("=" * 70)


if os.path.exists(best_weights_path):

    autoencoder.load_weights(
        best_weights_path
    )

    print(
        "Best weights loaded successfully."
    )

else:

    print(
        "Best weights file not found."
    )


# =========================================================
# SAVE FULL AUTOENCODER
# =========================================================

print()
print("=" * 70)
print("SAVING SKIP AUTOENCODER")
print("=" * 70)


full_model_path = os.path.join(
    MODEL_DIR,
    "warli_autoencoder.keras"
)


autoencoder.save(
    full_model_path
)


print()
print("Full Autoencoder saved:")
print(full_model_path)


# =========================================================
# SAVE HISTORY
# =========================================================

history_path = os.path.join(
    MODEL_DIR,
    "warli_autoencoder_history.npy"
)


np.save(
    history_path,
    history.history
)


print()
print("Training history saved:")
print(history_path)


# =========================================================
# FINAL EVALUATION
# =========================================================

print()
print("=" * 70)
print("FINAL VALIDATION")
print("=" * 70)


results = autoencoder.evaluate(
    val_dataset,
    verbose=1
)


for name, value in zip(
    autoencoder.metrics_names,
    results
):

    print(
        f"{name}: {value:.6f}"
    )


# =========================================================
# TEST ONE IMAGE
# =========================================================

print()
print("=" * 70)
print("TESTING ONE VALIDATION IMAGE")
print("=" * 70)


test_image, _ = next(
    iter(val_dataset)
)


reconstruction = autoencoder(
    test_image[:1],
    training=False
)


mse_value = tf.reduce_mean(
    tf.square(
        test_image[:1] -
        reconstruction
    )
)


mae_value = tf.reduce_mean(
    tf.abs(
        test_image[:1] -
        reconstruction
    )
)


print()
print(
    "Input shape:",
    test_image[:1].shape
)


print(
    "Output shape:",
    reconstruction.shape
)


print(
    "Input range:",
    float(tf.reduce_min(test_image[:1])),
    float(tf.reduce_max(test_image[:1]))
)


print(
    "Output range:",
    float(tf.reduce_min(reconstruction)),
    float(tf.reduce_max(reconstruction))
)


print(
    "MSE:",
    float(mse_value)
)


print(
    "MAE:",
    float(mae_value)
)


# =========================================================
# COMPLETE
# =========================================================

print()
print("=" * 70)
print("SKIP AUTOENCODER TRAINING COMPLETE")
print("=" * 70)

print()
print("Saved files:")

print(
    "models/warli_autoencoder.keras"
)

print(
    "models/warli_skip_autoencoder_best.weights.h5"
)

print(
    "models/warli_autoencoder_history.npy"
)

print()
print("=" * 70)