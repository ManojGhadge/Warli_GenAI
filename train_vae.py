import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 256
LATENT_DIM = 128

BATCH_SIZE = 4
EPOCHS = 80

LEARNING_RATE = 1e-4

BETA = 0.001

DATASET_DIR = r"C:\Users\DELL\Downloads\archive (1)\warli painting"

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 70)
print("WARLI VAE TRAINING")
print("=" * 70)

print("TensorFlow:", tf.__version__)
print("Dataset:", DATASET_DIR)
print("Image size:", IMG_SIZE)
print("Latent dimension:", LATENT_DIM)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Beta:", BETA)


# ============================================================
# RANDOM SEEDS
# ============================================================

tf.random.set_seed(42)
np.random.seed(42)


# ============================================================
# LOAD DATASET
# ============================================================

print("\n" + "=" * 70)
print("LOADING WARLI DATASET")
print("=" * 70)

valid_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)

image_paths = []

for filename in os.listdir(DATASET_DIR):

    path = os.path.join(
        DATASET_DIR,
        filename
    )

    if os.path.isfile(path):

        if filename.lower().endswith(valid_extensions):

            image_paths.append(path)

image_paths = sorted(image_paths)

print("Images found:", len(image_paths))

if len(image_paths) == 0:

    raise RuntimeError(
        "No images found in dataset directory."
    )


# ============================================================
# LOAD IMAGES
# ============================================================

print("\nLoading images...")

images = []

for i, path in enumerate(image_paths):

    try:

        image = Image.open(path).convert("RGB")

        image = image.resize(
            (IMG_SIZE, IMG_SIZE),
            Image.Resampling.LANCZOS
        )

        image = np.asarray(
            image,
            dtype=np.float32
        )

        image /= 255.0

        images.append(image)

    except Exception as e:

        print(
            "Could not load:",
            path,
            e
        )


images = np.array(
    images,
    dtype=np.float32
)

print("Dataset shape:", images.shape)

print(
    "Dataset range:",
    images.min(),
    "to",
    images.max()
)

print(
    "Dataset mean/std:",
    images.mean(),
    images.std()
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

indices = np.arange(len(images))

np.random.shuffle(indices)

split = int(
    len(images) * 0.85
)

train_indices = indices[:split]
val_indices = indices[split:]

x_train = images[train_indices]
x_val = images[val_indices]

print("\nTraining images:", len(x_train))
print("Validation images:", len(x_val))


# ============================================================
# DATA AUGMENTATION
# ============================================================

augmentation = keras.Sequential(
    [
        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.05
        ),

        layers.RandomZoom(
            height_factor=0.08,
            width_factor=0.08
        ),
    ],
    name="augmentation"
)


# ============================================================
# SAMPLING LAYER
# ============================================================

class Sampling(layers.Layer):

    def call(self, inputs):

        z_mean, z_log_var = inputs

        epsilon = tf.random.normal(
            shape=tf.shape(z_mean)
        )

        return (
            z_mean
            +
            tf.exp(
                0.5 * z_log_var
            )
            *
            epsilon
        )


# ============================================================
# ENCODER
# ============================================================

def build_encoder():

    encoder_input = keras.Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="encoder_input"
    )

    x = augmentation(
        encoder_input
    )

    x = layers.Conv2D(
        32,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(
        64,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(
        128,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(
        256,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2D(
        256,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Flatten()(x)

    x = layers.Dense(
        512
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    z_mean = layers.Dense(
        LATENT_DIM,
        name="z_mean"
    )(x)

    z_log_var = layers.Dense(
        LATENT_DIM,
        name="z_log_var"
    )(x)

    z = Sampling()(
        [z_mean, z_log_var]
    )

    return keras.Model(
        encoder_input,
        [z_mean, z_log_var, z],
        name="encoder"
    )


# ============================================================
# DECODER
# ============================================================

def build_decoder():

    decoder_input = keras.Input(
        shape=(LATENT_DIM,),
        name="decoder_input"
    )

    x = layers.Dense(
        8 * 8 * 256
    )(decoder_input)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Reshape(
        (8, 8, 256)
    )(x)

    x = layers.Conv2DTranspose(
        256,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(
        128,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(
        64,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(
        32,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    x = layers.Conv2DTranspose(
        16,
        4,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.2)(x)

    output = layers.Conv2D(
        3,
        3,
        padding="same",
        activation="sigmoid",
        name="decoder_output"
    )(x)

    return keras.Model(
        decoder_input,
        output,
        name="decoder"
    )


# ============================================================
# BUILD MODELS
# ============================================================

print("\n" + "=" * 70)
print("BUILDING MODELS")
print("=" * 70)

encoder = build_encoder()
decoder = build_decoder()

encoder.summary()
decoder.summary()


# ============================================================
# VAE
# ============================================================

class VAE(keras.Model):

    def __init__(
        self,
        encoder,
        decoder,
        beta=0.001,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta

        self.total_loss_tracker = keras.metrics.Mean(
            name="total_loss"
        )

        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )

        self.kl_loss_tracker = keras.metrics.Mean(
            name="kl_loss"
        )

    @property
    def metrics(self):

        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker
        ]

    def train_step(self, data):

        if isinstance(data, tuple):

            data = data[0]

        with tf.GradientTape() as tape:

            z_mean, z_log_var, z = self.encoder(
                data,
                training=True
            )

            reconstruction = self.decoder(
                z,
                training=True
            )

            # MAE
            reconstruction_loss = tf.reduce_mean(
                tf.abs(
                    data - reconstruction
                )
            )

            # KL divergence
            kl_loss = -0.5 * tf.reduce_mean(
                1
                + z_log_var
                - tf.square(z_mean)
                - tf.exp(z_log_var)
            )

            total_loss = (
                reconstruction_loss
                +
                self.beta * kl_loss
            )

        grads = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        self.optimizer.apply_gradients(
            zip(
                grads,
                self.trainable_weights
            )
        )

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss":
                self.kl_loss_tracker.result()
        }

    def test_step(self, data):

        if isinstance(data, tuple):

            data = data[0]

        z_mean, z_log_var, z = self.encoder(
            data,
            training=False
        )

        reconstruction = self.decoder(
            z_mean,
            training=False
        )

        reconstruction_loss = tf.reduce_mean(
            tf.abs(
                data - reconstruction
            )
        )

        kl_loss = -0.5 * tf.reduce_mean(
            1
            + z_log_var
            - tf.square(z_mean)
            - tf.exp(z_log_var)
        )

        total_loss = (
            reconstruction_loss
            +
            self.beta * kl_loss
        )

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss":
                self.kl_loss_tracker.result()
        }


# ============================================================
# CREATE VAE
# ============================================================

vae = VAE(
    encoder,
    decoder,
    beta=BETA
)

vae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "vae_best.keras"
)

callbacks = [

    keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor="val_loss",
        save_best_only=True
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1
    ),

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True
    )
]


# ============================================================
# DATASETS
# ============================================================

train_ds = tf.data.Dataset.from_tensor_slices(
    x_train
)

train_ds = train_ds.shuffle(
    len(x_train)
)

train_ds = train_ds.batch(
    BATCH_SIZE
)

train_ds = train_ds.prefetch(
    tf.data.AUTOTUNE
)


val_ds = tf.data.Dataset.from_tensor_slices(
    x_val
)

val_ds = val_ds.batch(
    BATCH_SIZE
)

val_ds = val_ds.prefetch(
    tf.data.AUTOTUNE
)


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

history = vae.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)


# ============================================================
# SAVE ENCODER
# ============================================================

print("\n" + "=" * 70)
print("SAVING MODELS")
print("=" * 70)

encoder_path = os.path.join(
    MODEL_DIR,
    "encoder_warli.keras"
)

decoder_path = os.path.join(
    MODEL_DIR,
    "decoder_warli.keras"
)

encoder.save(
    encoder_path
)

decoder.save(
    decoder_path
)

print("Encoder saved:")
print(encoder_path)

print("Decoder saved:")
print(decoder_path)


# ============================================================
# FINAL TEST
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

z_mean, z_log_var, z = encoder(
    x_val[:4],
    training=False
)

reconstruction = decoder(
    z_mean,
    training=False
)

reconstruction = reconstruction.numpy()

mse = np.mean(
    (x_val[:4] - reconstruction) ** 2
)

mae = np.mean(
    np.abs(
        x_val[:4] - reconstruction
    )
)

print("Validation MSE:", mse)
print("Validation MAE:", mae)

print(
    "z_mean mean/std:",
    z_mean.numpy().mean(),
    z_mean.numpy().std()
)

print(
    "z_log_var mean/std:",
    z_log_var.numpy().mean(),
    z_log_var.numpy().std()
)

print("\nTRAINING COMPLETE")