import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image


# =========================================================
# CONFIGURATION
# =========================================================

DATA_DIR = r"C:\Users\DELL\Downloads\archive (1)\warli painting"

IMAGE_SIZE = 256
LATENT_DIM = 512
BATCH_SIZE = 4
EPOCHS = 80

BETA = 0.001

MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

np.random.seed(42)
tf.random.set_seed(42)


# =========================================================
# PRINT CONFIG
# =========================================================

print("=" * 70)
print("WARLI SKIP-CONNECTION VAE")
print("=" * 70)

print("TensorFlow:", tf.__version__)
print("Dataset:", DATA_DIR)
print("Image size:", IMAGE_SIZE)
print("Latent dimension:", LATENT_DIM)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("KL beta:", BETA)


# =========================================================
# FIND IMAGES
# =========================================================

image_files = []

for extension in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
    image_files.extend(
        glob.glob(
            os.path.join(DATA_DIR, extension)
        )
    )

image_files = sorted(list(set(image_files)))

print("\nImages found:", len(image_files))

if len(image_files) == 0:
    raise RuntimeError(
        "No images found in dataset directory."
    )

for path in image_files[:10]:
    print(" ", os.path.basename(path))


# =========================================================
# LOAD IMAGE
# =========================================================

def load_image(path):

    image = Image.open(path).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.LANCZOS
    )

    image = np.asarray(
        image,
        dtype=np.float32
    )

    image /= 255.0

    return image


# =========================================================
# LOAD DATASET
# =========================================================

print("\nLoading images...")

images = []

for i, path in enumerate(image_files):

    try:

        image = load_image(path)

        images.append(image)

    except Exception as e:

        print(
            "Skipping:",
            path,
            "ERROR:",
            e
        )


images = np.asarray(
    images,
    dtype=np.float32
)

print("Loaded images:", len(images))
print("Dataset shape:", images.shape)

print(
    "Dataset min/max:",
    images.min(),
    images.max()
)


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

indices = np.arange(len(images))

np.random.shuffle(indices)

images = images[indices]

split = int(
    len(images) * 0.80
)

train_images = images[:split]
val_images = images[split:]

print("\nTraining images:", len(train_images))
print("Validation images:", len(val_images))


# =========================================================
# TF DATASET
# =========================================================

train_dataset = tf.data.Dataset.from_tensor_slices(
    train_images
)

train_dataset = train_dataset.shuffle(
    len(train_images)
)

train_dataset = train_dataset.batch(
    BATCH_SIZE
)

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


val_dataset = tf.data.Dataset.from_tensor_slices(
    val_images
)

val_dataset = val_dataset.batch(
    BATCH_SIZE
)

val_dataset = val_dataset.prefetch(
    tf.data.AUTOTUNE
)


# =========================================================
# SAMPLING LAYER
# =========================================================

@keras.utils.register_keras_serializable()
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


# =========================================================
# ENCODER
# =========================================================

def build_encoder():

    encoder_input = keras.Input(
        shape=(
            IMAGE_SIZE,
            IMAGE_SIZE,
            3
        ),
        name="encoder_input"
    )

    # -----------------------------------------------------
    # BLOCK 1
    # -----------------------------------------------------

    x1 = layers.Conv2D(
        32,
        3,
        strides=2,
        padding="same"
    )(encoder_input)

    x1 = layers.BatchNormalization()(x1)
    x1 = layers.LeakyReLU()(x1)

    # 128 x 128 x 32


    # -----------------------------------------------------
    # BLOCK 2
    # -----------------------------------------------------

    x2 = layers.Conv2D(
        64,
        3,
        strides=2,
        padding="same"
    )(x1)

    x2 = layers.BatchNormalization()(x2)
    x2 = layers.LeakyReLU()(x2)

    # 64 x 64 x 64


    # -----------------------------------------------------
    # BLOCK 3
    # -----------------------------------------------------

    x3 = layers.Conv2D(
        128,
        3,
        strides=2,
        padding="same"
    )(x2)

    x3 = layers.BatchNormalization()(x3)
    x3 = layers.LeakyReLU()(x3)

    # 32 x 32 x 128


    # -----------------------------------------------------
    # BLOCK 4
    # -----------------------------------------------------

    x4 = layers.Conv2D(
        256,
        3,
        strides=2,
        padding="same"
    )(x3)

    x4 = layers.BatchNormalization()(x4)
    x4 = layers.LeakyReLU()(x4)

    # 16 x 16 x 256


    # -----------------------------------------------------
    # BOTTLENECK
    # -----------------------------------------------------

    x5 = layers.Conv2D(
        512,
        3,
        strides=2,
        padding="same"
    )(x4)

    x5 = layers.BatchNormalization()(x5)
    x5 = layers.LeakyReLU()(x5)

    # 8 x 8 x 512


    # -----------------------------------------------------
    # LATENT
    # -----------------------------------------------------

    flat = layers.Flatten()(x5)

    dense = layers.Dense(
        1024
    )(flat)

    dense = layers.BatchNormalization()(dense)
    dense = layers.LeakyReLU()(dense)

    z_mean = layers.Dense(
        LATENT_DIM,
        name="z_mean"
    )(dense)

    z_log_var = layers.Dense(
        LATENT_DIM,
        name="z_log_var"
    )(dense)

    z = Sampling(
        name="z_sampling"
    )(
        [z_mean, z_log_var]
    )


    # -----------------------------------------------------
    # IMPORTANT:
    # RETURN SKIP FEATURES TOO
    # -----------------------------------------------------

    return keras.Model(
        encoder_input,
        [
            z_mean,
            z_log_var,
            z,
            x1,
            x2,
            x3,
            x4
        ],
        name="warli_skip_encoder"
    )


# =========================================================
# DECODER
# =========================================================

def build_decoder():

    z_input = keras.Input(
        shape=(LATENT_DIM,),
        name="decoder_latent"
    )

    skip1 = keras.Input(
        shape=(128, 128, 32),
        name="skip1"
    )

    skip2 = keras.Input(
        shape=(64, 64, 64),
        name="skip2"
    )

    skip3 = keras.Input(
        shape=(32, 32, 128),
        name="skip3"
    )

    skip4 = keras.Input(
        shape=(16, 16, 256),
        name="skip4"
    )


    # -----------------------------------------------------
    # LATENT -> FEATURE MAP
    # -----------------------------------------------------

    x = layers.Dense(
        1024
    )(z_input)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    x = layers.Dense(
        8 * 8 * 512
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    x = layers.Reshape(
        (8, 8, 512)
    )(x)


    # -----------------------------------------------------
    # 8 -> 16
    # -----------------------------------------------------

    x = layers.Conv2DTranspose(
        256,
        3,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    # SKIP CONNECTION
    x = layers.Concatenate()(
        [x, skip4]
    )


    # -----------------------------------------------------
    # 16 -> 32
    # -----------------------------------------------------

    x = layers.Conv2DTranspose(
        128,
        3,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    # SKIP CONNECTION
    x = layers.Concatenate()(
        [x, skip3]
    )


    # -----------------------------------------------------
    # 32 -> 64
    # -----------------------------------------------------

    x = layers.Conv2DTranspose(
        64,
        3,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    # SKIP CONNECTION
    x = layers.Concatenate()(
        [x, skip2]
    )


    # -----------------------------------------------------
    # 64 -> 128
    # -----------------------------------------------------

    x = layers.Conv2DTranspose(
        32,
        3,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)

    # SKIP CONNECTION
    x = layers.Concatenate()(
        [x, skip1]
    )


    # -----------------------------------------------------
    # 128 -> 256
    # -----------------------------------------------------

    x = layers.Conv2DTranspose(
        16,
        3,
        strides=2,
        padding="same"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU()(x)


    # -----------------------------------------------------
    # OUTPUT
    # -----------------------------------------------------

    output = layers.Conv2D(
        3,
        3,
        padding="same",
        activation="sigmoid",
        name="decoder_output"
    )(x)


    return keras.Model(
        [
            z_input,
            skip1,
            skip2,
            skip3,
            skip4
        ],
        output,
        name="warli_skip_decoder"
    )


# =========================================================
# BUILD MODELS
# =========================================================

print("\n" + "=" * 70)
print("BUILDING MODELS")
print("=" * 70)

encoder = build_encoder()
decoder = build_decoder()

encoder.summary()
decoder.summary()


# =========================================================
# VAE WITH SKIP CONNECTIONS
# =========================================================

class SkipVAE(keras.Model):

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

        # -------------------------------------------------
        # METRICS
        # -------------------------------------------------

        self.total_loss_tracker = keras.metrics.Mean(
            name="total_loss"
        )

        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )

        self.kl_loss_tracker = keras.metrics.Mean(
            name="kl_loss"
        )

        self.mse_tracker = keras.metrics.Mean(
            name="mse"
        )

        self.mae_tracker = keras.metrics.Mean(
            name="mae"
        )

    # -----------------------------------------------------
    # METRICS PROPERTY
    # -----------------------------------------------------

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
            self.mse_tracker,
            self.mae_tracker,
        ]

    # =====================================================
    # CALL
    # =====================================================

    def call(self, inputs, training=False):

        # Encoder
        (
            z_mean,
            z_log_var,
            z,
            s1,
            s2,
            s3,
            s4
        ) = self.encoder(
            inputs,
            training=training
        )

        # Decoder receives latent vector + skip features
        reconstruction = self.decoder(
            [
                z,
                s1,
                s2,
                s3,
                s4
            ],
            training=training
        )

        return reconstruction

    # =====================================================
    # TRAIN STEP
    # =====================================================

    def train_step(self, data):

        # Dataset may return (image, label)
        if isinstance(data, tuple):
            data = data[0]

        with tf.GradientTape() as tape:

            # -------------------------------------------------
            # ENCODER
            # -------------------------------------------------

            (
                z_mean,
                z_log_var,
                z,
                s1,
                s2,
                s3,
                s4
            ) = self.encoder(
                data,
                training=True
            )

            # -------------------------------------------------
            # DECODER
            # -------------------------------------------------

            reconstruction = self.decoder(
                [
                    z,
                    s1,
                    s2,
                    s3,
                    s4
                ],
                training=True
            )

            # -------------------------------------------------
            # MSE
            # -------------------------------------------------

            mse = tf.reduce_mean(
                tf.square(
                    data - reconstruction
                )
            )

            # -------------------------------------------------
            # MAE
            # -------------------------------------------------

            mae = tf.reduce_mean(
                tf.abs(
                    data - reconstruction
                )
            )

            # -------------------------------------------------
            # SSIM LOSS
            # -------------------------------------------------

            ssim = tf.reduce_mean(
                1.0 - tf.image.ssim(
                    data,
                    reconstruction,
                    max_val=1.0
                )
            )

            # -------------------------------------------------
            # RECONSTRUCTION LOSS
            #
            # MSE + MAE + SSIM
            # -------------------------------------------------

            reconstruction_loss = (
                mse
                + 0.5 * mae
                + 0.1 * ssim
            )

            # -------------------------------------------------
            # KL LOSS
            # -------------------------------------------------

            kl_loss = -0.5 * tf.reduce_mean(
                1
                + z_log_var
                - tf.square(z_mean)
                - tf.exp(z_log_var)
            )

            # -------------------------------------------------
            # TOTAL LOSS
            # -------------------------------------------------

            total_loss = (
                reconstruction_loss
                + self.beta * kl_loss
            )

        # -----------------------------------------------------
        # GRADIENTS
        # -----------------------------------------------------

        gradients = tape.gradient(
            total_loss,
            self.trainable_weights
        )

        self.optimizer.apply_gradients(
            zip(
                gradients,
                self.trainable_weights
            )
        )

        # -----------------------------------------------------
        # UPDATE METRICS
        # -----------------------------------------------------

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        self.mse_tracker.update_state(
            mse
        )

        self.mae_tracker.update_state(
            mae
        )

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss":
                self.kl_loss_tracker.result(),
            "mse":
                self.mse_tracker.result(),
            "mae":
                self.mae_tracker.result(),
        }

    # =====================================================
    # TEST STEP
    # =====================================================

    def test_step(self, data):

        # Dataset may return (image, label)
        if isinstance(data, tuple):
            data = data[0]

        # -------------------------------------------------
        # ENCODER
        # -------------------------------------------------

        (
            z_mean,
            z_log_var,
            z,
            s1,
            s2,
            s3,
            s4
        ) = self.encoder(
            data,
            training=False
        )

        # -------------------------------------------------
        # DECODER
        # -------------------------------------------------

        reconstruction = self.decoder(
            [
                z,
                s1,
                s2,
                s3,
                s4
            ],
            training=False
        )

        # -------------------------------------------------
        # MSE
        # -------------------------------------------------

        mse = tf.reduce_mean(
            tf.square(
                data - reconstruction
            )
        )

        # -------------------------------------------------
        # MAE
        # -------------------------------------------------

        mae = tf.reduce_mean(
            tf.abs(
                data - reconstruction
            )
        )

        # -------------------------------------------------
        # SSIM
        # -------------------------------------------------

        ssim = tf.reduce_mean(
            1.0 - tf.image.ssim(
                data,
                reconstruction,
                max_val=1.0
            )
        )

        # -------------------------------------------------
        # RECONSTRUCTION LOSS
        # -------------------------------------------------

        reconstruction_loss = (
            mse
            + 0.5 * mae
            + 0.1 * ssim
        )

        # -------------------------------------------------
        # KL
        # -------------------------------------------------

        kl_loss = -0.5 * tf.reduce_mean(
            1
            + z_log_var
            - tf.square(z_mean)
            - tf.exp(z_log_var)
        )

        # -------------------------------------------------
        # TOTAL
        # -------------------------------------------------

        total_loss = (
            reconstruction_loss
            + self.beta * kl_loss
        )

        # -------------------------------------------------
        # UPDATE METRICS
        # -------------------------------------------------

        self.total_loss_tracker.update_state(
            total_loss
        )

        self.reconstruction_loss_tracker.update_state(
            reconstruction_loss
        )

        self.kl_loss_tracker.update_state(
            kl_loss
        )

        self.mse_tracker.update_state(
            mse
        )

        self.mae_tracker.update_state(
            mae
        )

        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss":
                self.reconstruction_loss_tracker.result(),
            "kl_loss":
                self.kl_loss_tracker.result(),
            "mse":
                self.mse_tracker.result(),
            "mae":
                self.mae_tracker.result(),
        }


# =========================================================
# CREATE VAE
# =========================================================

vae = SkipVAE(
    encoder,
    decoder,
    beta=BETA,
    name="warli_skip_vae"
)

# =========================================================
# BUILD VAE BEFORE ModelCheckpoint
# =========================================================

print("=" * 70)
print("BUILDING VAE")
print("=" * 70)

dummy_input = tf.zeros(
    (1, 256, 256, 3),
    dtype=tf.float32
)

# This now works because SkipVAE has call()
dummy_output = vae(
    dummy_input,
    training=False
)

print("VAE built successfully")
print("Input shape :", dummy_input.shape)
print("Output shape:", dummy_output.shape)
print("Output min  :", float(tf.reduce_min(dummy_output)))
print("Output max  :", float(tf.reduce_max(dummy_output)))

# =========================================================
# COMPILE
# =========================================================

vae.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=1e-4
    )
)


# =========================================================
# CALLBACKS
# =========================================================

checkpoint_path = os.path.join(
    MODEL_DIR,
    "warli_skip_vae_best.weights.h5"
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
# TRAIN
# =========================================================

print("\n" + "=" * 70)
print("STARTING TRAINING")
print("=" * 70)

# ============================================================
# BUILD VAE BEFORE TRAINING / CHECKPOINTING
# ============================================================

print("\n" + "=" * 60)
print("BUILDING VAE")
print("=" * 60)

dummy_input = tf.zeros(
    (1, 256, 256, 3),
    dtype=tf.float32
)

_ = vae(dummy_input, training=False)

print("VAE built successfully!")
print("VAE built:", vae.built)

history = vae.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)


# =========================================================
# FINAL VALIDATION
# =========================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

results = vae.evaluate(
    val_dataset,
    return_dict=True,
    verbose=1
)

for key, value in results.items():

    print(
        f"{key}: {value:.6f}"
    )


# =========================================================
# LATENT STATISTICS
# =========================================================

print("\nCalculating latent statistics...")

z_means = []
z_log_vars = []

for batch in val_dataset:

    (
        z_mean,
        z_log_var,
        z,
        s1,
        s2,
        s3,
        s4
    ) = encoder(
        batch,
        training=False
    )

    z_means.append(
        z_mean.numpy()
    )

    z_log_vars.append(
        z_log_var.numpy()
    )


z_means = np.concatenate(
    z_means,
    axis=0
)

z_log_vars = np.concatenate(
    z_log_vars,
    axis=0
)


print(
    "z_mean mean/std:",
    z_means.mean(),
    z_means.std()
)

print(
    "z_log_var mean/std:",
    z_log_vars.mean(),
    z_log_vars.std()
)


# =========================================================
# SAVE ENCODER
# =========================================================

print("\n" + "=" * 70)
print("SAVING MODELS")
print("=" * 70)

encoder_path = os.path.join(
    MODEL_DIR,
    "encoder_warli_skip.keras"
)

decoder_path = os.path.join(
    MODEL_DIR,
    "decoder_warli_skip.keras"
)

vae_path = os.path.join(
    MODEL_DIR,
    "warli_skip_vae.keras"
)


encoder.save(
    encoder_path
)

decoder.save(
    decoder_path
)

vae.save(
    vae_path
)


print("Encoder saved:")
print(encoder_path)

print("Decoder saved:")
print(decoder_path)

print("Full VAE saved:")
print(vae_path)


# =========================================================
# SAVE TRAINING HISTORY
# =========================================================

np.save(
    os.path.join(
        MODEL_DIR,
        "warli_skip_history.npy"
    ),
    history.history
)


# =========================================================
# COMPLETE
# =========================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)