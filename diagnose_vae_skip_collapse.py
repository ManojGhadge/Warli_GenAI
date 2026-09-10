"""
Diagnose why VAE "random generation" produces black images.

This runs the SAME decoder in three ways and compares the raw
(pre-clip) output statistics:

  1. Reconstruction  -> real z          + real skip features (feature_64/32)
  2. Zero-skip gen   -> random z        + zero skip features
  3. Real-skip gen   -> random z        + real skip features (from step 1)

If (2) collapses to a near-zero / near-constant range while (1) and (3)
don't, that confirms the decoder is out-of-distribution when its skip
inputs are zeroed, not a general bug in the model or the app code.

Usage:
    python diagnose_vae_skip_collapse.py
Expects the same layout as your existing load_vae.py / test_vae.py:
    models/encoder.keras/  (config.json + model.weights.h5)
    models/decoder.keras/
    dataset/test/test.jpg
"""

import os
import json
import copy

import numpy as np
import tensorflow as tf
from PIL import Image


# =========================================================
# CUSTOM SAMPLING LAYER (same as your scripts)
# =========================================================

@tf.keras.utils.register_keras_serializable()
class Sampling(tf.keras.layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# =========================================================
# MODEL LOADER (same as your scripts)
# =========================================================

def load_compatible_model(model_dir):
    config_path = os.path.join(model_dir, "config.json")
    weights_path = os.path.join(model_dir, "model.weights.h5")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    clean_config = copy.deepcopy(config_data)

    def clean(obj):
        if isinstance(obj, dict):
            obj.pop("quantization_config", None)
            for value in obj.values():
                clean(value)
        elif isinstance(obj, list):
            for item in obj:
                clean(item)

    clean(clean_config)
    clean_config.pop("compile_config", None)

    model = tf.keras.models.model_from_json(
        json.dumps(clean_config),
        custom_objects={"Sampling": Sampling}
    )
    model.load_weights(weights_path)
    return model


def describe(name, array):
    array = np.asarray(array)
    print(
        f"{name:<28} shape={str(array.shape):<20} "
        f"min={array.min(): .5f}  max={array.max(): .5f}  "
        f"mean={array.mean(): .5f}  std={array.std(): .5f}  "
        f"range={array.max() - array.min(): .5f}"
    )


def verdict(range_val, label):
    if range_val < 0.05:
        print(f"  -> ⚠️  {label}: COLLAPSED (near-constant output, will render as a flat/black image)")
    elif range_val < 0.15:
        print(f"  -> ⚠️  {label}: WEAK contrast (image will look washed out / dim)")
    else:
        print(f"  -> ✅ {label}: healthy dynamic range")


# =========================================================
# LOAD MODELS
# =========================================================

print("Loading VAE Encoder...")
encoder = load_compatible_model("models/encoder.keras")
print("Encoder loaded.\n")

print("Loading VAE Decoder...")
decoder = load_compatible_model("models/decoder.keras")
print("Decoder loaded.\n")

print("Decoder inputs :", [str(x.shape) for x in decoder.inputs])
print("Decoder output :", decoder.output_shape)
print()

# =========================================================
# LOAD + ENCODE A REAL IMAGE
# =========================================================

IMAGE_PATH = "dataset/test/test.jpg"

image = Image.open(IMAGE_PATH).convert("RGB").resize((256, 256))
image_array = np.asarray(image, dtype=np.float32) / 255.0
input_image = np.expand_dims(image_array, axis=0)

print("Encoding real image...")
encoder_outputs = encoder.predict(input_image, verbose=0)

z_mean = encoder_outputs[0]
z_log_var = encoder_outputs[1]
z_real = encoder_outputs[2]
feature_64_real = encoder_outputs[3]
feature_32_real = encoder_outputs[4]

print("Real skip feature shapes:", feature_64_real.shape, feature_32_real.shape)
print()

# =========================================================
# CASE 1: RECONSTRUCTION (real z + real skips)
# =========================================================

print("=" * 78)
print("CASE 1 — Reconstruction: real z + real skip features")
print("=" * 78)
recon_raw = decoder.predict([z_real, feature_64_real, feature_32_real], verbose=0)
describe("raw decoder output", recon_raw)
verdict(float(recon_raw.max() - recon_raw.min()), "Reconstruction")
print()

# =========================================================
# CASE 2: "PURE" RANDOM GENERATION (random z + ZERO skips)
# =========================================================

print("=" * 78)
print("CASE 2 — Zero-skip generation: random z + zero skip features")
print("=" * 78)
random_z = np.random.normal(0, 1, size=(1, z_real.shape[-1])).astype(np.float32)
skip_a_zero = np.zeros_like(feature_64_real)
skip_b_zero = np.zeros_like(feature_32_real)

zero_skip_raw = decoder.predict([random_z, skip_a_zero, skip_b_zero], verbose=0)
describe("raw decoder output", zero_skip_raw)
verdict(float(zero_skip_raw.max() - zero_skip_raw.min()), "Zero-skip generation")
print()

# =========================================================
# CASE 3: RANDOM z + REAL SKIPS (workaround used in the app)
# =========================================================

print("=" * 78)
print("CASE 3 — Real-skip generation: random z + REAL skip features")
print("=" * 78)
real_skip_raw = decoder.predict([random_z, feature_64_real, feature_32_real], verbose=0)
describe("raw decoder output", real_skip_raw)
verdict(float(real_skip_raw.max() - real_skip_raw.min()), "Real-skip generation")
print()

# =========================================================
# SUMMARY
# =========================================================

print("=" * 78)
print("SUMMARY")
print("=" * 78)
r1 = float(recon_raw.max() - recon_raw.min())
r2 = float(zero_skip_raw.max() - zero_skip_raw.min())
r3 = float(real_skip_raw.max() - real_skip_raw.min())

print(f"Reconstruction range      : {r1:.5f}")
print(f"Zero-skip generation range: {r2:.5f}")
print(f"Real-skip generation range: {r3:.5f}")
print()

if r2 < 0.05 and r1 > 0.15:
    print(
        "CONFIRMED: the decoder produces healthy output when given real "
        "skip features, but collapses to a near-constant output when the "
        "skip inputs are zeroed. This is a skip-connection dependency, not "
        "a bug in the app or the weights themselves."
    )
elif r2 > 0.15:
    print(
        "Zero-skip generation did NOT collapse here. If your app is still "
        "showing black images, the issue is likely elsewhere (e.g. output "
        "clipping range, or a mismatch between this script's input order "
        "and the app's). Compare the app's raw min/max/mean to CASE 2 above."
    )
else:
    print(
        "Inconclusive — reconstruction itself has low dynamic range. Check "
        "that dataset/test/test.jpg is a valid, non-blank Warli image."
    )