import os
import json
import copy
import time
import io
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image

# ============================================================
# PAGE CONFIGURATION — must be first Streamlit command
# ============================================================

st.set_page_config(
    page_title="Warli Generative AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# AUTO-DOWNLOAD MODELS FROM HUGGING FACE HUB
# ============================================================
import importlib.util as _ilu, sys as _sys
_dm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "download_models.py")
_spec = _ilu.spec_from_file_location("download_models", _dm_path)
_dm   = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_dm)

if not _dm.all_models_present():
    with st.spinner("Downloading models from Hugging Face Hub (first run only)…"):
        _dm.download_all()

try:
    from skimage.metrics import structural_similarity as sk_ssim
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False


# ============================================================
# PROFESSIONAL DASHBOARD THEME
# ============================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #0F1013;
    --bg-surface: #181A20;
    --bg-surface-2: #1F222A;
    --bg-card: #1C1F27;
    --border-soft: #2B2F3A;
    --text-primary: #F3EFE8;
    --text-muted: #9A968F;
    --text-faint: #6E6A64;
    --accent: #E08D3C;
    --accent-strong: #B5651D;
    --accent-soft: rgba(224, 141, 60, 0.14);
    --good: #3FC57A;
    --warn: #E0B23C;
    --bad: #E0593C;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}

[data-testid="stAppViewContainer"] { background: var(--bg-canvas); }
[data-testid="stHeader"] { background: rgba(15, 16, 19, 0.0); }
[data-testid="stAppViewContainer"] .main .block-container {
    padding-top: 1.6rem;
    max-width: 1300px;
}
h1, h2, h3, h4, h5, h6 { color: var(--text-primary) !important; }
p, span, label, div { color: var(--text-primary); }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--text-muted) !important; }

section[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border-soft);
}
section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small { color: var(--text-muted) !important; }
section[data-testid="stSidebar"] hr { border-color: var(--border-soft); }

.sb-brand {
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.2rem 0 1rem 0; margin-bottom: 0.4rem;
    border-bottom: 1px solid var(--border-soft);
}
.sb-brand .sb-logo {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, var(--accent-strong), var(--accent));
    display: flex; align-items: center; justify-content: center; font-size: 1.2rem;
}
.sb-brand .sb-title { font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.02rem; line-height: 1.1; }
.sb-brand .sb-subtitle { font-size: 0.72rem; color: var(--text-muted) !important; letter-spacing: 0.03em; }

.sb-section-label {
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--text-faint) !important; font-weight: 700; margin: 1.1rem 0 0.5rem 0;
}
.sb-nav-item {
    display: flex; align-items: center; gap: 0.55rem;
    padding: 0.5rem 0.65rem; border-radius: 9px; margin-bottom: 0.3rem;
    font-size: 0.87rem; font-weight: 500;
    background: var(--bg-surface-2); border: 1px solid transparent;
}
.sb-nav-item .sb-icon { font-size: 0.95rem; }
.sb-status-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.42rem 0.65rem; border-radius: 9px; margin-bottom: 0.3rem;
    background: var(--bg-surface-2); font-size: 0.83rem;
}
.sb-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 0.45rem; }
.sb-dot-good { background: var(--good); box-shadow: 0 0 6px var(--good); }
.sb-dot-bad  { background: var(--bad);  box-shadow: 0 0 6px var(--bad); }
.sb-stat-box {
    background: var(--bg-surface-2); border: 1px solid var(--border-soft);
    border-radius: 10px; padding: 0.6rem 0.7rem; text-align: center;
}
.sb-stat-box .sb-stat-value { font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.15rem; color: var(--accent); }
.sb-stat-box .sb-stat-label { font-size: 0.66rem; color: var(--text-muted) !important; text-transform: uppercase; letter-spacing: 0.04em; }

section[data-testid="stSidebar"] div.stButton > button {
    width: 100%; background: transparent; border: 1px solid var(--border-soft);
    color: var(--text-primary) !important; font-weight: 500; font-size: 0.85rem; border-radius: 9px;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
    border-color: var(--accent); color: var(--accent) !important;
    background: var(--accent-soft); transform: none; box-shadow: none;
}

.warli-hero {
    background: linear-gradient(120deg, #7A3B1E 0%, #B5651D 55%, #D98A3D 100%);
    padding: 2rem 2.3rem; border-radius: 16px; color: #FFF8EE;
    margin-bottom: 1.5rem; box-shadow: 0 10px 28px rgba(0,0,0,0.35);
    border: 1px solid rgba(255,255,255,0.08);
}
.warli-hero h1 {
    font-family: 'Poppins', sans-serif; font-weight: 800; font-size: 2.05rem;
    margin: 0 0 0.35rem 0; color: #FFFFFF !important;
}
.warli-hero p { font-size: 0.98rem; opacity: 0.95; margin: 0; color: #FFF3E2 !important; }
.warli-badge-row { margin-top: 1rem; }
.warli-badge {
    display: inline-block; background: rgba(0,0,0,0.18);
    border: 1px solid rgba(255,255,255,0.3); border-radius: 999px;
    padding: 0.32rem 0.9rem; font-size: 0.8rem; margin-right: 0.5rem;
    margin-top: 0.35rem; font-weight: 600; color: #FFF8EE !important;
}

.metric-card {
    background: var(--bg-card); border: 1px solid var(--border-soft);
    border-left: 4px solid var(--accent); border-radius: 12px;
    padding: 0.9rem 1.05rem; box-shadow: 0 3px 12px rgba(0,0,0,0.25);
    margin-bottom: 0.6rem; height: 100%;
}
.metric-card .metric-label {
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--text-muted) !important; font-weight: 700; margin-bottom: 0.2rem;
}
.metric-card .metric-value {
    font-family: 'Poppins', sans-serif; font-size: 1.5rem;
    font-weight: 700; color: var(--text-primary) !important; line-height: 1.15;
}
.metric-card .metric-sub { font-size: 0.74rem; color: var(--text-faint) !important; margin-top: 0.15rem; }

.section-title {
    font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.05rem;
    color: var(--accent) !important; border-bottom: 1px solid var(--border-soft);
    padding-bottom: 0.4rem; margin: 1rem 0 0.8rem 0;
}
.status-pill {
    display: inline-block; padding: 0.28rem 0.85rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; border: 1px solid transparent;
}
.status-good { background: rgba(63,197,122,0.14); color: var(--good) !important; border-color: rgba(63,197,122,0.35); }
.status-warn { background: rgba(224,178,60,0.14); color: var(--warn) !important; border-color: rgba(224,178,60,0.35); }
.status-bad  { background: rgba(224,89,60,0.14);  color: var(--bad)  !important; border-color: rgba(224,89,60,0.35); }

div.stButton > button {
    background: linear-gradient(120deg, #B5651D, #E08D3C);
    color: #FFF8EE !important; border: none; border-radius: 10px;
    padding: 0.6rem 1.15rem; font-weight: 700; letter-spacing: 0.01em;
    transition: all 0.15s ease-in-out; box-shadow: 0 4px 12px rgba(181,101,29,0.25);
}
div.stButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 8px 18px rgba(181,101,29,0.4);
    color: #FFFFFF !important;
}

div.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: var(--bg-surface); padding: 6px;
    border-radius: 12px; border: 1px solid var(--border-soft);
}
div.stTabs [data-baseweb="tab"] {
    height: 42px; border-radius: 8px;
    color: var(--text-muted) !important; font-weight: 600; font-size: 0.9rem; background: transparent;
}
div.stTabs [aria-selected="true"] { background: var(--accent-soft) !important; color: var(--accent) !important; }
div.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }
div.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-surface) !important;
    border: 1.5px dashed var(--border-soft) !important;
    border-radius: 12px !important;
}
.stDataFrame, [data-testid="stDataFrame"] {
    border: 1px solid var(--border-soft); border-radius: 10px; overflow: hidden;
}
hr { border-color: var(--border-soft) !important; }
[data-testid="stAlert"] { border-radius: 10px; }
div[data-baseweb="slider"] div[role="slider"] { background-color: var(--accent) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# PATHS
# ============================================================

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Autoencoder  → single .keras file
AUTOENCODER_PATH = os.path.join(MODELS_DIR, "warli_autoencoder.keras")

# VAE          → folder packages (config.json + model.weights.h5)
VAE_ENCODER_DIR  = os.path.join(MODELS_DIR, "encoder.keras")
VAE_DECODER_DIR  = os.path.join(MODELS_DIR, "decoder.keras")

# Transformer  → folder package
TRANSFORMER_DIR  = os.path.join(MODELS_DIR, "warli_cct_best.keras")

# Diffusion    → folder package
DIFFUSION_DIR    = os.path.join(MODELS_DIR, "diffusion.keras")

# GAN          → StyleGAN2-ADA pkl file
GAN_PKL_PATH     = os.path.join(MODELS_DIR, "gan", "GAN_best_checkpoint.pkl")
STYLEGAN2_DIR    = os.path.join(BASE_DIR, "stylegan2")


# ============================================================
# CUSTOM LAYER: GroupNormalization  (needed for VAE)
# ============================================================

@tf.keras.utils.register_keras_serializable(package="Custom")
class GroupNormalization(tf.keras.layers.Layer):
    """Lightweight Group Normalization compatible with the saved VAE."""

    def __init__(self, groups=32, axis=-1, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.groups  = groups
        self.axis    = axis
        self.epsilon = epsilon

    def build(self, input_shape):
        dim = input_shape[self.axis]
        self.gamma = self.add_weight(name="gamma", shape=(dim,), initializer="ones",  trainable=True)
        self.beta  = self.add_weight(name="beta",  shape=(dim,), initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        input_shape = tf.shape(inputs)
        # reshape → [B, H, W, G, C//G]
        ndim = inputs.shape.rank
        if ndim == 4:
            B, H, W, C = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
            G = self.groups
            x = tf.reshape(inputs, [B, H, W, G, C // G])
            mean, var = tf.nn.moments(x, axes=[1, 2, 4], keepdims=True)
            x = (x - mean) / tf.sqrt(var + self.epsilon)
            x = tf.reshape(x, [B, H, W, C])
        else:
            mean, var = tf.nn.moments(inputs, axes=list(range(1, ndim)), keepdims=True)
            x = (inputs - mean) / tf.sqrt(var + self.epsilon)
        return x * self.gamma + self.beta

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"groups": self.groups, "axis": self.axis, "epsilon": self.epsilon})
        return cfg


# ============================================================
# CUSTOM LAYERS: Transformer
# ============================================================

@tf.keras.utils.register_keras_serializable(package="warli")
class PatchExtractor(tf.keras.layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = tf.shape(patches)[-1]
        return tf.reshape(patches, [batch_size, -1, patch_dims])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"patch_size": self.patch_size})
        return cfg


@tf.keras.utils.register_keras_serializable(package="warli")
class PatchEmbedding(tf.keras.layers.Layer):
    def __init__(self, num_patches, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.embed_dim   = embed_dim
        self.projection  = tf.keras.layers.Dense(embed_dim)
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=num_patches, output_dim=embed_dim
        )

    def build(self, input_shape):
        # Trigger sub-layer builds explicitly to suppress Keras warnings
        self.projection.build(input_shape)
        super().build(input_shape)

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_patches": self.num_patches, "embed_dim": self.embed_dim})
        return cfg


@tf.keras.utils.register_keras_serializable(package="warli")
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, mlp_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim    = embed_dim
        self.num_heads    = num_heads
        self.mlp_dim      = mlp_dim
        self.dropout_rate = dropout
        self.norm1     = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.dropout1  = tf.keras.layers.Dropout(dropout)
        self.norm2     = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(mlp_dim, activation=tf.nn.gelu),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embed_dim),
            tf.keras.layers.Dropout(dropout),
        ])

    def call(self, x, training=False):
        attn = self.attention(self.norm1(x), self.norm1(x), training=training)
        x = x + self.dropout1(attn, training=training)
        return x + self.mlp(self.norm2(x), training=training)

    def build(self, input_shape):
        super().build(input_shape)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "embed_dim": self.embed_dim, "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim, "dropout": self.dropout_rate,
        })
        return cfg


# ============================================================
# CUSTOM LAYERS: Diffusion UNet
# ============================================================

@tf.keras.utils.register_keras_serializable(package="warli")
class SinusoidalEmbedding(tf.keras.layers.Layer):
    def __init__(self, dim=32, **kwargs):
        super().__init__(**kwargs); self.dim = dim
    def call(self, x):
        x = tf.cast(x, tf.float32)
        half = self.dim // 2
        freqs = tf.exp(-tf.math.log(10000.0) * tf.range(half, dtype=tf.float32) / float(half))
        args  = x[:, None] * freqs[None, :]
        emb   = tf.concat([tf.sin(args), tf.cos(args)], axis=-1)
        return tf.cast(emb, self.compute_dtype)
    def get_config(self):
        c = super().get_config(); c["dim"] = self.dim; return c

@tf.keras.utils.register_keras_serializable()
class GetItem(tf.keras.layers.Layer):
    """Identity pass-through — slice args are dropped during config patching."""
    def __init__(self, **kwargs): super().__init__(**kwargs)
    def call(self, inputs):
        if isinstance(inputs, (list, tuple)): return inputs[0]
        return inputs
    def get_config(self): return super().get_config()


# patches_to_image: registered as a serializable function so the
# Transformer's Lambda layer can be restored from config.json
# Input:  [B, num_patches, patch_size*patch_size*C]  (1024 patches, patch_size=8, C=3  → 192)
# Output: [B, 256, 256, 3]
@tf.keras.utils.register_keras_serializable(package="warli")
def patches_to_image(patches):
    batch_size         = tf.shape(patches)[0]
    num_patches_side   = 32          # 32 × 32 = 1024 patches
    patch_size         = 8
    channels           = 3
    images = tf.reshape(patches, [batch_size, num_patches_side, num_patches_side,
                                  patch_size, patch_size, channels])
    images = tf.transpose(images, [0, 1, 3, 2, 4, 5])
    images = tf.reshape(images, [batch_size, 256, 256, channels])
    return images


# ============================================================
# FOLDER-BASED MODEL LOADER  (config.json + model.weights.h5)
# ============================================================

def load_folder_model(model_dir, custom_objects=None):
    """Load a Keras model saved in folder format."""
    config_path  = os.path.join(model_dir, "config.json")
    weights_path = os.path.join(model_dir, "model.weights.h5")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config.json in: {model_dir}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing model.weights.h5 in: {model_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = json.load(f)

    # Strip keys that break older Keras model_from_json
    clean = copy.deepcopy(config_data)
    def _strip(obj):
        if isinstance(obj, dict):
            obj.pop("quantization_config", None)
            obj.pop("compile_config", None)
            for v in obj.values():
                _strip(v)
        elif isinstance(obj, list):
            for item in obj:
                _strip(item)
    _strip(clean)
    clean.pop("compile_config", None)

    model = tf.keras.models.model_from_json(
        json.dumps(clean),
        custom_objects=custom_objects or {}
    )
    model.load_weights(weights_path)
    return model


# ============================================================
# MODEL LOADERS (cached)
# ============================================================

@st.cache_resource
def load_autoencoder():
    """Single .keras file — no custom layers needed."""
    if not os.path.exists(AUTOENCODER_PATH):
        raise FileNotFoundError(f"Missing: {AUTOENCODER_PATH}")
    return tf.keras.models.load_model(AUTOENCODER_PATH, compile=False)


@st.cache_resource
def load_vae_models():
    """
    VAE encoder  → outputs a single spatial tensor of shape [B, H, W, 2*latent_ch].
                   The first half of the channel dim is z_mean, second half z_log_var.
    VAE decoder  → takes that same spatial tensor as input and outputs [B, H, W, 3].
    """
    custom_objs = {"GroupNormalization": GroupNormalization}
    encoder = load_folder_model(VAE_ENCODER_DIR, custom_objs)
    decoder = load_folder_model(VAE_DECODER_DIR, custom_objs)
    return encoder, decoder


@st.cache_resource
def load_transformer():
    """Transformer saved in folder format with custom patch/embedding layers."""
    custom_objs = {
        "PatchExtractor":   PatchExtractor,
        "PatchEmbedding":   PatchEmbedding,
        "TransformerBlock": TransformerBlock,
        "patches_to_image": patches_to_image,
    }
    return load_folder_model(TRANSFORMER_DIR, custom_objs)


@st.cache_resource
def load_diffusion():
    """Load Stable Diffusion v1.5 + Warli LoRA weights."""
    import torch
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        dtype=torch.float32,
        safety_checker=None,
    )
    pipe = pipe.to("cpu")
    pipe.load_lora_weights(DIFFUSION_DIR)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@st.cache_resource
def load_gan():
    """Load StyleGAN2-ADA Generator from pkl — requires stylegan2/ folder."""
    import sys
    if STYLEGAN2_DIR not in sys.path:
        sys.path.insert(0, STYLEGAN2_DIR)
    # Disable custom CUDA ops — required for CPU inference
    from torch_utils.ops import conv2d_gradfix, grid_sample_gradfix
    conv2d_gradfix.enabled      = False
    grid_sample_gradfix.enabled = False
    import legacy, torch
    with open(GAN_PKL_PATH, "rb") as f:
        G = legacy.load_network_pkl(f)["G_ema"].eval().float()
    return G


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize((256, 256))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # [1, 256, 256, 3]


def to_display(arr):
    """Convert model output to displayable [H, W, 3] float32 in [0, 1]."""
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    return np.clip(arr, 0.0, 1.0)


# ============================================================
# METRICS
# ============================================================

def compute_mse(a, b):
    return float(np.mean((a - b) ** 2))

def compute_mae(a, b):
    return float(np.mean(np.abs(a - b)))

def compute_psnr(a, b):
    mse = compute_mse(a, b)
    return 100.0 if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))

def compute_ssim(a, b):
    if SKIMAGE_AVAILABLE:
        try:
            return float(sk_ssim(a, b, channel_axis=-1, data_range=1.0))
        except Exception:
            pass
    mu_x, mu_y = a.mean(), b.mean()
    var_x, var_y = a.var(), b.var()
    cov = ((a - mu_x) * (b - mu_y)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2*mu_x*mu_y+c1)*(2*cov+c2)) / ((mu_x**2+mu_y**2+c1)*(var_x+var_y+c2)))

def quality_badge(psnr):
    if psnr >= 30:
        return "status-good", "Excellent"
    elif psnr >= 20:
        return "status-warn", "Moderate"
    return "status-bad", "Low"

def log_performance(model_name, metrics):
    if "performance_log" not in st.session_state:
        st.session_state["performance_log"] = []
    st.session_state["performance_log"].append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model": model_name,
        **metrics,
    })

def metric_card(label, value, sub=""):
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# INFERENCE HELPERS
# ============================================================

def autoencoder_reconstruct(model, x):
    """x: [1, 256, 256, 3]"""
    t0 = time.perf_counter()
    out = model.predict(x, verbose=0)
    ms = (time.perf_counter() - t0) * 1000
    return to_display(out), ms


def vae_reconstruct(encoder, decoder, x):
    """
    Encoder outputs a single [B, H, W, 2*C] spatial tensor.
    First C channels = z_mean, last C channels = z_log_var.
    Reparameterise → z  (shape [B, H, W, C]),  then decode.
    """
    t0 = time.perf_counter()

    mean_logvar = encoder.predict(x, verbose=0)          # [1, 32, 32, 32]
    C = mean_logvar.shape[-1] // 2                       # 16
    z_mean    = mean_logvar[..., :C]                     # [1, 32, 32, 16]
    z_log_var = mean_logvar[..., C:]                     # [1, 32, 32, 16]

    eps = np.random.normal(0, 1, z_mean.shape).astype(np.float32)
    z   = z_mean + np.exp(0.5 * z_log_var) * eps        # reparameterize

    out = decoder.predict(z, verbose=0)                  # [1, 256, 256, 3]
    ms  = (time.perf_counter() - t0) * 1000

    kl_per_dim = -0.5 * (1 + z_log_var - z_mean**2 - np.exp(z_log_var))
    kl = float(np.mean(kl_per_dim))

    return to_display(out), z_mean, z_log_var, z, ms, kl


def vae_generate(encoder, decoder, x):
    """
    Pure generation: encode → sample a fresh z from N(0,I)
    centred on z_mean → decode.
    """
    t0 = time.perf_counter()

    mean_logvar = encoder.predict(x, verbose=0)
    C = mean_logvar.shape[-1] // 2
    z_mean    = mean_logvar[..., :C]
    z_log_var = mean_logvar[..., C:]

    eps = np.random.normal(0, 1, z_mean.shape).astype(np.float32)
    z   = z_mean + np.exp(0.5 * z_log_var) * eps

    out = decoder.predict(z, verbose=0)
    ms  = (time.perf_counter() - t0) * 1000
    return to_display(out), ms


def extract_transformer_features(model, x):
    """
    Use the final LayerNorm ('feature_norm') as a feature extractor.
    Falls back to the last layer if 'feature_norm' is not found.
    """
    # find the feature extraction layer
    layer_name = None
    for candidate in ["feature_norm", "transformer_output_norm", "final_ln"]:
        try:
            model.get_layer(candidate)
            layer_name = candidate
            break
        except ValueError:
            pass

    t0 = time.perf_counter()
    if layer_name:
        feat_model = tf.keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)
        token_feats = feat_model.predict(x, verbose=0)   # [1, num_tokens, embed_dim]
    else:
        # fallback: use full model output
        token_feats = model.predict(x, verbose=0)
        if token_feats.ndim == 3:
            pass
        else:
            token_feats = token_feats.reshape(1, -1, token_feats.shape[-1])

    ms = (time.perf_counter() - t0) * 1000
    feat_vec = np.mean(token_feats, axis=1).astype(np.float32)   # mean-pool tokens
    return token_feats, feat_vec, ms


def diffusion_generate(pipe, prompt, num_steps=20, guidance=7.5, seed=None):
    """
    Generate a 512x512 Warli image using Stable Diffusion v1.5 + LoRA.
    The LoRA was fine-tuned with trigger word 'sks_warli'.
    """
    import torch
    t0 = time.perf_counter()
    generator = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
    result = pipe(
        prompt=prompt,
        negative_prompt="blurry, low quality, modern, photo, realistic, 3d, watermark",
        num_inference_steps=num_steps,
        guidance_scale=guidance,
        width=512,
        height=512,
        generator=generator,
    ).images[0]
    ms  = (time.perf_counter() - t0) * 1000
    out = np.array(result, dtype=np.float32) / 255.0
    return out, ms


def gan_generate(G, seed=None, truncation=0.7):
    """Generate one 256×256 Warli image from StyleGAN2 Generator."""
    import torch
    t0 = time.perf_counter()
    rng = np.random.RandomState(seed) if seed is not None else np.random
    z = torch.from_numpy(rng.randn(1, G.z_dim)).float()
    c = torch.zeros([1, G.c_dim])
    with torch.no_grad():
        img = G(z, c, truncation_psi=truncation, noise_mode="const")
    img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)[0].numpy()
    ms  = (time.perf_counter() - t0) * 1000
    return (img.astype(np.float32) / 255.0), ms


# ============================================================
# SAVE IMAGE UTILITY
# ============================================================

def save_image(arr, folder, filename):
    out_folder = os.path.join(OUTPUTS_DIR, folder)
    os.makedirs(out_folder, exist_ok=True)
    path = os.path.join(out_folder, filename)
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)
    return path


# ============================================================
# LOAD ALL MODELS  (before sidebar so status dots are live)
# ============================================================

model_status = {
    "Autoencoder":    False,
    "VAE Encoder":    False,
    "VAE Decoder":    False,
    "Transformer":    False,
    "Diffusion":      False,
    "GAN":            False,
}
load_error = None

try:
    autoencoder = load_autoencoder()
    model_status["Autoencoder"] = True

    encoder, decoder = load_vae_models()
    model_status["VAE Encoder"] = True
    model_status["VAE Decoder"] = True

    transformer = load_transformer()
    model_status["Transformer"] = True

    diffusion = load_diffusion()
    model_status["Diffusion"] = True

    gan_generator = load_gan()
    model_status["GAN"] = True

    models_loaded = True
except Exception as e:
    models_loaded = False
    load_error = e


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-logo">🎨</div>
            <div>
                <div class="sb-title">Warli Generative AI</div>
                <div class="sb-subtitle">Model Performance Console</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-label">Pipeline</div>', unsafe_allow_html=True)
    for icon, label in [
        ("🔄", "Autoencoder"),
        ("✨", "Variational Autoencoder"),
        ("🧠", "Transformer"),
        ("📊", "Performance Dashboard"),
    ]:
        st.markdown(
            f'<div class="sb-nav-item"><span class="sb-icon">{icon}</span> {label}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-section-label">Model Status</div>', unsafe_allow_html=True)
    for name, ok in model_status.items():
        dot = "sb-dot-good" if ok else "sb-dot-bad"
        lbl = "Loaded" if ok else "Not loaded"
        st.markdown(
            f'<div class="sb-status-row">'
            f'<span><span class="sb-dot {dot}"></span>{name}</span>'
            f'<span style="color:var(--text-muted);">{lbl}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-section-label">Session Stats</div>', unsafe_allow_html=True)
    _log  = st.session_state.get("performance_log", [])
    _runs = len(_log)
    _lats = [r.get("latency_ms", np.nan) for r in _log]
    _avg  = f"{np.nanmean(_lats):.0f} ms" if _lats else "—"
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(
            f'<div class="sb-stat-box"><div class="sb-stat-value">{_runs}</div>'
            f'<div class="sb-stat-label">Total Runs</div></div>',
            unsafe_allow_html=True,
        )
    with sc2:
        st.markdown(
            f'<div class="sb-stat-box"><div class="sb-stat-value">{_avg}</div>'
            f'<div class="sb-stat-label">Avg Latency</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-section-label">Evaluation Metrics</div>', unsafe_allow_html=True)
    with st.expander("What's measured?", expanded=False):
        st.caption(
            "**MSE / MAE** — pixel-level error\n\n"
            "**PSNR** — peak signal-to-noise ratio (dB)\n\n"
            "**SSIM** — structural similarity index\n\n"
            "**Latency** — inference time (ms)\n\n"
            "**KL Divergence** — VAE latent regularity"
        )

    st.markdown('<div class="sb-section-label">Controls</div>', unsafe_allow_html=True)
    if st.button("🗑️  Clear Performance Log"):
        st.session_state["performance_log"] = []
        st.rerun()

    st.caption("Models loaded from `models/`.")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="warli-hero">
        <h1>🎨 Warli Generative AI</h1>
        <p>AI-powered Warli art analysis and generation — benchmarked with
        real reconstruction-quality metrics across every model in the pipeline.</p>
        <div class="warli-badge-row">
            <span class="warli-badge">🖼️ Autoencoder</span>
            <span class="warli-badge">✨ Variational Autoencoder</span>
            <span class="warli-badge">🧠 Transformer</span>
            <span class="warli-badge">🌀 Diffusion</span>
            <span class="warli-badge">🎭 StyleGAN2</span>
            <span class="warli-badge">🎨 AI Variation Generator</span>
            <span class="warli-badge">📊 Performance Analytics</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models_loaded:
    st.error("❌ One or more models failed to load.")
    st.exception(load_error)
    st.stop()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("🖼️ Upload a Warli Artwork")
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Upload a Warli image above to begin.")
    st.stop()

pil_image   = Image.open(uploaded_file).convert("RGB")
input_image = preprocess_image(pil_image)

st.markdown('<div class="section-title">Original Warli Artwork</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    st.image(pil_image, caption="Uploaded Image", use_container_width=True)
with c2:
    metric_card("Width",  f"{pil_image.width}px")
with c3:
    metric_card("Height", f"{pil_image.height}px")

st.divider()


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "🔄 Autoencoder",
    "✨ VAE",
    "🧠 Transformer",
    "🌀 Diffusion",
    "🎭 GAN",
    "🎨 AI Variation Generator",
    "📊 Performance Dashboard",
    "ℹ️ Model Information",
])


# ──────────────────────────────────────────────────────────────
# TAB 1 — AUTOENCODER
# ──────────────────────────────────────────────────────────────

with tab1:
    st.header("Autoencoder Reconstruction")
    st.write(
        "The Autoencoder compresses the Warli artwork into a compact latent "
        "representation and reconstructs it."
    )

    if st.button("Generate Autoencoder Reconstruction", key="ae_btn"):
        with st.spinner("Running Autoencoder…"):
            try:
                ae_out, ae_ms = autoencoder_reconstruct(autoencoder, input_image)
                ae_path = save_image(ae_out, "autoencoder", "reconstruction.png")

                c1, c2 = st.columns(2)
                with c1:
                    st.image(input_image[0], caption="Original", use_container_width=True)
                with c2:
                    st.image(ae_out, caption="Autoencoder Reconstruction", use_container_width=True)

                orig = input_image[0]
                mse_v  = compute_mse(orig, ae_out)
                mae_v  = compute_mae(orig, ae_out)
                psnr_v = compute_psnr(orig, ae_out)
                ssim_v = compute_ssim(orig, ae_out)
                b_cls, b_lbl = quality_badge(psnr_v)

                st.success("Reconstruction complete.")
                st.markdown('<div class="section-title">Performance Metrics</div>', unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1: metric_card("MSE",     f"{mse_v:.6f}",  "Lower is better")
                with m2: metric_card("MAE",     f"{mae_v:.6f}",  "Lower is better")
                with m3: metric_card("PSNR",    f"{psnr_v:.2f} dB", "Higher is better")
                with m4: metric_card("SSIM",    f"{ssim_v:.4f}", "1.0 = identical")
                with m5: metric_card("Latency", f"{ae_ms:.1f} ms",  "Inference time")

                st.markdown(
                    f'<span class="status-pill {b_cls}">Reconstruction Quality: {b_lbl}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Saved to: {ae_path}")
                log_performance("Autoencoder", {
                    "mse": mse_v, "mae": mae_v, "psnr": psnr_v,
                    "ssim": ssim_v, "latency_ms": ae_ms,
                })
            except Exception as e:
                st.error("Autoencoder inference failed.")
                st.exception(e)


# ──────────────────────────────────────────────────────────────
# TAB 2 — VAE
# ──────────────────────────────────────────────────────────────

with tab2:
    st.header("Variational Autoencoder")
    st.write(
        "The VAE learns a probabilistic latent space of Warli art patterns. "
        "Reconstruct or generate new artwork by sampling from the latent distribution."
    )

    if st.button("Run VAE Reconstruction", key="vae_recon_btn"):
        with st.spinner("Running VAE…"):
            try:
                vae_out, z_mean, z_log_var, z, vae_ms, kl = vae_reconstruct(
                    encoder, decoder, input_image
                )
                vae_path = save_image(vae_out, "vae", "reconstruction.png")

                c1, c2 = st.columns(2)
                with c1:
                    st.image(input_image[0], caption="Original Warli", use_container_width=True)
                with c2:
                    st.image(vae_out, caption="VAE Reconstruction", use_container_width=True)

                orig = input_image[0]
                mse_v  = compute_mse(orig, vae_out)
                mae_v  = compute_mae(orig, vae_out)
                psnr_v = compute_psnr(orig, vae_out)
                ssim_v = compute_ssim(orig, vae_out)
                b_cls, b_lbl = quality_badge(psnr_v)

                st.success("VAE reconstruction complete.")
                st.markdown('<div class="section-title">Reconstruction Quality</div>', unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1: metric_card("MSE",     f"{mse_v:.6f}",  "Lower is better")
                with m2: metric_card("MAE",     f"{mae_v:.6f}",  "Lower is better")
                with m3: metric_card("PSNR",    f"{psnr_v:.2f} dB", "Higher is better")
                with m4: metric_card("SSIM",    f"{ssim_v:.4f}", "1.0 = identical")
                with m5: metric_card("Latency", f"{vae_ms:.1f} ms", "Inference time")

                st.markdown(
                    f'<span class="status-pill {b_cls}">Reconstruction Quality: {b_lbl}</span>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="section-title">Latent Space Diagnostics</div>', unsafe_allow_html=True)
                l1, l2, l3 = st.columns(3)
                with l1: metric_card("Latent Shape",   str(z.shape),   "Spatial latent map")
                with l2: metric_card("KL Divergence",  f"{kl:.4f}",    "Regularity vs. N(0,1)")
                with l3:
                    active = int(np.sum(np.exp(z_log_var) < 0.5))
                    total  = int(np.prod(z.shape[1:]))
                    metric_card("Active Dims", f"{active} / {total}", "Posterior variance < 0.5")

                st.caption(f"Saved to: {vae_path}")
                log_performance("VAE (Reconstruction)", {
                    "mse": mse_v, "mae": mae_v, "psnr": psnr_v,
                    "ssim": ssim_v, "latency_ms": vae_ms, "kl_divergence": kl,
                })

                # cache for generation
                st.session_state["vae_input_image"] = input_image

            except Exception as e:
                st.error("VAE reconstruction failed.")
                st.exception(e)

    st.divider()
    st.subheader("🎲 Generate New Warli Artwork")
    st.write("Sample a new latent vector and decode it into a novel artwork.")

    generation_count = st.slider("Number of samples", 1, 4, 1)

    if st.button("Generate New Artwork", key="vae_gen_btn"):
        with st.spinner("Generating artwork…"):
            try:
                ref = st.session_state.get("vae_input_image", input_image)
                cols = st.columns(generation_count)
                latencies = []
                for i in range(generation_count):
                    gen_out, gen_ms = vae_generate(encoder, decoder, ref)
                    latencies.append(gen_ms)
                    path = save_image(gen_out, "vae", f"generated_{i+1}.png")
                    with cols[i]:
                        st.image(gen_out, caption=f"Sample {i+1}", use_container_width=True)
                        st.caption(f"{gen_ms:.1f} ms  •  {path}")

                avg_ms = float(np.mean(latencies))
                st.success(f"Generation complete — avg {avg_ms:.1f} ms per sample.")
                log_performance("VAE (Generation)", {
                    "samples": generation_count, "latency_ms": avg_ms,
                })
            except Exception as e:
                st.error("VAE generation failed.")
                st.exception(e)


# ──────────────────────────────────────────────────────────────
# TAB 3 — TRANSFORMER
# ──────────────────────────────────────────────────────────────

with tab3:
    st.header("Transformer Feature Extraction & Reconstruction")
    st.write(
        "The Transformer processes the Warli image as a sequence of patches "
        "and produces both a feature representation and a reconstructed image."
    )

    if st.button("Run Transformer", key="tr_btn"):
        with st.spinner("Running Transformer…"):
            try:
                token_feats, feat_vec, tr_ms = extract_transformer_features(
                    transformer, input_image
                )

                # Also get full reconstruction if the model outputs an image
                tr_out_raw = transformer.predict(input_image, verbose=0)
                if tr_out_raw.ndim == 4 and tr_out_raw.shape[-1] == 3:
                    tr_out = to_display(tr_out_raw)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(input_image[0], caption="Original", use_container_width=True)
                    with c2:
                        st.image(tr_out, caption="Transformer Reconstruction", use_container_width=True)

                    orig   = input_image[0]
                    mse_v  = compute_mse(orig, tr_out)
                    mae_v  = compute_mae(orig, tr_out)
                    psnr_v = compute_psnr(orig, tr_out)
                    ssim_v = compute_ssim(orig, tr_out)
                    b_cls, b_lbl = quality_badge(psnr_v)

                    st.markdown('<div class="section-title">Reconstruction Quality</div>', unsafe_allow_html=True)
                    m1, m2, m3, m4, m5 = st.columns(5)
                    with m1: metric_card("MSE",     f"{mse_v:.6f}",  "Lower is better")
                    with m2: metric_card("MAE",     f"{mae_v:.6f}",  "Lower is better")
                    with m3: metric_card("PSNR",    f"{psnr_v:.2f} dB", "Higher is better")
                    with m4: metric_card("SSIM",    f"{ssim_v:.4f}", "1.0 = identical")
                    with m5: metric_card("Latency", f"{tr_ms:.1f} ms",  "Inference time")

                    st.markdown(
                        f'<span class="status-pill {b_cls}">Reconstruction Quality: {b_lbl}</span>',
                        unsafe_allow_html=True,
                    )
                    tr_path = save_image(tr_out, "transformer", "reconstruction.png")
                    st.caption(f"Saved to: {tr_path}")
                    log_performance("Transformer", {
                        "mse": mse_v, "mae": mae_v, "psnr": psnr_v,
                        "ssim": ssim_v, "latency_ms": tr_ms,
                    })

                st.markdown('<div class="section-title">Feature Analysis</div>', unsafe_allow_html=True)
                f1, f2, f3, f4 = st.columns(4)
                with f1: metric_card("Token Features Shape", str(token_feats.shape))
                with f2: metric_card("Feature Vector Dim",   str(feat_vec.shape[-1]))
                with f3: metric_card("L2 Norm",    f"{float(np.linalg.norm(feat_vec)):.3f}")
                with f4: metric_card("Latency",    f"{tr_ms:.1f} ms")

                f5, f6, f7 = st.columns(3)
                with f5: metric_card("Mean",    f"{feat_vec.mean():.4f}")
                with f6: metric_card("Std Dev", f"{feat_vec.std():.4f}")
                with f7:
                    sparsity = float(np.mean(np.abs(feat_vec) < 1e-3) * 100)
                    metric_card("Sparsity", f"{sparsity:.1f}%", "Near-zero activations")

                st.markdown('<div class="section-title">Feature Vector Profile</div>', unsafe_allow_html=True)
                st.line_chart(pd.Series(feat_vec.reshape(-1), name="Activation"))
                st.caption("Activation profile across all embedding dimensions.")

                npy_path = os.path.join(OUTPUTS_DIR, "transformer", "features.npy")
                os.makedirs(os.path.dirname(npy_path), exist_ok=True)
                np.save(npy_path, feat_vec)
                st.caption(f"Feature vector saved to: {npy_path}")

            except Exception as e:
                st.error("Transformer inference failed.")
                st.exception(e)


# ──────────────────────────────────────────────────────────────
# TAB 4 — DIFFUSION (Stable Diffusion v1.5 + LoRA)
# ──────────────────────────────────────────────────────────────

with tab4:
    st.header("🌀 Stable Diffusion + LoRA — Warli Art Generation")
    st.write(
        "Stable Diffusion v1.5 fine-tuned with a Warli-specific LoRA adapter "
        "(rank=16, trained 800 steps). Generates 512×512 Warli paintings from a text prompt. "
        "No input image needed — purely text-to-image."
    )
    st.warning("⚠️ Runs on CPU — expect **5–15 minutes per image**. The model IS running. Do not click again while waiting.")

    DEFAULT_PROMPT = "sks_warli traditional indian warli folk art painting, white geometric stick figures on earthy terracotta brown background"

    prompt_text = st.text_area(
        "Prompt",
        value=DEFAULT_PROMPT,
        height=80,
        help="Start with 'sks_warli' — this is the LoRA trigger word that activates the Warli style."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        diff_steps    = st.slider("Steps", 10, 50, 20, 5, help="More steps = better quality, slower")
    with col_b:
        diff_guidance = st.slider("Guidance scale", 3.0, 15.0, 7.5, 0.5, help="Higher = closer to prompt")
    with col_c:
        diff_num      = st.slider("Images", 1, 4, 1)

    diff_seed_on  = st.checkbox("Fixed seed", key="diff_seed_check")
    diff_seed_val = int(st.number_input("Seed", value=42, step=1, key="diff_seed_num")) if diff_seed_on else None

    if st.button("🌀 Generate Warli Art", key="diff_btn"):
        with st.spinner(f"Running Stable Diffusion + LoRA ({diff_steps} steps)… please wait."):
            try:
                cols = st.columns(diff_num)
                latencies = []
                for i in range(diff_num):
                    s = (diff_seed_val + i) if diff_seed_val is not None else None
                    gen_out, gen_ms = diffusion_generate(
                        diffusion,
                        prompt=prompt_text,
                        num_steps=diff_steps,
                        guidance=diff_guidance,
                        seed=s,
                    )
                    latencies.append(gen_ms)
                    path = save_image(gen_out, "diffusion", f"generated_{i+1}.png")
                    with cols[i]:
                        st.image(gen_out, caption=f"Generated {i+1}", use_container_width=True)
                        st.caption(f"{gen_ms:.0f} ms  •  seed={s}")

                avg_ms = float(np.mean(latencies))
                st.success(f"✅ Done — {avg_ms:.0f} ms per image")

                st.markdown('<div class="section-title">Generation Stats</div>', unsafe_allow_html=True)
                g1, g2, g3, g4 = st.columns(4)
                with g1: metric_card("Base Model",   "SD v1.5",           "Stable Diffusion")
                with g2: metric_card("LoRA Rank",    "16",                "Fine-tune adapter size")
                with g3: metric_card("Output",       "512 × 512 × 3",     "RGB pixels")
                with g4: metric_card("Avg Latency",  f"{avg_ms:.0f} ms",  "CPU inference")

                log_performance("Diffusion (SD+LoRA)", {
                    "latency_ms": avg_ms,
                    "steps": diff_steps,
                    "guidance": diff_guidance,
                })
            except Exception as e:
                st.error("Diffusion generation failed.")
                st.exception(e)

    with st.expander("ℹ️ How Stable Diffusion + LoRA works"):
        st.markdown(
            "**Stable Diffusion v1.5** is a latent diffusion model trained on 400M images. "
            "It denoises in a compressed latent space (64×64) then decodes to 512×512.\n\n"
            "**LoRA (Low-Rank Adaptation):** Instead of fine-tuning all 860M parameters, "
            "LoRA adds small adapter matrices (rank=16, only 6MB) to the attention layers. "
            "These adapters learn the Warli style while the base model retains its general knowledge.\n\n"
            "**Training:** 800 steps on Warli images with trigger word `sks_warli`. "
            "Final loss ~0.05–0.08 (healthy convergence).\n\n"
            "**Trigger word:** Always start your prompt with `sks_warli` — "
            "this activates the LoRA adapter and steers the model toward Warli style.\n\n"
            "**Guidance scale:** Controls how strictly the model follows the text prompt. "
            "7.5 is standard. Higher = more literal, lower = more creative."
        )


# ──────────────────────────────────────────────────────────────
# TAB 5 — GAN
# ──────────────────────────────────────────────────────────────

with tab5:
    st.header("🎭 StyleGAN2 — Warli Art Generation")
    st.write(
        "A StyleGAN2-ADA Generator trained on Warli paintings. "
        "Takes a 512-dimensional random latent vector and synthesises a photorealistic "
        "256×256 Warli artwork in a single forward pass. No input image needed."
    )
    st.warning(
        "⚠️ StyleGAN2 runs on CPU here — expect **1–3 minutes per image**. "
        "The model IS running. Do not click again while waiting."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        num_gan_images = st.slider("Number of images", 1, 4, 1, key="gan_n")
    with col_b:
        truncation = st.slider(
            "Truncation ψ", 0.3, 1.0, 0.7, 0.05,
            help="Lower = more typical Warli style, higher = more diverse/experimental"
        )

    use_gan_seed = st.checkbox("Use fixed seed (reproducible)", key="gan_seed_check")
    gan_seed_val = int(st.number_input("Seed", value=42, step=1, key="gan_seed_num")) if use_gan_seed else None

    if st.button("🎭 Generate Warli Art (GAN)", key="gan_btn"):
        with st.spinner(f"Running StyleGAN2… generating {num_gan_images} image(s). This takes 1–3 min on CPU."):
            try:
                cols = st.columns(num_gan_images)
                latencies = []
                for i in range(num_gan_images):
                    s = (gan_seed_val + i) if gan_seed_val is not None else None
                    gen_out, gen_ms = gan_generate(gan_generator, seed=s, truncation=truncation)
                    latencies.append(gen_ms)
                    path = save_image(gen_out, "gan", f"generated_{i+1}.png")
                    with cols[i]:
                        st.image(gen_out, caption=f"GAN Sample {i+1}", use_container_width=True)
                        st.caption(f"{gen_ms:.0f} ms  •  seed={s}")

                avg_ms = float(np.mean(latencies))
                st.success(f"✅ Done — {avg_ms:.0f} ms per image")

                st.markdown('<div class="section-title">Generation Stats</div>', unsafe_allow_html=True)
                g1, g2, g3, g4 = st.columns(4)
                with g1: metric_card("Model",        "StyleGAN2-ADA",    "Architecture")
                with g2: metric_card("Latent Dim",   "512",              "z_dim")
                with g3: metric_card("Output",       "256 × 256 × 3",    "RGB image")
                with g4: metric_card("Avg Latency",  f"{avg_ms:.0f} ms", "CPU inference")

                log_performance("GAN", {"latency_ms": avg_ms, "truncation": truncation})

            except Exception as e:
                st.error("GAN generation failed.")
                st.exception(e)

    with st.expander("ℹ️ How StyleGAN2 works"):
        st.markdown(
            "**StyleGAN2 Architecture:**\n"
            "1. **Mapping Network** — takes random z `[1, 512]` → intermediate W space `[1, 512]` "
            "through 8 fully-connected layers\n"
            "2. **Synthesis Network** — starts from a learned 4×4 constant, progressively "
            "upsamples through 7 blocks (4→8→16→32→64→128→256) using adaptive instance normalization\n"
            "3. **Style injection** — at each resolution the W vector controls the style "
            "(colour, texture, structure) via learned affine transforms\n\n"
            "**Truncation ψ:**\n"
            "Controls diversity. At ψ=1.0 — full latent space, maximum variety. "
            "At ψ=0.5 — truncated toward the mean, more typical Warli-looking outputs.\n\n"
            "**Why so slow on CPU?**\n"
            "StyleGAN2 uses custom CUDA convolution kernels (upfirdn2d). "
            "On CPU these fall back to PyTorch's standard ops which are ~100× slower than GPU."
        )


# ──────────────────────────────────────────────────────────────
# TAB 6 — PERFORMANCE DASHBOARD
# ──────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────
# TAB 6 — AI VARIATION GENERATOR
# ──────────────────────────────────────────────────────────────

with tab6:
    st.header("🎨 AI Variation Generator")
    st.write(
        "Generate multiple creative Warli artwork variations from a single reference image "
        "using latent-space exploration with our trained Variational Autoencoder. "
        "Each variation independently samples a new latent vector — no two outputs are the same."
    )

    # ── lazy import of variation module ────────────────────────
    import sys as _sys
    _feat_dir = os.path.join(BASE_DIR, "features")
    if _feat_dir not in _sys.path:
        _sys.path.insert(0, _feat_dir)
    from vae_variation import generate_variations, compute_variation_diversity, build_zip

    # ── Upload ─────────────────────────────────────────────────
    var_upload = st.file_uploader(
        "Upload a Warli reference image",
        type=["jpg", "jpeg", "png"],
        key="var_uploader",
    )

    if var_upload is not None:
        var_pil   = Image.open(var_upload).convert("RGB")
        var_input = preprocess_image(var_pil)          # [1, 256, 256, 3]
        st.session_state["var_pil"]   = var_pil
        st.session_state["var_input"] = var_input

    # Recover from session state if already uploaded this session
    var_pil   = st.session_state.get("var_pil")
    var_input = st.session_state.get("var_input")

    if var_pil is None:
        st.info("Upload a Warli image above to begin.")
    else:
        # ── Show reference image ───────────────────────────────
        col_ref, col_info1, col_info2 = st.columns([1, 1, 1])
        with col_ref:
            st.image(var_pil, caption="Reference Image", use_container_width=True)
        with col_info1:
            metric_card("Width",  f"{var_pil.width}px",  "Original")
            metric_card("Height", f"{var_pil.height}px", "Original")
        with col_info2:
            metric_card("Input to VAE", "256 × 256 × 3", "After preprocessing")
            metric_card("Latent shape", "32 × 32 × 16",  "z_mean / z_log_var")

        st.divider()

        # ── Controls ───────────────────────────────────────────
        st.markdown('<div class="section-title">Generation Settings</div>',
                    unsafe_allow_html=True)

        ctrl1, ctrl2 = st.columns(2)

        with ctrl1:
            n_variations = st.selectbox(
                "Number of variations",
                options=[2, 4, 6, 8],
                index=1,                        # default = 4
                key="var_n",
            )

        with ctrl2:
            alpha = st.slider(
                "Variation strength (α)",
                min_value=0.1,
                max_value=1.0,
                value=0.4,
                step=0.05,
                key="var_alpha",
                help="0.2–0.4 = subtle  |  0.5–0.7 = moderate  |  0.8–1.0 = strong",
            )

        # Strength presets
        preset_cols = st.columns(4)
        preset_map  = {"Subtle (0.2)": 0.2, "Moderate (0.4)": 0.4,
                       "Strong (0.7)": 0.7, "Max (1.0)": 1.0}
        for col, (label, val) in zip(preset_cols, preset_map.items()):
            with col:
                if st.button(label, key=f"preset_{val}"):
                    st.session_state["var_alpha"] = val
                    st.rerun()

        # Strength description
        if alpha <= 0.25:
            strength_desc = "🟢 Subtle — very close to reference, minor variations"
        elif alpha <= 0.5:
            strength_desc = "🟡 Moderate — clear variations, Warli identity preserved ✅ recommended"
        elif alpha <= 0.75:
            strength_desc = "🟠 Strong — significant latent drift, some detail changes"
        else:
            strength_desc = "🔴 Maximum — strong variation, some structural drift"
        st.caption(strength_desc)

        st.divider()

        # ── Generate button ────────────────────────────────────
        gen_col, regen_col = st.columns([2, 1])
        with gen_col:
            gen_btn    = st.button("🎨 Generate Variations",   key="var_gen_btn",   type="primary")
        with regen_col:
            regen_btn  = st.button("🔄 Regenerate (new samples)", key="var_regen_btn")

        trigger = gen_btn or regen_btn

        if trigger:
            with st.spinner(f"Encoding reference image and generating {n_variations} variations…"):
                try:
                    t0 = time.perf_counter()
                    images, diag = generate_variations(
                        encoder, decoder,
                        var_input,
                        n_variations=n_variations,
                        alpha=alpha,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000

                    # Compute diversity metrics vs. original
                    orig_display = to_display(var_input)
                    mse_scores   = compute_variation_diversity(orig_display, images)

                    # Store in session state so results persist on reruns
                    st.session_state["var_images"]    = images
                    st.session_state["var_mse"]       = mse_scores
                    st.session_state["var_elapsed"]   = elapsed_ms
                    st.session_state["var_alpha_used"]= alpha
                    st.session_state["var_diag"]      = diag
                    st.session_state["var_n_used"]    = n_variations

                except Exception as e:
                    st.error("Variation generation failed.")
                    st.exception(e)

        # ── Display results (persist from session state) ───────
        images    = st.session_state.get("var_images")
        mse_scores = st.session_state.get("var_mse", [])
        elapsed   = st.session_state.get("var_elapsed", 0)
        alpha_used= st.session_state.get("var_alpha_used", alpha)
        diag      = st.session_state.get("var_diag")
        n_used    = st.session_state.get("var_n_used", n_variations)

        if images is not None:
            st.success(
                f"✅ {n_used} variations generated in {elapsed:.0f} ms  "
                f"(α = {alpha_used:.2f})"
            )

            # ── Latent diagnostics ─────────────────────────────
            st.markdown('<div class="section-title">Latent Space Diagnostics</div>',
                        unsafe_allow_html=True)
            d1, d2, d3, d4 = st.columns(4)
            z_mean    = diag["z_mean"]
            z_log_var = diag["z_log_var"]
            std_dev   = diag["std_dev"]
            with d1:
                metric_card("z_mean range",
                            f"{z_mean.min():.3f} → {z_mean.max():.3f}",
                            "Encoder mean output")
            with d2:
                metric_card("Perturbation scale",
                            f"{diag.get('z_scale', 0.0):.4f}",
                            "Direct latent noise magnitude")
            with d3:
                active = int(np.sum(std_dev > 0.1))
                total  = int(np.prod(std_dev.shape[1:]))
                metric_card("Active dims",
                            f"{active} / {total}",
                            "std_dev > 0.1")
            with d4:
                kl = float(np.mean(-0.5 * (1 + z_log_var - z_mean**2 - np.exp(np.clip(z_log_var, -10, 10)))))
                metric_card("KL divergence", f"{kl:.4f}", "Latent regularity")

            # ── Results grid ───────────────────────────────────
            st.markdown('<div class="section-title">Generated Variations</div>',
                        unsafe_allow_html=True)

            # Layout: 2 or 4 columns depending on count
            n_cols  = min(4, n_used)
            rows    = (n_used + n_cols - 1) // n_cols

            img_idx = 0
            for row in range(rows):
                cols = st.columns(n_cols)
                for col in cols:
                    if img_idx >= n_used:
                        break
                    img   = images[img_idx]
                    mse_v = mse_scores[img_idx] if img_idx < len(mse_scores) else 0.0

                    with col:
                        st.image(img, caption=f"Variation {img_idx + 1}",
                                 use_container_width=True)
                        st.caption(f"MSE vs original: {mse_v:.6f}")

                        # Per-image download
                        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
                        pil_out   = Image.fromarray(img_uint8)
                        buf       = io.BytesIO()
                        pil_out.save(buf, format="PNG")
                        st.download_button(
                            label=f"⬇ Download V{img_idx + 1}",
                            data=buf.getvalue(),
                            file_name=f"warli_variation_{img_idx + 1}.png",
                            mime="image/png",
                            key=f"dl_var_{img_idx}_{alpha_used}",
                        )
                    img_idx += 1

            # ── Download all as ZIP ────────────────────────────
            st.divider()
            zip_bytes = build_zip(images)
            st.download_button(
                label=f"⬇ Download All {n_used} Variations as ZIP",
                data=zip_bytes,
                file_name="warli_variations.zip",
                mime="application/zip",
                key=f"dl_zip_{alpha_used}_{n_used}",
            )

            # ── Diversity summary ──────────────────────────────
            st.markdown('<div class="section-title">Diversity Analysis</div>',
                        unsafe_allow_html=True)
            st.write(
                "MSE between each variation and the original image. "
                "Higher MSE = more deviation from reference."
            )
            div_cols = st.columns(len(images))
            for i, (col, mse_v) in enumerate(zip(div_cols, mse_scores)):
                with col:
                    metric_card(
                        f"V{i+1} MSE",
                        f"{mse_v:.6f}",
                        "vs original",
                    )

            # Pairwise diversity between variations
            if len(images) >= 2:
                pairwise = []
                for i in range(len(images)):
                    for j in range(i + 1, len(images)):
                        pairwise.append(float(np.mean((images[i] - images[j]) ** 2)))
                st.caption(
                    f"Mean pairwise MSE between variations: {np.mean(pairwise):.6f}  "
                    f"(0 = identical, >0.001 = visually distinct)"
                )

            # Warn if outputs are suspiciously similar
            if np.mean(mse_scores) < 1e-6:
                st.warning(
                    "⚠️ All variations are nearly identical to the original. "
                    "This may mean the VAE's std_dev is very small (posterior collapse). "
                    "Try increasing α to 1.5 or higher."
                )

    with st.expander("ℹ️ How AI Variation Generator works"):
        st.markdown(
            "**How it works:**\n\n"
            "```\n"
            "scale = 0.05 + (alpha - 0.1) / 0.9 × 0.35\n"
            "z     = z_mean + scale × epsilon,   epsilon ~ N(0, I)\n"
            "```\n\n"
            "1. Encoder runs **once** → z_mean `[1, 32, 32, 16]`\n"
            "2. Each variation samples a **fresh independent** epsilon from N(0,1)\n"
            "3. Scale is calibrated to the decoder's sensitivity range:\n"
            "   - α=0.3 → scale=0.14 → subtle latent drift\n"
            "   - α=0.6 → scale=0.26 → clear variation, structure preserved\n"
            "   - α=1.0 → scale=0.40 → strong variation\n"
            "4. Decoder generates 256×256 image from each z\n\n"
            "**Why this works:** Decoder sensitivity measurements show output "
            "MSE of 0.004–0.060 at these scales — visible but not noisy. "
            "All samples are in the neighbourhood of z_mean so the subject "
            "identity is preserved."
        )


with tab7:
    st.header("📊 Performance Dashboard")
    st.write("Consolidated metrics for every model run this session.")

    log = st.session_state.get("performance_log", [])
    if not log:
        st.info("No runs yet — go to any model tab and generate a result.")
    else:
        df = pd.DataFrame(log)
        st.markdown('<div class="section-title">Run History</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

        recon_df = df[df["model"].isin(["Autoencoder", "VAE (Reconstruction)", "Transformer"])].copy()
        if not recon_df.empty:
            latest = recon_df.sort_values("timestamp").groupby("model").tail(1).set_index("model")
            st.markdown('<div class="section-title">Reconstruction Quality Comparison</div>', unsafe_allow_html=True)

            colA, colB = st.columns(2)
            with colA:
                if "psnr" in latest.columns:
                    st.bar_chart(latest["psnr"])
                    st.caption("PSNR by model — higher is better")
            with colB:
                if "ssim" in latest.columns:
                    st.bar_chart(latest["ssim"])
                    st.caption("SSIM by model — closer to 1 is better")

            colC, colD = st.columns(2)
            with colC:
                if "mse" in latest.columns:
                    st.bar_chart(latest["mse"])
                    st.caption("MSE by model — lower is better")
            with colD:
                if "latency_ms" in latest.columns:
                    st.bar_chart(latest["latency_ms"])
                    st.caption("Inference latency (ms)")

            if "psnr" in latest.columns:
                best = latest["psnr"].idxmax()
                st.markdown(
                    f'<span class="status-pill status-good">Best this session: '
                    f'{best} ({latest.loc[best, "psnr"]:.2f} dB PSNR)</span>',
                    unsafe_allow_html=True,
                )

        with st.expander("ℹ️ Metric definitions"):
            st.markdown(
                "- **MSE** — mean squared pixel error (lower = better)\n"
                "- **MAE** — mean absolute pixel error (lower = better)\n"
                "- **PSNR** — peak signal-to-noise ratio in dB (higher = better; ≥30 dB is excellent)\n"
                "- **SSIM** — structural similarity index; 1.0 = identical\n"
                "- **KL Divergence** — VAE latent regularity vs. N(0,1) prior\n"
                "- **Latency** — wall-clock inference time for one forward pass"
            )


# ──────────────────────────────────────────────────────────────
# TAB 5 — MODEL INFORMATION
# ──────────────────────────────────────────────────────────────

with tab8:
    st.header("Model Information")

    st.subheader("Autoencoder")
    try:
        st.write("Input shape:",  autoencoder.input_shape)
        st.write("Output shape:", autoencoder.output_shape)
        st.write("Parameters:",   f"{autoencoder.count_params():,}")
    except Exception:
        st.warning("Autoencoder info unavailable.")

    st.divider()

    st.subheader("VAE Encoder")
    st.write("Input shape:",   encoder.input_shape)
    st.write("Output shape:",  encoder.output_shape)
    st.write("Note:", "Outputs a combined [z_mean | z_log_var] spatial tensor — "
             "split on the channel axis (first half = mean, second = log-variance).")
    st.write("Parameters:", f"{encoder.count_params():,}")

    st.divider()

    st.subheader("VAE Decoder")
    st.write("Input shape:",   decoder.input_shape)
    st.write("Output shape:",  decoder.output_shape)
    st.write("Parameters:",    f"{decoder.count_params():,}")

    st.divider()

    st.subheader("Transformer")
    st.write("Model name:",    transformer.name)
    st.write("Input shape:",   transformer.input_shape)
    st.write("Output shape:",  transformer.output_shape)
    st.write("Parameters:",    f"{transformer.count_params():,}")

    st.divider()

    st.subheader("Diffusion (Stable Diffusion v1.5 + LoRA)")
    st.write("Base model:   Stable Diffusion v1.5 (runwayml/stable-diffusion-v1-5)")
    st.write("Fine-tuning:  LoRA rank=16, 800 steps on Warli art")
    st.write("Output:       512×512×3 RGB")
    st.write("Trigger word: sks_warli")
    st.write("LoRA weights: 6 MB (pytorch_lora_weights.safetensors)")

    st.divider()

    st.subheader("StyleGAN2 Generator (GAN)")
    try:
        st.write("Architecture:   StyleGAN2-ADA")
        st.write("z_dim:",         gan_generator.z_dim)
        st.write("w_dim:",         gan_generator.w_dim)
        st.write("Output:",        f"{gan_generator.img_resolution}×{gan_generator.img_resolution}×{gan_generator.img_channels}")
        st.write("Parameters:",    f"{sum(p.numel() for p in gan_generator.parameters()):,}")
    except Exception:
        st.warning("GAN info unavailable.")

    st.divider()

    st.subheader("Parameter Comparison")
    try:
        param_df = pd.DataFrame({
            "Model": ["Autoencoder", "VAE Encoder", "VAE Decoder", "Transformer", "StyleGAN2"],
            "Parameters": [
                autoencoder.count_params(),
                encoder.count_params(),
                decoder.count_params(),
                transformer.count_params(),
                sum(p.numel() for p in gan_generator.parameters()),
            ],
        }).set_index("Model")
        st.bar_chart(param_df)
        st.caption("Note: SD v1.5 has ~860M params (not shown — base model is external).")
    except Exception:
        st.caption("Parameter comparison unavailable.")


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption("Warli Generative AI  •  Autoencoder  •  VAE  •  Transformer  •  Diffusion  •  StyleGAN2  •  AI Variation Generator  •  Performance Analytics")
