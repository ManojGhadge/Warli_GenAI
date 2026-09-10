import os
import json
import copy
import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from PIL import Image

try:
    from skimage.metrics import structural_similarity as sk_ssim
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Warli Generative AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROFESSIONAL DASHBOARD THEME (forced, theme-independent)
# ============================================================
# Streamlit's built-in dark/light theme was fighting the previous CSS
# (light sidebar + dark canvas = unreadable text). This block now forces
# one consistent dark dashboard palette across the whole app, sidebar
# included, so nothing depends on the user's Streamlit theme setting.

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

/* ---------- Canvas / App shell ---------- */
[data-testid="stAppViewContainer"] {
    background: var(--bg-canvas);
}
[data-testid="stHeader"] {
    background: rgba(15, 16, 19, 0.0);
}
[data-testid="stAppViewContainer"] .main .block-container {
    padding-top: 1.6rem;
    max-width: 1300px;
}
h1, h2, h3, h4, h5, h6 { color: var(--text-primary) !important; }
p, span, label, div { color: var(--text-primary); }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--text-muted) !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border-soft);
}
section[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}
section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small {
    color: var(--text-muted) !important;
}
section[data-testid="stSidebar"] hr {
    border-color: var(--border-soft);
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.2rem 0 1rem 0;
    margin-bottom: 0.4rem;
    border-bottom: 1px solid var(--border-soft);
}
.sb-brand .sb-logo {
    width: 38px; height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--accent-strong), var(--accent));
    display: flex; align-items: center; justify-content: center;
    font-size: 1.2rem;
}
.sb-brand .sb-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.02rem;
    line-height: 1.1;
}
.sb-brand .sb-subtitle {
    font-size: 0.72rem;
    color: var(--text-muted) !important;
    letter-spacing: 0.03em;
}

.sb-section-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-faint) !important;
    font-weight: 700;
    margin: 1.1rem 0 0.5rem 0;
}

.sb-nav-item {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.5rem 0.65rem;
    border-radius: 9px;
    margin-bottom: 0.3rem;
    font-size: 0.87rem;
    font-weight: 500;
    background: var(--bg-surface-2);
    border: 1px solid transparent;
}
.sb-nav-item .sb-icon { font-size: 0.95rem; }

.sb-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.42rem 0.65rem;
    border-radius: 9px;
    margin-bottom: 0.3rem;
    background: var(--bg-surface-2);
    font-size: 0.83rem;
}
.sb-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    display: inline-block;
    margin-right: 0.45rem;
}
.sb-dot-good { background: var(--good); box-shadow: 0 0 6px var(--good); }
.sb-dot-bad  { background: var(--bad); box-shadow: 0 0 6px var(--bad); }

.sb-stat-box {
    background: var(--bg-surface-2);
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    padding: 0.6rem 0.7rem;
    text-align: center;
}
.sb-stat-box .sb-stat-value {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    color: var(--accent);
}
.sb-stat-box .sb-stat-label {
    font-size: 0.66rem;
    color: var(--text-muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

section[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    background: transparent;
    border: 1px solid var(--border-soft);
    color: var(--text-primary) !important;
    font-weight: 500;
    font-size: 0.85rem;
    border-radius: 9px;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
    border-color: var(--accent);
    color: var(--accent) !important;
    background: var(--accent-soft);
    transform: none;
    box-shadow: none;
}

/* ---------- Hero header ---------- */
.warli-hero {
    background: linear-gradient(120deg, #7A3B1E 0%, #B5651D 55%, #D98A3D 100%);
    padding: 2rem 2.3rem;
    border-radius: 16px;
    color: #FFF8EE;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 28px rgba(0,0,0,0.35);
    border: 1px solid rgba(255,255,255,0.08);
}
.warli-hero h1 {
    font-family: 'Poppins', sans-serif;
    font-weight: 800;
    font-size: 2.05rem;
    margin: 0 0 0.35rem 0;
    color: #FFFFFF !important;
}
.warli-hero p {
    font-size: 0.98rem;
    opacity: 0.95;
    margin: 0;
    color: #FFF3E2 !important;
}
.warli-badge-row { margin-top: 1rem; }
.warli-badge {
    display: inline-block;
    background: rgba(0,0,0,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 999px;
    padding: 0.32rem 0.9rem;
    font-size: 0.8rem;
    margin-right: 0.5rem;
    margin-top: 0.35rem;
    font-weight: 600;
    color: #FFF8EE !important;
}

/* ---------- Cards / metrics ---------- */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    border-left: 4px solid var(--accent);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
    box-shadow: 0 3px 12px rgba(0,0,0,0.25);
    margin-bottom: 0.6rem;
    height: 100%;
}
.metric-card .metric-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted) !important;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.metric-card .metric-value {
    font-family: 'Poppins', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    line-height: 1.15;
}
.metric-card .metric-sub {
    font-size: 0.74rem;
    color: var(--text-faint) !important;
    margin-top: 0.15rem;
}

.section-title {
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.05rem;
    color: var(--accent) !important;
    border-bottom: 1px solid var(--border-soft);
    padding-bottom: 0.4rem;
    margin: 1rem 0 0.8rem 0;
}

.status-pill {
    display: inline-block;
    padding: 0.28rem 0.85rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    border: 1px solid transparent;
}
.status-good { background: rgba(63, 197, 122, 0.14); color: var(--good) !important; border-color: rgba(63, 197, 122, 0.35); }
.status-warn { background: rgba(224, 178, 60, 0.14); color: var(--warn) !important; border-color: rgba(224, 178, 60, 0.35); }
.status-bad  { background: rgba(224, 89, 60, 0.14); color: var(--bad) !important; border-color: rgba(224, 89, 60, 0.35); }

/* ---------- Buttons (main area) ---------- */
div.stButton > button {
    background: linear-gradient(120deg, #B5651D, #E08D3C);
    color: #FFF8EE !important;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.15rem;
    font-weight: 700;
    letter-spacing: 0.01em;
    transition: all 0.15s ease-in-out;
    box-shadow: 0 4px 12px rgba(181, 101, 29, 0.25);
}
div.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 18px rgba(181, 101, 29, 0.4);
    color: #FFFFFF !important;
}

/* ---------- Tabs ---------- */
div.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--bg-surface);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid var(--border-soft);
}
div.stTabs [data-baseweb="tab"] {
    height: 42px;
    border-radius: 8px;
    color: var(--text-muted) !important;
    font-weight: 600;
    font-size: 0.9rem;
    background: transparent;
}
div.stTabs [aria-selected="true"] {
    background: var(--accent-soft) !important;
    color: var(--accent) !important;
}
div.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }
div.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* ---------- Misc widgets ---------- */
[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-surface) !important;
    border: 1.5px dashed var(--border-soft) !important;
    border-radius: 12px !important;
}
.stDataFrame, [data-testid="stDataFrame"] {
    border: 1px solid var(--border-soft);
    border-radius: 10px;
    overflow: hidden;
}
hr { border-color: var(--border-soft) !important; }
[data-testid="stAlert"] { border-radius: 10px; }

/* Slider accent */
div[data-baseweb="slider"] div[role="slider"] { background-color: var(--accent) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

AUTOENCODER_DIR = os.path.join(MODELS_DIR, "best_model.keras")
VAE_ENCODER_DIR = os.path.join(MODELS_DIR, "encoder.keras")
VAE_DECODER_DIR = os.path.join(MODELS_DIR, "decoder.keras")
TRANSFORMER_DIR = os.path.join(MODELS_DIR, "warli_cct_best.keras")


# ============================================================
# CUSTOM VAE SAMPLING LAYER
# ============================================================

@tf.keras.utils.register_keras_serializable()
class Sampling(tf.keras.layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# ============================================================
# CUSTOM TRANSFORMER STOCHASTIC DEPTH
# ============================================================

@tf.keras.utils.register_keras_serializable()
class StochasticDepth(tf.keras.layers.Layer):
    def __init__(self, drop_prob=0.0, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = drop_prob

    def call(self, inputs, training=None):
        if not training or self.drop_prob == 0.0:
            return inputs
        keep_prob = 1.0 - self.drop_prob
        shape = (tf.shape(inputs)[0], 1, 1)
        random_tensor = keep_prob + tf.random.uniform(shape)
        binary_tensor = tf.floor(random_tensor)
        return (inputs / keep_prob) * binary_tensor

    def get_config(self):
        config = super().get_config()
        config.update({"drop_prob": self.drop_prob})
        return config


# ============================================================
# CUSTOM TRANSFORMER SEQPOOL
# ============================================================

@tf.keras.utils.register_keras_serializable()
class SeqPool(tf.keras.layers.Layer):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        attention = tf.keras.layers.Dense(1, use_bias=False)(inputs)
        attention = tf.nn.softmax(attention, axis=1)
        return tf.reduce_sum(inputs * attention, axis=1)


# ============================================================
# GENERIC COMPATIBLE MODEL LOADER
# ============================================================

def load_compatible_model(model_dir, custom_objects=None):
    config_path = os.path.join(model_dir, "config.json")
    weights_path = os.path.join(model_dir, "model.weights.h5")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config.json:\n{config_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing model.weights.h5:\n{weights_path}")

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
        custom_objects=custom_objects or {}
    )
    model.load_weights(weights_path)
    return model


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_vae_models():
    encoder = load_compatible_model(VAE_ENCODER_DIR, {"Sampling": Sampling})
    decoder = load_compatible_model(VAE_DECODER_DIR, {"Sampling": Sampling})
    return encoder, decoder


@st.cache_resource
def load_transformer():
    return load_compatible_model(
        TRANSFORMER_DIR,
        {"StochasticDepth": StochasticDepth, "SeqPool": SeqPool}
    )


@st.cache_resource
def load_autoencoder():
    return load_compatible_model(AUTOENCODER_DIR)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((256, 256))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    return np.expand_dims(image_array, axis=0)


def output_to_image(output):
    output = np.asarray(output)
    if output.ndim == 4:
        output = output[0]
    return np.clip(output, 0, 1)


# ============================================================
# PERFORMANCE METRICS UTILITIES
# ============================================================

def compute_mse(original, reconstructed):
    return float(np.mean((original - reconstructed) ** 2))


def compute_mae(original, reconstructed):
    return float(np.mean(np.abs(original - reconstructed)))


def compute_psnr(original, reconstructed, max_val=1.0):
    mse = compute_mse(original, reconstructed)
    if mse == 0:
        return 100.0
    return float(20 * np.log10(max_val) - 10 * np.log10(mse))


def compute_ssim(original, reconstructed):
    if SKIMAGE_AVAILABLE:
        try:
            return float(sk_ssim(
                original, reconstructed,
                channel_axis=-1, data_range=1.0
            ))
        except Exception:
            pass
    mu_x, mu_y = original.mean(), reconstructed.mean()
    var_x, var_y = original.var(), reconstructed.var()
    cov_xy = ((original - mu_x) * (reconstructed - mu_y)).mean()
    c1, c2 = (0.01 ** 2), (0.03 ** 2)
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(numerator / denominator)


def quality_badge(psnr):
    if psnr >= 30:
        return "status-good", "Excellent"
    elif psnr >= 20:
        return "status-warn", "Moderate"
    else:
        return "status-bad", "Low"


def log_performance(model_name, metrics):
    if "performance_log" not in st.session_state:
        st.session_state["performance_log"] = []
    record = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model": model_name,
        **metrics
    }
    st.session_state["performance_log"].append(record)


def metric_card(label, value, sub=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# MODEL INFERENCE WRAPPERS (with timing)
# ============================================================

def vae_reconstruct(encoder, decoder, input_image):
    t0 = time.perf_counter()
    encoder_outputs = encoder.predict(input_image, verbose=0)
    z_mean, z_log_var, z = encoder_outputs[0], encoder_outputs[1], encoder_outputs[2]
    feature_64, feature_32 = encoder_outputs[3], encoder_outputs[4]
    reconstructed = decoder.predict([z, feature_64, feature_32], verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    kl_per_dim = -0.5 * (1 + z_log_var - np.square(z_mean) - np.exp(z_log_var))
    kl_divergence = float(np.mean(np.sum(kl_per_dim, axis=-1)))

    return (
        output_to_image(reconstructed),
        z_mean, z_log_var, z, feature_64, feature_32,
        elapsed_ms, kl_divergence
    )


def vae_generate(encoder, decoder, input_image):
    """
    Generate a new Warli artwork using:

        random latent z
        +
        real encoder skip features

    The decoder was trained with skip features, so zero skip
    tensors cause weak/black outputs.
    """

    t0 = time.perf_counter()

    # ---------------------------------------------------------
    # Encode the reference Warli image
    # ---------------------------------------------------------

    encoder_outputs = encoder.predict(
        input_image,
        verbose=0
    )

    z_mean = encoder_outputs[0]
    z_log_var = encoder_outputs[1]

    # Real skip features required by this decoder
    skip_a = encoder_outputs[3]
    skip_b = encoder_outputs[4]

    # ---------------------------------------------------------
    # Sample a new latent vector
    # ---------------------------------------------------------

    epsilon = np.random.normal(
        0,
        1,
        size=z_mean.shape
    ).astype(np.float32)

    random_z = (
        z_mean +
        np.exp(0.5 * z_log_var) * epsilon
    )

    # ---------------------------------------------------------
    # Decode random latent + REAL skip features
    # ---------------------------------------------------------

    generated = decoder.predict(
        [
            random_z,
            skip_a,
            skip_b
        ],
        verbose=0
    )

    elapsed_ms = (
        time.perf_counter() - t0
    ) * 1000

    generated = output_to_image(
        generated
    )

    return generated, elapsed_ms


def autoencoder_reconstruct(model, input_image):
    t0 = time.perf_counter()
    output = model.predict(input_image, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return output_to_image(output), elapsed_ms


def extract_transformer_features(model, input_image):
    feature_layer = model.get_layer("final_ln")
    feature_model = tf.keras.Model(inputs=model.input, outputs=feature_layer.output)

    t0 = time.perf_counter()
    token_features = feature_model.predict(input_image, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    feature_vector = np.mean(token_features, axis=1).astype(np.float32)
    return token_features, feature_vector, elapsed_ms


# ============================================================
# SAVE IMAGE
# ============================================================

def save_image(image_array, folder, filename):
    output_folder = os.path.join(OUTPUTS_DIR, folder)
    os.makedirs(output_folder, exist_ok=True)
    path = os.path.join(output_folder, filename)
    image_uint8 = (np.clip(image_array, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(image_uint8).save(path)
    return path


# ============================================================
# MODEL LOADING (done before sidebar so we can show live status)
# ============================================================

model_status = {"Autoencoder": False, "VAE Encoder": False, "VAE Decoder": False, "CCT Transformer": False}
load_error = None

try:
    encoder, decoder = load_vae_models()
    model_status["VAE Encoder"] = True
    model_status["VAE Decoder"] = True

    transformer = load_transformer()
    model_status["CCT Transformer"] = True

    autoencoder = load_autoencoder()
    model_status["Autoencoder"] = True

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
        unsafe_allow_html=True
    )

    st.markdown('<div class="sb-section-label">Pipeline</div>', unsafe_allow_html=True)
    nav_items = [
        ("🔄", "Autoencoder"),
        ("✨", "Variational Autoencoder"),
        ("🧠", "CCT Transformer"),
        ("📊", "Performance Dashboard"),
    ]
    for icon, label in nav_items:
        st.markdown(
            f"""
            <div class="sb-nav-item"><span class="sb-icon">{icon}</span> {label}</div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('<div class="sb-section-label">Model Status</div>', unsafe_allow_html=True)
    for name, ok in model_status.items():
        dot_cls = "sb-dot-good" if ok else "sb-dot-bad"
        state_label = "Loaded" if ok else "Not loaded"
        st.markdown(
            f"""
            <div class="sb-status-row">
                <span><span class="sb-dot {dot_cls}"></span>{name}</span>
                <span style="color: var(--text-muted);">{state_label}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('<div class="sb-section-label">Session Stats</div>', unsafe_allow_html=True)
    _log = st.session_state.get("performance_log", [])
    _total_runs = len(_log)
    _avg_latency = np.mean([r.get("latency_ms", np.nan) for r in _log]) if _log else np.nan
    _avg_latency_str = f"{_avg_latency:.0f} ms" if not np.isnan(_avg_latency) else "—"

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(
            f"""<div class="sb-stat-box"><div class="sb-stat-value">{_total_runs}</div>
            <div class="sb-stat-label">Total Runs</div></div>""",
            unsafe_allow_html=True
        )
    with sc2:
        st.markdown(
            f"""<div class="sb-stat-box"><div class="sb-stat-value">{_avg_latency_str}</div>
            <div class="sb-stat-label">Avg Latency</div></div>""",
            unsafe_allow_html=True
        )

    st.markdown('<div class="sb-section-label">Evaluation Metrics</div>', unsafe_allow_html=True)
    with st.expander("What's measured?", expanded=False):
        st.caption(
            "**MSE / MAE** — pixel-level error\n\n"
            "**PSNR** — peak signal-to-noise ratio\n\n"
            "**SSIM** — structural similarity\n\n"
            "**Latency** — inference time (ms)\n\n"
            "**KL Divergence** — VAE latent regularity\n\n"
            "**Feature stats** — Transformer embeddings"
        )

    st.markdown('<div class="sb-section-label">Controls</div>', unsafe_allow_html=True)
    if st.button("🗑️  Clear Performance Log"):
        st.session_state["performance_log"] = []
        st.rerun()

    st.caption("Models are loaded from `Warli_Generative_AI/models`.")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="warli-hero">
        <h1>🎨 Warli Generative AI</h1>
        <p>AI-based Warli art analysis and generation, benchmarked with real
        reconstruction-quality metrics across every model in the pipeline.</p>
        <div class="warli-badge-row">
            <span class="warli-badge">🖼️ Autoencoder</span>
            <span class="warli-badge">✨ Variational Autoencoder</span>
            <span class="warli-badge">🧠 CCT Transformer</span>
            <span class="warli-badge">📊 Performance Analytics</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

if not models_loaded:
    st.error("Model loading failed. See details below.")
    st.exception(load_error)
    st.stop()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("🖼️ Upload Warli Artwork")

uploaded_file = st.file_uploader(
    "Choose a Warli image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is None:
    st.info("Upload a Warli image to start.")
    st.stop()


# ============================================================
# LOAD UPLOADED IMAGE
# ============================================================

image = Image.open(uploaded_file).convert("RGB")
input_image = preprocess_image(image)


# ============================================================
# ORIGINAL IMAGE
# ============================================================

st.markdown('<div class="section-title">Original Warli Artwork</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.image(image, caption="Uploaded Image", use_container_width=True)

with col2:
    metric_card("Original Width", f"{image.width}px")

with col3:
    metric_card("Original Height", f"{image.height}px")

st.divider()


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🔄 Autoencoder",
        "✨ VAE",
        "🧠 Transformer",
        "📊 Performance Dashboard",
        "ℹ️ Model Information"
    ]
)


# ============================================================
# AUTOENCODER TAB
# ============================================================

with tab1:
    st.header("Autoencoder Reconstruction")
    st.write(
        "The Autoencoder compresses the Warli artwork into a learned "
        "representation and reconstructs the image."
    )

    if st.button("Generate Autoencoder Reconstruction", key="ae_button"):
        with st.spinner("Running Autoencoder..."):
            try:
                ae_output, ae_latency = autoencoder_reconstruct(autoencoder, input_image)
                ae_path = save_image(ae_output, "autoencoder", "gui_reconstruction.png")

                c1, c2 = st.columns(2)
                with c1:
                    st.image(input_image[0], caption="Original", use_container_width=True)
                with c2:
                    st.image(ae_output, caption="Autoencoder Reconstruction", use_container_width=True)

                orig = input_image[0]
                mse = compute_mse(orig, ae_output)
                mae = compute_mae(orig, ae_output)
                psnr = compute_psnr(orig, ae_output)
                ssim_val = compute_ssim(orig, ae_output)
                badge_cls, badge_label = quality_badge(psnr)

                st.success("Autoencoder reconstruction completed.")

                st.markdown('<div class="section-title">Performance Metrics</div>', unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1:
                    metric_card("MSE", f"{mse:.6f}", "Lower is better")
                with m2:
                    metric_card("MAE", f"{mae:.6f}", "Lower is better")
                with m3:
                    metric_card("PSNR", f"{psnr:.2f} dB", "Higher is better")
                with m4:
                    metric_card("SSIM", f"{ssim_val:.4f}", "1.0 = identical")
                with m5:
                    metric_card("Latency", f"{ae_latency:.1f} ms", "Inference time")

                st.markdown(
                    f'<span class="status-pill {badge_cls}">Reconstruction Quality: {badge_label}</span>',
                    unsafe_allow_html=True
                )

                st.caption(f"Saved to: {ae_path}")

                log_performance("Autoencoder", {
                    "mse": mse, "mae": mae, "psnr": psnr,
                    "ssim": ssim_val, "latency_ms": ae_latency
                })

            except Exception as e:
                st.error("Autoencoder inference failed.")
                st.exception(e)


# ============================================================
# VAE TAB
# ============================================================

with tab2:
    st.header("Variational Autoencoder")
    st.write(
        "The VAE extracts a 512-dimensional latent representation and "
        "reconstructs the Warli artwork using the learned latent "
        "representation and encoder skip features."
    )

    if st.button("Run VAE Reconstruction", key="vae_reconstruction"):
        with st.spinner("Running VAE..."):
            try:
                (
                    vae_output, z_mean, z_log_var, z,
                    feature_64, feature_32, vae_latency, kl_div
                ) = vae_reconstruct(encoder, decoder, input_image)

                vae_path = save_image(vae_output, "vae", "gui_vae_reconstruction.png")

                c1, c2 = st.columns(2)
                with c1:
                    st.image(input_image[0], caption="Original Warli", use_container_width=True)
                with c2:
                    st.image(vae_output, caption="VAE Reconstruction", use_container_width=True)

                orig = input_image[0]
                mse = compute_mse(orig, vae_output)
                mae = compute_mae(orig, vae_output)
                psnr = compute_psnr(orig, vae_output)
                ssim_val = compute_ssim(orig, vae_output)
                badge_cls, badge_label = quality_badge(psnr)

                st.success("VAE reconstruction completed.")

                st.markdown('<div class="section-title">Reconstruction Quality</div>', unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1:
                    metric_card("MSE", f"{mse:.6f}", "Lower is better")
                with m2:
                    metric_card("MAE", f"{mae:.6f}", "Lower is better")
                with m3:
                    metric_card("PSNR", f"{psnr:.2f} dB", "Higher is better")
                with m4:
                    metric_card("SSIM", f"{ssim_val:.4f}", "1.0 = identical")
                with m5:
                    metric_card("Latency", f"{vae_latency:.1f} ms", "Inference time")

                st.markdown(
                    f'<span class="status-pill {badge_cls}">Reconstruction Quality: {badge_label}</span>',
                    unsafe_allow_html=True
                )

                st.markdown('<div class="section-title">Latent Space Diagnostics</div>', unsafe_allow_html=True)
                l1, l2, l3, l4 = st.columns(4)
                with l1:
                    metric_card("Latent Dimension", str(z.shape[-1]))
                with l2:
                    metric_card("KL Divergence", f"{kl_div:.3f}", "Regularity vs. N(0,1) prior")
                with l3:
                    metric_card("Skip Feature A", str(feature_64.shape))
                with l4:
                    metric_card("Skip Feature B", str(feature_32.shape))

                active_dims = int(np.sum(np.exp(z_log_var) < 0.5))
                st.caption(
                    f"Active latent dimensions (posterior variance < 0.5): "
                    f"{active_dims} / {z.shape[-1]}"
                )
                st.caption(f"Saved to: {vae_path}")

                log_performance("VAE (Reconstruction)", {
                    "mse": mse, "mae": mae, "psnr": psnr, "ssim": ssim_val,
                    "latency_ms": vae_latency, "kl_divergence": kl_div
                })

                st.session_state["z_mean"] = z_mean
                st.session_state["z_log_var"] = z_log_var
                st.session_state["z"] = z
                st.session_state["feature_64"] = feature_64
                st.session_state["feature_32"] = feature_32

            except Exception as e:
                st.error("VAE reconstruction failed.")
                st.exception(e)

    st.divider()
    st.subheader("🎲 Random Latent Generation")
    st.write(
        "Generate a new latent vector from the VAE latent distribution and "
        "decode it into an artwork."
    )

    has_cached_skips = ("feature_64" in st.session_state) and ("feature_32" in st.session_state)

    skip_source = st.radio(
        "Skip-connection source for the decoder",
        options=[
            "Zero (pure noise — may collapse to black on this architecture)",
            "Reuse skip features from the last VAE Reconstruction (recommended)"
        ],
        index=1 if has_cached_skips else 0,
        help=(
            "This decoder is a U-Net-style network: it takes the latent z "
            "AND two skip-connection feature maps from the encoder. If those "
            "skip maps are zeroed out, the decoder is fed input it was never "
            "trained on and commonly collapses to a near-constant (black) "
            "image. Reusing real skip features from an encoded image keeps "
            "the decoder in-distribution while z still varies."
        )
    )

    if skip_source.startswith("Reuse") and not has_cached_skips:
        st.warning(
            "No cached skip features yet — run **Run VAE Reconstruction** "
            "above at least once first, then come back here."
        )

    generation_count = st.slider("Number of latent samples", min_value=1, max_value=4, value=1)

    if st.button("Generate New Warli Artwork", key="vae_generate"):
        with st.spinner("Generating artwork..."):
            try:
                use_cached = skip_source.startswith("Reuse") and has_cached_skips
                skip_a_src = st.session_state.get("feature_64") if use_cached else None
                skip_b_src = st.session_state.get("feature_32") if use_cached else None

                cols = st.columns(generation_count)
                gen_latencies = []
                raw_ranges = []

                for i in range(generation_count):

                        generated, gen_latency = vae_generate(
                            encoder,
                            decoder,
                            input_image
                        )

                        gen_latencies.append(gen_latency)

                        path = save_image(
                            generated,
                            "vae",
                            f"generated_warli_{i+1}.png"
                        )

                        with cols[i]:
                            st.image(
                                generated,
                                caption=f"Generated {i+1}",
                                use_container_width=True
                            )

                            st.caption(
                                f"{gen_latency:.1f} ms"
                            )

                            st.caption(path)

                st.success("VAE generation completed.")

                avg_latency = float(np.mean(gen_latencies))
                min_range = float(np.min(raw_ranges))

                g1, g2 = st.columns(2)
                with g1:
                    metric_card(
                        "Avg. Generation Latency",
                        f"{avg_latency:.1f} ms",
                        f"Across {generation_count} sample(s)"
                    )
                with g2:
                    metric_card(
                        "Narrowest Output Range",
                        f"{min_range:.4f}",
                        "Raw pre-clip max − min (smallest across samples)"
                    )

                if min_range < 0.05:
                    st.markdown(
                        '<span class="status-pill status-bad">⚠️ Decoder output is nearly constant '
                        '(range &lt; 0.05) — this is why the image looks black/blank. '
                        'Try the "Reuse skip features" option above, or see the note below.</span>',
                        unsafe_allow_html=True
                    )
                    with st.expander("Why does this happen, and how do I fix it properly?"):
                        st.markdown(
                            "This decoder was trained with real encoder skip "
                            "features as input, not zeros. Feeding zeros pushes "
                            "the network outside anything it saw during training, "
                            "and Conv/BatchNorm/ReLU stacks commonly collapse "
                            "toward a constant output in that regime.\n\n"
                            "**Options, in order of effort:**\n"
                            "1. **Quick workaround (already applied above):** reuse "
                            "real skip features from an encoded image so the "
                            "decoder stays in-distribution while `z` still varies — "
                            "this gives *z*-driven variation but isn't fully "
                            "'from-scratch' generation.\n"
                            "2. **Better workaround:** precompute an *average* skip "
                            "feature map over a batch of training images (instead "
                            "of one image's features) and use that as a neutral "
                            "baseline for generation.\n"
                            "3. **Proper fix:** retrain the decoder with "
                            "skip-connection dropout (randomly zeroing skip maps "
                            "during training) so it learns to generate "
                            "meaningfully even without them. This is the standard "
                            "way U-Net-style generators are made to support "
                            "true random sampling."
                        )

                log_performance("VAE (Generation)", {
                    "samples": generation_count,
                    "avg_latency_ms": avg_latency,
                    "skip_source": "cached" if use_cached else "zero",
                    "min_raw_range": min_range
                })

            except Exception as e:
                st.error("VAE generation failed.")
                st.exception(e)


# ============================================================
# TRANSFORMER TAB
# ============================================================

with tab3:
    st.header("CCT Transformer Feature Extraction")
    st.write(
        "The CCT Transformer analyzes the Warli artwork and extracts a "
        "256-dimensional feature representation."
    )

    if st.button("Extract Transformer Features", key="transformer_button"):
        with st.spinner("Extracting Transformer features..."):
            try:
                token_features, feature_vector, tr_latency = extract_transformer_features(
                    transformer, input_image
                )

                feature_path = os.path.join(OUTPUTS_DIR, "transformer")
                os.makedirs(feature_path, exist_ok=True)
                npy_path = os.path.join(feature_path, "gui_transformer_features.npy")
                np.save(npy_path, feature_vector)

                st.success("Transformer feature extraction completed.")

                st.markdown('<div class="section-title">Output Shapes</div>', unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                with m1:
                    metric_card("Token Features", str(token_features.shape))
                with m2:
                    metric_card("Feature Vector", str(feature_vector.shape))
                with m3:
                    metric_card("Feature Dimension", str(feature_vector.shape[-1]))

                st.markdown('<div class="section-title">Feature Quality Metrics</div>', unsafe_allow_html=True)

                l2_norm = float(np.linalg.norm(feature_vector))
                sparsity = float(np.mean(np.abs(feature_vector) < 1e-3) * 100)
                feat_std = float(feature_vector.std())
                token_var = float(np.mean(np.var(token_features, axis=1)))

                s1, s2, s3, s4, s5 = st.columns(5)
                with s1:
                    metric_card("Min", f"{feature_vector.min():.4f}")
                with s2:
                    metric_card("Max", f"{feature_vector.max():.4f}")
                with s3:
                    metric_card("Mean", f"{feature_vector.mean():.4f}")
                with s4:
                    metric_card("Std Dev", f"{feat_std:.4f}", "Spread of activations")
                with s5:
                    metric_card("Latency", f"{tr_latency:.1f} ms", "Inference time")

                s6, s7, s8 = st.columns(3)
                with s6:
                    metric_card("L2 Norm", f"{l2_norm:.3f}", "Embedding magnitude")
                with s7:
                    metric_card("Sparsity", f"{sparsity:.1f}%", "Near-zero activations")
                with s8:
                    metric_card("Token Variance", f"{token_var:.4f}", "Avg. variance across patch tokens")

                st.markdown('<div class="section-title">256-D Feature Vector</div>', unsafe_allow_html=True)
                st.dataframe(feature_vector.reshape(1, -1), use_container_width=True)

                st.line_chart(feature_vector.reshape(-1))
                st.caption("Feature activation profile across the 256 embedding dimensions.")

                st.caption(f"Saved to: {npy_path}")

                log_performance("CCT Transformer", {
                    "feature_dim": int(feature_vector.shape[-1]),
                    "l2_norm": l2_norm,
                    "sparsity_pct": sparsity,
                    "std_dev": feat_std,
                    "latency_ms": tr_latency
                })

            except Exception as e:
                st.error("Transformer feature extraction failed.")
                st.exception(e)


# ============================================================
# PERFORMANCE DASHBOARD TAB
# ============================================================

with tab4:
    st.header("📊 Performance Dashboard")
    st.write(
        "A consolidated, run-by-run comparison of every model evaluated in "
        "this session. Run the Autoencoder, VAE, and Transformer tabs above "
        "to populate this dashboard."
    )

    log = st.session_state.get("performance_log", [])

    if not log:
        st.info("No runs logged yet. Generate a result in any tab to see metrics here.")
    else:
        df = pd.DataFrame(log)

        st.markdown('<div class="section-title">Run History</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

        recon_df = df[df["model"].isin(["Autoencoder", "VAE (Reconstruction)"])].copy()

        if not recon_df.empty:
            st.markdown('<div class="section-title">Reconstruction Quality Comparison</div>', unsafe_allow_html=True)

            latest = recon_df.sort_values("timestamp").groupby("model").tail(1).set_index("model")

            colA, colB = st.columns(2)
            with colA:
                if "psnr" in latest.columns:
                    st.bar_chart(latest["psnr"])
                    st.caption("PSNR by model (higher = better fidelity)")
            with colB:
                if "ssim" in latest.columns:
                    st.bar_chart(latest["ssim"])
                    st.caption("SSIM by model (closer to 1 = more structurally similar)")

            colC, colD = st.columns(2)
            with colC:
                if "mse" in latest.columns:
                    st.bar_chart(latest["mse"])
                    st.caption("MSE by model (lower = better)")
            with colD:
                if "latency_ms" in latest.columns:
                    st.bar_chart(latest["latency_ms"])
                    st.caption("Inference latency (ms) by model")

            best_model = latest["psnr"].idxmax() if "psnr" in latest.columns else None
            if best_model:
                st.markdown(
                    f'<span class="status-pill status-good">Best reconstruction quality this session: '
                    f'{best_model} ({latest.loc[best_model, "psnr"]:.2f} dB PSNR)</span>',
                    unsafe_allow_html=True
                )

        transformer_df = df[df["model"] == "CCT Transformer"]
        if not transformer_df.empty:
            st.markdown('<div class="section-title">Transformer Feature Runs</div>', unsafe_allow_html=True)
            st.dataframe(
                transformer_df[["timestamp", "feature_dim", "l2_norm", "sparsity_pct", "std_dev", "latency_ms"]],
                use_container_width=True
            )

        with st.expander("ℹ️ What do these metrics mean?"):
            st.markdown(
                """
                - **MSE (Mean Squared Error)** — average squared pixel-wise
                  difference between original and reconstructed image.
                  Lower values indicate a closer reconstruction.
                - **MAE (Mean Absolute Error)** — average absolute pixel-wise
                  difference; less sensitive to outliers than MSE.
                - **PSNR (Peak Signal-to-Noise Ratio, dB)** — standard
                  image-fidelity metric. Roughly: 30+ dB is excellent,
                  20–30 dB is moderate, below 20 dB indicates visible
                  degradation.
                - **SSIM (Structural Similarity Index)** — compares
                  luminance, contrast, and structure between images;
                  ranges from -1 to 1, where 1 means identical.
                - **KL Divergence** — for the VAE, measures how far the
                  learned latent distribution is from the standard normal
                  prior; very high values can indicate posterior collapse
                  risk or under-regularization.
                - **Latency (ms)** — wall-clock inference time for a single
                  forward pass on the current hardware.
                - **Feature L2 Norm / Sparsity / Std Dev** — quality
                  indicators for the Transformer's embedding: overall
                  magnitude, the fraction of near-zero activations, and
                  how spread out the activations are.
                """
            )


# ============================================================
# MODEL INFORMATION TAB
# ============================================================

with tab5:
    st.header("Model Information")

    st.subheader("Autoencoder")
    try:
        st.write("Input:", autoencoder.input_shape)
        st.write("Output:", autoencoder.output_shape)
        st.write("Parameters:", f"{autoencoder.count_params():,}")
    except Exception:
        st.warning("Autoencoder information unavailable.")

    st.divider()

    st.subheader("VAE Encoder")
    st.write("Input:", encoder.input_shape)
    st.write("Outputs:", [str(x.shape) for x in encoder.outputs])
    st.write("Parameters:", f"{encoder.count_params():,}")

    st.divider()

    st.subheader("VAE Decoder")
    st.write("Inputs:", [str(x.shape) for x in decoder.inputs])
    st.write("Output:", decoder.output_shape)
    st.write("Parameters:", f"{decoder.count_params():,}")

    st.divider()

    st.subheader("CCT Transformer")
    st.write("Model:", transformer.name)
    st.write("Input:", transformer.input_shape)
    st.write("Output:", transformer.output_shape)
    st.write("Parameters:", f"{transformer.count_params():,}")

    st.warning(
        "The saved Transformer classifier has 14 output classes, while "
        "your current classes.csv contains 8 classes. Therefore this GUI "
        "uses the Transformer primarily for its verified 256-D feature "
        "extraction rather than displaying an unverified class mapping."
    )

    st.divider()

    st.subheader("Parameter Comparison")
    try:
        param_df = pd.DataFrame({
            "Model": ["Autoencoder", "VAE Encoder", "VAE Decoder", "CCT Transformer"],
            "Parameters": [
                autoencoder.count_params(),
                encoder.count_params(),
                decoder.count_params(),
                transformer.count_params(),
            ]
        }).set_index("Model")
        st.bar_chart(param_df)
    except Exception:
        st.caption("Parameter comparison unavailable.")


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption("Warli Generative AI • Autoencoder • VAE • CCT Transformer • Performance Analytics")