import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import matplotlib.pyplot as plt

# =========================================================
# CUSTOM TRANSFORMER LAYERS
# =========================================================

from transformer_layers import (
    PatchExtractor,
    PatchEmbedding,
    TransformerBlock,
    patches_to_image
)

from vae_layers import Sampling


# =========================================================
# CONFIGURATION
# =========================================================

IMAGE_SIZE = 256

AE_MODEL_PATH = "models/warli_autoencoder.keras"
VAE_ENCODER_PATH = "models/encoder_warli_skip.keras"
VAE_DECODER_PATH = "models/decoder_warli_skip.keras"
TRANSFORMER_V2_PATH = "models/warli_transformer_v2.keras"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Warli Art AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# MODEL LOADING  (must come before anything that calls them)
# ============================================================

@st.cache_resource
def load_ae():
    autoencoder = tf.keras.models.load_model(AE_MODEL_PATH, compile=False)
    return autoencoder


@st.cache_resource
def load_vae():
    custom_objects = {
        "Sampling": Sampling,
        "Custom>Sampling": Sampling
    }

    if not os.path.exists(VAE_ENCODER_PATH):
        raise FileNotFoundError(f"VAE encoder not found:\n{VAE_ENCODER_PATH}")

    if not os.path.exists(VAE_DECODER_PATH):
        raise FileNotFoundError(f"VAE decoder not found:\n{VAE_DECODER_PATH}")

    encoder = tf.keras.models.load_model(
        VAE_ENCODER_PATH, custom_objects=custom_objects, compile=False
    )
    decoder = tf.keras.models.load_model(
        VAE_DECODER_PATH, custom_objects=custom_objects, compile=False
    )
    return encoder, decoder


@st.cache_resource
def load_transformer_v2():
    if not os.path.exists(TRANSFORMER_V2_PATH):
        raise FileNotFoundError(f"Transformer V2 model not found:\n{TRANSFORMER_V2_PATH}")

    custom_objects = {
        "PatchExtractor": PatchExtractor,
        "PatchEmbedding": PatchEmbedding,
        "TransformerBlock": TransformerBlock,
        "patches_to_image": patches_to_image
    }

    transformer = tf.keras.models.load_model(
        TRANSFORMER_V2_PATH, custom_objects=custom_objects, compile=False
    )
    return transformer


def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    image = np.array(image, dtype=np.float32)
    image = image / 255.0
    return image


# ============================================================
# SHARED RECONSTRUCTION + METRICS HELPERS
# (used by both the Reconstruction tab and the Comparison tab
#  so every model is run through the exact same code path)
# ============================================================

def run_model(model_choice, x_batch):
    """Runs the chosen model on a preprocessed batch and returns
    the clipped reconstruction plus latent vector (Skip-VAE only)."""

    latent = None

    if model_choice == "Autoencoder":
        model = load_ae()
        reconstruction = model(x_batch, training=False).numpy()[0]

    elif model_choice == "Transformer V2":
        model = load_transformer_v2()
        reconstruction = model(x_batch, training=False).numpy()[0]

    elif model_choice == "Skip-VAE":
        encoder, decoder = load_vae()

        encoder_outputs = encoder(
            {"encoder_input": x_batch},
            training=False
        )

        z_mean = encoder_outputs[0]
        z = z_mean

        s1 = encoder_outputs[3]
        s2 = encoder_outputs[4]
        s3 = encoder_outputs[5]
        s4 = encoder_outputs[6]

        reconstruction = decoder([z, s1, s2, s3, s4], training=False).numpy()[0]
        latent = z.numpy()[0]

    else:
        raise ValueError(f"Unknown model choice: {model_choice}")

    reconstruction = np.clip(reconstruction, 0.0, 1.0)
    return reconstruction, latent


def compute_metrics(x, x_batch, reconstruction):
    """Computes MSE, MAE, SSIM and PSNR for a reconstruction."""

    mse = float(np.mean(np.square(x - reconstruction)))
    mae = float(np.mean(np.abs(x - reconstruction)))

    recon_batch = tf.convert_to_tensor(np.expand_dims(reconstruction, axis=0))
    x_tensor = tf.convert_to_tensor(x_batch)

    ssim = float(tf.image.ssim(x_tensor, recon_batch, max_val=1.0)[0].numpy())
    psnr = float(tf.image.psnr(x_tensor, recon_batch, max_val=1.0)[0].numpy())

    return mse, mae, ssim, psnr


# ============================================================
# WARLI ART COLOR THEME
# ============================================================

st.markdown("""
<style>

    .stApp {
        background-color: #F5E8D2;
        color: #3B2418;
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    section[data-testid="stSidebar"] {
        background-color: #3B2418;
        border-right: 3px solid #8B5A2B;
    }

    section[data-testid="stSidebar"] * {
        color: #FFF7E8 !important;
    }

    .warli-header {
        background: linear-gradient(135deg, #4A2818, #6B3A20);
        padding: 28px 35px;
        border-radius: 18px;
        margin-bottom: 25px;
        border-left: 7px solid #D49A3A;
        border-bottom: 5px solid #8B5A2B;
        box-shadow: 0 8px 20px rgba(59,36,24,0.25);
    }

    .warli-title {
        color: #FFF7E8;
        font-size: 38px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    .warli-subtitle {
        color: #EACB9A;
        font-size: 17px;
        letter-spacing: 0.5px;
    }

    .section-title {
        color: #4A2818;
        font-size: 23px;
        font-weight: 750;
        margin-top: 25px;
        margin-bottom: 14px;
        border-left: 5px solid #B66A2C;
        padding-left: 12px;
    }

    .dashboard-card {
        background-color: #FFF8EC;
        padding: 22px;
        border-radius: 15px;
        border: 1px solid #DFC39C;
        border-left: 6px solid #9A6232;
        box-shadow: 0 5px 14px rgba(70,45,25,0.12);
        min-height: 125px;
    }

    .card-label {
        color: #795333;
        font-size: 14px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .card-value {
        color: #3B2418;
        font-size: 27px;
        font-weight: 800;
        margin-top: 12px;
    }

    .card-description {
        color: #795333;
        font-size: 13px;
        margin-top: 5px;
    }

    .model-card {
        background-color: #FFF8EC;
        padding: 20px;
        border-radius: 14px;
        border-top: 5px solid #B66A2C;
        box-shadow: 0 5px 15px rgba(70,45,25,0.12);
        min-height: 145px;
    }

    .model-name {
        color: #4A2818;
        font-size: 19px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .model-description {
        color: #6B4A31;
        font-size: 14px;
        line-height: 1.6;
    }

    .image-card {
        background-color: #FFF8EC;
        padding: 12px;
        border-radius: 15px;
        border: 1px solid #DFC39C;
        box-shadow: 0 5px 15px rgba(70,45,25,0.12);
    }

    .image-label {
        color: #4A2818;
        font-size: 14px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 8px;
        text-align: center;
    }

    .info-box {
        background-color: #FFF8EC;
        padding: 20px 24px;
        border-radius: 14px;
        border-left: 6px solid #D49A3A;
        box-shadow: 0 5px 14px rgba(70,45,25,0.12);
        color: #4A2818;
        font-size: 14px;
        line-height: 1.7;
    }

    .metric-box {
        background-color: #FFF8EC;
        padding: 22px;
        border-radius: 15px;
        border-left: 6px solid #B66A2C;
        box-shadow: 0 5px 14px rgba(70,45,25,0.12);
    }

    .warli-footer {
        background-color: #3B2418;
        padding: 25px;
        margin-top: 45px;
        border-radius: 15px;
        text-align: center;
        color: #F5E8D2;
        border-top: 5px solid #B66A2C;
    }

    .footer-title {
        color: #FFF7E8;
        font-size: 19px;
        font-weight: 750;
    }

    .footer-text {
        color: #DDBF91;
        font-size: 13px;
        margin-top: 8px;
    }

    .stButton > button {
        background-color: #7A4325;
        color: white;
        border-radius: 9px;
        border: none;
        padding: 10px 22px;
        font-weight: 700;
    }

    .stButton > button:hover {
        background-color: #A45D2E;
        color: white;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: #FFF8EC;
        border-radius: 10px 10px 0 0;
        padding: 8px 18px;
        color: #4A2818;
        font-weight: 700;
    }

    .stTabs [aria-selected="true"] {
        background-color: #B66A2C !important;
        color: #FFF7E8 !important;
    }

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="warli-header">
    <div class="warli-title">🎨 WARLI ART AI</div>
    <div class="warli-subtitle">
        Intelligent Warli Painting Reconstruction &nbsp;|&nbsp;
        Deep Learning Performance Analysis
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown("## 🎨 Model Selection")

model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["Autoencoder", "Skip-VAE", "Transformer V2"]
)

st.sidebar.markdown("## 📁 Upload Image")

uploaded_file = st.sidebar.file_uploader(
    "Upload a Warli painting",
    type=["jpg", "jpeg", "png"]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    **Warli Art AI**

    Image Reconstruction System

    Models:
    - Convolutional Autoencoder
    - Skip-VAE
    - Transformer V2
    """
)


# ============================================================
# MODEL INFO (used in both tabs)
# ============================================================

model_info = {
    "Autoencoder": (
        "🔵 Convolutional Skip Autoencoder",
        "Learns compact image representations and reconstructs "
        "the original Warli painting using encoder-decoder layers."
    ),
    "Skip-VAE": (
        "🟣 Skip-VAE",
        "Learns a probabilistic latent representation while "
        "preserving spatial information through skip connections."
    ),
    "Transformer V2": (
        "🟠 Transformer V2",
        "Uses patch extraction, positional embeddings and "
        "multi-head self-attention to model global image structure."
    )
}


# ============================================================
# TABS
# ============================================================

tab_overview, tab_reconstruction, tab_comparison = st.tabs(
    ["🏠 Overview", "🔬 Reconstruction", "📊 Model Comparison"]
)


# ------------------------------------------------------------
# OVERVIEW TAB
# ------------------------------------------------------------

with tab_overview:

    st.markdown('<div class="section-title">📊 Dashboard Overview</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown("""
        <div class="dashboard-card">
            <div class="card-label">Image Size</div>
            <div class="card-value">256 × 256</div>
            <div class="card-description">Standard input resolution</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="dashboard-card">
            <div class="card-label">Models</div>
            <div class="card-value">3</div>
            <div class="card-description">Deep learning models</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="dashboard-card">
            <div class="card-label">Input Channels</div>
            <div class="card-value">RGB</div>
            <div class="card-description">3-channel color image</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown("""
        <div class="dashboard-card">
            <div class="card-label">Task</div>
            <div class="card-value">Reconstruction</div>
            <div class="card-description">Image restoration</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">🧠 Deep Learning Models</div>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    for col, key in zip((m1, m2, m3), model_info.keys()):
        name, desc = model_info[key]
        with col:
            st.markdown(f"""
            <div class="model-card">
                <div class="model-name">{name}</div>
                <div class="model-description">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    if uploaded_file is None:
        st.markdown('<div class="section-title">🖼️ Getting Started</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
            <b>Ready for Reconstruction</b><br><br>
            Upload a Warli painting from the sidebar, then switch to the
            <b>Reconstruction</b> tab to run the selected model and view
            performance graphs.
        </div>
        """, unsafe_allow_html=True)


# ------------------------------------------------------------
# RECONSTRUCTION TAB
# ------------------------------------------------------------

with tab_reconstruction:

    st.markdown(
        f'<div class="section-title">Selected Model — {model_info[model_choice][0]}</div>',
        unsafe_allow_html=True
    )
    st.markdown(f"""
    <div class="model-card">
        <div class="model-description">{model_info[model_choice][1]}</div>
    </div>
    """, unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("Please upload a Warli painting image from the sidebar to run reconstruction.")

    else:
        image = Image.open(uploaded_file)
        x = preprocess_image(image)
        x_batch = np.expand_dims(x, axis=0)

        # -----------------------------------------------
        # INPUT IMAGE ANALYSIS
        # -----------------------------------------------

        st.markdown('<div class="section-title">🖼️ Input Image Analysis</div>', unsafe_allow_html=True)

        orig_w, orig_h = image.size
        info1, info2, info3 = st.columns(3)

        with info1:
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="card-label">Original Width</div>
                <div class="card-value">{orig_w} px</div>
            </div>
            """, unsafe_allow_html=True)

        with info2:
            st.markdown(f"""
            <div class="dashboard-card">
                <div class="card-label">Original Height</div>
                <div class="card-value">{orig_h} px</div>
            </div>
            """, unsafe_allow_html=True)

        with info3:
            st.markdown("""
            <div class="dashboard-card">
                <div class="card-label">Color Mode</div>
                <div class="card-value">RGB</div>
            </div>
            """, unsafe_allow_html=True)

        # -----------------------------------------------
        # RECONSTRUCTION
        # -----------------------------------------------

        st.markdown('<div class="section-title">🔬 AI Reconstruction</div>', unsafe_allow_html=True)

        try:
            reconstruction, latent = run_model(model_choice, x_batch)
            mse, mae, ssim, psnr = compute_metrics(x, x_batch, reconstruction)

            # -------------------------------------------
            # IMAGE DISPLAY
            # -------------------------------------------

            col1, col2 = st.columns(2)

            with col1:
                st.markdown('<div class="image-label">ORIGINAL WARLI PAINTING</div>', unsafe_allow_html=True)
                st.markdown('<div class="image-card">', unsafe_allow_html=True)
                st.image(image, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                st.markdown('<div class="image-label">AI RECONSTRUCTION</div>', unsafe_allow_html=True)
                st.markdown('<div class="image-card">', unsafe_allow_html=True)
                st.image(reconstruction, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # -------------------------------------------
            # PERFORMANCE METRICS
            # -------------------------------------------

            st.markdown('<div class="section-title">📊 Reconstruction Performance</div>', unsafe_allow_html=True)

            pm1, pm2, pm3, pm4 = st.columns(4)

            with pm1:
                st.metric("MSE ↓", f"{mse:.6f}")
            with pm2:
                st.metric("MAE ↓", f"{mae:.6f}")
            with pm3:
                st.metric("SSIM ↑", f"{ssim:.4f}")
            with pm4:
                st.metric("PSNR ↑", f"{psnr:.2f} dB")

            if model_choice == "Skip-VAE" and latent is not None:
                st.caption(f"Latent shape: {latent.shape}")

            st.markdown("""
            <div class="info-box">
            <b>📌 Metric Interpretation</b><br><br>
            <b>MSE</b> measures the average squared pixel reconstruction error.
            Lower values indicate better reconstruction quality.<br><br>
            <b>MAE</b> measures the average absolute difference between original
            and reconstructed pixels. Lower is better.<br><br>
            <b>SSIM</b> measures structural similarity between the original and
            reconstructed painting. Values closer to 1 indicate stronger
            structural preservation.<br><br>
            <b>PSNR</b> (Peak Signal-to-Noise Ratio, in dB) measures overall
            reconstruction fidelity. Higher values indicate a cleaner, more
            accurate reconstruction.
            </div>
            """, unsafe_allow_html=True)

            # -------------------------------------------
            # ERROR DISTRIBUTION GRAPH
            # -------------------------------------------

            st.markdown('<div class="section-title">📈 Reconstruction Error Analysis</div>', unsafe_allow_html=True)

            error_map = np.mean(np.abs(x - reconstruction), axis=2)

            plt.style.use("default")

            fig, ax = plt.subplots(figsize=(10, 4))
            fig.patch.set_facecolor("#FFF8EC")
            ax.set_facecolor("#FFF8EC")
            ax.hist(error_map.flatten(), bins=50, color="#B66A2C", edgecolor="#4A2818")
            ax.set_title("Pixel Reconstruction Error Distribution", color="#3B2418")
            ax.set_xlabel("Absolute Pixel Error", color="#3B2418")
            ax.set_ylabel("Frequency", color="#3B2418")
            ax.tick_params(colors="#3B2418")
            ax.grid(alpha=0.2)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            # -------------------------------------------
            # ERROR HEATMAP
            # -------------------------------------------

            st.markdown('<div class="section-title">🔥 Reconstruction Error Heatmap</div>', unsafe_allow_html=True)

            fig2, ax2 = plt.subplots(figsize=(8, 6))
            fig2.patch.set_facecolor("#FFF8EC")
            im = ax2.imshow(error_map, cmap="inferno")
            ax2.set_title("Pixel-Level Reconstruction Error", color="#3B2418")
            ax2.axis("off")
            cbar = fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
            cbar.ax.yaxis.set_tick_params(color="#3B2418")
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

            # -------------------------------------------
            # METRIC BAR GRAPH
            # -------------------------------------------

            st.markdown('<div class="section-title">📊 Current Model Performance</div>', unsafe_allow_html=True)

            fig3, ax3 = plt.subplots(figsize=(8, 4))
            fig3.patch.set_facecolor("#FFF8EC")
            ax3.set_facecolor("#FFF8EC")
            metric_names = ["MSE", "MAE", "SSIM"]
            metric_values = [mse, mae, ssim]
            ax3.bar(metric_names, metric_values, color=["#B66A2C", "#9A6232", "#D49A3A"])
            ax3.set_title(f"{model_choice} Performance Metrics", color="#3B2418")
            ax3.set_ylabel("Metric Value", color="#3B2418")
            ax3.tick_params(colors="#3B2418")
            ax3.grid(axis="y", alpha=0.2)
            st.pyplot(fig3, use_container_width=True)
            plt.close(fig3)

        except Exception as e:
            st.error(f"{model_choice} reconstruction failed.")
            st.exception(e)


# ------------------------------------------------------------
# MODEL COMPARISON TAB
# ------------------------------------------------------------

with tab_comparison:

    st.markdown('<div class="section-title">📊 Model Comparison</div>', unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("Upload a Warli painting from the sidebar to compare all three models on it.")

    else:
        st.markdown("""
        <div class="info-box">
            Runs <b>Autoencoder</b>, <b>Skip-VAE</b>, and <b>Transformer V2</b>
            on the uploaded image and compares MSE, MAE, SSIM, and PSNR side by side.
        </div>
        """, unsafe_allow_html=True)

        run_comparison = st.button("▶️ Run Comparison Across All Models")

        cache_key = f"{uploaded_file.file_id}" if hasattr(uploaded_file, "file_id") else uploaded_file.name

        if run_comparison or st.session_state.get("comparison_cache_key") == cache_key:

            image = Image.open(uploaded_file)
            x = preprocess_image(image)
            x_batch = np.expand_dims(x, axis=0)

            if run_comparison or st.session_state.get("comparison_cache_key") != cache_key:
                results = {}
                errors = {}

                with st.spinner("Running all three models..."):
                    for name in ["Autoencoder", "Skip-VAE", "Transformer V2"]:
                        try:
                            reconstruction, _ = run_model(name, x_batch)
                            mse, mae, ssim, psnr = compute_metrics(x, x_batch, reconstruction)
                            results[name] = {
                                "reconstruction": reconstruction,
                                "mse": mse,
                                "mae": mae,
                                "ssim": ssim,
                                "psnr": psnr
                            }
                        except Exception as e:
                            errors[name] = str(e)

                st.session_state["comparison_results"] = results
                st.session_state["comparison_errors"] = errors
                st.session_state["comparison_cache_key"] = cache_key

            results = st.session_state.get("comparison_results", {})
            errors = st.session_state.get("comparison_errors", {})

            for name, err in errors.items():
                st.warning(f"{name} could not be run: {err}")

            if results:

                # -----------------------------------------------
                # RECONSTRUCTED IMAGES SIDE BY SIDE
                # -----------------------------------------------

                st.markdown('<div class="section-title">🖼️ Reconstructions Side by Side</div>', unsafe_allow_html=True)

                img_cols = st.columns(len(results) + 1)

                with img_cols[0]:
                    st.markdown('<div class="image-label">ORIGINAL</div>', unsafe_allow_html=True)
                    st.markdown('<div class="image-card">', unsafe_allow_html=True)
                    st.image(image, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                for col, name in zip(img_cols[1:], results.keys()):
                    with col:
                        st.markdown(f'<div class="image-label">{name.upper()}</div>', unsafe_allow_html=True)
                        st.markdown('<div class="image-card">', unsafe_allow_html=True)
                        st.image(results[name]["reconstruction"], use_container_width=True)
                        st.markdown('</div>', unsafe_allow_html=True)

                # -----------------------------------------------
                # METRICS TABLE
                # -----------------------------------------------

                st.markdown('<div class="section-title">📋 Metrics Table</div>', unsafe_allow_html=True)

                table_rows = []
                for name, r in results.items():
                    table_rows.append({
                        "Model": name,
                        "MSE ↓": round(r["mse"], 6),
                        "MAE ↓": round(r["mae"], 6),
                        "SSIM ↑": round(r["ssim"], 4),
                        "PSNR (dB) ↑": round(r["psnr"], 2)
                    })

                st.dataframe(table_rows, use_container_width=True, hide_index=True)

                # -----------------------------------------------
                # BEST MODEL CALLOUTS
                # -----------------------------------------------

                best_mse = min(results, key=lambda n: results[n]["mse"])
                best_mae = min(results, key=lambda n: results[n]["mae"])
                best_ssim = max(results, key=lambda n: results[n]["ssim"])
                best_psnr = max(results, key=lambda n: results[n]["psnr"])

                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    st.markdown(f"""
                    <div class="dashboard-card">
                        <div class="card-label">Best MSE</div>
                        <div class="card-value" style="font-size:20px;">{best_mse}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with b2:
                    st.markdown(f"""
                    <div class="dashboard-card">
                        <div class="card-label">Best MAE</div>
                        <div class="card-value" style="font-size:20px;">{best_mae}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with b3:
                    st.markdown(f"""
                    <div class="dashboard-card">
                        <div class="card-label">Best SSIM</div>
                        <div class="card-value" style="font-size:20px;">{best_ssim}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with b4:
                    st.markdown(f"""
                    <div class="dashboard-card">
                        <div class="card-label">Best PSNR</div>
                        <div class="card-value" style="font-size:20px;">{best_psnr}</div>
                    </div>
                    """, unsafe_allow_html=True)

                # -----------------------------------------------
                # PER-METRIC COMPARISON BAR CHARTS
                # -----------------------------------------------

                st.markdown('<div class="section-title">📈 Metric Comparison Charts</div>', unsafe_allow_html=True)

                model_names = list(results.keys())
                bar_colors = ["#B66A2C", "#9A6232", "#D49A3A"][:len(model_names)]

                plt.style.use("default")

                def comparison_bar(values, title, ylabel, higher_is_better):
                    fig, ax = plt.subplots(figsize=(7, 3.5))
                    fig.patch.set_facecolor("#FFF8EC")
                    ax.set_facecolor("#FFF8EC")
                    bars = ax.bar(model_names, values, color=bar_colors, edgecolor="#4A2818")
                    best_idx = int(np.argmax(values)) if higher_is_better else int(np.argmin(values))
                    bars[best_idx].set_edgecolor("#3B2418")
                    bars[best_idx].set_linewidth(2.5)
                    ax.set_title(title, color="#3B2418")
                    ax.set_ylabel(ylabel, color="#3B2418")
                    ax.tick_params(colors="#3B2418")
                    ax.grid(axis="y", alpha=0.2)
                    return fig

                cmp1, cmp2 = st.columns(2)

                with cmp1:
                    mse_values = [results[n]["mse"] for n in model_names]
                    fig_mse = comparison_bar(mse_values, "MSE Comparison (lower is better)", "MSE", higher_is_better=False)
                    st.pyplot(fig_mse, use_container_width=True)
                    plt.close(fig_mse)

                with cmp2:
                    mae_values = [results[n]["mae"] for n in model_names]
                    fig_mae = comparison_bar(mae_values, "MAE Comparison (lower is better)", "MAE", higher_is_better=False)
                    st.pyplot(fig_mae, use_container_width=True)
                    plt.close(fig_mae)

                cmp3, cmp4 = st.columns(2)

                with cmp3:
                    ssim_values = [results[n]["ssim"] for n in model_names]
                    fig_ssim = comparison_bar(ssim_values, "SSIM Comparison (higher is better)", "SSIM", higher_is_better=True)
                    st.pyplot(fig_ssim, use_container_width=True)
                    plt.close(fig_ssim)

                with cmp4:
                    psnr_values = [results[n]["psnr"] for n in model_names]
                    fig_psnr = comparison_bar(psnr_values, "PSNR Comparison (higher is better)", "PSNR (dB)", higher_is_better=True)
                    st.pyplot(fig_psnr, use_container_width=True)
                    plt.close(fig_psnr)


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="warli-footer">
    <div class="footer-title">🎨 WARLI ART AI</div>
    <div class="footer-text">AI-Based Warli Painting Reconstruction System</div>
    <div class="footer-text">Autoencoder &nbsp;•&nbsp; Skip-VAE &nbsp;•&nbsp; Transformer V2</div>
    <div class="footer-text">Deep Learning &nbsp;|&nbsp; Computer Vision &nbsp;|&nbsp; Image Reconstruction</div>
    <div class="footer-text">© 2026 Warli Art AI Project</div>
</div>
""", unsafe_allow_html=True)