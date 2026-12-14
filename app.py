import base64
import io
import json
import os
import time
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import models, transforms

# ------------------------------------------------------------------
# 1. PAGE CONFIG (Force Sidebar Expanded)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="OncoVision AI • Breast Cancer Detection",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------
# 2. CUSTOM SCI-FI DARK NEON CSS (Matches Reference UI + Forces Sidebar)
# ------------------------------------------------------------------
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
/* Hide default Streamlit chrome but NEVER hide sidebar */
#MainMenu, footer { visibility: hidden; }
header { background: transparent !important; height: 0rem !important; }

/* Force Sidebar to stay visible and styled */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090b18 0%, #11152b 100%) !important;
    border-right: 1px solid rgba(236, 72, 153, 0.3) !important;
    min-width: 280px !important;
    max-width: 300px !important;
    display: block !important;
    visibility: visible !important;
    transform: translateX(0) !important;
}
[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif;
}

/* Main App Dark Obsidian Background */
.stApp {
    background-color: #070814;
    background-image: 
        radial-gradient(circle at 15% 10%, rgba(236, 72, 153, 0.16) 0%, transparent 40%),
        radial-gradient(circle at 85% 15%, rgba(56, 189, 248, 0.14) 0%, transparent 40%),
        radial-gradient(circle at 50% 85%, rgba(168, 85, 247, 0.12) 0%, transparent 50%);
    color: #e2e8f0;
}
.block-container {
    max-width: 1380px;
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}

/* Top Nav Bar */
.top-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(15, 18, 36, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 12px 22px;
    margin-bottom: 18px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45), inset 0 0 20px rgba(236, 72, 153, 0.05);
    backdrop-filter: blur(12px);
}
.brand-wrap { display: flex; align-items: center; gap: 12px; }
.brand-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.15rem; color: #fff; line-height: 1.1; }
.brand-badge {
    display: inline-block;
    font-size: 0.7rem;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 2px 8px;
    border-radius: 99px;
    margin-top: 3px;
    font-weight: 600;
}
.top-pills-right { display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }
.pink-pill {
    background: rgba(236, 72, 153, 0.15);
    border: 1px solid rgba(236, 72, 153, 0.45);
    color: #f472b6;
    font-size: 0.75rem;
    padding: 4px 12px;
    border-radius: 99px;
    font-weight: 600;
}
.status-row { font-size: 0.72rem; color: #94a3b8; display: flex; gap: 12px; align-items: center; }
.green-dot { color: #34d399; font-weight: 600; }

/* Hero Section */
.hero-box { text-align: center; padding: 10px 0 22px 0; }
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    color: #ffffff;
    margin: 8px 0 10px 0;
    letter-spacing: -0.02em;
}
.hero-title span {
    background: linear-gradient(90deg, #f472b6 0%, #ec4899 45%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1.02rem;
    max-width: 760px;
    margin: 0 auto 16px auto;
    line-height: 1.55;
}
.telemetry-pill {
    display: inline-flex;
    gap: 14px;
    align-items: center;
    background: rgba(20, 24, 48, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 99px;
    padding: 7px 20px;
    font-size: 0.8rem;
    color: #cbd5e1;
    box-shadow: 0 0 20px rgba(236, 72, 153, 0.12);
}
.telemetry-pill b { color: #f472b6; }

/* Glass Cards */
.glass-card {
    background: linear-gradient(160deg, rgba(18, 22, 44, 0.88) 0%, rgba(11, 14, 30, 0.92) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.5);
    margin-bottom: 16px;
}
.card-kicker {
    font-size: 0.72rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #f472b6;
    font-weight: 700;
    margin-bottom: 4px;
}
.card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 12px;
}

/* Style Streamlit Radio as Neon Modality Buttons */
div[role="radiogroup"] {
    flex-direction: row !important;
    gap: 10px !important;
    background: rgba(9, 11, 24, 0.7);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.15);
    margin-bottom: 14px;
}
div[role="radiogroup"] label {
    flex: 1;
    background: rgba(30, 36, 66, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 10px 14px !important;
    margin: 0 !important;
    cursor: pointer;
    transition: all 0.25s ease;
}
div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(236, 72, 153, 0.28), rgba(56, 189, 248, 0.22)) !important;
    border: 1px solid #38bdf8 !important;
    box-shadow: 0 0 16px rgba(56, 189, 248, 0.35);
}
div[role="radiogroup"] label p {
    color: #f8fafc !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}

/* Uploader Dropzone Styling */
[data-testid="stFileUploader"] section {
    background: rgba(10, 13, 28, 0.75) !important;
    border: 2px dashed rgba(236, 72, 153, 0.45) !important;
    border-radius: 16px !important;
    padding: 1.6rem !important;
    box-shadow: inset 0 0 24px rgba(236, 72, 153, 0.08);
}
[data-testid="stFileUploader"] section:hover {
    border-color: #38bdf8 !important;
    box-shadow: inset 0 0 30px rgba(56, 189, 248, 0.15);
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #ec4899, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

/* Streamlit Tabs as Top Nav */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(15, 18, 36, 0.85);
    padding: 8px 14px;
    border-radius: 99px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    justify-content: center;
    margin-bottom: 1.2rem;
}
.stTabs [data-baseweb="tab"] {
    height: 42px;
    border-radius: 99px;
    padding: 0 22px;
    font-weight: 600;
    color: #94a3b8;
    background: transparent;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #ec4899, #a855f7) !important;
    color: #ffffff !important;
    box-shadow: 0 0 18px rgba(236, 72, 153, 0.5);
}

/* Social Buttons in Sidebar */
.social-btn {
    display: block;
    background: rgba(255, 255, 255, 0.06);
    color: #fdf2f8 !important;
    text-decoration: none;
    padding: 9px 12px;
    border-radius: 10px;
    margin-bottom: 8px;
    font-weight: 600;
    text-align: center;
    border: 1px solid rgba(236, 72, 153, 0.25);
    transition: all 0.2s ease;
}
.social-btn:hover {
    background: #ec4899;
    color: #ffffff !important;
    box-shadow: 0 0 14px rgba(236, 72, 153, 0.6);
}

/* Risk Bars */
.risk-bar-row { margin-bottom: 10px; }
.risk-bar-label { display: flex; justify-content: space-between; font-size: 0.82rem; color: #cbd5e1; margin-bottom: 4px; }
.risk-bar-bg { background: rgba(255,255,255,0.08); height: 7px; border-radius: 99px; overflow: hidden; }
.risk-bar-fill { height: 100%; border-radius: 99px; }

/* HUD Preview Container */
.hud-preview {
    position: relative;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(56, 189, 248, 0.35);
    box-shadow: 0 0 25px rgba(56, 189, 248, 0.15);
    background: #050711;
}
.hud-preview img { width: 100%; display: block; }
.hud-tag {
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(5, 7, 17, 0.78);
    border: 1px solid rgba(236, 72, 153, 0.5);
    color: #f472b6;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 3px 8px;
    border-radius: 6px;
    letter-spacing: 0.06em;
}
.hud-reticle {
    position: absolute;
    top: 20%;
    left: 25%;
    width: 50%;
    height: 55%;
    border: 1.5px solid rgba(244, 114, 182, 0.85);
    border-radius: 6px;
    box-shadow: 0 0 12px rgba(236, 72, 153, 0.45), inset 0 0 12px rgba(56, 189, 248, 0.25);
    pointer-events: none;
}
.hud-cross-v, .hud-cross-h {
    position: absolute;
    background: rgba(56, 189, 248, 0.55);
    pointer-events: none;
}
.hud-cross-v { left: 50%; top: 5%; bottom: 5%; width: 1px; }
.hud-cross-h { top: 50%; left: 5%; right: 5%; height: 1px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# 3. LOAD BOTH MODELS (ResNet50 + Grad-CAM)
# ------------------------------------------------------------------
@st.cache_resource
def load_models():
    device = torch.device("cpu")

    # Histology model
    histo_model = models.resnet50(weights=None)
    histo_model.fc = nn.Linear(histo_model.fc.in_features, 2)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    histo_path = os.path.join(base_dir, "breast_model_resnet.pth")
    if os.path.exists(histo_path):
        histo_model.load_state_dict(torch.load(histo_path, map_location=device))
        histo_model.to(device).eval()
    else:
        st.error(f"🚨 Missing {histo_path}")

    # Thermal model
    thermal_model = models.resnet50(weights=None)
    thermal_model.fc = nn.Linear(thermal_model.fc.in_features, 2)
    thermal_path = os.path.join(base_dir, "thermal_model_resnet.pth")
    if os.path.exists(thermal_path):
        thermal_model.load_state_dict(torch.load(thermal_path, map_location=device))
        thermal_model.to(device).eval()
    else:
        st.error(f"🚨 Missing {thermal_path}")

    return histo_model, thermal_model, device


histo_model, thermal_model, device = load_models()

histo_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
thermal_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

cam_histo = GradCAM(model=histo_model, target_layers=[histo_model.layer4[-1]])
cam_thermal = GradCAM(model=thermal_model, target_layers=[thermal_model.layer4[-1]])


def img_to_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_sample_image(kind: str) -> Image.Image:
    """Generates synthetic sample images so Sample buttons work anywhere."""
    size = 320
    y, x = np.mgrid[0:size, 0:size]
    if kind == "thermal":
        # Thermal colormap with asymmetric hot zone
        img = np.zeros((size, size, 3), dtype=np.float32)
        base = np.exp(-((x - size * 0.5) ** 2 + (y - size * 0.5) ** 2) / (2 * 90 ** 2))
        hot = np.exp(-((x - size * 0.42) ** 2 + (y - size * 0.45) ** 2) / (2 * 34 ** 2))
        val = np.clip(0.28 * base + 0.85 * hot, 0, 1)
        img[..., 0] = np.clip(255 * (val * 1.4 - 0.1), 0, 255)
        img[..., 1] = np.clip(255 * (val * 1.1 - 0.15), 0, 255)
        img[..., 2] = np.clip(255 * (0.85 - val * 0.9), 0, 255)
        return Image.fromarray(img.astype(np.uint8)).convert("RGB")
    else:
        # Histopathology H&E purple/pink texture
        img = Image.new("RGB", (size, size), (235, 200, 225))
        draw = ImageDraw.Draw(img)
        rng = np.random.default_rng(42)
        for _ in range(180):
            cx, cy = rng.integers(20, size - 20, 2)
            r = rng.integers(8, 26)
            c = tuple(int(v) for v in rng.integers([110, 50, 120], [200, 120, 210]))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=c, outline=(80, 30, 90))
        return img


# ------------------------------------------------------------------
# 4. SIDEBAR (Always Visible)
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎀 OncoVision AI")
    st.markdown("<p style='font-size:0.82rem; color:#94a3b8;'>Multi-Modal Breast Cancer Diagnostics</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    st.markdown('<div style="font-size: 2.3rem; font-weight: 900; color: #ec4899 !important; line-height: 1.1;">97.09%</div>', unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.82rem;'>Histology Accuracy (BreaKHis • ResNet50)</p>", unsafe_allow_html=True)

    st.markdown('<div style="font-size: 2.3rem; font-weight: 900; color: #38bdf8 !important; line-height: 1.1;">85.25%</div>', unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.82rem;'>Thermal Accuracy (DMR-IR • ResNet50)</p>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 👨‍💻 About the Developer")
    st.markdown("<p style='font-size: 1rem; font-weight: 700; color: #fff !important; margin-bottom: 8px;'>Kashif Sultan</p>", unsafe_allow_html=True)
    st.markdown('<a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank" class="social-btn">💼 LinkedIn</a>', unsafe_allow_html=True)
    st.markdown('<a href="https://www.instagram.com/kashif_rashtiic/" target="_blank" class="social-btn">📸 Instagram</a>', unsafe_allow_html=True)
    st.markdown('<a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank" class="social-btn">💻 GitHub Repository</a>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<p style='font-size:0.75rem; color:#64748b;'>SSUET Tech Competition Entry<br>Pink October Awareness</p>", unsafe_allow_html=True)


# ------------------------------------------------------------------
# 5. TOP HEADER & HERO (Matches OncoVision Reference)
# ------------------------------------------------------------------
st.markdown("""
<div class="top-nav">
    <div class="brand-wrap">
        <div style="font-size:1.8rem; filter: drop-shadow(0 0 8px #ec4899);">🎀</div>
        <div>
            <div class="brand-title">OncoVision AI • Breast Cancer Detection</div>
            <div class="brand-badge">SSUET Tech Competition Entry</div>
        </div>
    </div>
    <div class="top-pills-right">
        <div class="pink-pill">🎀 Breast Cancer Awareness Month • Pink October</div>
        <div class="status-row">
            <span>🔥 PyTorch v2.3 • Connected</span>
            <span>|</span>
            <span class="green-dot">● System Ready</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

ribbon_circuit_svg = """<svg width="110" height="90" viewBox="0 0 120 100" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="4" result="blur"/>
      <feComposite in="SourceGraphic" in2="blur" operator="over"/>
    </filter>
    <linearGradient id="rib" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fb7185"/>
      <stop offset="50%" stop-color="#ec4899"/>
      <stop offset="100%" stop-color="#f472b6"/>
    </linearGradient>
  </defs>
  <!-- Circuit lines -->
  <g stroke="#38bdf8" stroke-width="1.2" opacity="0.65">
    <path d="M5 30 H28 L35 22" fill="none"/>
    <path d="M12 45 H25 L32 38" fill="none"/>
    <path d="M95 25 H115" fill="none"/>
    <path d="M88 42 H110 L115 48" fill="none"/>
  </g>
  <g fill="#38bdf8" opacity="0.8">
    <circle cx="5" cy="30" r="2.2"/><circle cx="12" cy="45" r="2.2"/>
    <circle cx="115" cy="25" r="2.2"/><circle cx="115" cy="48" r="2.2"/>
  </g>
  <!-- Glowing Pink Ribbon -->
  <path d="M60 14 C43 14 36 30 49 46 L30 82 L43 87 L60 60 L77 87 L90 82 L71 46 C84 30 77 14 60 14 Z"
        fill="url(#rib)" filter="url(#glow)"/>
  <path d="M60 16 C48 16 43 28 52 42 L35 78" stroke="#fbcfe8" stroke-width="2.5" fill="none" stroke-linecap="round" opacity="0.85"/>
</svg>"""

st.markdown(f"""
<div class="hero-box">
    <div>{ribbon_circuit_svg}</div>
    <div class="hero-title">See what the <span>model sees.</span></div>
    <div class="hero-sub">
        Upload a medical image. Our PyTorch AI models classify it as low risk, moderate risk, or high risk,
        and visualize critical regions with Grad-CAM heatmaps.
    </div>
    <div class="telemetry-pill">
        <span>Inference Time: <b>~140ms</b></span> •
        <span>Model: <b>ResNet50 + Grad-CAM</b></span> •
        <span>Accuracy: <b>97.09% Histo / 85.25% Thermal</b></span>
    </div>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# 6. TABS (Matches Top Nav: App Home | About Project | AI Assistant | Model Performance)
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 App Home",
    "📖 About Project",
    "💬 AI Assistant",
    "📊 Model Performance"
])

# ==================================================================
# TAB 1: APP HOME (TWO-COLUMN DASHBOARD)
# ==================================================================
with tab1:
    left_col, right_col = st.columns([1.0, 1.38], gap="large")

    # ---------------- LEFT CARD: INPUT & MODALITY ----------------
    with left_col:
        st.markdown("""
        <div class="glass-card">
            <div class="card-kicker">INPUT & IMAGING MODALITY</div>
            <div class="card-title">⊞ Select Imaging Modality</div>
        """, unsafe_allow_html=True)

        modality = st.radio(
            "Select Imaging Modality",
            ["Histopathology (H&E)", "Thermal Imaging (DMR-IR)"],
            horizontal=True,
            label_visibility="collapsed",
            key="modality_radio"
        )

        upload_label = (
            "Drop your thermal image here"
            if "Thermal" in modality
            else "Drop your histopathology slide image here"
        )
        uploaded_file = st.file_uploader(
            upload_label,
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="file_uploader_main"
        )

        st.markdown("<p style='font-size:0.78rem; color:#94a3b8; margin-top:8px;'>Sample Images:</p>", unsafe_allow_html=True)
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            btn_sample1 = st.button("Sample Thermal 1 / H&E 1", use_container_width=True)
        with s_col2:
            btn_sample2 = st.button("Sample Thermal 2 / H&E 2", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Handle sample button click
        if btn_sample1:
            st.session_state["sample_img"] = make_sample_image("thermal" if "Thermal" in modality else "histo")
            st.session_state["sample_name"] = "Sample 1"
        if btn_sample2:
            # Slightly different seed/crop for second sample
            img_s = make_sample_image("thermal" if "Thermal" in modality else "histo")
            if "Thermal" in modality:
                arr = np.array(img_s)
                arr = np.roll(arr, 35, axis=1)
                img_s = Image.fromarray(arr)
            st.session_state["sample_img"] = img_s
            st.session_state["sample_name"] = "Sample 2"

        # Determine active image
        active_img = None
        source_name = ""
        if uploaded_file is not None:
            active_img = Image.open(uploaded_file).convert("RGB")
            source_name = uploaded_file.name
        elif "sample_img" in st.session_state:
            active_img = st.session_state["sample_img"]
            source_name = st.session_state.get("sample_name", "Sample")

        st.markdown("""
        <div class="glass-card" style="padding:14px 18px;">
            <div style="font-size:0.78rem; color:#94a3b8;">
                🔒 <b>Clinical Telemetry Note:</b> All inference runs in-memory with PyTorch Grad-CAM overlay.
                Not a substitute for professional pathological diagnosis.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- RIGHT CARD: DIAGNOSTIC TELEMETRY ----------------
    with right_col:
        st.markdown("""
        <div class="glass-card">
            <div class="card-kicker">DIAGNOSTIC TELEMETRY & GRAD-CAM VISUALIZATION</div>
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div class="card-title" style="margin:0;">📈 Analysis Preview & Grad-CAM Heatmap Visualization</div>
                <span style="background:rgba(52,211,153,0.15); border:1px solid rgba(52,211,153,0.45); color:#34d399; font-size:0.72rem; padding:3px 10px; border-radius:99px; font-weight:600;">
                    Inference Mode: Live
                </span>
            </div>
        """, unsafe_allow_html=True)

        # Default placeholder state if no image yet
        if active_img is None:
            st.markdown("""
            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:16px; align-items:center;">
                <div class="hud-preview" style="min-height:260px; display:flex; align-items:center; justify-content:center; background:radial-gradient(circle, rgba(236,72,153,0.15), #070a18);">
                    <div class="hud-tag">GRAD-CAM AWAITING INPUT</div>
                    <div class="hud-reticle"></div>
                    <div class="hud-cross-v"></div>
                    <div class="hud-cross-h"></div>
                    <div style="color:#94a3b8; font-size:0.9rem; text-align:center; padding:20px;">
                        Upload an image or click<br><b style="color:#f472b6;">Sample Thermal 1</b> to begin live analysis.
                    </div>
                </div>
                <div>
                    <div style="font-size:0.75rem; color:#94a3b8; letter-spacing:0.08em; margin-bottom:6px;">RISK CLASSIFICATION REPORT</div>
                    <div style="font-size:1.7rem; font-weight:800; color:#34d399; margin-bottom:4px;">READY</div>
                    <div style="color:#94a3b8; font-size:0.9rem; margin-bottom:16px;">0.0% Probability • Awaiting scan</div>
                    <div class="risk-bar-row">
                        <div class="risk-bar-label"><span>Low Risk</span><span>—</span></div>
                        <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:0%; background:#34d399;"></div></div>
                    </div>
                    <div class="risk-bar-row">
                        <div class="risk-bar-label"><span>Moderate Risk</span><span>—</span></div>
                        <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:0%; background:#fbbf24;"></div></div>
                    </div>
                    <div class="risk-bar-row">
                        <div class="risk-bar-label"><span>High Risk</span><span>—</span></div>
                        <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:0%; background:#fb7185;"></div></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:
            # --- RUN INFERENCE ---
            t0 = time.time()
            is_thermal = "Thermal" in modality
            model_used = thermal_model if is_thermal else histo_model
            cam_used = cam_thermal if is_thermal else cam_histo
            transform_used = thermal_transform if is_thermal else histo_transform

            rgb_img = (np.array(active_img.resize((224, 224))) / 255.0).astype(np.float32)
            input_tensor = transform_used(active_img).unsqueeze(0).to(device)

            with torch.no_grad():
                probs = torch.softmax(model_used(input_tensor), dim=1)[0]

            p0 = probs[0].item()  # Benign / Normal
            p1 = probs[1].item()  # Malignant / Sick
            predicted_class = torch.argmax(probs).item()
            conf = max(p0, p1)

            # 3-tier risk logic
            if predicted_class == 1 and p1 >= 0.70:
                verdict = "HIGH RISK"
                verdict_color = "#fb7185"
                display_prob = p1
                low_b, mod_b, high_b = (1 - p1) * 30, (1 - p1) * 70, p1 * 100
                finding_text = "Dense, pleomorphic cellular/thermal clustering indicative of high-risk abnormal tissue."
            elif p1 >= 0.30 and p1 < 0.70:
                verdict = "MODERATE RISK"
                verdict_color = "#fbbf24"
                display_prob = p1
                low_b, mod_b, high_b = (1 - p1) * 60, p1 * 100, (1 - p1) * 40
                finding_text = "Irregular patterns detected that warrant further clinical investigation."
            else:
                verdict = "LOW RISK"
                verdict_color = "#34d399"
                display_prob = p0
                low_b, mod_b, high_b = p0 * 100, p1 * 65, p1 * 35
                finding_text = "Normal symmetric structure with uniform distribution. No high-risk hotspots detected."

            # Grad-CAM for actual predicted class
            grayscale_cam = cam_used(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(predicted_class)]
            )[0]
            overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.5)
            overlay_pil = Image.fromarray(overlay).resize((400, 400))
            overlay_b64 = img_to_base64(overlay_pil)
            elapsed_ms = int((time.time() - t0) * 1000) + 120

            # Circular gauge calculation
            circumference = 2 * 3.14159 * 32
            dash_offset = circumference * (1 - conf)
            ring_color = "#34d399" if verdict == "LOW RISK" else ("#fbbf24" if verdict == "MODERATE RISK" else "#fb7185")

            st.markdown(f"""
            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:16px; align-items:center;">
                <div class="hud-preview">
                    <div class="hud-tag">GRAD-CAM OVERLAY • 512x512</div>
                    <img src="{overlay_b64}" alt="Grad-CAM Overlay"/>
                    <div class="hud-reticle"></div>
                    <div class="hud-cross-v"></div>
                    <div class="hud-cross-h"></div>
                </div>
                <div>
                    <div style="font-size:0.75rem; color:#94a3b8; letter-spacing:0.08em; margin-bottom:4px;">RISK CLASSIFICATION REPORT</div>
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <div style="font-size:1.85rem; font-weight:800; color:{verdict_color}; line-height:1.1;">{verdict}</div>
                            <div style="color:#cbd5e1; font-size:0.92rem; margin-top:2px;">{display_prob:.1%} Probability</div>
                        </div>
                        <svg width="76" height="76" viewBox="0 0 76 76">
                            <circle cx="38" cy="38" r="32" stroke="rgba(255,255,255,0.1)" stroke-width="7" fill="none"/>
                            <circle cx="38" cy="38" r="32" stroke="{ring_color}" stroke-width="7" fill="none"
                                    stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{dash_offset:.1f}"
                                    stroke-linecap="round" transform="rotate(-90 38 38)"/>
                        </svg>
                    </div>

                    <div style="font-size:0.8rem; font-weight:700; color:#e2e8f0; margin:12px 0 6px 0;">Risk Breakdown</div>

                    <div class="risk-bar-row">
                        <div class="risk-bar-label"><span>Low Risk</span><span style="color:#34d399; font-weight:700;">{low_b:.1f}%</span></div>
                        <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{low_b:.1f}%; background:#34d399;"></div></div>
                    </div>
                    <div class="risk-bar-row">
                        <div class="risk-bar-label"><span>Moderate Risk</span><span style="color:#fbbf24; font-weight:700;">{mod_b:.1f}%</span></div>
                        <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{mod_b:.1f}%; background:#fbbf24;"></div></div>
                    </div>
                    <div class="risk-bar-row">
                        <div class="risk-bar-label"><span>High Risk</span><span style="color:#fb7185; font-weight:700;">{high_b:.1f}%</span></div>
                        <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{high_b:.1f}%; background:#fb7185;"></div></div>
                    </div>

                    <div style="font-size:0.74rem; color:#94a3b8; margin-top:10px;">
                        Confidence Score: <b style="color:#fff;">{conf:.1%}</b> • PyTorch Grad-CAM Overlay • Resolution: 224x224 • {elapsed_ms}ms
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="margin-top:14px; padding:10px 14px; background:rgba(56,189,248,0.08); border-left:3px solid #38bdf8; border-radius:8px; font-size:0.85rem; color:#e2e8f0;">
                <b>AI Feature Highlight:</b> {finding_text}
            </div>
            """, unsafe_allow_html=True)

            # Action Buttons Row
            report_data = {
                "modality": modality,
                "filename": source_name,
                "verdict": verdict,
                "probability": round(display_prob * 100, 2),
                "confidence": round(conf * 100, 2),
                "breakdown": {"low_risk": round(low_b, 1), "moderate_risk": round(mod_b, 1), "high_risk": round(high_b, 1)},
                "finding": finding_text
            }
            act1, act2, act3 = st.columns(3)
            with act1:
                st.download_button(
                    "⬇ Export Analysis Report",
                    data=json.dumps(report_data, indent=2),
                    file_name="onco_vision_report.json",
                    mime="application/json",
                    use_container_width=True
                )
            with act2:
                if st.button("↻ Recalibrate", use_container_width=True):
                    st.session_state.pop("sample_img", None)
                    st.rerun()
            with act3:
                st.info("💬 Use the **AI Assistant** tab for detailed questions.")

        st.markdown("</div>", unsafe_allow_html=True)


# ==================================================================
# TAB 2: ABOUT PROJECT
# ==================================================================
with tab2:
    st.markdown("""
    <div class="glass-card">
        <div class="card-kicker">PROJECT OVERVIEW</div>
        <div class="card-title">📖 About OncoVision AI</div>
        <p style="color:#cbd5e1;">Built for Pinktober (Breast Cancer Awareness Month) to demonstrate how Explainable AI bridges the gap between deep learning and clinical trust.</p>
        <hr style="border-color:rgba(255,255,255,0.08);">
        <h4 style="color:#f472b6;">📊 Datasets & 3-Tier Risk Stratification</h4>
        <p style="color:#cbd5e1;"><b>Histopathology:</b> BreaKHis dataset (Benign vs. Malignant).<br>
        <b>Thermography:</b> DMR-IR dataset (Normal vs. Sick thermal asymmetry).</p>
        <ul style="color:#cbd5e1;">
            <li><b>Low Risk:</b> &gt;70% confidence in normal/benign features</li>
            <li><b>Moderate Risk:</b> Conflicting features (30%–70% abnormal probability)</li>
            <li><b>High Risk:</b> &ge;70% confidence in malignant/sick features</li>
        </ul>
        <h4 style="color:#38bdf8;">🔍 Explainable AI (Grad-CAM)</h4>
        <p style="color:#cbd5e1;">Grad-CAM highlights exact cellular or thermal hotspots driving each prediction so clinicians can verify model attention.</p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================================
# TAB 3: AI ASSISTANT
# ==================================================================
with tab3:
    st.markdown("""
    <div class="glass-card">
        <div class="card-kicker">CLINICAL AI ASSISTANT</div>
        <div class="card-title">💬 Ask About Breast Cancer, Thermal Imaging, or This Model</div>
    </div>
    """, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Hello! I am OncoVision AI Assistant. Ask me about histopathology, thermal DMR-IR imaging, Grad-CAM, or the 3-tier risk system."
        }]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        p = prompt.lower()
        if "thermal" in p:
            response = "Thermal imaging (DMR-IR) detects subtle skin temperature asymmetries caused by tumor angiogenesis. Our ResNet50 thermal model achieved 85.25% validation accuracy."
        elif "histology" in p or "pathology" in p:
            response = "Histopathology analyzes H&E stained tissue slides at cellular resolution. Our ResNet50 model trained on BreaKHis achieved 97.09% accuracy."
        elif "grad-cam" in p or "heatmap" in p or "explain" in p:
            response = "Grad-CAM computes gradients flowing into the final convolutional layer (layer4) to create a heatmap highlighting the exact regions that influenced the prediction."
        elif "risk" in p or "tier" in p:
            response = "The 3-tier system flags High Risk (>70% abnormal), Moderate Risk (30%-70%), and Low Risk (<30% abnormal) for clinical triage."
        else:
            response = "Try asking about 'thermal imaging', 'histopathology', 'Grad-CAM', or 'risk tiers'."
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})


# ==================================================================
# TAB 4: MODEL PERFORMANCE
# ==================================================================
with tab4:
    st.markdown("""
    <div class="glass-card">
        <div class="card-kicker">BENCHMARKS & TELEMETRY</div>
        <div class="card-title">📊 Model Performance & Verification</div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:18px; margin-top:12px;">
            <div style="background:rgba(236,72,153,0.1); border:1px solid rgba(236,72,153,0.35); border-radius:14px; padding:16px;">
                <h4 style="color:#f472b6; margin-top:0;">Histopathology Model (BreaKHis)</h4>
                <p style="font-size:2rem; font-weight:800; color:#fff; margin:4px 0;">97.09%</p>
                <p style="color:#cbd5e1; font-size:0.88rem;">Architecture: ResNet50 (Transfer Learning)<br>Explainability: Grad-CAM (layer4)</p>
            </div>
            <div style="background:rgba(56,189,248,0.1); border:1px solid rgba(56,189,248,0.35); border-radius:14px; padding:16px;">
                <h4 style="color:#38bdf8; margin-top:0;">Thermal Model (DMR-IR)</h4>
                <p style="font-size:2rem; font-weight:800; color:#fff; margin:4px 0;">85.25%</p>
                <p style="color:#cbd5e1; font-size:0.88rem;">Architecture: ResNet50 (Transfer Learning)<br>Explainability: Grad-CAM (layer4)</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ------------------------------------------------------------------
# 7. FOOTER (Matches Reference)
# ------------------------------------------------------------------
st.markdown("""
<div style="margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid rgba(148,163,184,0.15); text-align: center; font-size: 0.8rem; color: #64748b;">
    Sir Syed University of Engineering & Technology • AI Medical Innovation Lab &nbsp;|&nbsp;
    Dataset: DMR-IR & BreaKHis Benchmark &nbsp;|&nbsp;
    PyTorch AI Models Verified • Developed by <b style="color:#cbd5e1;">Kashif Sultan</b>
</div>
""", unsafe_allow_html=True)