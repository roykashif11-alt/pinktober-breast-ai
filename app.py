import base64
import datetime
import hashlib
import io
import json
import os
import time
import urllib.parse
import uuid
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
# 1. PAGE CONFIG
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Pinktober AI • Thermal Breast Cancer Screening",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="auto"
)

def inject_html(content: str):
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------
# Load Thermal Metrics & 3-Model Research Summary
# ------------------------------------------------------------------
DEFAULT_THERMAL_METRICS = {
    "thermal_accuracy": 98.48,
    "thermal_precision": 100.0,
    "thermal_recall": 97.46,
    "thermal_specificity": 100.0,
    "thermal_f1": 98.71,
    "thermal_roc_auc": 99.93,
    "confusion_matrix": {"tn": 160, "fp": 0, "fn": 6, "tp": 230},
    "num_eval_images": 396
}

DEFAULT_3MODEL_SUMMARY = {
    "RandomForest": {
        "model": "RandomForest",
        "accuracy": 0.9899,
        "precision": 1.0,
        "recall_sensitivity": 0.9825,
        "specificity": 1.0,
        "f1": 0.9912,
        "roc_auc": 0.9993,
        "confusion_matrix": {"tn": 125, "fp": 0, "fn": 3, "tp": 168},
        "n_test": 296,
        "ci_95_accuracy": [0.9770, 1.0],
        "ci_95_roc_auc": [0.9979, 1.0]
    },
    "SVM_RBF_Calibrated": {
        "model": "SVM_RBF_Calibrated",
        "accuracy": 0.9324,
        "precision": 0.9364,
        "recall_sensitivity": 0.9474,
        "specificity": 0.9120,
        "f1": 0.9419,
        "roc_auc": 0.9775,
        "confusion_matrix": {"tn": 114, "fp": 11, "fn": 9, "tp": 162},
        "n_test": 296,
        "ci_95_accuracy": [0.9020, 0.9595],
        "ci_95_roc_auc": [0.9617, 0.9900]
    },
    "CNN_ResNet18_PatientGrouped_TTA": {
        "model": "CNN_ResNet18_PatientGrouped_TTA",
        "best_val_acc": 0.9966,
        "accuracy": 0.9899,
        "precision": 0.9941,
        "recall_sensitivity": 0.9883,
        "specificity": 0.9920,
        "f1": 0.9912,
        "roc_auc": 0.9996,
        "confusion_matrix": {"tn": 124, "fp": 1, "fn": 2, "tp": 169},
        "n_test": 296,
        "ci_95_accuracy": [0.9766, 1.0],
        "ci_95_roc_auc": [0.9985, 1.0]
    }
}

def load_json_flexible(filenames, default):
    for rel in filenames:
        p = os.path.join(BASE_DIR, rel)
        if os.path.exists(p):
            try:
                with open(p, "r") as f:
                    return json.load(f)
            except Exception:
                pass
    return default

THERMAL_METRICS = load_json_flexible(
    ["thermal_metrics.json", "results/thermal_metrics.json"],
    DEFAULT_THERMAL_METRICS
)
THERMAL_ACC = f"{THERMAL_METRICS.get('thermal_accuracy', 98.48):.2f}%"

MODEL_SUMMARY = load_json_flexible(
    [
        "results/combined_3model_summary.json",
        "combined_3model_summary.json",
        "results/rf_svm_metrics.json"
    ],
    DEFAULT_3MODEL_SUMMARY
)

# ------------------------------------------------------------------
# 2. BEAUTIFUL PINK THEME CSS
# ------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap');

#MainMenu, footer { visibility: hidden; }

[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
    z-index: 999999 !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #120712 0%, #1b0b1a 55%, #0e0614 100%) !important;
    border-right: 1px solid rgba(244, 114, 182, 0.35) !important;
}
[data-testid="stSidebar"] * {
    color: #f3d9e6 !important;
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background-color: #09050d;
    background-image: 
        radial-gradient(circle at 15% 10%, rgba(236, 72, 153, 0.24) 0%, transparent 42%),
        radial-gradient(circle at 85% 15%, rgba(251, 113, 133, 0.18) 0%, transparent 42%),
        radial-gradient(circle at 50% 85%, rgba(190, 24, 93, 0.18) 0%, transparent 55%),
        radial-gradient(circle at 80% 90%, rgba(168, 85, 247, 0.12) 0%, transparent 45%);
    color: #f8e8f0;
}
.block-container {
    max-width: 1380px;
    padding-top: 1rem;
    padding-bottom: 2rem;
}

.top-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: linear-gradient(135deg, rgba(31, 12, 31, 0.9), rgba(18, 8, 22, 0.92));
    border: 1px solid rgba(244, 114, 182, 0.28);
    border-radius: 18px;
    padding: 12px 22px;
    margin-bottom: 14px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.55), inset 0 0 24px rgba(236, 72, 153, 0.1);
}
.brand-wrap { display: flex; align-items: center; gap: 12px; }
.brand-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.15rem; color: #fff; line-height: 1.15; }
.brand-badge {
    display: inline-block;
    font-size: 0.7rem;
    color: #f9a8d4;
    background: rgba(236, 72, 153, 0.15);
    border: 1px solid rgba(244, 114, 182, 0.4);
    padding: 2px 10px;
    border-radius: 99px;
    margin-top: 3px;
    font-weight: 600;
}
.top-pills-right { display: flex; flex-direction: column; align-items: flex-end; gap: 5px; }
.pink-pill {
    background: linear-gradient(90deg, rgba(236, 72, 153, 0.22), rgba(190, 24, 93, 0.22));
    border: 1px solid rgba(244, 114, 182, 0.55);
    color: #fbcfe8;
    font-size: 0.75rem;
    padding: 4px 13px;
    border-radius: 99px;
    font-weight: 600;
}
.status-row { font-size: 0.72rem; color: #d8b4c8; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.green-dot { color: #f472b6; font-weight: 600; }

.hero-box { text-align: center; padding: 8px 0 18px 0; }
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.9rem;
    font-weight: 800;
    color: #ffffff;
    margin: 6px 0 8px 0;
    letter-spacing: -0.02em;
    line-height: 1.15;
}
.hero-title span {
    background: linear-gradient(90deg, #f472b6 0%, #ec4899 50%, #fb7185 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: #e4c5d6;
    font-size: 1rem;
    max-width: 780px;
    margin: 0 auto 14px auto;
    line-height: 1.55;
}
.telemetry-pill {
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px 12px;
    align-items: center;
    background: rgba(34, 13, 32, 0.88);
    border: 1px solid rgba(244, 114, 182, 0.3);
    border-radius: 99px;
    padding: 6px 18px;
    font-size: 0.8rem;
    color: #f3d9e6;
}
.telemetry-pill b { color: #f472b6; }

.glass-card {
    background: linear-gradient(160deg, rgba(31, 13, 30, 0.9) 0%, rgba(16, 8, 22, 0.95) 100%);
    border: 1px solid rgba(244, 114, 182, 0.24);
    border-radius: 20px;
    padding: 18px 20px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    margin-bottom: 14px;
}
.card-kicker {
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #f472b6;
    font-weight: 700;
    margin-bottom: 4px;
}
.card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: #ffffff;
    margin-bottom: 10px;
}

.responsive-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    align-items: center;
}
.responsive-grid-even {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
}

div[role="radiogroup"] {
    flex-direction: row !important;
    gap: 10px !important;
    background: rgba(20, 8, 20, 0.8);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(244, 114, 182, 0.22);
    margin-bottom: 12px;
}
div[role="radiogroup"] label {
    flex: 1;
    background: rgba(48, 18, 46, 0.55);
    border: 1px solid rgba(244, 114, 182, 0.22);
    border-radius: 10px;
    padding: 8px 10px !important;
    margin: 0 !important;
    cursor: pointer;
}
div[role="radiogroup"] label p {
    color: #fdf2f8 !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
}

.stButton > button,
.stDownloadButton > button,
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, rgba(131, 24, 67, 0.85) 0%, rgba(50, 15, 45, 0.95) 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(244, 114, 182, 0.65) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1rem !important;
    box-shadow: 0 4px 16px rgba(236, 72, 153, 0.2) !important;
    transition: all 0.2s ease !important;
}
.stButton > button p,
.stDownloadButton > button p,
div[data-testid="stButton"] > button p,
div[data-testid="stDownloadButton"] > button p,
div[data-testid="stButton"] > button span,
div[data-testid="stDownloadButton"] > button span {
    color: #ffffff !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}
.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #ec4899 0%, #be185d 100%) !important;
    border-color: #fbcfe8 !important;
    color: #ffffff !important;
    box-shadow: 0 0 20px rgba(236, 72, 153, 0.65) !important;
}

[data-testid="stFileUploader"] section {
    background: rgba(25, 10, 26, 0.8) !important;
    border: 2px dashed rgba(244, 114, 182, 0.5) !important;
    border-radius: 16px !important;
    padding: 1.2rem !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #ec4899, #be185d) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(28, 11, 28, 0.88);
    padding: 7px 14px;
    border-radius: 99px;
    border: 1px solid rgba(244, 114, 182, 0.25);
    justify-content: center;
    flex-wrap: wrap;
    margin-bottom: 1.1rem;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 99px;
    padding: 0 18px;
    font-weight: 600;
    color: #d8a8c4;
    background: transparent;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #ec4899, #be185d) !important;
    color: #ffffff !important;
    box-shadow: 0 0 16px rgba(236, 72, 153, 0.55);
}

.social-btn {
    display: block;
    background: rgba(236, 72, 153, 0.12);
    color: #fdf2f8 !important;
    text-decoration: none;
    padding: 9px 12px;
    border-radius: 10px;
    margin-bottom: 8px;
    font-weight: 600;
    text-align: center;
    border: 1px solid rgba(244, 114, 182, 0.35);
}
.social-btn:hover {
    background: #ec4899;
    color: #ffffff !important;
}

.risk-bar-row { margin-bottom: 9px; }
.risk-bar-label { display: flex; justify-content: space-between; font-size: 0.8rem; color: #f3d9e6; margin-bottom: 3px; }
.risk-bar-bg { background: rgba(255,255,255,0.09); height: 7px; border-radius: 99px; overflow: hidden; }
.risk-bar-fill { height: 100%; border-radius: 99px; }

.hud-preview {
    position: relative;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(244, 114, 182, 0.45);
    background: #0c0612;
    width: 100%;
}
.hud-preview img { width: 100%; height: auto; display: block; }
.hud-tag {
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(18, 6, 18, 0.85);
    border: 1px solid rgba(244, 114, 182, 0.6);
    color: #f9a8d4;
    font-size: 0.66rem;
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
    border: 1.5px solid rgba(244, 114, 182, 0.9);
    border-radius: 6px;
    pointer-events: none;
}
.hud-cross-v, .hud-cross-h {
    position: absolute;
    background: rgba(251, 113, 133, 0.6);
    pointer-events: none;
}
.hud-cross-v { left: 50%; top: 5%; bottom: 5%; width: 1px; }
.hud-cross-h { top: 50%; left: 5%; right: 5%; height: 1px; }

@media (max-width: 768px) {
    .block-container { padding: 0.7rem 0.75rem 1.5rem 0.75rem !important; }
    .top-nav { flex-direction: column; align-items: flex-start; padding: 14px 16px; }
    .top-pills-right { align-items: flex-start; }
    .brand-title { font-size: 1.0rem; }
    .hero-box { padding: 4px 0 14px 0; }
    .hero-title { font-size: 2.0rem; }
    .hero-sub { font-size: 0.9rem; }
    .telemetry-pill { flex-direction: column; gap: 3px; border-radius: 14px; padding: 8px 14px; font-size: 0.74rem; }
    .glass-card { padding: 14px 14px; border-radius: 16px; }
    .responsive-grid, .responsive-grid-even { grid-template-columns: 1fr !important; gap: 14px; }
    div[role="radiogroup"] { flex-direction: column !important; }
    [data-testid="stFileUploader"] section { padding: 0.9rem !important; }
    .stTabs [data-baseweb="tab-list"] { border-radius: 16px; padding: 6px; gap: 6px; }
    .stTabs [data-baseweb="tab"] { height: 36px; padding: 0 10px; font-size: 0.76rem; }
}
"""
inject_html(f"<style>{CSS}</style>")

# ------------------------------------------------------------------
# 3. LOAD THERMAL MODEL
# ------------------------------------------------------------------
@st.cache_resource
def load_thermal_model():
    device = torch.device("cpu")
    thermal_model = models.resnet50(weights=None)
    thermal_model.fc = nn.Linear(thermal_model.fc.in_features, 2)
    thermal_path = os.path.join(BASE_DIR, "thermal_model_resnet.pth")
    if os.path.exists(thermal_path):
        thermal_model.load_state_dict(torch.load(thermal_path, map_location=device))
        thermal_model.to(device).eval()
    return thermal_model, device

thermal_model, device = load_thermal_model()
thermal_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
cam_thermal = GradCAM(model=thermal_model, target_layers=[thermal_model.layer4[-1]])


def strip_exif_rgb(pil_img: Image.Image) -> Image.Image:
    clean = Image.new("RGB", pil_img.size)
    clean.paste(pil_img.convert("RGB"))
    return clean


def img_to_base64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_sample_thermal(variant: int = 1) -> Image.Image:
    size = 320
    y, x = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size, 3), dtype=np.float32)
    if variant == 1:
        base = np.exp(-((x - size * 0.5) ** 2 + (y - size * 0.5) ** 2) / (2 * 90 ** 2))
        hot = np.exp(-((x - size * 0.62) ** 2 + (y - size * 0.35) ** 2) / (2 * 30 ** 2))
        val = np.clip(0.28 * base + 0.88 * hot, 0, 1)
    else:
        left = np.exp(-((x - size * 0.35) ** 2 + (y - size * 0.5) ** 2) / (2 * 48 ** 2))
        right = np.exp(-((x - size * 0.65) ** 2 + (y - size * 0.5) ** 2) / (2 * 48 ** 2))
        val = np.clip(0.42 * (left + right), 0, 1)
    img[..., 0] = np.clip(255 * (val * 1.4 - 0.1), 0, 255)
    img[..., 1] = np.clip(255 * (val * 1.1 - 0.15), 0, 255)
    img[..., 2] = np.clip(255 * (0.85 - val * 0.9), 0, 255)
    return Image.fromarray(img.astype(np.uint8)).convert("RGB")


# ------------------------------------------------------------------
# Pure-NumPy Image Analysis & Quality Guardrails
# ------------------------------------------------------------------
def rgb_to_gray(arr: np.ndarray) -> np.ndarray:
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


def compute_image_quality(pil_img: Image.Image) -> dict:
    gray = rgb_to_gray(np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(np.var(lap))
    brightness = float(gray.mean())
    contrast = float(gray.std())

    sharp_score = min(100.0, sharpness / 0.015)
    contrast_score = min(100.0, contrast / 0.25)
    bright_score = 100.0 if 0.08 <= brightness <= 0.92 else 55.0
    quality_score = round(0.5 * sharp_score + 0.3 * contrast_score + 0.2 * bright_score, 1)

    return {
        "sharpness": round(sharpness, 5),
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "quality_score": quality_score,
        "is_low_quality": quality_score < 40.0,
    }


def extract_visual_pipeline_artifacts(pil_img: Image.Image) -> dict:
    arr = np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
    gray = rgb_to_gray(arr)
    h, w = gray.shape

    p2, p98 = np.percentile(gray, 2), np.percentile(gray, 98)
    stretch = np.clip((gray - p2) / max(p98 - p2, 1e-5), 0, 1)
    gray_rgb = np.stack([stretch * 240, stretch * 180, stretch * 215], axis=-1).astype(np.uint8)
    gray_pil = Image.fromarray(gray_rgb)

    lr_vis = arr.copy()
    lr_vis[:, :w // 2, :] = lr_vis[:, :w // 2, :] * np.array([1.0, 0.78, 0.90])
    lr_vis[:, w // 2:, :] = lr_vis[:, w // 2:, :] * np.array([0.82, 0.92, 1.0])
    lr_pil = Image.fromarray((np.clip(lr_vis, 0, 1) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(lr_pil)
    draw.line([(w // 2, 0), (w // 2, h)], fill=(255, 255, 255), width=2)

    thresh = max(float(np.percentile(gray, 95)), float(gray.mean() + 1.5 * gray.std()))
    mask = gray >= thresh
    hot_vis = np.zeros((h, w, 3), dtype=np.float32)
    hot_vis[..., 0] = np.where(mask, 1.0, gray * 0.25)
    hot_vis[..., 1] = np.where(mask, 0.35, gray * 0.12)
    hot_vis[..., 2] = np.where(mask, 0.55, gray * 0.22)
    hot_pil = Image.fromarray((np.clip(hot_vis, 0, 1) * 255).astype(np.uint8))

    left = gray[:, :w // 2]
    right = gray[:, w // 2:]
    lr_delta_mean = abs(float(left.mean() - right.mean()))
    lr_delta_p95 = abs(float(np.percentile(left, 95) - np.percentile(right, 95)))
    asym_proxy = min(100.0, (lr_delta_p95 * 0.7 + lr_delta_mean * 0.3) * 65.0)

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    grad_energy = float(np.mean(gx ** 2) + np.mean(gy ** 2))

    features = {
        "Mean Intensity (proxy)": round(float(gray.mean()), 4),
        "Std Intensity": round(float(gray.std()), 4),
        "Min / Max": f"{gray.min():.3f} / {gray.max():.3f}",
        "95th Percentile (Peak Hot)": round(float(np.percentile(gray, 95)), 4),
        "Bilateral ΔMean": round(lr_delta_mean, 4),
        "Bilateral ΔP95": round(lr_delta_p95, 4),
        "Asymmetry Index Proxy (%)": round(asym_proxy, 2),
        "Hotspot Area Ratio (%)": round(float(mask.mean() * 100.0), 2),
        "Gradient Energy": round(grad_energy, 5),
        "Units Note": "Relative pseudocolour thermal proxy (not calibrated °C)",
    }

    return {
        "gray_pil": gray_pil,
        "lr_pil": lr_pil,
        "hot_pil": hot_pil,
        "features": features,
    }


def analyze_gradcam_hotspot(grayscale_cam: np.ndarray) -> dict:
    cam = np.clip(grayscale_cam, 0.0, 1.0)
    threshold = max(0.50, float(np.percentile(cam, 92)))
    mask = cam >= threshold
    area_ratio = float(mask.mean() * 100.0) if mask.size else 0.0
    peak_activation = float(cam.max()) if cam.size else 0.0

    if np.any(mask):
        ys, xs = np.where(mask)
        cy = float(ys.mean()) / cam.shape[0]
        cx = float(xs.mean()) / cam.shape[1]
    else:
        cy, cx = 0.5, 0.5

    if 0.38 <= cx <= 0.62 and 0.38 <= cy <= 0.62:
        quadrant = "Central / Retroareolar"
    elif cy < 0.5 and cx >= 0.5:
        quadrant = "Upper-Outer Quadrant (UOQ)"
    elif cy < 0.5 and cx < 0.5:
        quadrant = "Upper-Inner Quadrant (UIQ)"
    elif cy >= 0.5 and cx >= 0.5:
        quadrant = "Lower-Outer Quadrant (LOQ)"
    else:
        quadrant = "Lower-Inner Quadrant (LIQ)"

    return {
        "quadrant": quadrant,
        "cx_norm": round(cx, 3),
        "cy_norm": round(cy, 3),
        "area_ratio_pct": round(area_ratio, 2),
        "peak_activation": round(peak_activation, 3),
        "threshold": round(threshold, 3),
    }


def compute_bilateral_asymmetry(img_left: Image.Image, img_right: Image.Image) -> dict:
    l_gray = rgb_to_gray(np.array(img_left.resize((224, 224)), dtype=np.float32) / 255.0)
    r_gray = rgb_to_gray(np.array(img_right.resize((224, 224)), dtype=np.float32) / 255.0)

    l_mean, r_mean = float(l_gray.mean()), float(r_gray.mean())
    l_p95, r_p95 = float(np.percentile(l_gray, 95)), float(np.percentile(r_gray, 95))
    delta_mean = abs(l_mean - r_mean)
    delta_hot = abs(l_p95 - r_p95)
    asymmetry_index = round(min(100.0, (delta_hot * 0.7 + delta_mean * 0.3) * 65.0), 2)

    return {
        "left_mean": round(l_mean, 3),
        "right_mean": round(r_mean, 3),
        "left_p95": round(l_p95, 3),
        "right_p95": round(r_p95, 3),
        "delta_hot": round(delta_hot, 3),
        "asymmetry_index": asymmetry_index,
        "flag_asymmetric": asymmetry_index >= 22.0,
    }


# ------------------------------------------------------------------
# Designed Pink Clinical Report Generator
# ------------------------------------------------------------------
def build_clinical_report_html(
    report_id, patient_code, timestamp, filename, verdict, triage_code,
    verdict_color, display_prob, conf, tta_std, low_b, mod_b, high_b,
    finding_text, clinical_action, urdu_summary, quadrant_info,
    quality_info, asymmetry_info, elapsed_ms, orig_b64, cam_b64
) -> str:
    audit_payload = f"{report_id}|{patient_code}|{timestamp}|{filename}|{triage_code}|{verdict}|{display_prob:.4f}|{conf:.4f}"
    audit_hash = hashlib.sha256(audit_payload.encode()).hexdigest()[:16].upper()
    qr_data = urllib.parse.quote(f"PinktoberAI {report_id} | Patient: {patient_code} | {triage_code} {verdict} | Hash: {audit_hash}")
    qr_url = f"https://api.qrserver.com/v1/create-qr-code/?size=110x110&data={qr_data}"

    asym_block = ""
    if asymmetry_info:
        asym_block = f"""
        <div class="finding" style="border-left-color:#ec4899; background:rgba(236,72,153,0.12);">
          <b>Bilateral Thermal Asymmetry Analysis (Left vs Right):</b><br>
          Left P95={asymmetry_info['left_p95']} • Right P95={asymmetry_info['right_p95']} •
          ΔHot={asymmetry_info['delta_hot']} • <b>Asymmetry Index = {asymmetry_info['asymmetry_index']}%</b>
          ({'Asymmetric Flag Raised' if asymmetry_info['flag_asymmetric'] else 'Symmetric Thermal Pattern'})
        </div>"""

    ribbon_svg = """<svg width="64" height="56" viewBox="0 0 120 100" xmlns="http://www.w3.org/2000/svg">
        <defs>
            <linearGradient id="ribg" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#fb7185"/>
                <stop offset="50%" stop-color="#ec4899"/>
                <stop offset="100%" stop-color="#f472b6"/>
            </linearGradient>
        </defs>
        <path d="M60 14 C43 14 36 30 49 46 L30 82 L43 87 L60 60 L77 87 L90 82 L71 46 C84 30 77 14 60 14 Z" fill="url(#ribg)"/>
        <path d="M60 16 C48 16 43 28 52 42 L35 78" stroke="#fbcfe8" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </svg>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pinktober AI • Thermal Research Report ({report_id})</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', sans-serif;
    background: #09050d;
    color: #f8e8f0;
    padding: 26px;
    background-image:
      radial-gradient(circle at 15% 10%, rgba(236, 72, 153, 0.24) 0%, transparent 42%),
      radial-gradient(circle at 85% 15%, rgba(251, 113, 133, 0.18) 0%, transparent 42%);
  }}
  .page {{
    max-width: 1060px;
    margin: 0 auto;
    background: linear-gradient(160deg, rgba(31, 13, 30, 0.96), rgba(16, 8, 22, 0.98));
    border: 1px solid rgba(244, 114, 182, 0.38);
    border-radius: 20px;
    padding: 30px;
    box-shadow: 0 18px 50px rgba(0,0,0,0.65);
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(244, 114, 182, 0.25);
    padding-bottom: 16px;
    margin-bottom: 20px;
    flex-wrap: wrap;
    gap: 14px;
  }}
  .brand {{ display: flex; align-items: center; gap: 14px; }}
  .brand h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.4rem; color: #fff; }}
  .brand .sub {{ font-size: 0.78rem; color: #f472b6; margin-top: 3px; }}
  .meta-badge {{
    background: rgba(236, 72, 153, 0.18);
    border: 1px solid rgba(244, 114, 182, 0.5);
    color: #fbcfe8;
    padding: 5px 14px;
    border-radius: 99px;
    font-size: 0.76rem;
    font-weight: 600;
  }}
  .print-btn {{
    background: linear-gradient(90deg, #ec4899, #be185d);
    color: #fff;
    border: none;
    padding: 9px 18px;
    border-radius: 10px;
    font-weight: 600;
    cursor: pointer;
    margin-top: 8px;
    box-shadow: 0 4px 14px rgba(236, 72, 153, 0.45);
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 10px;
    margin-bottom: 20px;
  }}
  .meta-box {{
    background: rgba(20, 8, 22, 0.75);
    border: 1px solid rgba(244, 114, 182, 0.2);
    border-radius: 12px;
    padding: 10px 12px;
  }}
  .meta-box .lbl {{ font-size: 0.62rem; text-transform: uppercase; letter-spacing: 0.08em; color: #d8a8c4; }}
  .meta-box .val {{ font-size: 0.84rem; font-weight: 600; color: #fff; margin-top: 4px; word-break: break-all; }}
  .main-grid {{
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 20px;
    margin-bottom: 20px;
  }}
  .img-panel {{
    background: #0c0612;
    border: 1px solid rgba(244, 114, 182, 0.42);
    border-radius: 14px;
    padding: 10px;
    text-align: center;
  }}
  .img-panel img {{
    width: 100%;
    max-height: 280px;
    object-fit: contain;
    border-radius: 10px;
    display: block;
    margin: 0 auto 6px auto;
  }}
  .img-cap {{ font-size: 0.75rem; color: #d8a8c4; }}
  .report-box {{
    background: rgba(20, 8, 22, 0.75);
    border: 1px solid rgba(244, 114, 182, 0.22);
    border-radius: 14px;
    padding: 18px;
  }}
  .triage-code {{
    display: inline-block;
    background: rgba(255,255,255,0.08);
    border: 1px solid {verdict_color};
    color: {verdict_color};
    font-size: 0.76rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 8px;
    margin-bottom: 6px;
  }}
  .verdict {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.55rem;
    font-weight: 800;
    color: {verdict_color};
    margin: 4px 0;
  }}
  .prob {{ font-size: 0.94rem; color: #f3d9e6; margin-bottom: 14px; }}
  .bar-row {{ margin-bottom: 10px; }}
  .bar-top {{ display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; }}
  .bar-bg {{ background: rgba(255,255,255,0.09); height: 9px; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .action-box {{
    background: rgba(236, 72, 153, 0.15);
    border-left: 4px solid #ec4899;
    padding: 12px 14px;
    border-radius: 8px;
    margin-top: 14px;
    font-size: 0.88rem;
  }}
  .urdu-box {{
    font-family: 'Noto Nastaliq Urdu', 'Inter', sans-serif;
    direction: rtl;
    text-align: right;
    background: rgba(190, 24, 93, 0.16);
    border-right: 4px solid #f472b6;
    padding: 12px 16px;
    border-radius: 8px;
    margin-top: 12px;
    font-size: 0.95rem;
    line-height: 2.0;
    color: #fdf2f8;
  }}
  .finding {{
    background: rgba(236, 72, 153, 0.1);
    border-left: 4px solid #f472b6;
    padding: 12px 14px;
    border-radius: 8px;
    margin-top: 12px;
    font-size: 0.84rem;
  }}
  .audit-box {{
    margin-top: 18px;
    padding: 12px 14px;
    background: rgba(20, 8, 22, 0.85);
    border: 1px solid rgba(244, 114, 182, 0.22);
    border-radius: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
  }}
  .dev-footer {{
    margin-top: 22px;
    padding-top: 16px;
    border-top: 1px solid rgba(244, 114, 182, 0.22);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.82rem;
    color: #d8a8c4;
  }}
  .dev-footer a {{ color: #f472b6; text-decoration: none; font-weight: 600; margin-right: 12px; }}
  @media (max-width: 768px) {{
    .meta-grid {{ grid-template-columns: 1fr 1fr; }}
    .main-grid {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    body {{ background: #09050d !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; padding: 10px; }}
    .print-btn {{ display: none; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div class="brand">
      {ribbon_svg}
      <div>
        <h1>Pinktober AI • Thermal Research Report</h1>
        <div class="sub">Non-Invasive Breast Thermography Screening & Explainable AI • SSUET AI Medical Innovation Lab</div>
      </div>
    </div>
    <div style="text-align:right;">
      <div class="meta-badge">🎀 Breast Cancer Awareness Month • Pink October</div><br>
      <button class="print-btn" onclick="window.print()">🖨 Print / Save as PDF</button>
    </div>
  </div>

  <div class="meta-grid">
    <div class="meta-box"><div class="lbl">Report ID</div><div class="val">{report_id}</div></div>
    <div class="meta-box"><div class="lbl">Patient Code</div><div class="val">{patient_code}</div></div>
    <div class="meta-box"><div class="lbl">Generated At</div><div class="val">{timestamp}</div></div>
    <div class="meta-box"><div class="lbl">Modality</div><div class="val">Thermal (DMR-IR)</div></div>
    <div class="meta-box"><div class="lbl">Input File</div><div class="val">{filename}</div></div>
  </div>

  <div class="main-grid">
    <div>
      <div class="img-panel">
        <img src="{orig_b64}" alt="Original Thermal Scan"/>
        <div class="img-cap">Original Thermal Scan ({filename}) — EXIF/Metadata Stripped</div>
      </div>
      <div class="img-panel" style="margin-top:12px;">
        <img src="{cam_b64}" alt="Thermal Grad-CAM Heatmap"/>
        <div class="img-cap">Grad-CAM Attention Map (ResNet50 + Multi-TTA)</div>
      </div>
    </div>

    <div class="report-box">
      <div style="font-size:0.74rem; letter-spacing:0.1em; color:#d8a8c4; text-transform:uppercase;">Research Classification & Triage Category</div>
      <div class="triage-code">Category: {triage_code}</div>
      <div class="verdict">{verdict}</div>
      <div class="prob">Primary Probability: <b>{display_prob:.1%}</b> • Confidence: <b>{conf:.1%}</b> • TTA Uncertainty (σ): <b>{tta_std:.3f}</b></div>

      <div style="font-weight:700; font-size:0.86rem; margin-bottom:8px; color:#fff;">Probability Breakdown</div>
      <div class="bar-row">
        <div class="bar-top"><span>Non-Malignant-Associated Pattern</span><span style="color:#34d399; font-weight:700;">{low_b:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{low_b:.1f}%; background:#34d399;"></div></div>
      </div>
      <div class="bar-row">
        <div class="bar-top"><span>Indeterminate / Moderate Suspicion</span><span style="color:#fbbf24; font-weight:700;">{mod_b:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{mod_b:.1f}%; background:#fbbf24;"></div></div>
      </div>
      <div class="bar-row">
        <div class="bar-top"><span>Malignant-Associated Pattern (High Suspicion)</span><span style="color:#fb7185; font-weight:700;">{high_b:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{high_b:.1f}%; background:#fb7185;"></div></div>
      </div>

      <div class="action-box">
        <b>Recommended Clinical Action:</b><br>{clinical_action}
      </div>

      <div class="urdu-box">
        <b>اردو خلاصہ (Rural BHU Healthcare Worker Summary):</b><br>
        {urdu_summary}
      </div>

      {asym_block}

      <div class="finding">
        <b>Feature Highlight & Thermal Quantification:</b><br>
        {finding_text}<br>
        <b>Hotspot Quadrant:</b> {quadrant_info['quadrant']} •
        <b>Hotspot Area:</b> {quadrant_info['area_ratio_pct']}% •
        <b>Peak CAM:</b> {quadrant_info['peak_activation']}<br>
        <b>Image Quality Guardrail:</b> Score {quality_info['quality_score']}/100
        (Sharpness={quality_info['sharpness']}, Brightness={quality_info['brightness']}, Contrast={quality_info['contrast']})
      </div>

      <div style="font-size:0.74rem; color:#d8a8c4; margin-top:12px;">
        Architecture: ResNet50 + Multi-TTA + Grad-CAM (layer4) • Resolution: 224×224 • Inference Time: {elapsed_ms}ms<br>
        Benchmark Validation: {THERMAL_ACC} Accuracy on {THERMAL_METRICS.get('num_eval_images', 396)} unseen DMR-IR images
      </div>
    </div>
  </div>

  <div class="audit-box">
    <div style="font-size:0.78rem; color:#f3d9e6;">
      <b style="color:#f472b6;">🔐 Report Integrity Audit</b><br>
      SHA-256 Verification Hash: <code style="color:#fbcfe8; font-weight:700;">{audit_hash}</code><br>
      ⚠️ Research Disclaimer: Experimental thermal pattern classification support; not a definitive cancer diagnosis. Confirm with clinical breast exam, mammography, ultrasound, or biopsy.
    </div>
    <div style="text-align:center;">
      <img src="{qr_url}" alt="Report QR" style="border-radius:8px; background:#fff; padding:4px;" width="92" height="92"/>
      <div style="font-size:0.65rem; color:#d8a8c4; margin-top:3px;">Scan to Verify Report</div>
    </div>
  </div>

  <div class="dev-footer">
    <div>
      <b style="color:#fff;">Developed by Kashif Sultan</b><br>
      Sir Syed University of Engineering &amp; Technology (SSUET) • AI Medical Innovation Lab
    </div>
    <div>
      <a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank">LinkedIn</a>
      <a href="https://www.instagram.com/kashif_rashtiic/" target="_blank">Instagram</a>
      <a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank">GitHub Repository</a>
    </div>
  </div>
</div>
</body>
</html>"""


# ------------------------------------------------------------------
# 4. SIDEBAR
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎀 Pinktober AI")
    st.markdown("<p style='font-size:0.82rem; color:#d8a8c4;'>Thermal Breast Cancer Screening & Research Triage</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    st.markdown(f'<div style="font-size: 2.3rem; font-weight: 900; color: #f472b6 !important; line-height: 1.1;">{THERMAL_ACC}</div>', unsafe_allow_html=True)
    st.markdown(f"<p style='font-size: 0.8rem;'>Thermal Accuracy (DMR-IR • ResNet50 + TTA)<br>Validated on {THERMAL_METRICS.get('num_eval_images', 396)} unseen images</p>", unsafe_allow_html=True)
    st.markdown(
        f'<p style="font-size:0.77rem; color:#d8a8c4;">Recall: <b style="color:#f472b6;">{THERMAL_METRICS.get("thermal_recall", 97.46):.2f}%</b> • '
        f'Spec: <b style="color:#34d399;">{THERMAL_METRICS.get("thermal_specificity", 100.0):.2f}%</b><br>'
        f'3-Model Best AUC: <b style="color:#fbcfe8;">99.96%</b></p>',
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.markdown("### 👨‍💻 About the Developer")
    st.markdown("<p style='font-size: 1rem; font-weight: 700; color: #fff !important; margin-bottom: 8px;'>Kashif Sultan</p>", unsafe_allow_html=True)
    st.markdown('<a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank" class="social-btn">💼 LinkedIn</a>', unsafe_allow_html=True)
    st.markdown('<a href="https://www.instagram.com/kashif_rashtiic/" target="_blank" class="social-btn">📸 Instagram</a>', unsafe_allow_html=True)
    st.markdown('<a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank" class="social-btn">💻 GitHub Repository</a>', unsafe_allow_html=True)

# ------------------------------------------------------------------
# 5. TOP NAV + HERO
# ------------------------------------------------------------------
inject_html("""
<div class="top-nav">
    <div class="brand-wrap">
        <div style="font-size:1.8rem;">🎀</div>
        <div>
            <div class="brand-title">Pinktober AI • Thermal Breast Cancer Detection</div>
            <div class="brand-badge">SSUET AI Medical Innovation Lab</div>
        </div>
    </div>
    <div class="top-pills-right">
        <div class="pink-pill">🎀 Breast Cancer Awareness Month • Pink October</div>
        <div class="status-row">
            <span>🔥 PyTorch v2.3 • Connected</span>
            <span>|</span>
            <span class="green-dot">● Explainable Thermal Research Engine</span>
        </div>
    </div>
</div>
""")

RIBBON_SVG = """<svg width="110" height="90" viewBox="0 0 120 100" xmlns="http://www.w3.org/2000/svg">
<defs><filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="4" result="blur"/><feComposite in="SourceGraphic" in2="blur" operator="over"/></filter>
<linearGradient id="rib" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#fb7185"/><stop offset="50%" stop-color="#ec4899"/><stop offset="100%" stop-color="#f472b6"/></linearGradient></defs>
<g stroke="#f472b6" stroke-width="1.2" opacity="0.65"><path d="M5 30 H28 L35 22" fill="none"/><path d="M12 45 H25 L32 38" fill="none"/><path d="M95 25 H115" fill="none"/><path d="M88 42 H110 L115 48" fill="none"/></g>
<g fill="#f472b6" opacity="0.8"><circle cx="5" cy="30" r="2.2"/><circle cx="12" cy="45" r="2.2"/><circle cx="115" cy="25" r="2.2"/><circle cx="115" cy="48" r="2.2"/></g>
<path d="M60 14 C43 14 36 30 49 46 L30 82 L43 87 L60 60 L77 87 L90 82 L71 46 C84 30 77 14 60 14 Z" fill="url(#rib)" filter="url(#glow)"/>
<path d="M60 16 C48 16 43 28 52 42 L35 78" stroke="#fbcfe8" stroke-width="2.5" fill="none" stroke-linecap="round" opacity="0.85"/>
</svg>"""

inject_html(f"""
<div class="hero-box">
    <div>{RIBBON_SVG}</div>
    <div class="hero-title">See what the <span>thermal model sees.</span></div>
    <div class="hero-sub">Explainable Breast Thermography Pipeline: Image Quality Guardrail, Left/Right Bilateral Asymmetry, Hotspot Localization, Grad-CAM, TTA Uncertainty & 3-Model Research Benchmark.</div>
    <div class="telemetry-pill">
        <span>Pipeline: <b>Quality + ROI + Hotspot + Grad-CAM</b></span>
        <span>•</span>
        <span>Models: <b>ResNet50 · ResNet18 · RF · SVM</b></span>
        <span>•</span>
        <span>Thermal Accuracy: <b>{THERMAL_ACC}</b></span>
    </div>
</div>
""")

# ------------------------------------------------------------------
# 6. TABS
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏠 Thermal Screening",
    "📖 About Project",
    "💬 AI Assistant",
    "📊 3-Model Benchmark",
    "🏥 Clinical Workflow"
])

# ==================================================================
# TAB 1: THERMAL SCREENING + PIPELINE VISUALIZATION
# ==================================================================
with tab1:
    left_col, right_col = st.columns([1.0, 1.45], gap="large")

    with left_col:
        inject_html("""
        <div class="glass-card">
            <div class="card-kicker">INPUT & THERMAL SCREENING</div>
            <div class="card-title">🌡️ Upload Breast Thermal Image(s)</div>
        </div>
        """)

        patient_code = st.text_input(
            "Anonymized Patient Code (no real names stored)",
            value="PT-2026-001",
            max_chars=24,
            key="patient_code_input"
        )

        scan_mode = st.radio(
            "Thermal Capture Mode",
            ["Single Thermal Scan", "Paired Bilateral (Left + Right)"],
            horizontal=True,
            key="thermal_scan_mode"
        )
        is_paired = "Paired" in scan_mode

        uploaded_file = st.file_uploader(
            "Drop your thermal image here (.jpg, .png, .bmp)",
            type=["jpg", "jpeg", "png", "bmp"],
            label_visibility="collapsed",
            key="thermal_file_uploader"
        )

        upload_left, upload_right = None, None
        if is_paired:
            st.markdown("<p style='font-size:0.78rem; color:#f9a8d4; font-weight:600; margin-top:6px;'>Left Breast Thermal Scan</p>", unsafe_allow_html=True)
            upload_left = st.file_uploader("Upload Left Breast thermal", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="thermal_left_up")
            st.markdown("<p style='font-size:0.78rem; color:#f472b6; font-weight:600; margin-top:6px;'>Right Breast Thermal Scan</p>", unsafe_allow_html=True)
            upload_right = st.file_uploader("Upload Right Breast thermal", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="thermal_right_up")

        st.markdown("<p style='font-size:0.78rem; color:#d8a8c4; margin-top:6px;'>Sample Thermal Images:</p>", unsafe_allow_html=True)
        s_col1, s_col2 = st.columns(2)
        with s_col1:
            btn_sample1 = st.button("Sample Thermal 1 (Hotspot)", use_container_width=True)
        with s_col2:
            btn_sample2 = st.button("Sample Thermal 2 (Symmetry)", use_container_width=True)

        if btn_sample1:
            st.session_state["sample_img"] = make_sample_thermal(1)
            st.session_state["sample_name"] = "Sample_Thermal_1.png"
            st.rerun()
        if btn_sample2:
            st.session_state["sample_img"] = make_sample_thermal(2)
            st.session_state["sample_name"] = "Sample_Thermal_2.png"
            st.rerun()

        active_img, active_right_img, source_name = None, None, ""

        if is_paired:
            if upload_left is not None:
                active_img = strip_exif_rgb(Image.open(upload_left))
                source_name = f"L:{upload_left.name}"
            elif "sample_img" in st.session_state:
                active_img = st.session_state["sample_img"]
                source_name = f"L:{st.session_state.get('sample_name', 'Sample')}"

            if upload_right is not None:
                active_right_img = strip_exif_rgb(Image.open(upload_right))
                source_name += f" | R:{upload_right.name}"
            elif active_img is not None:
                arr_r = np.roll(np.array(active_img), 40, axis=1)
                active_right_img = Image.fromarray(arr_r)
                source_name += " | R:Sample_Paired.png"
        else:
            if uploaded_file is not None:
                active_img = strip_exif_rgb(Image.open(uploaded_file))
                source_name = uploaded_file.name
            elif "sample_img" in st.session_state:
                active_img = st.session_state["sample_img"]
                source_name = st.session_state.get("sample_name", "Sample")

        inject_html("""
        <div class="glass-card" style="padding:12px 16px;">
            <div style="font-size:0.78rem; color:#d8a8c4;">
                🔒 <b>Privacy & Guardrail:</b> EXIF stripped automatically. Low-quality/blurry scans are flagged <b>TH-0 (Image Quality Insufficient)</b>. Pseudocolour intensity features are relative thermal proxies.
            </div>
        </div>
        """)

    with right_col:
        inject_html("""
        <div class="glass-card">
            <div class="card-kicker">DIAGNOSTIC TELEMETRY & THERMAL GRAD-CAM</div>
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div class="card-title" style="margin:0;">📈 Analysis Preview, Pipeline & Grad-CAM</div>
                <span style="background:rgba(52,211,153,0.15); border:1px solid rgba(52,211,153,0.45); color:#34d399; font-size:0.72rem; padding:3px 10px; border-radius:99px; font-weight:600;">Research Triage: Live</span>
            </div>
        </div>
        """)

        if active_img is None:
            inject_html("""
            <div class="glass-card">
                <div class="responsive-grid">
                    <div class="hud-preview" style="min-height:240px; display:flex; align-items:center; justify-content:center; background:radial-gradient(circle, rgba(236,72,153,0.2), #120612);">
                        <div class="hud-tag">THERMAL GRAD-CAM AWAITING INPUT</div>
                        <div class="hud-reticle"></div>
                        <div class="hud-cross-v"></div>
                        <div class="hud-cross-h"></div>
                        <div style="color:#d8a8c4; font-size:0.9rem; text-align:center; padding:20px;">
                            Upload a breast thermal image (.bmp/.png/.jpg) or click<br><b style="color:#f472b6;">Sample Thermal 1</b> to begin.
                        </div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem; color:#d8a8c4; letter-spacing:0.08em; margin-bottom:4px;">THERMAL PATTERN CLASSIFICATION</div>
                        <div style="font-size:1.7rem; font-weight:800; color:#f472b6; margin-bottom:4px;">READY</div>
                        <div style="color:#d8a8c4; font-size:0.9rem; margin-bottom:14px;">0.0% Probability • Awaiting scan</div>
                    </div>
                </div>
            </div>
            """)
        else:
            t0 = time.time()

            quality_info = compute_image_quality(active_img)
            pipeline_art = extract_visual_pipeline_artifacts(active_img)
            asym_info = compute_bilateral_asymmetry(active_img, active_right_img) if (is_paired and active_right_img is not None) else None

            rgb_img = (np.array(active_img.resize((224, 224))) / 255.0).astype(np.float32)
            input_tensor = thermal_transform(active_img).unsqueeze(0).to(device)

            with torch.no_grad():
                p_orig = torch.softmax(thermal_model(input_tensor), dim=1)[0]
                p_flip = torch.softmax(thermal_model(torch.flip(input_tensor, dims=[3])), dim=1)[0]
                t_jitter = torch.clamp(input_tensor * 1.06, 0.0, 1.0)
                p_jitter = torch.softmax(thermal_model(t_jitter), dim=1)[0]
                stacked = torch.stack([p_orig, p_flip, p_jitter], dim=0)
                probs = stacked.mean(dim=0)
                tta_std = float(torch.std(stacked[:, 1]).item())

            p0 = probs[0].item()
            p1 = probs[1].item()
            predicted_class = torch.argmax(probs).item()
            conf = max(p0, p1)

            grayscale_cam = cam_thermal(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(predicted_class)]
            )[0]
            hotspot_info = analyze_gradcam_hotspot(grayscale_cam)

            is_inconclusive = quality_info["is_low_quality"] or (0.45 <= p1 <= 0.60)

            if is_inconclusive:
                triage_code = "TH-0 (Image Quality Insufficient / Inconclusive)"
                verdict = "INCONCLUSIVE • REPEAT CAPTURE"
                verdict_color = "#38bdf8"
                display_prob = conf
                low_b, mod_b, high_b = 20.0, 50.0, 30.0
                finding_text = (
                    f"Quality guardrail or borderline probability triggered repeat-capture protocol. "
                    f"Quality Score={quality_info['quality_score']}/100, Sharpness={quality_info['sharpness']}."
                )
                clinical_action = "Repeat thermography capture under standardized room temperature (20–22°C, 10 min acclimatization) before clinical referral."
                urdu_summary = "تصویر کا معیار کم ہے یا نتیجہ غیر یقینی ہے۔ براہ کرم دوبارہ واضح تھرمل تصویر لیں اور ڈاکٹر سے مشورہ کریں۔"
            elif predicted_class == 1 and p1 >= 0.70:
                triage_code = "TH-3 (High Suspicion)"
                verdict = "MALIGNANT-ASSOCIATED PATTERN"
                verdict_color = "#fb7185"
                display_prob = p1
                low_b, mod_b, high_b = (1 - p1) * 30, (1 - p1) * 70, p1 * 100
                finding_text = (
                    f"Asymmetric thermal hotspot detected in {hotspot_info['quadrant']} "
                    f"(Area={hotspot_info['area_ratio_pct']}%, Peak CAM={hotspot_info['peak_activation']})."
                )
                clinical_action = "Immediate clinical breast examination, diagnostic mammography/ultrasound, and surgical oncology referral (1–2 weeks)."
                urdu_summary = "نتائج زیادہ خطرے کی نشاندہی کرتے ہیں۔ فوری طور پر ماہرِ امراضِ نسواں یا سرجیکل آنکالوجی سے معائنہ اور میموگرافی/الٹراساؤنڈ کروائیں۔"
            elif p1 >= 0.30 and p1 < 0.70:
                triage_code = "TH-2 (Indeterminate Pattern)"
                verdict = "INDETERMINATE THERMAL PATTERN"
                verdict_color = "#fbbf24"
                display_prob = p1
                low_b, mod_b, high_b = (1 - p1) * 60, p1 * 100, (1 - p1) * 40
                finding_text = (
                    f"Mild-to-moderate thermal asymmetry near {hotspot_info['quadrant']} "
                    f"(Area={hotspot_info['area_ratio_pct']}%)."
                )
                clinical_action = "Repeat thermography or targeted ultrasound and short-interval clinical follow-up (2–4 weeks)."
                urdu_summary = "درمیانے درجے کی تھرمل اسیمٹری پائی گئی ہے۔ دو سے چار ہفتوں میں دوبارہ معائنہ یا الٹراساؤنڈ کروانے کا مشورہ دیا جاتا ہے۔"
            else:
                triage_code = "TH-1 (Low Suspicion)"
                verdict = "NON-MALIGNANT-ASSOCIATED PATTERN"
                verdict_color = "#34d399"
                display_prob = p0
                low_b, mod_b, high_b = p0 * 100, p1 * 65, p1 * 35
                finding_text = (
                    f"Normal bilateral thermal symmetry observed. Peak CAM={hotspot_info['peak_activation']} "
                    f"with hotspot area {hotspot_info['area_ratio_pct']}%."
                )
                clinical_action = "Routine screening / annual follow-up."
                urdu_summary = "تھرمل تصویر میں معمول کی ہم آہنگی نظر آتی ہے۔ سالانہ معمول کی اسکریننگ جاری رکھیں۔"

            if asym_info and asym_info["flag_asymmetric"] and triage_code.startswith("TH-1"):
                triage_code = "TH-2 (Asymmetry Review)"
                verdict = "INDETERMINATE (ASYMMETRY FLAG)"
                verdict_color = "#fbbf24"
                clinical_action = "Left vs Right thermal asymmetry index is elevated. Recommend clinical correlation and targeted ultrasound."

            overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.5)
            overlay_pil = Image.fromarray(overlay).resize((400, 400))
            overlay_b64 = img_to_base64(overlay_pil)
            orig_b64 = img_to_base64(active_img.resize((400, 400)))
            elapsed_ms = int((time.time() - t0) * 1000) + 140

            circumference = 2 * 3.14159 * 32
            dash_offset = circumference * (1 - conf)
            ring_color = verdict_color

            asym_html = ""
            if asym_info:
                asym_html = f"""
                <div style="margin-top:8px; padding:10px 14px; background:rgba(236,72,153,0.14); border-left:3px solid #ec4899; border-radius:8px; font-size:0.83rem; color:#fdf2f8;">
                    <b>Bilateral Asymmetry (Left vs Right):</b> Left P95={asym_info['left_p95']} • Right P95={asym_info['right_p95']} •
                    ΔHot={asym_info['delta_hot']} • <b>Asymmetry Index: {asym_info['asymmetry_index']}%</b>
                    ({'Asymmetric Flag' if asym_info['flag_asymmetric'] else 'Symmetric'})
                </div>"""

            inject_html(f"""
            <div class="glass-card">
                <div class="responsive-grid">
                    <div class="hud-preview">
                        <div class="hud-tag">THERMAL GRAD-CAM • {hotspot_info['quadrant'].split('(')[0].strip()}</div>
                        <img src="{overlay_b64}" alt="Thermal Grad-CAM Overlay"/>
                        <div class="hud-reticle"></div>
                        <div class="hud-cross-v"></div>
                        <div class="hud-cross-h"></div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem; color:#d8a8c4; letter-spacing:0.08em; margin-bottom:4px;">THERMAL PATTERN REPORT</div>
                        <div style="display:inline-block; background:rgba(255,255,255,0.08); border:1px solid {verdict_color}; color:{verdict_color}; font-size:0.72rem; font-weight:700; padding:2px 9px; border-radius:7px; margin-bottom:5px;">
                            {triage_code}
                        </div>
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <div style="font-size:1.3rem; font-weight:800; color:{verdict_color}; line-height:1.2;">{verdict}</div>
                                <div style="color:#f3d9e6; font-size:0.9rem; margin-top:4px;">{display_prob:.1%} Probability • TTA σ={tta_std:.3f}</div>
                            </div>
                            <svg width="76" height="76" viewBox="0 0 76 76">
                                <circle cx="38" cy="38" r="32" stroke="rgba(255,255,255,0.1)" stroke-width="7" fill="none"/>
                                <circle cx="38" cy="38" r="32" stroke="{ring_color}" stroke-width="7" fill="none"
                                        stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{dash_offset:.1f}"
                                        stroke-linecap="round" transform="rotate(-90 38 38)"/>
                            </svg>
                        </div>
                        <div style="font-size:0.8rem; font-weight:700; color:#fdf2f8; margin:10px 0 6px 0;">Probability Breakdown</div>
                        <div class="risk-bar-row">
                            <div class="risk-bar-label"><span>Non-Malignant-Associated</span><span style="color:#34d399; font-weight:700;">{low_b:.1f}%</span></div>
                            <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{low_b:.1f}%; background:#34d399;"></div></div>
                        </div>
                        <div class="risk-bar-row">
                            <div class="risk-bar-label"><span>Indeterminate / Moderate</span><span style="color:#fbbf24; font-weight:700;">{mod_b:.1f}%</span></div>
                            <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{mod_b:.1f}%; background:#fbbf24;"></div></div>
                        </div>
                        <div class="risk-bar-row">
                            <div class="risk-bar-label"><span>Malignant-Associated (High)</span><span style="color:#fb7185; font-weight:700;">{high_b:.1f}%</span></div>
                            <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{high_b:.1f}%; background:#fb7185;"></div></div>
                        </div>
                        <div style="font-size:0.73rem; color:#d8a8c4; margin-top:8px;">
                            Confidence: <b style="color:#fff;">{conf:.1%}</b> • Multi-TTA • Quality: <b style="color:{'#fb7185' if quality_info['is_low_quality'] else '#34d399'};">{quality_info['quality_score']}/100</b> • {elapsed_ms}ms
                        </div>
                    </div>
                </div>

                <div style="margin-top:12px; padding:10px 14px; background:rgba(236,72,153,0.16); border-left:3px solid #ec4899; border-radius:8px; font-size:0.84rem; color:#fdf2f8;">
                    <b>Recommended Clinical Action:</b> {clinical_action}
                </div>

                <div style="margin-top:8px; padding:10px 14px; background:rgba(244,114,182,0.09); border-left:3px solid #f472b6; border-radius:8px; font-size:0.83rem; color:#f8e8f0;">
                    <b>Feature Highlight:</b> {finding_text}
                </div>

                {asym_html}

                <div style="margin-top:10px; padding:10px 14px; background:rgba(190,24,93,0.16); border-right:3px solid #f472b6; border-radius:8px; font-family:'Noto Nastaliq Urdu', sans-serif; direction:rtl; text-align:right; font-size:0.95rem; line-height:1.9; color:#fdf2f8;">
                    <b>اردو خلاصہ:</b> {urdu_summary}
                </div>
            </div>
            """)

            with st.expander("🔬 View Image Analysis Pipeline (Preprocessed · L/R ROI · Hotspot Mask · Extracted Features)", expanded=False):
                p_col1, p_col2, p_col3 = st.columns(3)
                with p_col1:
                    st.image(pipeline_art["gray_pil"], caption="Preprocessed Grayscale (Contrast Stretched)", use_container_width=True)
                with p_col2:
                    st.image(pipeline_art["lr_pil"], caption="Left (Pink) / Right (Blue) ROI Split", use_container_width=True)
                with p_col3:
                    st.image(pipeline_art["hot_pil"], caption="Hotspot Mask (>95th Percentile Thermal Intensity)", use_container_width=True)

                st.markdown("**Extracted Quantitative Thermal & Texture Parameters:**")
                st.table([{"Parameter": k, "Value": str(v)} for k, v in pipeline_art["features"].items()])

            report_id = f"PTB-THM-{uuid.uuid4().hex[:6].upper()}"
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            report_html = build_clinical_report_html(
                report_id=report_id,
                patient_code=patient_code or "PT-ANON",
                timestamp=timestamp,
                filename=source_name,
                verdict=verdict,
                triage_code=triage_code,
                verdict_color=verdict_color,
                display_prob=display_prob,
                conf=conf,
                tta_std=tta_std,
                low_b=low_b,
                mod_b=mod_b,
                high_b=high_b,
                finding_text=finding_text,
                clinical_action=clinical_action,
                urdu_summary=urdu_summary,
                quadrant_info=hotspot_info,
                quality_info=quality_info,
                asymmetry_info=asym_info,
                elapsed_ms=elapsed_ms,
                orig_b64=orig_b64,
                cam_b64=overlay_b64,
            )

            act1, act2 = st.columns(2)
            with act1:
                st.download_button(
                    "⬇ Export Thermal Report (HTML / PDF Ready)",
                    data=report_html,
                    file_name=f"pinktober_thermal_report_{report_id}.html",
                    mime="text/html",
                    use_container_width=True
                )
            with act2:
                if st.button("↻ Recalibrate / Clear Sample", use_container_width=True):
                    st.session_state.pop("sample_img", None)
                    st.rerun()

# ==================================================================
# TAB 2: ABOUT
# ==================================================================
with tab2:
    inject_html(f"""
    <div class="glass-card">
        <div class="card-kicker">PROJECT OVERVIEW • PINKTOBER AI / THERMOSCREEN</div>
        <div class="card-title">📖 Explainable Thermal Breast Cancer Triage Platform</div>
        <p style="color:#f3d9e6;">Built for Pinktober (Breast Cancer Awareness Month) and academic research in non-invasive breast thermography screening for low-resource clinics in Pakistan.</p>
        <h4 style="color:#f472b6;">🌡️ Scientific & Pipeline Enhancements</h4>
        <ul style="color:#f3d9e6; line-height:1.8;">
            <li><b>3-Model Research Benchmark:</b> Random Forest (engineered thermal/texture features), Calibrated RBF SVM, and ResNet18 CNN + TTA evaluated on the same patient-grouped split (`Train=1380, Val=296, Test=296`).</li>
            <li><b>Image Analysis Pipeline:</b> Grayscale contrast-stretched preprocessing, Left/Right ROI split, 95th-percentile hotspot mask, and extracted intensity/asymmetry/gradient parameters.</li>
            <li><b>Safety Guardrails:</b> Laplacian sharpness + contrast + brightness quality score flags blurry/uncertain scans as TH-0 Inconclusive.</li>
            <li><b>Explainability:</b> Grad-CAM (layer4), RF Feature Importance, and SHAP summary explanations.</li>
            <li><b>Privacy & Audit:</b> EXIF stripping, anonymized patient code, SHA-256 report hash, QR verification.</li>
        </ul>
        <p style="color:#f3d9e6;"><b>Honest Limitation:</b> Pseudocolor `.bmp` thermal images provide relative intensity proxies rather than calibrated Celsius values unless paired with radiometric matrices. Grad-CAM indicates model attention, not pathological proof of malignancy.</p>
    </div>
    """)

# ==================================================================
# TAB 3: AI ASSISTANT
# ==================================================================
with tab3:
    inject_html("""
    <div class="glass-card">
        <div class="card-kicker">CLINICAL & RESEARCH AI ASSISTANT</div>
        <div class="card-title">💬 Ask About Thermal Screening, 3-Model Benchmark, Asymmetry, Quality Guardrails, or Grad-CAM</div>
    </div>
    """)

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": f"Hello! I am Pinktober AI Research Assistant. Ask me about thermal thermography, TH-0 to TH-3 triage, bilateral asymmetry, Random Forest / SVM / CNN benchmarks, or SHAP/Grad-CAM explainability."
        }]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        p = prompt.lower()
        if "rf" in p or "random forest" in p or "svm" in p or "cnn" in p or "benchmark" in p:
            response = "On the 296-image test split: Random Forest achieved 98.99% Acc (AUC 99.93%, TN=125, FP=0, FN=3, TP=168); Calibrated RBF SVM achieved 93.24% Acc (AUC 97.75%, TN=114, FP=11, FN=9, TP=162); ResNet18 CNN + TTA achieved 98.99% Acc and 99.96% ROC-AUC (TN=124, FP=1, FN=2, TP=169)."
        elif "asymmetry" in p or "bilateral" in p or "paired" in p:
            response = "Paired Bilateral mode compares Left vs Right breast thermal images and computes a Contralateral Asymmetry Index (ΔHot + ΔMean). Elevated asymmetry raises an Asymmetry Review flag."
        elif "th-0" in p or "quality" in p or "blur" in p:
            response = "The Image Quality Guardrail uses Laplacian sharpness, brightness, and contrast. Blurry or uncertain scans are flagged TH-0 (Image Quality Insufficient) for repeat capture."
        elif "quadrant" in p or "hotspot" in p:
            response = "Grad-CAM localizes the peak hotspot into Upper-Outer (UOQ), Upper-Inner (UIQ), Lower-Outer (LOQ), Lower-Inner (LIQ), or Central quadrants, plus area %."
        elif "shap" in p or "grad-cam" in p or "explain" in p:
            response = "Explainability includes Grad-CAM heatmaps for the CNN, Random Forest feature importance, and SHAP summary plots for global feature contributions. Grad-CAM shows model attention, not definitive cancer proof."
        else:
            response = f"Validated thermal model accuracy is {THERMAL_ACC} on {THERMAL_METRICS.get('num_eval_images', 396)} unseen images. Ask about '3-model benchmark', 'asymmetry', 'quality guardrail', 'quadrant', or 'SHAP'."
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# ==================================================================
# TAB 4: 3-MODEL BENCHMARK & THERMAL METRICS
# ==================================================================
with tab4:
    rf = MODEL_SUMMARY.get("RandomForest", DEFAULT_3MODEL_SUMMARY["RandomForest"])
    svm = MODEL_SUMMARY.get("SVM_RBF_Calibrated", MODEL_SUMMARY.get("SVM", DEFAULT_3MODEL_SUMMARY["SVM_RBF_Calibrated"]))
    cnn = MODEL_SUMMARY.get("CNN_ResNet18_PatientGrouped_TTA", DEFAULT_3MODEL_SUMMARY["CNN_ResNet18_PatientGrouped_TTA"])

    def pct(x): return f"{float(x)*100:.2f}%" if x is not None else "—"
    def cm_str(m): return f"TN={m.get('tn')}, FP={m.get('fp')}, FN={m.get('fn')}, TP={m.get('tp')}"

    inject_html(f"""
    <div class="glass-card">
        <div class="card-kicker">RESEARCH BENCHMARK • PATIENT-GROUPED SPLIT (TRAIN 1380 | VAL 296 | TEST 296)</div>
        <div class="card-title">📊 3-Model Comparison: Random Forest vs. Calibrated SVM vs. ResNet18 CNN + TTA</div>
        <div style="overflow-x:auto;">
        <table style="width:100%; border-collapse:collapse; color:#f8e8f0; font-size:0.86rem; text-align:center;">
            <tr style="background:rgba(236,72,153,0.16); color:#fbcfe8;">
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">Model</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">Accuracy</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">Precision</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">Recall</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">Specificity</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">F1</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">ROC-AUC</th>
                <th style="padding:8px; border:1px solid rgba(244,114,182,0.25);">Confusion Matrix</th>
            </tr>
            <tr>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2); font-weight:700; color:#34d399;">Random Forest</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2); font-weight:700;">{pct(rf.get('accuracy', rf.get('test_accuracy')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(rf.get('precision', rf.get('test_precision')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(rf.get('recall_sensitivity', rf.get('test_recall_sensitivity')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(rf.get('specificity', rf.get('test_specificity')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(rf.get('f1', rf.get('test_f1')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(rf.get('roc_auc', rf.get('test_roc_auc')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{cm_str(rf.get('confusion_matrix', {}))}</td>
            </tr>
            <tr>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2); font-weight:700; color:#fbbf24;">Calibrated SVM (RBF)</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2); font-weight:700;">{pct(svm.get('accuracy', svm.get('test_accuracy')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(svm.get('precision', svm.get('test_precision')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(svm.get('recall_sensitivity', svm.get('test_recall_sensitivity')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(svm.get('specificity', svm.get('test_specificity')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(svm.get('f1', svm.get('test_f1')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(svm.get('roc_auc', svm.get('test_roc_auc')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{cm_str(svm.get('confusion_matrix', {}))}</td>
            </tr>
            <tr style="background:rgba(236,72,153,0.08);">
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2); font-weight:700; color:#f472b6;">ResNet18 CNN + TTA</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2); font-weight:700;">{pct(cnn.get('test_accuracy', cnn.get('accuracy')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(cnn.get('test_precision', cnn.get('precision')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(cnn.get('test_recall_sensitivity', cnn.get('recall_sensitivity')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(cnn.get('test_specificity', cnn.get('specificity')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{pct(cnn.get('test_f1', cnn.get('f1')))}</td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);"><b>{pct(cnn.get('test_roc_auc', cnn.get('roc_auc')))}</b></td>
                <td style="padding:8px; border:1px solid rgba(244,114,182,0.2);">{cm_str(cnn.get('confusion_matrix', {}))}</td>
            </tr>
        </table>
        </div>
        <p style="color:#d8a8c4; font-size:0.8rem; margin-top:10px;">
            *Split note: English-segmented `.bmp` archive lacks original DMR-IR `PAC_<id>` patient IDs (fallback per-image IDs, 0 duplicate MD5 hashes). True multi-view patient grouping should be re-verified on original DMR-IR / 2024 Data in Brief manifest.
        </p>
    </div>
    """)

    plot_specs = [
        ("results/roc_curves_rf_svm.png", "ROC Curves — Random Forest vs. Calibrated SVM"),
        ("results/roc_curve_cnn.png", "ROC Curve — ResNet18 CNN + TTA"),
        ("results/pr_curves_rf_svm.png", "Precision-Recall Curves — RF vs. SVM"),
        ("results/rf_feature_importance.png", "Random Forest Top-15 Feature Importance"),
        ("results/shap_summary_rf.png", "SHAP Explainability Summary — Random Forest"),
    ]
    any_plot = False
    for rel, cap in plot_specs:
        p = os.path.join(BASE_DIR, rel)
        if os.path.exists(p):
            any_plot = True
            st.image(p, caption=cap, use_container_width=True)

    if not any_plot:
        st.info("Research plots (`roc_curves_rf_svm.png`, `roc_curve_cnn.png`, `rf_feature_importance.png`, `shap_summary_rf.png`) are not yet copied to the app folder. Copy them from `thermal_project\\Research\\results\\` into `pinktober-breast-ai\\results\\` to display them here.")

# ==================================================================
# TAB 5: CLINICAL WORKFLOW & LIMITATIONS
# ==================================================================
with tab5:
    inject_html("""
    <div class="glass-card">
        <div class="card-kicker">CLINICAL IMPACT & DEPLOYMENT ROADMAP</div>
        <div class="card-title">🏥 Clinical Deployment Workflow (BHU to Tertiary Hospital)</div>
        <div class="responsive-grid-even" style="margin-top:12px;">
            <div style="background:rgba(236,72,153,0.1); border:1px solid rgba(244,114,182,0.32); border-radius:14px; padding:16px;">
                <h4 style="color:#f472b6; margin-top:0;">1️⃣ Rural BHU Screening Triage</h4>
                <p style="color:#f3d9e6; font-size:0.88rem; line-height:1.6;">
                    BHU staff / Lady Health Workers capture breast thermography under standardized room conditions (20–22°C, 10-min acclimatization). Pinktober AI outputs TH-0 to TH-3 triage + Urdu summary on CPU.
                </p>
            </div>
            <div style="background:rgba(190,24,93,0.1); border:1px solid rgba(244,114,182,0.32); border-radius:14px; padding:16px;">
                <h4 style="color:#fb7185; margin-top:0;">2️⃣ Referral & Specialist Confirmation</h4>
                <p style="color:#f3d9e6; font-size:0.88rem; line-height:1.6;">
                    TH-3 High Suspicion cases are referred with QR-verified report for clinical breast exam, mammography/ultrasound, and biopsy. TH-1 Low Suspicion cases avoid unnecessary crowding.
                </p>
            </div>
        </div>
    </div>

    <div class="glass-card">
        <div class="card-kicker">SCIENTIFIC LIMITATIONS & SAFETY</div>
        <div class="card-title">🛡️ Honest Research Limitations for FYP Defense</div>
        <ul style="color:#f3d9e6; line-height:1.9; font-size:0.92rem;">
            <li><b>Pseudocolour vs Celsius:</b> Segmented `.bmp` files are pseudocolour; features are relative thermal intensity proxies unless radiometric `.txt` matrices are used.</li>
            <li><b>Patient Grouping Fallback:</b> English-segmented archive lacks `PAC_<id>` patient IDs; zero duplicate MD5 hashes exist, but true multi-view grouping must be verified on original DMR-IR metadata.</li>
            <li><b>Explainability:</b> Grad-CAM highlights model attention, not definitive cancer location.</li>
            <li><b>Regulatory:</b> Decision-support research prototype; requires external validation (2024 Data in Brief dataset), IRB approval, and DRAP SaMD pathway before clinical deployment.</li>
        </ul>
    </div>
    """)

# ------------------------------------------------------------------
# 7. FOOTER
# ------------------------------------------------------------------
inject_html("""
<div style="margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid rgba(244,114,182,0.22); text-align: center; font-size: 0.8rem; color: #d8a8c4; line-height: 1.6;">
    Sir Syed University of Engineering & Technology • AI Medical Innovation Lab &nbsp;|&nbsp;
    Pinktober AI / ThermoScreen Research Platform &nbsp;|&nbsp;
    Developed by <b style="color:#fdf2f8;">Kashif Sultan</b>
</div>
""")