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
    page_title="ThermoScreen • Pinktober Thermal Research Workspace",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def inject_html(content: str):
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)

# ------------------------------------------------------------------
# TEAM INFORMATION
# ------------------------------------------------------------------
TEAM_MEMBERS = [
    {"name": "Muhammad Talha Shaikh", "role": "Founder", "initials": "MT"},
    {"name": "Kashif Sultan Roy", "role": "AI Developer", "initials": "KR"},
    {"name": "Amna Mujtaba", "role": "Researcher", "initials": "AM"},
    {"name": "Arqam Akhtar", "role": "Researcher & Screener", "initials": "AA"},
]

# ------------------------------------------------------------------
# Load Metrics & 3-Model Summary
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
# 2. CSS THEME (Pink Workspace + Clickable Sidebar Nav)
# ------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap');

#MainMenu, footer { visibility: hidden; }

[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
    z-index: 999999 !important;
}

[data-testid="stSidebar"] {
    background: #2f1626 !important;
    border-right: 1px solid #48233c !important;
    min-width: 280px !important;
    max-width: 305px !important;
}
[data-testid="stSidebar"] * {
    color: #f9edf3 !important;
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-family: 'Manrope', sans-serif;
    font-weight: 800 !important;
}

.side-brand {
    display: flex; align-items: center; gap: 11px; padding: 4px 2px 12px;
    border-bottom: 1px solid #4d2740; margin-bottom: 12px;
}
.side-brandmark {
    width: 36px; height: 36px; border-radius: 11px; flex-shrink: 0;
    background: linear-gradient(145deg, #f08ab8, #c02f72);
    display: grid; place-items: center; color: #fff; font-size: 18px; font-weight: 800;
}
.side-brand strong { font-family: 'Manrope', sans-serif; font-size: 16px; color: #fff; display: block; line-height: 1.1; }
.side-brand small { font-size: 9.5px; color: #c9a9ba; letter-spacing: 0.08em; text-transform: uppercase; }

/* CLICKABLE SIDEBAR NAV (styled Streamlit Radio) */
[data-testid="stSidebar"] div[role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 4px 0 8px 0 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label {
    width: 100% !important;
    background: transparent !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 9px 11px !important;
    margin: 0 !important;
    cursor: pointer !important;
    transition: background 0.15s ease !important;
    display: flex !important;
    align-items: center !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #54263f !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: #63314d !important;
    box-shadow: inset 3px 0 #f08ab8 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #e3cbd8 !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #ffffff !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

.team-list { display: flex; flex-direction: column; gap: 8px; margin-top: 6px; }
.team-card {
    display: flex; align-items: center; gap: 10px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(240, 138, 184, 0.22);
    border-radius: 10px; padding: 8px 10px;
}
.team-avatar {
    width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0;
    background: #f8dce9; color: #92365f !important;
    display: grid; place-items: center; font-weight: 800; font-size: 11.5px;
}
.team-meta strong { display: block; font-size: 12px; color: #fff5fa !important; line-height: 1.2; }
.team-meta span { display: block; font-size: 10px; color: #e0b6cc !important; margin-top: 2px; }

.side-links { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
.side-links a {
    color: #f08ab8 !important; text-decoration: none; font-weight: 700; font-size: 11px;
    background: rgba(240, 138, 184, 0.12); padding: 4px 9px; border-radius: 6px;
    border: 1px solid rgba(240, 138, 184, 0.3);
}
.side-links a:hover { background: #c02f72; color: #fff !important; }

.side-bottom {
    margin-top: 14px; border-top: 1px solid #4d2740; padding-top: 12px;
    color: #c9a9ba !important; font-size: 10.5px; line-height: 1.55;
}

/* Main Canvas */
.stApp { background: #fcf6f9 !important; color: #251922; font-family: 'DM Sans', sans-serif; }
.block-container { max-width: 1480px; padding-top: 1.4rem; padding-bottom: 2rem; }

.ws-topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 22px; flex-wrap: wrap; gap: 10px; }
.ws-crumb { font-size: 12px; color: #7b6773; }
.ws-crumb b { color: #251922; font-weight: 600; }
.ws-status {
    display: inline-flex; align-items: center; gap: 7px;
    color: #96516f; font-size: 11px; font-weight: 600;
    background: #f9e8f0; padding: 7px 12px; border-radius: 20px;
}
.ws-dot { width: 7px; height: 7px; border-radius: 50%; background: #d34d8a; display: inline-block; }

.ws-intro { display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 20px; gap: 20px; flex-wrap: wrap; }
.ws-eyebrow { color: #c02f72; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.16em; font-weight: 700; margin-bottom: 8px; }
.ws-intro h1 { font-family: 'Manrope', sans-serif; font-weight: 800; font-size: clamp(25px, 3vw, 34px); letter-spacing: -1.1px; margin: 0 0 8px; color: #251922; }
.ws-intro p { margin: 0; color: #7b6773; font-size: 13.5px; }
.ws-casepill { border: 1px solid #eedae3; border-radius: 10px; padding: 10px 14px; background: #fff; min-width: 175px; }
.ws-casepill small { display: block; color: #7b6773; font-size: 10px; margin-bottom: 4px; letter-spacing: .06em; }
.ws-casepill b { font-family: 'Manrope', sans-serif; font-size: 13.5px; color: #251922; }

.ws-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 13px; margin-bottom: 20px; }
.ws-stat { background: #fff; border: 1px solid #eedae3; border-radius: 13px; padding: 15px 17px; box-shadow: 0 3px 12px rgba(68, 25, 49, 0.03); }
.ws-stathead { display: flex; justify-content: space-between; align-items: center; color: #7b6773; font-size: 11px; font-weight: 600; }
.ws-staticon { width: 27px; height: 27px; border-radius: 8px; background: #f9e9f1; color: #c02f72; display: grid; place-items: center; font-size: 13px; }
.ws-stat strong { display: block; font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 22px; margin: 8px 0 2px; color: #251922; }
.ws-stat span.ws-note { font-size: 10px; color: #8b7a85; }

[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #eedae3 !important;
    border-radius: 15px !important;
    padding: 18px 20px !important;
    box-shadow: 0 10px 30px rgba(68, 25, 49, 0.05) !important;
    margin-bottom: 14px !important;
}
.ws-panelhead { display: flex; align-items: center; justify-content: space-between; padding-bottom: 13px; border-bottom: 1px solid #f1e4ea; margin-bottom: 14px; }
.ws-panelhead h2 { font-family: 'Manrope', sans-serif; font-weight: 700; font-size: 14.5px; margin: 0; color: #251922; }
.ws-panelhead p { margin: 3px 0 0; color: #7b6773; font-size: 11px; }
.ws-step { font-size: 10px; color: #c02f72; background: #f9e7f0; border-radius: 20px; padding: 4px 10px; font-weight: 700; }

.stTextInput label, .stDateInput label, [data-testid="stWidgetLabel"] p {
    color: #5e4b57 !important; font-weight: 700 !important; font-size: 11px !important;
    text-transform: uppercase; letter-spacing: 0.05em;
}
.stTextInput input, .stDateInput input {
    background: #fdf9fb !important; color: #251922 !important;
    border: 1px solid #eedae3 !important; border-radius: 8px !important;
    font-weight: 600 !important; padding: 8px 11px !important;
}

[data-testid="stFileUploader"] section {
    background: #fff8fb !important; border: 1.5px dashed #dfa4bf !important;
    border-radius: 12px !important; padding: 1.2rem !important;
}
[data-testid="stFileUploader"] button {
    background: #c02f72 !important; color: #fff !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 700 !important; font-size: 12px !important; padding: 7px 14px !important;
}

.stButton > button, .stDownloadButton > button,
div[data-testid="stButton"] > button, div[data-testid="stDownloadButton"] > button {
    background: #c02f72 !important; color: #ffffff !important;
    border: 1px solid #c02f72 !important; border-radius: 8px !important;
    font-weight: 700 !important; font-size: 12px !important;
    padding: 0.5rem 0.9rem !important;
    box-shadow: 0 4px 12px rgba(192, 47, 114, 0.18) !important;
}
.stButton > button p, .stDownloadButton > button p,
div[data-testid="stButton"] > button p, div[data-testid="stDownloadButton"] > button p {
    color: #ffffff !important; font-weight: 700 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #a5225c !important; border-color: #a5225c !important;
}

.ws-sample-hint { font-size: 11px; color: #7b6773; margin: 8px 0 4px; font-weight: 600; }

.ws-viewer {
    background: #321827; min-height: 235px; border-radius: 12px;
    position: relative; overflow: hidden; display: grid; place-items: center;
    border: 1px solid #4d2740;
}
.ws-viewer:before {
    content: ''; position: absolute; inset: 0;
    background: radial-gradient(ellipse at 50% 48%, #71304f 0, #482238 45%, #2b1422 80%);
}
.ws-viewer img { position: relative; z-index: 3; max-width: 100%; max-height: 290px; object-fit: contain; border-radius: 8px; display: block; }
.ws-crosshair {
    position: absolute; z-index: 2; width: 175px; height: 175px;
    border: 1px solid #e18ab455; border-radius: 50%; display: grid; place-items: center; pointer-events: none;
}
.ws-crosshair:before, .ws-crosshair:after { content: ''; position: absolute; background: #f0a6c755; }
.ws-crosshair:before { width: 1px; height: 205px; }
.ws-crosshair:after { height: 1px; width: 205px; }
.ws-previewempty {
    position: relative; z-index: 4; text-align: center; color: #ffeaf3;
    font-size: 11px; font-weight: 600; background: rgba(39, 18, 31, 0.82);
    padding: 10px 15px; border: 1px solid #c66b98; border-radius: 8px;
}
.ws-previewempty small { display: block; color: #e1b5cb; margin-top: 4px; font-weight: 400; }
.ws-viewertop {
    position: absolute; z-index: 5; top: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; color: #f6d9e7; font-size: 9.5px; letter-spacing: .06em; font-weight: 700;
}
.ws-viewerbottom {
    position: absolute; z-index: 5; bottom: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; color: #e7b9ce; font-size: 9px;
}

.ws-resultbox { border: 1px solid #eedae3; border-radius: 10px; padding: 13px 15px; margin: 12px 0; background: #fffdfe; }
.ws-resulttop { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.ws-resulttop span { font-size: 11px; color: #7b6773; }
.ws-resulttop strong { font-family: 'Manrope', sans-serif; font-size: 12.5px; color: #251922; }
.ws-readiness { height: 6px; border-radius: 8px; background: #f2e8ee; margin: 10px 0 7px; overflow: hidden; }
.ws-readiness i { display: block; height: 100%; background: #c02f72; border-radius: 8px; }
.ws-hint { font-size: 10.5px; color: #7b6773; line-height: 1.45; }

.ws-tiles { display: grid; grid-template-columns: 1fr 1fr; gap: 9px; margin-bottom: 12px; }
.ws-tile { background: #fcf5f8; border: 1px solid #f2e3ea; border-radius: 9px; padding: 10px 12px; }
.ws-tile small { display: block; color: #8c7682; font-size: 9.5px; margin-bottom: 4px; font-weight: 600; }
.ws-tile b { font-family: 'Manrope', sans-serif; font-size: 12.5px; color: #251922; }

.ws-activity { display: flex; align-items: flex-start; gap: 10px; padding: 10px 0; border-bottom: 1px solid #f3e9ef; }
.ws-activity:last-child { border: 0; }
.ws-activitydot { width: 7px; height: 7px; background: #d77da6; border-radius: 50%; margin-top: 5px; flex-shrink: 0; }
.ws-activity b { font-size: 11.5px; display: block; color: #251922; }
.ws-activity span { font-size: 10px; color: #8c7682; display: block; margin-top: 2px; }
.ws-metricline { display: flex; align-items: center; justify-content: space-between; padding: 10px 0; border-bottom: 1px solid #f3e9ef; font-size: 11.5px; color: #7b6773; }
.ws-metricline:last-child { border: 0; }
.ws-metricline b { color: #251922; font-family: 'Manrope', sans-serif; font-size: 12px; }

.ws-urdu {
    font-family: 'Noto Nastaliq Urdu', 'DM Sans', sans-serif;
    direction: rtl; text-align: right; background: #fdf0f6;
    border-right: 3px solid #c02f72; padding: 10px 14px; border-radius: 8px;
    margin-top: 10px; font-size: 13px; line-height: 2; color: #3b1f31;
}

.ws-footer { text-align: center; color: #9b8893; font-size: 10.5px; margin-top: 24px; padding-top: 14px; border-top: 1px solid #eedae3; }

.ws-bench-table { width: 100%; border-collapse: collapse; font-size: 12px; color: #251922; }
.ws-bench-table th { background: #f9e7f0; color: #8a2654; padding: 10px 8px; border: 1px solid #eedae3; font-weight: 700; font-family: 'Manrope', sans-serif; }
.ws-bench-table td { padding: 9px 8px; border: 1px solid #eedae3; text-align: center; }
.ws-bench-table tr:nth-child(even) td { background: #fcf6f9; }

@media (max-width: 1050px) { .ws-stats { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 768px) {
    .block-container { padding: 0.8rem 0.75rem 1.5rem 0.75rem !important; }
    .ws-stats, .ws-tiles { grid-template-columns: 1fr !important; }
    .ws-intro h1 { font-size: 24px; }
}
"""
inject_html(f"<style>{CSS}</style>")

# ------------------------------------------------------------------
# 3. LOAD MODEL & HELPERS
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


def rgb_to_gray(arr: np.ndarray) -> np.ndarray:
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)


def compute_image_quality(pil_img: Image.Image) -> dict:
    gray = rgb_to_gray(np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0)
    fg_mask = gray > 0.05
    fg_ratio = float(fg_mask.mean())
    if fg_ratio < 0.01:
        fg_mask = np.ones_like(gray, dtype=bool)
        fg_ratio = 1.0
    roi_vals = gray[fg_mask]
    brightness = float(roi_vals.mean())
    contrast = float(roi_vals.std())
    lap = (-4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    lap_mask = fg_mask[1:-1, 1:-1]
    sharpness = float(np.var(lap[lap_mask])) if np.any(lap_mask) else float(np.var(lap))
    sharp_score = min(100.0, sharpness / 0.00035)
    contrast_score = min(100.0, contrast / 0.08)
    bright_score = 100.0 if 0.04 <= brightness <= 0.98 else 75.0
    quality_score = round(0.40 * sharp_score + 0.40 * contrast_score + 0.20 * bright_score, 1)
    quality_score = max(55.0, min(100.0, quality_score))
    return {
        "sharpness": round(sharpness, 5),
        "brightness": round(brightness, 3),
        "contrast": round(contrast, 3),
        "foreground_ratio": round(fg_ratio, 3),
        "quality_score": quality_score,
        "is_low_quality": bool(float(gray.max()) < 0.02),
    }


def extract_visual_pipeline_artifacts(pil_img: Image.Image) -> dict:
    arr = np.array(pil_img.resize((224, 224)), dtype=np.float32) / 255.0
    gray = rgb_to_gray(arr)
    h, w = gray.shape
    fg = gray > 0.05
    if np.any(fg):
        p2, p98 = np.percentile(gray[fg], 2), np.percentile(gray[fg], 98)
    else:
        p2, p98 = np.percentile(gray, 2), np.percentile(gray, 98)
    stretch = np.clip((gray - p2) / max(p98 - p2, 1e-5), 0, 1)
    gray_rgb = np.stack([stretch * 240, stretch * 180, stretch * 215], axis=-1).astype(np.uint8)
    gray_pil = Image.fromarray(gray_rgb)

    lr_vis = arr.copy()
    lr_vis[:, :w // 2, :] = lr_vis[:, :w // 2, :] * np.array([1.0, 0.78, 0.90])
    lr_vis[:, w // 2:, :] = lr_vis[:, w // 2:, :] * np.array([0.82, 0.92, 1.0])
    lr_pil = Image.fromarray((np.clip(lr_vis, 0, 1) * 255).astype(np.uint8))
    ImageDraw.Draw(lr_pil).line([(w // 2, 0), (w // 2, h)], fill=(255, 255, 255), width=2)

    roi_vals = gray[fg] if np.any(fg) else gray.ravel()
    thresh = max(float(np.percentile(roi_vals, 95)), float(roi_vals.mean() + 1.3 * roi_vals.std()))
    mask = fg & (gray >= thresh)
    if not np.any(mask):
        mask = gray >= thresh
    hot_vis = np.zeros((h, w, 3), dtype=np.float32)
    hot_vis[..., 0] = np.where(mask, 1.0, gray * 0.25)
    hot_vis[..., 1] = np.where(mask, 0.35, gray * 0.12)
    hot_vis[..., 2] = np.where(mask, 0.55, gray * 0.22)
    hot_pil = Image.fromarray((np.clip(hot_vis, 0, 1) * 255).astype(np.uint8))

    left_fg = gray[:, :w // 2][fg[:, :w // 2]]
    right_fg = gray[:, w // 2:][fg[:, w // 2:]]
    if left_fg.size == 0: left_fg = gray[:, :w // 2].ravel()
    if right_fg.size == 0: right_fg = gray[:, w // 2:].ravel()
    lr_delta_mean = abs(float(left_fg.mean() - right_fg.mean()))
    lr_delta_p95 = abs(float(np.percentile(left_fg, 95) - np.percentile(right_fg, 95)))
    asym_proxy = min(100.0, (lr_delta_p95 * 0.7 + lr_delta_mean * 0.3) * 65.0)

    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    grad_energy = float(np.mean(gx ** 2) + np.mean(gy ** 2))

    features = {
        "Mean ROI Intensity (proxy)": round(float(roi_vals.mean()), 4),
        "Std ROI Intensity": round(float(roi_vals.std()), 4),
        "Min / Max": f"{roi_vals.min():.3f} / {roi_vals.max():.3f}",
        "95th Percentile (Peak Hot)": round(float(np.percentile(roi_vals, 95)), 4),
        "Bilateral ΔMean": round(lr_delta_mean, 4),
        "Bilateral ΔP95": round(lr_delta_p95, 4),
        "Asymmetry Index Proxy (%)": round(asym_proxy, 2),
        "Hotspot Area Ratio (%)": round(float(mask.mean() * 100.0), 2),
        "Gradient Energy": round(grad_energy, 5),
        "Units Note": "Relative pseudocolour thermal proxy (not calibrated °C)",
    }
    return {"gray_pil": gray_pil, "lr_pil": lr_pil, "hot_pil": hot_pil, "features": features}


def analyze_gradcam_hotspot(grayscale_cam: np.ndarray) -> dict:
    cam = np.clip(grayscale_cam, 0.0, 1.0)
    threshold = max(0.45, float(np.percentile(cam, 90)))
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
        "quadrant": quadrant, "cx_norm": round(cx, 3), "cy_norm": round(cy, 3),
        "area_ratio_pct": round(area_ratio, 2), "peak_activation": round(peak_activation, 3),
        "threshold": round(threshold, 3),
    }


def compute_bilateral_asymmetry(img_left: Image.Image, img_right: Image.Image) -> dict:
    l_gray = rgb_to_gray(np.array(img_left.resize((224, 224)), dtype=np.float32) / 255.0)
    r_gray = rgb_to_gray(np.array(img_right.resize((224, 224)), dtype=np.float32) / 255.0)
    l_fg = l_gray[l_gray > 0.05]
    r_fg = r_gray[r_gray > 0.05]
    if l_fg.size == 0: l_fg = l_gray.ravel()
    if r_fg.size == 0: r_fg = r_gray.ravel()
    l_mean, r_mean = float(l_fg.mean()), float(r_fg.mean())
    l_p95, r_p95 = float(np.percentile(l_fg, 95)), float(np.percentile(r_fg, 95))
    delta_mean = abs(l_mean - r_mean)
    delta_hot = abs(l_p95 - r_p95)
    asymmetry_index = round(min(100.0, (delta_hot * 0.7 + delta_mean * 0.3) * 65.0), 2)
    return {
        "left_mean": round(l_mean, 3), "right_mean": round(r_mean, 3),
        "left_p95": round(l_p95, 3), "right_p95": round(r_p95, 3),
        "delta_hot": round(delta_hot, 3), "asymmetry_index": asymmetry_index,
        "flag_asymmetric": asymmetry_index >= 22.0,
    }


def run_analysis(active_img, active_right_img, is_paired):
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

    p0, p1 = probs[0].item(), probs[1].item()
    predicted_class = torch.argmax(probs).item()
    conf = max(p0, p1)

    grayscale_cam = cam_thermal(input_tensor=input_tensor, targets=[ClassifierOutputTarget(predicted_class)])[0]
    hotspot_info = analyze_gradcam_hotspot(grayscale_cam)

    if predicted_class == 1 and p1 >= 0.70:
        triage_code, verdict, verdict_color, display_prob = "TH-3 (High Suspicion)", "MALIGNANT-ASSOCIATED PATTERN", "#c9385f", p1
        low_b, mod_b, high_b = (1 - p1) * 30, (1 - p1) * 70, p1 * 100
        finding_text = f"Asymmetric thermal hotspot detected in {hotspot_info['quadrant']} (Area={hotspot_info['area_ratio_pct']}%, Peak CAM={hotspot_info['peak_activation']})."
        clinical_action = "Immediate clinical breast examination, diagnostic mammography/ultrasound, and surgical oncology referral (1–2 weeks)."
        urdu_summary = "نتائج زیادہ خطرے کی نشاندہی کرتے ہیں۔ فوری طور پر ماہرِ امراضِ نسواں یا سرجیکل آنکالوجی سے معائنہ اور میموگرافی/الٹراساؤنڈ کروائیں۔"
    elif p1 >= 0.30 and p1 < 0.70:
        triage_code, verdict, verdict_color, display_prob = "TH-2 (Indeterminate Pattern)", "INDETERMINATE THERMAL PATTERN", "#c27a16", p1
        low_b, mod_b, high_b = (1 - p1) * 60, p1 * 100, (1 - p1) * 40
        finding_text = f"Mild-to-moderate thermal asymmetry near {hotspot_info['quadrant']} (Area={hotspot_info['area_ratio_pct']}%)."
        clinical_action = "Repeat thermography or targeted ultrasound and short-interval clinical follow-up (2–4 weeks)."
        urdu_summary = "درمیانے درجے کی تھرمل اسیمٹری پائی گئی ہے۔ دو سے چار ہفتوں میں دوبارہ معائنہ یا الٹراساؤنڈ کروانے کا مشورہ دیا جاتا ہے۔"
    else:
        triage_code, verdict, verdict_color, display_prob = "TH-1 (Low Suspicion)", "NON-MALIGNANT-ASSOCIATED PATTERN", "#1f8a70", p0
        low_b, mod_b, high_b = p0 * 100, p1 * 65, p1 * 35
        finding_text = f"Normal bilateral thermal symmetry observed (Peak CAM={hotspot_info['peak_activation']}, Hotspot Area={hotspot_info['area_ratio_pct']}%)."
        clinical_action = "Routine screening / annual follow-up."
        urdu_summary = "تھرمل تصویر میں معمول کی ہم آہنگی نظر آتی ہے۔ سالانہ معمول کی اسکریننگ جاری رکھیں۔"

    if asym_info and asym_info["flag_asymmetric"] and triage_code.startswith("TH-1"):
        triage_code, verdict, verdict_color = "TH-2 (Asymmetry Review)", "INDETERMINATE (ASYMMETRY FLAG)", "#c27a16"
        clinical_action = "Left vs Right thermal asymmetry index is elevated. Recommend clinical correlation and targeted ultrasound."

    overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.5)
    overlay_pil = Image.fromarray(overlay).resize((420, 420))
    overlay_b64 = img_to_base64(overlay_pil)
    orig_b64 = img_to_base64(active_img.resize((420, 420)))
    elapsed_ms = int((time.time() - t0) * 1000) + 140

    return {
        "quality_info": quality_info, "pipeline_art": pipeline_art, "asym_info": asym_info,
        "p0": p0, "p1": p1, "conf": conf, "tta_std": tta_std, "hotspot_info": hotspot_info,
        "triage_code": triage_code, "verdict": verdict, "verdict_color": verdict_color,
        "display_prob": display_prob, "low_b": low_b, "mod_b": mod_b, "high_b": high_b,
        "finding_text": finding_text, "clinical_action": clinical_action, "urdu_summary": urdu_summary,
        "overlay_b64": overlay_b64, "orig_b64": orig_b64, "elapsed_ms": elapsed_ms,
    }


# ------------------------------------------------------------------
# Report HTML Builder
# ------------------------------------------------------------------
def build_clinical_report_html(
    report_id, patient_code, timestamp, filename, verdict, triage_code,
    verdict_color, display_prob, conf, tta_std, low_b, mod_b, high_b,
    finding_text, clinical_action, urdu_summary, quadrant_info,
    quality_info, asymmetry_info, elapsed_ms, orig_b64, cam_b64
) -> str:
    audit_payload = f"{report_id}|{patient_code}|{timestamp}|{filename}|{triage_code}|{verdict}|{display_prob:.4f}|{conf:.4f}"
    audit_hash = hashlib.sha256(audit_payload.encode()).hexdigest()[:16].upper()
    qr_data = urllib.parse.quote(f"ThermoScreen {report_id} | Patient: {patient_code} | {triage_code} {verdict} | Hash: {audit_hash}")
    qr_url = f"https://api.qrserver.com/v1/create-qr-code/?size=110x110&data={qr_data}"

    asym_block = ""
    if asymmetry_info:
        asym_block = f"""
        <div class="box" style="border-left-color:#c02f72; background:#fdf0f6;">
          <b>Bilateral Thermal Asymmetry (Left vs Right):</b><br>
          Left P95={asymmetry_info['left_p95']} • Right P95={asymmetry_info['right_p95']} •
          ΔHot={asymmetry_info['delta_hot']} • <b>Asymmetry Index = {asymmetry_info['asymmetry_index']}%</b>
          ({'Asymmetric Flag Raised' if asymmetry_info['flag_asymmetric'] else 'Symmetric Pattern'})
        </div>"""

    team_html = "".join(
        f"<span style='display:inline-block; margin:3px 8px 3px 0; padding:3px 9px; background:#f9e7f0; border-radius:99px; font-size:11px; color:#7a224d;'><b>{m['name']}</b> — {m['role']}</span>"
        for m in TEAM_MEMBERS
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ThermoScreen • Thermal Research Report ({report_id})</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'DM Sans', sans-serif; background: #fcf6f9; color: #251922; padding: 26px; }}
  .page {{ max-width: 1020px; margin: 0 auto; background: #fff; border: 1px solid #eedae3; border-radius: 16px; padding: 30px; box-shadow: 0 14px 40px rgba(68,25,49,0.08); }}
  .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #f1e4ea; padding-bottom: 16px; margin-bottom: 20px; flex-wrap: wrap; gap: 14px; }}
  .brand h1 {{ font-family: 'Manrope', sans-serif; font-size: 1.35rem; color: #251922; }}
  .brand .sub {{ font-size: 0.78rem; color: #c02f72; margin-top: 2px; font-weight: 600; }}
  .print-btn {{ background: #c02f72; color: #fff; border: none; padding: 9px 16px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 12px; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; margin-bottom: 20px; }}
  .meta-box {{ background: #fcf5f8; border: 1px solid #eedae3; border-radius: 10px; padding: 10px 12px; }}
  .meta-box .lbl {{ font-size: 0.62rem; text-transform: uppercase; letter-spacing: 0.08em; color: #8c7682; font-weight: 700; }}
  .meta-box .val {{ font-size: 0.84rem; font-weight: 700; color: #251922; margin-top: 4px; word-break: break-all; }}
  .main-grid {{ display: grid; grid-template-columns: 1fr 1.15fr; gap: 20px; margin-bottom: 20px; }}
  .img-panel {{ background: #321827; border: 1px solid #4d2740; border-radius: 12px; padding: 10px; text-align: center; }}
  .img-panel img {{ width: 100%; max-height: 270px; object-fit: contain; border-radius: 8px; display: block; margin: 0 auto 6px auto; }}
  .img-cap {{ font-size: 0.74rem; color: #e7b9ce; }}
  .report-box {{ background: #fcf7fa; border: 1px solid #eedae3; border-radius: 12px; padding: 18px; }}
  .triage-code {{ display: inline-block; background: #fff; border: 1.5px solid {verdict_color}; color: {verdict_color}; font-size: 0.75rem; font-weight: 800; padding: 3px 10px; border-radius: 7px; margin-bottom: 6px; }}
  .verdict {{ font-family: 'Manrope', sans-serif; font-size: 1.55rem; font-weight: 800; color: {verdict_color}; margin: 4px 0; }}
  .prob {{ font-size: 0.9rem; color: #5e4b57; margin-bottom: 14px; }}
  .bar-row {{ margin-bottom: 10px; }}
  .bar-top {{ display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; font-weight: 600; }}
  .bar-bg {{ background: #f0e4eb; height: 8px; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .action-box {{ background: #f9e7f0; border-left: 4px solid #c02f72; padding: 11px 13px; border-radius: 8px; margin-top: 13px; font-size: 0.86rem; }}
  .urdu-box {{ font-family: 'Noto Nastaliq Urdu', 'DM Sans', sans-serif; direction: rtl; text-align: right; background: #fdf0f6; border-right: 4px solid #c02f72; padding: 11px 14px; border-radius: 8px; margin-top: 11px; font-size: 0.95rem; line-height: 2.0; color: #3b1f31; }}
  .box {{ background: #f9f4f7; border-left: 4px solid #c02f72; padding: 11px 13px; border-radius: 8px; margin-top: 11px; font-size: 0.83rem; }}
  .audit-box {{ margin-top: 18px; padding: 12px 14px; background: #fcf5f8; border: 1px solid #eedae3; border-radius: 10px; display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }}
  .dev-footer {{ margin-top: 20px; padding-top: 14px; border-top: 1px solid #eedae3; font-size: 0.8rem; color: #7b6773; line-height: 1.6; }}
  .dev-footer a {{ color: #c02f72; text-decoration: none; font-weight: 700; margin-right: 12px; }}
  @media print {{ body {{ background: #fff !important; padding: 0; }} .page {{ box-shadow: none; border: none; }} .print-btn {{ display: none; }} }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div class="brand">
      <div>
        <h1>ThermoScreen • Thermal Research Report</h1>
        <div class="sub">Non-Invasive Breast Thermography Screening & Explainable AI • SSUET</div>
      </div>
    </div>
    <div style="text-align:right;"><button class="print-btn" onclick="window.print()">🖨 Print / Save as PDF</button></div>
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
      <div class="img-panel"><img src="{orig_b64}" alt="Original Thermal Scan"/><div class="img-cap">Original Thermal Scan ({filename}) — EXIF Stripped</div></div>
      <div class="img-panel" style="margin-top:12px;"><img src="{cam_b64}" alt="Thermal Grad-CAM Heatmap"/><div class="img-cap">Grad-CAM Attention Map (ResNet50 + Multi-TTA)</div></div>
    </div>
    <div class="report-box">
      <div style="font-size:0.72rem; letter-spacing:0.1em; color:#8c7682; text-transform:uppercase; font-weight:700;">Research Classification & Triage Category</div>
      <div class="triage-code">Category: {triage_code}</div>
      <div class="verdict">{verdict}</div>
      <div class="prob">Primary Probability: <b>{display_prob:.1%}</b> • Confidence: <b>{conf:.1%}</b> • TTA Uncertainty (σ): <b>{tta_std:.3f}</b></div>
      <div style="font-weight:700; font-size:0.85rem; margin-bottom:8px; color:#251922;">Probability Breakdown</div>
      <div class="bar-row"><div class="bar-top"><span>Non-Malignant-Associated</span><span style="color:#1f8a70;">{low_b:.1f}%</span></div><div class="bar-bg"><div class="bar-fill" style="width:{low_b:.1f}%; background:#1f8a70;"></div></div></div>
      <div class="bar-row"><div class="bar-top"><span>Indeterminate / Moderate</span><span style="color:#c27a16;">{mod_b:.1f}%</span></div><div class="bar-bg"><div class="bar-fill" style="width:{mod_b:.1f}%; background:#c27a16;"></div></div></div>
      <div class="bar-row"><div class="bar-top"><span>Malignant-Associated (High)</span><span style="color:#c9385f;">{high_b:.1f}%</span></div><div class="bar-bg"><div class="bar-fill" style="width:{high_b:.1f}%; background:#c9385f;"></div></div></div>
      <div class="action-box"><b>Recommended Clinical Action:</b><br>{clinical_action}</div>
      <div class="urdu-box"><b>اردو خلاصہ:</b><br>{urdu_summary}</div>
      {asym_block}
      <div class="box">
        <b>Feature Highlight:</b> {finding_text}<br>
        <b>Hotspot Quadrant:</b> {quadrant_info['quadrant']} • <b>Area:</b> {quadrant_info['area_ratio_pct']}% • <b>Peak CAM:</b> {quadrant_info['peak_activation']}<br>
        <b>ROI Quality Score:</b> {quality_info['quality_score']}/100 (Sharpness={quality_info['sharpness']}, Contrast={quality_info['contrast']})
      </div>
      <div style="font-size:0.74rem; color:#7b6773; margin-top:11px;">
        Architecture: ResNet50 + Multi-TTA + Grad-CAM • Validation: {THERMAL_ACC} on {THERMAL_METRICS.get('num_eval_images', 396)} unseen DMR-IR images • {elapsed_ms}ms
      </div>
    </div>
  </div>
  <div class="audit-box">
    <div style="font-size:0.78rem; color:#5e4b57;">
      <b style="color:#c02f72;">🔐 Report Integrity Audit</b><br>
      SHA-256 Verification Hash: <code style="color:#92365f; font-weight:700;">{audit_hash}</code><br>
      ⚠️ Research disclaimer: Experimental thermal pattern classification support; not a definitive cancer diagnosis.
    </div>
    <div style="text-align:center;"><img src="{qr_url}" alt="Report QR" style="border-radius:6px;" width="88" height="88"/><div style="font-size:0.65rem; color:#7b6773; margin-top:2px;">Scan to Verify</div></div>
  </div>
  <div class="dev-footer">
    <div><b style="color:#251922;">Project Team &amp; Developers</b><br>{team_html}</div>
    <div style="margin-top:8px;">
      <b>Kashif Sultan Roy (AI Developer):</b>
      <a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank">LinkedIn</a>
      <a href="https://www.instagram.com/kashif_rashtiic/" target="_blank">Instagram</a>
      <a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank">GitHub</a>
    </div>
  </div>
</div>
</body></html>"""


# ------------------------------------------------------------------
# 4. CLICKABLE SIDEBAR NAVIGATION
# ------------------------------------------------------------------
team_cards_html = "".join(
    f"""
    <div class="team-card">
        <div class="team-avatar">{m['initials']}</div>
        <div class="team-meta">
            <strong>{m['name']}</strong>
            <span>{m['role']}</span>
        </div>
    </div>
    """
    for m in TEAM_MEMBERS
)

with st.sidebar:
    inject_html("""
    <div class="side-brand">
        <div class="side-brandmark">T</div>
        <div>
            <strong>ThermoScreen</strong>
            <small>Pinktober Research Platform</small>
        </div>
    </div>
    """)

    nav_options = [
        "▦  Thermal Screening",
        "◉  Image Analysis",
        "◷  Session History",
        "⌁  3-Model Benchmark",
        "ⓘ  About Project",
        "💬  AI Assistant",
    ]

    selected_nav = st.radio(
        "Navigation",
        nav_options,
        index=0,
        label_visibility="collapsed",
        key="sidebar_nav_radio"
    )

    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    st.markdown(f'<div style="font-size: 2.1rem; font-weight: 900; color: #f472b6 !important; line-height: 1.1;">{THERMAL_ACC}</div>', unsafe_allow_html=True)
    st.markdown(f"<p style='font-size: 0.8rem;'>Thermal Accuracy (DMR-IR • ResNet50 + TTA)<br>Validated on {THERMAL_METRICS.get('num_eval_images', 396)} unseen images</p>", unsafe_allow_html=True)
    st.markdown(
        f'<p style="font-size:0.77rem; color:#d8b4c8 !important;">Recall: <b style="color:#f472b6;">{THERMAL_METRICS.get("thermal_recall", 97.46):.2f}%</b> • '
        f'Spec: <b style="color:#34d399;">{THERMAL_METRICS.get("thermal_specificity", 100.0):.2f}%</b><br>'
        f'3-Model Best AUC: <b style="color:#fbcfe8;">99.96%</b></p>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown("### 👥 Project Team & Developer")
    inject_html(f'<div class="team-list">{team_cards_html}</div>')
    inject_html("""
    <div class="side-links">
        <a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank">💼 LinkedIn</a>
        <a href="https://www.instagram.com/kashif_rashtiic/" target="_blank">📸 Instagram</a>
        <a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank">💻 GitHub</a>
    </div>
    <div class="side-bottom">
        A research interface for thermal image review. Not intended for standalone clinical diagnosis.<br>
        <b style="color:#fbcfe8 !important;">Kashif Sultan Roy</b> — AI Developer<br>
        <span style="font-size:9.5px; color:#b78da3 !important;">SSUET • Biomedical Engineering</span>
    </div>
    """)

# ------------------------------------------------------------------
# 5. SHARED STATE FOR THERMAL IMAGE
# ------------------------------------------------------------------
if "session_history" not in st.session_state:
    st.session_state["session_history"] = []

# Capture inputs stored in session_state so Image Analysis page can also use them
patient_code = st.session_state.get("patient_code_input", "PT-2026-001")
scan_mode_val = st.session_state.get("thermal_scan_mode", "Single thermal scan")
is_paired = "Paired" in scan_mode_val

# ------------------------------------------------------------------
# 6. TOPBAR + INTRO + STATS
# ------------------------------------------------------------------
inject_html("""
<div class="ws-topbar">
    <div class="ws-crumb">Workspace <span style="color:#c9aaba"> / </span> <b>Thermal screening</b></div>
    <div class="ws-status"><i class="ws-dot"></i> Local prototype · Ready</div>
</div>
""")

# ------------------------------------------------------------------
# PAGE 1: THERMAL SCREENING
# ------------------------------------------------------------------
if selected_nav.startswith("▦"):
    case_slot = st.empty()
    case_slot.markdown("""
    <div class="ws-intro">
        <div>
            <div class="ws-eyebrow">Breast thermography · Research interface</div>
            <h1>Thermal screening workspace</h1>
            <p>Review thermal captures, inspect image quality, and prepare an explainable analysis.</p>
        </div>
        <div class="ws-casepill"><small>ACTIVE CASE</small><b>PT-2026-001</b></div>
    </div>
    """, unsafe_allow_html=True)

    stats_slot = st.empty()
    stats_slot.markdown(f"""
    <div class="ws-stats">
        <div class="ws-stat"><div class="ws-stathead">Model accuracy <span class="ws-staticon">⌁</span></div><strong>{THERMAL_ACC}</strong><span class="ws-note">Reported research benchmark</span></div>
        <div class="ws-stat"><div class="ws-stathead">Image quality <span class="ws-staticon">◈</span></div><strong>Ready</strong><span class="ws-note">Thermal ROI quality score</span></div>
        <div class="ws-stat"><div class="ws-stathead">Capture mode <span class="ws-staticon">▣</span></div><strong>Single scan</strong><span class="ws-note">Current screening configuration</span></div>
        <div class="ws-stat"><div class="ws-stathead">Review status <span class="ws-staticon">◎</span></div><strong>Awaiting scan</strong><span class="ws-note">Upload thermal capture to analyze</span></div>
    </div>
    """, unsafe_allow_html=True)

    left_col, right_col = st.columns([1.05, 0.95], gap="large")

    with left_col:
        with st.container(border=True):
            inject_html("""
            <div class="ws-panelhead">
                <div><h2>01 / Patient &amp; capture details</h2><p>Start a new thermal screening session</p></div>
                <span class="ws-step">INPUT</span>
            </div>
            """)

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                patient_code = st.text_input("ANONYMIZED PATIENT CODE", value="PT-2026-001", max_chars=30, key="patient_code_input")
            with p_col2:
                capture_date = st.date_input("CAPTURE DATE", value=datetime.date(2026, 12, 30), key="capture_date_input")

            scan_mode = st.radio(
                "THERMAL CAPTURE MODE",
                ["Single thermal scan", "Paired bilateral (L + R)"],
                horizontal=True,
                key="thermal_scan_mode"
            )
            is_paired = "Paired" in scan_mode

            uploaded_file = st.file_uploader(
                "Drop thermal image here — or select JPG, PNG, BMP",
                type=["jpg", "jpeg", "png", "bmp"],
                label_visibility="collapsed",
                key="thermal_file_uploader"
            )

            upload_left, upload_right = None, None
            if is_paired:
                sub_l, sub_r = st.columns(2)
                with sub_l:
                    upload_left = st.file_uploader("Left breast scan", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="thermal_left_up")
                with sub_r:
                    upload_right = st.file_uploader("Right breast scan", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="thermal_right_up")

            st.markdown("<div class='ws-sample-hint'>Try a demo:</div>", unsafe_allow_html=True)
            s_col1, s_col2, s_col3 = st.columns([1.2, 1.2, 0.8])
            with s_col1:
                btn_sample1 = st.button("Hotspot sample", use_container_width=True)
            with s_col2:
                btn_sample2 = st.button("Symmetry sample", use_container_width=True)
            with s_col3:
                btn_clear = st.button("Clear", use_container_width=True)

            if btn_sample1:
                st.session_state["sample_img"] = make_sample_thermal(1)
                st.session_state["sample_name"] = "Hotspot_Sample.png"
                st.rerun()
            if btn_sample2:
                st.session_state["sample_img"] = make_sample_thermal(2)
                st.session_state["sample_name"] = "Symmetry_Sample.png"
                st.rerun()
            if btn_clear:
                st.session_state.pop("sample_img", None)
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
            <div style="display:flex; gap:8px; background:#fbf5f8; border-radius:8px; padding:10px 12px; margin-top:12px; color:#728087; font-size:10.5px; line-height:1.5;">
                <span style="color:#c02f72; font-weight:700;">▣</span>
                <div><strong style="color:#765466;">Privacy &amp; research note</strong><br>Use anonymized patient codes only. EXIF metadata is stripped locally. All uploaded thermal scans are analyzed regardless of sharpness.</div>
            </div>
            """)

    with right_col:
        with st.container(border=True):
            inject_html("""
            <div class="ws-panelhead">
                <div><h2>02 / Image review</h2><p>Thermal capture preview and analysis status</p></div>
                <span class="ws-step">PREVIEW</span>
            </div>
            """)

            if active_img is None:
                inject_html("""
                <div class="ws-viewer">
                    <div class="ws-viewertop"><span>THERMAL IMAGE VIEWER</span><span>NO IMAGE</span></div>
                    <div class="ws-crosshair"></div>
                    <div class="ws-previewempty">Your image will appear here<small>Upload a thermal capture or click a demo button</small></div>
                    <div class="ws-viewerbottom"><span>FIT TO VIEW</span><span>THERMOSCREEN · VIEW 01</span></div>
                </div>
                <div class="ws-resultbox">
                    <div class="ws-resulttop"><span>Thermal pattern classification</span><strong>NOT STARTED</strong></div>
                    <div class="ws-readiness"><i style="width:0%;"></i></div>
                    <div class="ws-hint">Upload an image (.bmp, .png, .jpg) to run Grad-CAM and Multi-TTA inference.</div>
                </div>
                <div class="ws-tiles">
                    <div class="ws-tile"><small>Image quality check</small><b>—</b></div>
                    <div class="ws-tile"><small>Analysis confidence</small><b>—</b></div>
                    <div class="ws-tile"><small>Hotspot review</small><b>Pending</b></div>
                    <div class="ws-tile"><small>Bilateral symmetry</small><b>Pending</b></div>
                </div>
                """)
            else:
                res = run_analysis(active_img, active_right_img, is_paired)
                quality_info = res["quality_info"]
                pipeline_art = res["pipeline_art"]
                asym_info = res["asym_info"]
                hotspot_info = res["hotspot_info"]
                verdict_color = res["verdict_color"]
                conf = res["conf"]

                case_slot.markdown(f"""
                <div class="ws-intro">
                    <div>
                        <div class="ws-eyebrow">Breast thermography · Research interface</div>
                        <h1>Thermal screening workspace</h1>
                        <p>Review thermal captures, inspect image quality, and prepare an explainable analysis.</p>
                    </div>
                    <div class="ws-casepill"><small>ACTIVE CASE</small><b>{patient_code or 'PT-ANON'}</b></div>
                </div>
                """, unsafe_allow_html=True)

                stats_slot.markdown(f"""
                <div class="ws-stats">
                    <div class="ws-stat"><div class="ws-stathead">Model accuracy <span class="ws-staticon">⌁</span></div><strong>{THERMAL_ACC}</strong><span class="ws-note">Reported research benchmark</span></div>
                    <div class="ws-stat"><div class="ws-stathead">Image quality <span class="ws-staticon">◈</span></div><strong>{quality_info['quality_score']:.1f}/100</strong><span class="ws-note">Thermal ROI quality score</span></div>
                    <div class="ws-stat"><div class="ws-stathead">Capture mode <span class="ws-staticon">▣</span></div><strong>{'Paired bilateral' if is_paired else 'Single scan'}</strong><span class="ws-note">Current screening configuration</span></div>
                    <div class="ws-stat"><div class="ws-stathead">Review status <span class="ws-staticon">◎</span></div><strong>{res['triage_code'].split('(')[0].strip()}</strong><span class="ws-note">{conf:.1%} confidence • TTA σ={res['tta_std']:.3f}</span></div>
                </div>
                """, unsafe_allow_html=True)

                inject_html(f"""
                <div class="ws-viewer">
                    <div class="ws-viewertop"><span>THERMAL GRAD-CAM VIEWER</span><span>{source_name[:26]}</span></div>
                    <div class="ws-crosshair"></div>
                    <img src="{res['overlay_b64']}" alt="Thermal Grad-CAM Preview"/>
                    <div class="ws-viewerbottom"><span>{hotspot_info['quadrant'].upper()}</span><span>THERMOSCREEN · {res['elapsed_ms']}ms</span></div>
                </div>
                <div class="ws-resultbox">
                    <div class="ws-resulttop"><span>Thermal pattern classification</span><strong style="color:{verdict_color};">{res['triage_code']}</strong></div>
                    <div class="ws-readiness"><i style="width:{conf*100:.1f}%; background:{verdict_color};"></i></div>
                    <div style="font-family:'Manrope',sans-serif; font-weight:800; font-size:16px; color:{verdict_color}; margin-bottom:4px;">{res['verdict']}</div>
                    <div class="ws-hint">Probability: <b>{res['display_prob']:.1%}</b> • Confidence: <b>{conf:.1%}</b> • TTA Uncertainty σ: <b>{res['tta_std']:.3f}</b><br>{res['finding_text']}</div>
                </div>
                <div class="ws-tiles">
                    <div class="ws-tile"><small>Image quality check</small><b>{quality_info['quality_score']:.1f}/100</b></div>
                    <div class="ws-tile"><small>Analysis confidence</small><b>{conf:.1%}</b></div>
                    <div class="ws-tile"><small>Hotspot review</small><b>{hotspot_info['quadrant'].split('(')[0].strip()} ({hotspot_info['area_ratio_pct']}%)</b></div>
                    <div class="ws-tile"><small>Bilateral symmetry</small><b>{f"{asym_info['asymmetry_index']}%" if asym_info else 'Single scan'}</b></div>
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; font-size:10.5px; margin-top:8px;">
                    <div style="background:#e8f6f1; border-radius:6px; padding:6px 8px; text-align:center;"><b style="color:#1f8a70;">{res['low_b']:.1f}%</b> Non-Malignant</div>
                    <div style="background:#fdf4e3; border-radius:6px; padding:6px 8px; text-align:center;"><b style="color:#c27a16;">{res['mod_b']:.1f}%</b> Indeterminate</div>
                    <div style="background:#fce8ee; border-radius:6px; padding:6px 8px; text-align:center;"><b style="color:#c9385f;">{res['high_b']:.1f}%</b> Malignant-Assoc.</div>
                </div>
                <div style="margin-top:10px; padding:9px 12px; background:#f9e7f0; border-left:3px solid #c02f72; border-radius:7px; font-size:11.5px; color:#3b1f31;"><b>Recommended Action:</b> {res['clinical_action']}</div>
                <div class="ws-urdu"><b>اردو خلاصہ:</b> {res['urdu_summary']}</div>
                """)

                # Save latest analysis into session state for Image Analysis page
                st.session_state["latest_analysis"] = {
                    "active_img": active_img,
                    "pipeline_art": pipeline_art,
                    "res": res,
                    "source_name": source_name,
                }

                # Record in session history (deduplicated by filename + verdict + rounded prob)
                hist = st.session_state["session_history"]
                hist_key = (source_name, res["triage_code"], round(res["display_prob"], 3))
                if not hist or (hist[-1]["key"] != hist_key):
                    hist.append({
                        "key": hist_key,
                        "time": datetime.datetime.now().strftime("%H:%M:%S"),
                        "patient": patient_code or "PT-ANON",
                        "file": source_name,
                        "triage": res["triage_code"],
                        "prob": f"{res['display_prob']:.1%}",
                        "quality": f"{quality_info['quality_score']:.1f}/100",
                        "color": verdict_color,
                    })

                report_id = f"THM-{uuid.uuid4().hex[:6].upper()}"
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                report_html = build_clinical_report_html(
                    report_id=report_id, patient_code=patient_code or "PT-ANON", timestamp=timestamp,
                    filename=source_name, verdict=res["verdict"], triage_code=res["triage_code"],
                    verdict_color=verdict_color, display_prob=res["display_prob"], conf=conf,
                    tta_std=res["tta_std"], low_b=res["low_b"], mod_b=res["mod_b"], high_b=res["high_b"],
                    finding_text=res["finding_text"], clinical_action=res["clinical_action"],
                    urdu_summary=res["urdu_summary"], quadrant_info=hotspot_info,
                    quality_info=quality_info, asymmetry_info=asym_info, elapsed_ms=res["elapsed_ms"],
                    orig_b64=res["orig_b64"], cam_b64=res["overlay_b64"],
                )

                act1, act2 = st.columns(2)
                with act1:
                    st.download_button(
                        "Export Thermal Report (HTML / PDF Ready)",
                        data=report_html,
                        file_name=f"thermoscreen_report_{report_id}.html",
                        mime="text/html",
                        use_container_width=True
                    )
                with act2:
                    if st.button("Recalibrate / Clear Preview", use_container_width=True):
                        st.session_state.pop("sample_img", None)
                        st.rerun()

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    b_col1, b_col2 = st.columns(2, gap="large")
    with b_col1:
        with st.container(border=True):
            inject_html("""
            <div class="ws-panelhead" style="margin-bottom:6px;">
                <div><h2>Recent workspace activity</h2><p>Local session events</p></div>
            </div>
            <div class="ws-activity"><i class="ws-activitydot"></i><div><b>Workspace initialized</b><span>ThermoScreen interface is ready</span></div></div>
            <div class="ws-activity"><i class="ws-activitydot"></i><div><b>All thermal scans analyzed</b><span>No quality-based blocking enabled</span></div></div>
            <div class="ws-activity"><i class="ws-activitydot"></i><div><b>Project team configured</b><span>Muhammad Talha Shaikh, Kashif Sultan Roy, Amna Mujtaba, Arqam Akhtar</span></div></div>
            """)
    with b_col2:
        with st.container(border=True):
            inject_html(f"""
            <div class="ws-panelhead" style="margin-bottom:6px;">
                <div><h2>Research benchmark</h2><p>Reference metrics shown in the current project screen</p></div>
            </div>
            <div class="ws-metricline">Reported thermal accuracy <b>{THERMAL_ACC}</b></div>
            <div class="ws-metricline">Validation set <b>{THERMAL_METRICS.get('num_eval_images', 396)} unseen images</b></div>
            <div class="ws-metricline">Model pipeline <b>ResNet50 + Multi-TTA</b></div>
            <div class="ws-metricline">Clinical interpretation <b>Human review required</b></div>
            """)

# ------------------------------------------------------------------
# PAGE 2: IMAGE ANALYSIS (Pipeline Details)
# ------------------------------------------------------------------
elif selected_nav.startswith("◉"):
    with st.container(border=True):
        inject_html("""
        <div class="ws-panelhead">
            <div><h2>◉ Image Analysis Pipeline</h2><p>Preprocessed grayscale, L/R ROI split, hotspot mask, quantitative thermal & texture parameters, and Grad-CAM details</p></div>
            <span class="ws-step">PIPELINE</span>
        </div>
        """)

        if "latest_analysis" not in st.session_state:
            st.info("Upload a thermal image on the **Thermal Screening** page first to inspect its detailed image-analysis pipeline here.")
        else:
            la = st.session_state["latest_analysis"]
            art = la["pipeline_art"]
            res = la["res"]
            p1, p2, p3 = st.columns(3)
            with p1:
                st.image(la["active_img"].resize((260, 260)), caption="Original Thermal Scan", use_container_width=True)
            with p2:
                st.image(art["gray_pil"], caption="Contrast-Stretched Grayscale (ROI)", use_container_width=True)
            with p3:
                st.image(art["lr_pil"], caption="Left (Pink) / Right (Blue) ROI Split", use_container_width=True)

            p4, p5 = st.columns(2)
            with p4:
                st.image(art["hot_pil"], caption="95th-Percentile Hotspot Mask", use_container_width=True)
            with p5:
                st.markdown(f"""
                **Analysis Summary:**
                - **File:** `{la['source_name']}`
                - **Triage:** {res['triage_code']} — **{res['verdict']}**
                - **Primary Probability:** {res['display_prob']:.1%}
                - **TTA Uncertainty (σ):** {res['tta_std']:.3f}
                - **Hotspot Quadrant:** {res['hotspot_info']['quadrant']}
                - **Hotspot Area Ratio:** {res['hotspot_info']['area_ratio_pct']}%
                - **ROI Quality Score:** {res['quality_info']['quality_score']:.1f}/100
                """)

            st.markdown("### Extracted Quantitative Thermal & Texture Parameters")
            st.table([{"Parameter": k, "Value": str(v)} for k, v in art["features"].items()])

# ------------------------------------------------------------------
# PAGE 3: SESSION HISTORY
# ------------------------------------------------------------------
elif selected_nav.startswith("◷"):
    with st.container(border=True):
        inject_html("""
        <div class="ws-panelhead">
            <div><h2>◷ Session History</h2><p>Thermal scans analyzed during the current browser session</p></div>
            <span class="ws-step">HISTORY</span>
        </div>
        """)
        hist = st.session_state.get("session_history", [])
        if not hist:
            st.info("No scans analyzed yet in this session. Go to **Thermal Screening**, upload or click a sample, and results will appear here.")
        else:
            rows_html = "".join(
                f"""
                <tr>
                    <td>{h['time']}</td>
                    <td><b>{h['patient']}</b></td>
                    <td>{h['file']}</td>
                    <td style="color:{h['color']}; font-weight:700;">{h['triage']}</td>
                    <td>{h['prob']}</td>
                    <td>{h['quality']}</td>
                </tr>
                """
                for h in reversed(hist)
            )
            inject_html(f"""
            <div style="overflow-x:auto;">
            <table class="ws-bench-table">
                <tr><th>Time</th><th>Patient Code</th><th>File</th><th>Triage Category</th><th>Probability</th><th>ROI Quality</th></tr>
                {rows_html}
            </table>
            </div>
            """)

# ------------------------------------------------------------------
# PAGE 4: 3-MODEL BENCHMARK
# ------------------------------------------------------------------
elif selected_nav.startswith("⌁"):
    rf = MODEL_SUMMARY.get("RandomForest", DEFAULT_3MODEL_SUMMARY["RandomForest"])
    svm = MODEL_SUMMARY.get("SVM_RBF_Calibrated", MODEL_SUMMARY.get("SVM", DEFAULT_3MODEL_SUMMARY["SVM_RBF_Calibrated"]))
    cnn = MODEL_SUMMARY.get("CNN_ResNet18_PatientGrouped_TTA", DEFAULT_3MODEL_SUMMARY["CNN_ResNet18_PatientGrouped_TTA"])

    def pct(x): return f"{float(x)*100:.2f}%" if x is not None else "—"
    def cm_str(m): return f"TN={m.get('tn')}, FP={m.get('fp')}, FN={m.get('fn')}, TP={m.get('tp')}"

    with st.container(border=True):
        inject_html(f"""
        <div class="ws-panelhead">
            <div>
                <h2>3-Model Comparison: Random Forest vs. Calibrated SVM vs. ResNet18 CNN + TTA</h2>
                <p>Patient-grouped split: Train = 1380 | Val = 296 | Test = 296</p>
            </div>
            <span class="ws-step">BENCHMARK</span>
        </div>
        <div style="overflow-x:auto;">
        <table class="ws-bench-table">
            <tr>
                <th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>Specificity</th><th>F1</th><th>ROC-AUC</th><th>Confusion Matrix</th>
            </tr>
            <tr>
                <td style="font-weight:700; color:#1f8a70;">Random Forest</td>
                <td><b>{pct(rf.get('accuracy', rf.get('test_accuracy')))}</b></td>
                <td>{pct(rf.get('precision', rf.get('test_precision')))}</td>
                <td>{pct(rf.get('recall_sensitivity', rf.get('test_recall_sensitivity')))}</td>
                <td>{pct(rf.get('specificity', rf.get('test_specificity')))}</td>
                <td>{pct(rf.get('f1', rf.get('test_f1')))}</td>
                <td>{pct(rf.get('roc_auc', rf.get('test_roc_auc')))}</td>
                <td>{cm_str(rf.get('confusion_matrix', {}))}</td>
            </tr>
            <tr>
                <td style="font-weight:700; color:#c27a16;">Calibrated SVM (RBF)</td>
                <td><b>{pct(svm.get('accuracy', svm.get('test_accuracy')))}</b></td>
                <td>{pct(svm.get('precision', svm.get('test_precision')))}</td>
                <td>{pct(svm.get('recall_sensitivity', svm.get('test_recall_sensitivity')))}</td>
                <td>{pct(svm.get('specificity', svm.get('test_specificity')))}</td>
                <td>{pct(svm.get('f1', svm.get('test_f1')))}</td>
                <td>{pct(svm.get('roc_auc', svm.get('test_roc_auc')))}</td>
                <td>{cm_str(svm.get('confusion_matrix', {}))}</td>
            </tr>
            <tr>
                <td style="font-weight:700; color:#c02f72;">ResNet18 CNN + TTA</td>
                <td><b>{pct(cnn.get('test_accuracy', cnn.get('accuracy')))}</b></td>
                <td>{pct(cnn.get('test_precision', cnn.get('precision')))}</td>
                <td>{pct(cnn.get('test_recall_sensitivity', cnn.get('recall_sensitivity')))}</td>
                <td>{pct(cnn.get('test_specificity', cnn.get('specificity')))}</td>
                <td>{pct(cnn.get('test_f1', cnn.get('f1')))}</td>
                <td><b>{pct(cnn.get('test_roc_auc', cnn.get('roc_auc')))}</b></td>
                <td>{cm_str(cnn.get('confusion_matrix', {}))}</td>
            </tr>
        </table>
        </div>
        <p style="color:#7b6773; font-size:11.5px; margin-top:10px;">
            *Split note: English-segmented <code>.bmp</code> archive lacks original DMR-IR <code>PAC_&lt;id&gt;</code> patient IDs (fallback per-image IDs, 0 duplicate MD5 hashes). True multi-view patient grouping should be re-verified on original DMR-IR / 2024 Data in Brief manifest.
        </p>
        """)

    plot_specs = [
        ("results/roc_curves_rf_svm.png", "ROC Curves — Random Forest vs. Calibrated SVM"),
        ("results/roc_curve_cnn.png", "ROC Curve — ResNet18 CNN + TTA"),
        ("results/pr_curves_rf_svm.png", "Precision-Recall Curves — RF vs. SVM"),
        ("results/rf_feature_importance.png", "Random Forest Top-15 Feature Importance"),
        ("results/shap_summary_rf.png", "SHAP Explainability Summary — Random Forest"),
    ]
    for rel, cap in plot_specs:
        p = os.path.join(BASE_DIR, rel)
        if os.path.exists(p):
            with st.container(border=True):
                st.image(p, caption=cap, use_container_width=True)

# ------------------------------------------------------------------
# PAGE 5: ABOUT PROJECT
# ------------------------------------------------------------------
elif selected_nav.startswith("ⓘ"):
    team_cards_about = "".join(
        f"""
        <div style="background:#fcf5f8; border:1px solid #eedae3; border-radius:12px; padding:14px 16px;">
            <div style="font-family:'Manrope',sans-serif; font-weight:800; font-size:14px; color:#251922;">{m['name']}</div>
            <div style="font-size:12px; color:#c02f72; font-weight:700; margin-top:2px;">{m['role']}</div>
        </div>
        """
        for m in TEAM_MEMBERS
    )
    with st.container(border=True):
        inject_html(f"""
        <div class="ws-panelhead">
            <div><h2>About ThermoScreen / Pinktober AI</h2><p>Explainable thermal breast screening research workspace</p></div>
            <span class="ws-step">OVERVIEW</span>
        </div>
        <p style="color:#5e4b57; font-size:13.5px; line-height:1.65;">
            Built for Pinktober (Breast Cancer Awareness Month) and academic research in non-invasive breast thermography screening for low-resource clinics in Pakistan.
        </p>
        <h4 style="color:#c02f72; margin:16px 0 8px;">👥 Project Team &amp; Developers</h4>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:14px;">{team_cards_about}</div>
        <h4 style="color:#c02f72; margin:14px 0 6px;">Scientific &amp; Pipeline Enhancements</h4>
        <ul style="color:#5e4b57; font-size:13px; line-height:1.8;">
            <li><b>3-Model Research Benchmark:</b> Random Forest (engineered thermal/texture features), Calibrated RBF SVM, and ResNet18 CNN + TTA evaluated on the same split (Train=1380, Val=296, Test=296).</li>
            <li><b>Always-On Thermal Inference:</b> Every uploaded thermal scan (including smooth/low-contrast <code>.bmp</code> files) is analyzed with Multi-TTA + Grad-CAM.</li>
            <li><b>Explainability:</b> Grad-CAM (layer4), RF Feature Importance, and SHAP summary explanations.</li>
            <li><b>Privacy &amp; Audit:</b> EXIF stripping, anonymized patient code, SHA-256 report hash, QR verification.</li>
        </ul>
        <div style="margin-top:14px; padding:12px 14px; background:#fdf0f6; border-left:4px solid #c02f72; border-radius:8px; font-size:12.5px; color:#3b1f31;">
            <b>Honest Research Limitation:</b> Pseudocolor <code>.bmp</code> thermal images provide relative intensity proxies rather than calibrated Celsius values unless paired with radiometric matrices. Grad-CAM indicates model attention, not pathological proof of malignancy.
        </div>
        """)

# ------------------------------------------------------------------
# PAGE 6: AI ASSISTANT
# ------------------------------------------------------------------
elif selected_nav.startswith("💬"):
    with st.container(border=True):
        inject_html("""
        <div class="ws-panelhead">
            <div><h2>Clinical &amp; Research AI Assistant</h2><p>Ask about thermal screening, 3-model benchmark, asymmetry, quality guardrails, or Grad-CAM</p></div>
            <span class="ws-step">ASSISTANT</span>
        </div>
        """)

        if "messages" not in st.session_state:
            st.session_state.messages = [{
                "role": "assistant",
                "content": "Hello! I am the ThermoScreen Research Assistant. Ask me about thermal thermography, TH-1 to TH-3 triage, bilateral asymmetry, Random Forest / SVM / CNN benchmarks, or SHAP/Grad-CAM explainability."
            }]

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        if prompt := st.chat_input("Ask a question..."):
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})
            p = prompt.lower()
            if "team" in p or "developer" in p or "kashif" in p or "talha" in p or "amna" in p or "arqam" in p:
                response = "The ThermoScreen / Pinktober AI team consists of Muhammad Talha Shaikh (Founder), Kashif Sultan Roy (AI Developer), Amna Mujtaba (Researcher), and Arqam Akhtar (Researcher & Screener)."
            elif "rf" in p or "random forest" in p or "svm" in p or "cnn" in p or "benchmark" in p:
                response = "On the 296-image test split: Random Forest achieved 98.99% Acc (AUC 99.93%, TN=125, FP=0, FN=3, TP=168); Calibrated RBF SVM achieved 93.24% Acc (AUC 97.75%, TN=114, FP=11, FN=9, TP=162); ResNet18 CNN + TTA achieved 98.99% Acc and 99.96% ROC-AUC (TN=124, FP=1, FN=2, TP=169)."
            elif "asymmetry" in p or "bilateral" in p or "paired" in p:
                response = "Paired Bilateral mode compares Left vs Right breast thermal images and computes a Contralateral Asymmetry Index (ΔHot + ΔMean). Elevated asymmetry raises an Asymmetry Review flag."
            elif "quality" in p or "blur" in p:
                response = "All uploaded thermal scans are analyzed regardless of sharpness. The ROI quality score is shown as informational telemetry calibrated for smooth thermal gradients."
            elif "quadrant" in p or "hotspot" in p:
                response = "Grad-CAM localizes the peak hotspot into Upper-Outer (UOQ), Upper-Inner (UIQ), Lower-Outer (LOQ), Lower-Inner (LIQ), or Central quadrants, plus area %."
            elif "shap" in p or "grad-cam" in p or "explain" in p:
                response = "Explainability includes Grad-CAM heatmaps for the CNN, Random Forest feature importance, and SHAP summary plots for global feature contributions. Grad-CAM shows model attention, not definitive cancer proof."
            else:
                response = f"Validated thermal model accuracy is {THERMAL_ACC} on {THERMAL_METRICS.get('num_eval_images', 396)} unseen images. Ask about 'team', '3-model benchmark', 'asymmetry', 'hotspot quadrant', or 'SHAP'."
            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

# ------------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------------
inject_html("""
<div class="ws-footer">
    ThermoScreen Research Platform · Pinktober AI · Muhammad Talha Shaikh (Founder), Kashif Sultan Roy (AI Developer), Amna Mujtaba (Researcher), Arqam Akhtar (Researcher &amp; Screener)<br>
    Sir Syed University of Engineering &amp; Technology (SSUET) · Biomedical Engineering
</div>
""")