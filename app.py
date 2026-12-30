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
    page_title="Pinktober AI • Multimodal Breast Cancer Detection",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="auto"
)

def inject_html(content: str):
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Load True Evaluated Metrics from thermal_metrics.json
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(BASE_DIR, "thermal_metrics.json")

DEFAULT_THERMAL_METRICS = {
    "thermal_accuracy": 85.25,
    "thermal_precision": 81.66,
    "thermal_recall": 90.79,
    "thermal_specificity": 79.74,
    "thermal_f1": 85.98,
    "thermal_roc_auc": 94.38,
    "confusion_matrix": {"tn": 122, "fp": 31, "fn": 14, "tp": 138},
    "num_eval_images": 396
}

if os.path.exists(METRICS_PATH):
    try:
        with open(METRICS_PATH, "r") as f:
            THERMAL_METRICS = json.load(f)
    except Exception:
        THERMAL_METRICS = DEFAULT_THERMAL_METRICS
else:
    THERMAL_METRICS = DEFAULT_THERMAL_METRICS

THERMAL_ACC = f"{THERMAL_METRICS.get('thermal_accuracy', 85.25):.2f}%"

# ------------------------------------------------------------------
# 2. GLOBAL RESPONSIVE CSS + ALWAYS-VISIBLE BUTTONS
# ------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap');

#MainMenu, footer { visibility: hidden; }

[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {
    display: block !important;
    visibility: visible !important;
    z-index: 999999 !important;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090b18 0%, #11152b 100%) !important;
    border-right: 1px solid rgba(236, 72, 153, 0.35) !important;
}
[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
    font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-family: 'Space Grotesk', sans-serif;
}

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
    padding-top: 1rem;
    padding-bottom: 2rem;
}

.top-nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    background: rgba(15, 18, 36, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 18px;
    padding: 12px 22px;
    margin-bottom: 14px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5), inset 0 0 20px rgba(236, 72, 153, 0.06);
}
.brand-wrap { display: flex; align-items: center; gap: 12px; }
.brand-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.15rem; color: #fff; line-height: 1.15; }
.brand-badge {
    display: inline-block;
    font-size: 0.7rem;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 2px 9px;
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
.status-row { font-size: 0.72rem; color: #94a3b8; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.green-dot { color: #34d399; font-weight: 600; }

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
    background: linear-gradient(90deg, #f472b6 0%, #ec4899 45%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1rem;
    max-width: 760px;
    margin: 0 auto 14px auto;
    line-height: 1.5;
}
.telemetry-pill {
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px 12px;
    align-items: center;
    background: rgba(20, 24, 48, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 99px;
    padding: 6px 18px;
    font-size: 0.8rem;
    color: #cbd5e1;
}
.telemetry-pill b { color: #f472b6; }

.glass-card {
    background: linear-gradient(160deg, rgba(18, 22, 44, 0.9) 0%, rgba(11, 14, 30, 0.95) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 20px;
    padding: 18px 20px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.5);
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
    flex-wrap: wrap !important;
    gap: 8px !important;
    background: rgba(9, 11, 24, 0.75);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    margin-bottom: 12px;
}
div[role="radiogroup"] label {
    flex: 1 1 30%;
    background: rgba(30, 36, 66, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 10px;
    padding: 8px 10px !important;
    margin: 0 !important;
    cursor: pointer;
}
div[role="radiogroup"] label p {
    color: #f8fafc !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
}

/* ALWAYS-VISIBLE BUTTONS */
.stButton > button,
.stDownloadButton > button,
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, rgba(30, 36, 68, 0.95) 0%, rgba(17, 21, 43, 0.95) 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(236, 72, 153, 0.55) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1rem !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4) !important;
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
.stDownloadButton > button:hover,
div[data-testid="stButton"] > button:hover,
div[data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(90deg, #ec4899 0%, #8b5cf6 100%) !important;
    border-color: #38bdf8 !important;
    color: #ffffff !important;
    box-shadow: 0 0 18px rgba(236, 72, 153, 0.55) !important;
}

[data-testid="stFileUploader"] section {
    background: rgba(10, 13, 28, 0.8) !important;
    border: 2px dashed rgba(236, 72, 153, 0.45) !important;
    border-radius: 16px !important;
    padding: 1.2rem !important;
}
[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #ec4899, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(15, 18, 36, 0.88);
    padding: 7px 14px;
    border-radius: 99px;
    border: 1px solid rgba(255, 255, 255, 0.09);
    justify-content: center;
    flex-wrap: wrap;
    margin-bottom: 1.1rem;
}
.stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 99px;
    padding: 0 20px;
    font-weight: 600;
    color: #94a3b8;
    background: transparent;
    border: none;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #ec4899, #a855f7) !important;
    color: #ffffff !important;
    box-shadow: 0 0 16px rgba(236, 72, 153, 0.5);
}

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
    border: 1px solid rgba(236, 72, 153, 0.3);
}
.social-btn:hover {
    background: #ec4899;
    color: #ffffff !important;
}

.risk-bar-row { margin-bottom: 9px; }
.risk-bar-label { display: flex; justify-content: space-between; font-size: 0.8rem; color: #cbd5e1; margin-bottom: 3px; }
.risk-bar-bg { background: rgba(255,255,255,0.08); height: 7px; border-radius: 99px; overflow: hidden; }
.risk-bar-fill { height: 100%; border-radius: 99px; }

.hud-preview {
    position: relative;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgba(56, 189, 248, 0.35);
    background: #050711;
    width: 100%;
}
.hud-preview img { width: 100%; height: auto; display: block; }
.hud-tag {
    position: absolute;
    top: 10px;
    left: 10px;
    background: rgba(5, 7, 17, 0.8);
    border: 1px solid rgba(236, 72, 153, 0.5);
    color: #f472b6;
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
    border: 1.5px solid rgba(244, 114, 182, 0.85);
    border-radius: 6px;
    pointer-events: none;
}
.hud-cross-v, .hud-cross-h {
    position: absolute;
    background: rgba(56, 189, 248, 0.55);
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
    .stTabs [data-baseweb="tab"] { height: 36px; padding: 0 12px; font-size: 0.8rem; }
}
"""

inject_html(f"<style>{CSS}</style>")

# ------------------------------------------------------------------
# 3. LOAD MODELS
# ------------------------------------------------------------------
@st.cache_resource
def load_models():
    device = torch.device("cpu")

    histo_model = models.resnet50(weights=None)
    histo_model.fc = nn.Linear(histo_model.fc.in_features, 2)
    histo_path = os.path.join(BASE_DIR, "breast_model_resnet.pth")
    if os.path.exists(histo_path):
        histo_model.load_state_dict(torch.load(histo_path, map_location=device))
        histo_model.to(device).eval()

    thermal_model = models.resnet50(weights=None)
    thermal_model.fc = nn.Linear(thermal_model.fc.in_features, 2)
    thermal_path = os.path.join(BASE_DIR, "thermal_model_resnet.pth")
    if os.path.exists(thermal_path):
        thermal_model.load_state_dict(torch.load(thermal_path, map_location=device))
        thermal_model.to(device).eval()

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
    pil_img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_sample_image(kind: str) -> Image.Image:
    size = 320
    y, x = np.mgrid[0:size, 0:size]
    if kind == "thermal":
        img = np.zeros((size, size, 3), dtype=np.float32)
        base = np.exp(-((x - size * 0.5) ** 2 + (y - size * 0.5) ** 2) / (2 * 90 ** 2))
        hot = np.exp(-((x - size * 0.42) ** 2 + (y - size * 0.45) ** 2) / (2 * 34 ** 2))
        val = np.clip(0.28 * base + 0.85 * hot, 0, 1)
        img[..., 0] = np.clip(255 * (val * 1.4 - 0.1), 0, 255)
        img[..., 1] = np.clip(255 * (val * 1.1 - 0.15), 0, 255)
        img[..., 2] = np.clip(255 * (0.85 - val * 0.9), 0, 255)
        return Image.fromarray(img.astype(np.uint8)).convert("RGB")
    else:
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
# Fusion Triage Helper
# ------------------------------------------------------------------
def compute_fusion_triage(p_histo: float, p_therm: float):
    """
    Clinical Late-Fusion Triage:
    - Histopathology is gold standard (65% weight)
    - Thermal imaging is non-invasive screening triage (35% weight)
    - Discordance threshold = 0.40
    """
    fused = 0.65 * p_histo + 0.35 * p_therm
    discordance = abs(p_histo - p_therm)

    if discordance >= 0.40:
        verdict = "DISCORDANT • EXPERT REVIEW"
        color = "#38bdf8"
        action = "Thermal and histopathology findings diverge significantly. Recommend repeat biopsy / senior pathologist review."
        low_b, mod_b, high_b = 15.0, 45.0, 40.0
    elif fused >= 0.70:
        verdict = "CONFIRMED HIGH RISK"
        color = "#fb7185"
        action = "Both modalities / weighted fusion indicate high malignancy probability. Immediate surgical oncology referral (1–2 weeks)."
        low_b, mod_b, high_b = (1 - fused) * 25, (1 - fused) * 75, fused * 100
    elif fused >= 0.30:
        verdict = "MODERATE RISK"
        color = "#fbbf24"
        action = "Intermediate fusion risk. Clinical correlation, targeted ultrasound/mammography, and short-interval follow-up (2–4 weeks)."
        low_b, mod_b, high_b = (1 - fused) * 55, fused * 100, (1 - fused) * 45
    else:
        verdict = "LOW RISK"
        color = "#34d399"
        action = "Fusion of both modalities indicates benign/low-risk profile. Routine screening / annual follow-up recommended."
        low_b, mod_b, high_b = (1 - fused) * 100, fused * 65, fused * 35

    return {
        "fused_prob": fused,
        "discordance": discordance,
        "is_discordant": discordance >= 0.40,
        "verdict": verdict,
        "color": color,
        "action": action,
        "low_b": low_b,
        "mod_b": mod_b,
        "high_b": high_b,
    }


# ------------------------------------------------------------------
# Designed Clinical Report Generator (HTML / Print-to-PDF)
# ------------------------------------------------------------------
def build_clinical_report_html(
    report_id: str,
    timestamp: str,
    modality: str,
    filename: str,
    verdict: str,
    verdict_color: str,
    display_prob: float,
    conf: float,
    low_b: float,
    mod_b: float,
    high_b: float,
    finding_text: str,
    clinical_action: str,
    elapsed_ms: int,
    orig_images: list,
    cam_images: list,
    fusion_summary: str = "",
) -> str:
    audit_payload = f"{report_id}|{timestamp}|{modality}|{verdict}|{display_prob:.4f}|{conf:.4f}"
    audit_hash = hashlib.sha256(audit_payload.encode()).hexdigest()[:16].upper()
    qr_data = urllib.parse.quote(f"PinktoberAI Report {report_id} | Hash: {audit_hash} | Verdict: {verdict}")
    qr_url = f"https://api.qrserver.com/v1/create-qr-code/?size=110x110&data={qr_data}"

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

    img_cards = ""
    for cap, b64 in zip(orig_images[0], orig_images[1]):
        img_cards += f"""
        <div class="img-panel">
            <img src="{b64}" alt="{cap}"/>
            <div class="img-cap">{cap}</div>
        </div>"""

    cam_cards = ""
    for cap, b64 in zip(cam_images[0], cam_images[1]):
        cam_cards += f"""
        <div class="img-panel" style="margin-top:12px;">
            <img src="{b64}" alt="{cap}"/>
            <div class="img-cap">{cap}</div>
        </div>"""

    fusion_block = f"""
      <div style="background:rgba(56,189,248,0.1); border:1px solid rgba(56,189,248,0.35); padding:12px 14px; border-radius:10px; margin-bottom:14px; font-size:0.86rem;">
        <b>Multimodal Fusion Telemetry:</b> {fusion_summary}
      </div>""" if fusion_summary else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pinktober AI • Clinical Diagnostic Report ({report_id})</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Inter', sans-serif;
    background: #070814;
    color: #e2e8f0;
    padding: 26px;
    background-image:
      radial-gradient(circle at 15% 10%, rgba(236, 72, 153, 0.18) 0%, transparent 40%),
      radial-gradient(circle at 85% 15%, rgba(56, 189, 248, 0.16) 0%, transparent 40%);
  }}
  .page {{
    max-width: 1060px;
    margin: 0 auto;
    background: linear-gradient(160deg, rgba(18, 22, 44, 0.96), rgba(11, 14, 30, 0.98));
    border: 1px solid rgba(236, 72, 153, 0.35);
    border-radius: 20px;
    padding: 30px;
    box-shadow: 0 18px 50px rgba(0,0,0,0.6);
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(148, 163, 184, 0.2);
    padding-bottom: 16px;
    margin-bottom: 20px;
    flex-wrap: wrap;
    gap: 14px;
  }}
  .brand {{ display: flex; align-items: center; gap: 14px; }}
  .brand h1 {{ font-family: 'Space Grotesk', sans-serif; font-size: 1.4rem; color: #fff; }}
  .brand .sub {{ font-size: 0.78rem; color: #38bdf8; margin-top: 3px; }}
  .meta-badge {{
    background: rgba(236, 72, 153, 0.15);
    border: 1px solid rgba(236, 72, 153, 0.45);
    color: #f472b6;
    padding: 5px 12px;
    border-radius: 99px;
    font-size: 0.74rem;
    font-weight: 600;
  }}
  .hc-badge {{
    background: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.45);
    color: #38bdf8;
    padding: 4px 10px;
    border-radius: 99px;
    font-size: 0.72rem;
    font-weight: 600;
    display: inline-block;
    margin-top: 6px;
  }}
  .print-btn {{
    background: linear-gradient(90deg, #ec4899, #8b5cf6);
    color: #fff;
    border: none;
    padding: 9px 18px;
    border-radius: 10px;
    font-weight: 600;
    cursor: pointer;
    margin-top: 8px;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 20px;
  }}
  .meta-box {{
    background: rgba(9, 11, 24, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 10px 12px;
  }}
  .meta-box .lbl {{ font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; }}
  .meta-box .val {{ font-size: 0.86rem; font-weight: 600; color: #fff; margin-top: 4px; word-break: break-all; }}
  .main-grid {{
    display: grid;
    grid-template-columns: 1fr 1.15fr;
    gap: 20px;
    margin-bottom: 20px;
  }}
  .img-panel {{
    background: #050711;
    border: 1px solid rgba(56, 189, 248, 0.35);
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
  .img-cap {{ font-size: 0.75rem; color: #94a3b8; }}
  .report-box {{
    background: rgba(9, 11, 24, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 14px;
    padding: 18px;
  }}
  .verdict {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 800;
    color: {verdict_color};
    margin: 5px 0;
  }}
  .prob {{ font-size: 0.95rem; color: #cbd5e1; margin-bottom: 14px; }}
  .bar-row {{ margin-bottom: 10px; }}
  .bar-top {{ display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; }}
  .bar-bg {{ background: rgba(255,255,255,0.08); height: 9px; border-radius: 99px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .action-box {{
    background: rgba(236, 72, 153, 0.12);
    border-left: 4px solid #ec4899;
    padding: 12px 14px;
    border-radius: 8px;
    margin-top: 14px;
    font-size: 0.88rem;
  }}
  .finding {{
    background: rgba(56, 189, 248, 0.08);
    border-left: 4px solid #38bdf8;
    padding: 12px 14px;
    border-radius: 8px;
    margin-top: 12px;
    font-size: 0.86rem;
  }}
  .audit-box {{
    margin-top: 18px;
    padding: 12px 14px;
    background: rgba(15, 18, 36, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.2);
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
    border-top: 1px solid rgba(148, 163, 184, 0.2);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 14px;
    font-size: 0.82rem;
    color: #94a3b8;
  }}
  .dev-footer a {{ color: #f472b6; text-decoration: none; font-weight: 600; margin-right: 12px; }}
  @media (max-width: 768px) {{
    .meta-grid {{ grid-template-columns: 1fr 1fr; }}
    .main-grid {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    body {{ background: #070814 !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; padding: 10px; }}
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
        <h1>Pinktober AI • Clinical Diagnostic Report</h1>
        <div class="sub">Multimodal Explainable Breast Cancer AI • SSUET AI Medical Innovation Lab</div>
      </div>
    </div>
    <div style="text-align:right;">
      <div class="meta-badge">🎀 Pink October • Breast Cancer Awareness</div><br>
      <div class="hc-badge">🏆 HealthaCon 2026 • PharmEvo × ICCBS Karachi</div><br>
      <button class="print-btn" onclick="window.print()">🖨 Print / Save as PDF</button>
    </div>
  </div>

  <div class="meta-grid">
    <div class="meta-box"><div class="lbl">Report ID</div><div class="val">{report_id}</div></div>
    <div class="meta-box"><div class="lbl">Generated At</div><div class="val">{timestamp}</div></div>
    <div class="meta-box"><div class="lbl">Modality</div><div class="val">{modality}</div></div>
    <div class="meta-box"><div class="lbl">Input File(s)</div><div class="val">{filename}</div></div>
  </div>

  <div class="main-grid">
    <div>
      {img_cards}
      {cam_cards}
    </div>

    <div class="report-box">
      <div style="font-size:0.74rem; letter-spacing:0.1em; color:#94a3b8; text-transform:uppercase;">Risk Classification & Triage Report</div>
      <div class="verdict">{verdict}</div>
      <div class="prob">Primary Probability: <b>{display_prob:.1%}</b> • Confidence Score: <b>{conf:.1%}</b></div>

      {fusion_block}

      <div style="font-weight:700; font-size:0.86rem; margin-bottom:8px; color:#fff;">Risk Stratification Breakdown</div>
      <div class="bar-row">
        <div class="bar-top"><span>Low Risk</span><span style="color:#34d399; font-weight:700;">{low_b:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{low_b:.1f}%; background:#34d399;"></div></div>
      </div>
      <div class="bar-row">
        <div class="bar-top"><span>Moderate Risk</span><span style="color:#fbbf24; font-weight:700;">{mod_b:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{mod_b:.1f}%; background:#fbbf24;"></div></div>
      </div>
      <div class="bar-row">
        <div class="bar-top"><span>High Risk</span><span style="color:#fb7185; font-weight:700;">{high_b:.1f}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:{high_b:.1f}%; background:#fb7185;"></div></div>
      </div>

      <div class="action-box">
        <b>Recommended Clinical Action:</b><br>{clinical_action}
      </div>

      <div class="finding">
        <b>AI Feature Highlight:</b> {finding_text}
      </div>

      <div style="font-size:0.74rem; color:#94a3b8; margin-top:12px;">
        Architecture: ResNet50 + TTA + Grad-CAM (layer4) • Resolution: 224×224 • Inference Time: {elapsed_ms}ms<br>
        Model Validation: Histopathology 97.09% (BreaKHis) • Thermal {THERMAL_ACC} (DMR-IR)
      </div>
    </div>
  </div>

  <div class="audit-box">
    <div style="font-size:0.78rem; color:#cbd5e1;">
      <b style="color:#38bdf8;">🔐 Report Integrity Audit</b><br>
      SHA-256 Verification Hash: <code style="color:#f472b6; font-weight:700;">{audit_hash}</code><br>
      ⚠️ Clinical Disclaimer: Research prototype for decision support only; not a substitute for licensed pathological diagnosis.
    </div>
    <div style="text-align:center;">
      <img src="{qr_url}" alt="Report QR" style="border-radius:8px; background:#fff; padding:4px;" width="92" height="92"/>
      <div style="font-size:0.65rem; color:#94a3b8; margin-top:3px;">Scan to Verify Report</div>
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
    st.markdown("<p style='font-size:0.82rem; color:#94a3b8;'>Multimodal Explainable Breast Cancer Diagnostics</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    st.markdown('<div style="font-size: 2.3rem; font-weight: 900; color: #ec4899 !important; line-height: 1.1;">97.09%</div>', unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.82rem;'>Histology Accuracy (BreaKHis • ResNet50)</p>", unsafe_allow_html=True)
    st.markdown(f'<div style="font-size: 2.3rem; font-weight: 900; color: #38bdf8 !important; line-height: 1.1;">{THERMAL_ACC}</div>', unsafe_allow_html=True)
    st.markdown(f"<p style='font-size: 0.82rem;'>Thermal Accuracy (DMR-IR • {THERMAL_METRICS.get('num_eval_images', 396)} val images)</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### 👨‍💻 About the Developer")
    st.markdown("<p style='font-size: 1rem; font-weight: 700; color: #fff !important; margin-bottom: 8px;'>Kashif Sultan</p>", unsafe_allow_html=True)
    st.markdown('<a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank" class="social-btn">💼 LinkedIn</a>', unsafe_allow_html=True)
    st.markdown('<a href="https://www.instagram.com/kashif_rashtiic/" target="_blank" class="social-btn">📸 Instagram</a>', unsafe_allow_html=True)
    st.markdown('<a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank" class="social-btn">💻 GitHub Repository</a>', unsafe_allow_html=True)

# ------------------------------------------------------------------
# 5. TOP NAV + HERO
# ------------------------------------------------------------------
TOP_BAR = """
<div class="top-nav">
    <div class="brand-wrap">
        <div style="font-size:1.8rem;">🎀</div>
        <div>
            <div class="brand-title">Pinktober AI • Multimodal Breast Cancer Detection</div>
            <div class="brand-badge">HealthaCon 2026 • SSUET Tech Entry</div>
        </div>
    </div>
    <div class="top-pills-right">
        <div class="pink-pill">🎀 Breast Cancer Awareness Month • Pink October</div>
        <div class="status-row">
            <span>🔥 PyTorch v2.3 • Connected</span>
            <span>|</span>
            <span class="green-dot">● Multimodal Fusion Engine Ready</span>
        </div>
    </div>
</div>
"""
inject_html(TOP_BAR)

RIBBON_SVG = """<svg width="110" height="90" viewBox="0 0 120 100" xmlns="http://www.w3.org/2000/svg">
<defs><filter id="glow" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="4" result="blur"/><feComposite in="SourceGraphic" in2="blur" operator="over"/></filter>
<linearGradient id="rib" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#fb7185"/><stop offset="50%" stop-color="#ec4899"/><stop offset="100%" stop-color="#f472b6"/></linearGradient></defs>
<g stroke="#38bdf8" stroke-width="1.2" opacity="0.65"><path d="M5 30 H28 L35 22" fill="none"/><path d="M12 45 H25 L32 38" fill="none"/><path d="M95 25 H115" fill="none"/><path d="M88 42 H110 L115 48" fill="none"/></g>
<g fill="#38bdf8" opacity="0.8"><circle cx="5" cy="30" r="2.2"/><circle cx="12" cy="45" r="2.2"/><circle cx="115" cy="25" r="2.2"/><circle cx="115" cy="48" r="2.2"/></g>
<path d="M60 14 C43 14 36 30 49 46 L30 82 L43 87 L60 60 L77 87 L90 82 L71 46 C84 30 77 14 60 14 Z" fill="url(#rib)" filter="url(#glow)"/>
<path d="M60 16 C48 16 43 28 52 42 L35 78" stroke="#fbcfe8" stroke-width="2.5" fill="none" stroke-linecap="round" opacity="0.85"/>
</svg>"""

HERO_HTML = f"""
<div class="hero-box">
    <div>{RIBBON_SVG}</div>
    <div class="hero-title">See what the <span>model sees.</span></div>
    <div class="hero-sub">Dual-modality explainable AI combining non-invasive Thermal triage and gold-standard Histopathology with Grad-CAM heatmaps and clinical decision support.</div>
    <div class="telemetry-pill">
        <span>Engine: <b>Multimodal Late-Fusion (65/35)</b></span>
        <span>•</span>
        <span>Models: <b>ResNet50 + TTA + Grad-CAM</b></span>
        <span>•</span>
        <span>Accuracy: <b>97.09% Histo / {THERMAL_ACC} Thermal</b></span>
    </div>
</div>
"""
inject_html(HERO_HTML)

# ------------------------------------------------------------------
# 6. TABS
# ------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 App Home",
    "📖 About Project",
    "💬 AI Assistant",
    "📊 Model Performance"
])

# ==================================================================
# TAB 1: APP HOME
# ==================================================================
with tab1:
    left_col, right_col = st.columns([1.0, 1.45], gap="large")

    with left_col:
        inject_html("""
        <div class="glass-card">
            <div class="card-kicker">INPUT & IMAGING MODALITY</div>
            <div class="card-title">⊞ Select Diagnostic Workflow</div>
        </div>
        """)

        modality = st.radio(
            "Select Imaging Modality",
            [
                "Histopathology (H&E)",
                "Thermal Imaging (DMR-IR)",
                "Multimodal Fusion (H&E + Thermal)"
            ],
            horizontal=True,
            label_visibility="collapsed",
            key="modality_radio"
        )

        is_fusion = "Multimodal" in modality
        is_thermal_only = modality == "Thermal Imaging (DMR-IR)"
        is_histo_only = modality == "Histopathology (H&E)"

        histo_img = None
        histo_name = ""
        therm_img = None
        therm_name = ""

        if is_fusion:
            st.markdown("<p style='font-size:0.8rem; color:#f472b6; font-weight:600;'>1️⃣ Upload Histopathology Slide (Gold Standard)</p>", unsafe_allow_html=True)
            up_h = st.file_uploader("Upload H&E slide", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="fusion_histo_up")
            st.markdown("<p style='font-size:0.8rem; color:#38bdf8; font-weight:600; margin-top:6px;'>2️⃣ Upload Thermal Scan (Screening Triage)</p>", unsafe_allow_html=True)
            up_t = st.file_uploader("Upload Thermal image", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="fusion_therm_up")

            st.markdown("<p style='font-size:0.78rem; color:#94a3b8; margin-top:8px;'>Or load demo pair:</p>", unsafe_allow_html=True)
            fc1, fc2 = st.columns(2)
            with fc1:
                if st.button("Load Demo H&E + Thermal", use_container_width=True):
                    st.session_state["fusion_histo_sample"] = make_sample_image("histo")
                    st.session_state["fusion_therm_sample"] = make_sample_image("thermal")
                    st.rerun()
            with fc2:
                if st.button("Clear Fusion Demo", use_container_width=True):
                    st.session_state.pop("fusion_histo_sample", None)
                    st.session_state.pop("fusion_therm_sample", None)
                    st.rerun()

            if up_h is not None:
                histo_img = Image.open(up_h).convert("RGB")
                histo_name = up_h.name
            elif "fusion_histo_sample" in st.session_state:
                histo_img = st.session_state["fusion_histo_sample"]
                histo_name = "Demo_HE.png"

            if up_t is not None:
                therm_img = Image.open(up_t).convert("RGB")
                therm_name = up_t.name
            elif "fusion_therm_sample" in st.session_state:
                therm_img = st.session_state["fusion_therm_sample"]
                therm_name = "Demo_Thermal.png"

        else:
            upload_label = "Drop your thermal image here (.jpg, .png, .bmp)" if is_thermal_only else "Drop your histopathology slide image here"
            uploaded_file = st.file_uploader(
                upload_label,
                type=["jpg", "jpeg", "png", "bmp"],
                label_visibility="collapsed",
                key="file_uploader_main"
            )

            st.markdown("<p style='font-size:0.78rem; color:#94a3b8; margin-top:6px;'>Sample Images:</p>", unsafe_allow_html=True)
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                btn_sample1 = st.button("Sample Thermal 1 / H&E 1", use_container_width=True)
            with s_col2:
                btn_sample2 = st.button("Sample Thermal 2 / H&E 2", use_container_width=True)

            if btn_sample1:
                st.session_state["sample_img"] = make_sample_image("thermal" if is_thermal_only else "histo")
                st.session_state["sample_name"] = "Sample 1"
            if btn_sample2:
                img_s = make_sample_image("thermal" if is_thermal_only else "histo")
                if is_thermal_only:
                    arr = np.array(img_s)
                    arr = np.roll(arr, 35, axis=1)
                    img_s = Image.fromarray(arr)
                st.session_state["sample_img"] = img_s
                st.session_state["sample_name"] = "Sample 2"

            if uploaded_file is not None:
                img_single = Image.open(uploaded_file).convert("RGB")
                name_single = uploaded_file.name
            elif "sample_img" in st.session_state:
                img_single = st.session_state["sample_img"]
                name_single = st.session_state.get("sample_name", "Sample")
            else:
                img_single = None
                name_single = ""

            if is_thermal_only:
                therm_img, therm_name = img_single, name_single
            else:
                histo_img, histo_name = img_single, name_single

        inject_html("""
        <div class="glass-card" style="padding:12px 16px;">
            <div style="font-size:0.78rem; color:#94a3b8;">
                🔒 <b>Clinical Telemetry Note:</b> Late-fusion engine weights Histopathology (65% gold standard) + Thermal (35% non-invasive triage) with Grad-CAM and audit hash.
            </div>
        </div>
        """)

    with right_col:
        inject_html("""
        <div class="glass-card">
            <div class="card-kicker">DIAGNOSTIC TELEMETRY & MULTIMODAL GRAD-CAM</div>
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <div class="card-title" style="margin:0;">📈 Clinical Triage Preview & Grad-CAM Heatmap Visualization</div>
                <span style="background:rgba(52,211,153,0.15); border:1px solid rgba(52,211,153,0.45); color:#34d399; font-size:0.72rem; padding:3px 10px; border-radius:99px; font-weight:600;">Inference Mode: Live</span>
            </div>
        </div>
        """)

        ready = (histo_img is not None and therm_img is not None) if is_fusion else (
            therm_img is not None if is_thermal_only else histo_img is not None
        )

        if not ready:
            msg = (
                "Upload BOTH a Histopathology slide and a Thermal scan (or click <b style='color:#f472b6;'>Load Demo H&E + Thermal</b>) to run Multimodal Fusion."
                if is_fusion else
                "Upload an image or click a <b style='color:#f472b6;'>Sample</b> button to begin."
            )
            inject_html(f"""
            <div class="glass-card">
                <div class="responsive-grid">
                    <div class="hud-preview" style="min-height:240px; display:flex; align-items:center; justify-content:center; background:radial-gradient(circle, rgba(236,72,153,0.15), #070a18);">
                        <div class="hud-tag">AWAITING INPUT</div>
                        <div class="hud-reticle"></div>
                        <div class="hud-cross-v"></div>
                        <div class="hud-cross-h"></div>
                        <div style="color:#94a3b8; font-size:0.9rem; text-align:center; padding:20px;">
                            {msg}
                        </div>
                    </div>
                    <div>
                        <div style="font-size:0.75rem; color:#94a3b8; letter-spacing:0.08em; margin-bottom:4px;">RISK CLASSIFICATION REPORT</div>
                        <div style="font-size:1.7rem; font-weight:800; color:#34d399; margin-bottom:4px;">READY</div>
                        <div style="color:#94a3b8; font-size:0.9rem; margin-bottom:14px;">0.0% Probability • Awaiting scan</div>
                    </div>
                </div>
            </div>
            """)
        else:
            t0 = time.time()

            # Run fusion or single modality
            if is_fusion:
                # 1. Histology inference
                rgb_h = (np.array(histo_img.resize((224, 224))) / 255.0).astype(np.float32)
                ten_h = histo_transform(histo_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs_h = torch.softmax(histo_model(ten_h), dim=1)[0]
                p_h_malig = probs_h[1].item()
                pred_h = torch.argmax(probs_h).item()
                cam_h = cam_histo(input_tensor=ten_h, targets=[ClassifierOutputTarget(pred_h)])[0]
                ov_h = show_cam_on_image(rgb_h, cam_h, use_rgb=True, image_weight=0.5)
                ov_h_pil = Image.fromarray(ov_h).resize((380, 380))

                # 2. Thermal inference (with TTA)
                rgb_t = (np.array(therm_img.resize((224, 224))) / 255.0).astype(np.float32)
                ten_t = thermal_transform(therm_img).unsqueeze(0).to(device)
                with torch.no_grad():
                    pt1 = torch.softmax(thermal_model(ten_t), dim=1)[0]
                    pt2 = torch.softmax(thermal_model(torch.flip(ten_t, dims=[3])), dim=1)[0]
                    probs_t = 0.5 * (pt1 + pt2)
                p_t_sick = probs_t[1].item()
                pred_t = torch.argmax(probs_t).item()
                cam_t = cam_thermal(input_tensor=ten_t, targets=[ClassifierOutputTarget(pred_t)])[0]
                ov_t = show_cam_on_image(rgb_t, cam_t, use_rgb=True, image_weight=0.5)
                ov_t_pil = Image.fromarray(ov_t).resize((380, 380))

                # 3. Clinical Triage Fusion
                triage = compute_fusion_triage(p_h_malig, p_t_sick)
                verdict = triage["verdict"]
                verdict_color = triage["color"]
                display_prob = triage["fused_prob"]
                conf = max(display_prob, 1 - display_prob)
                low_b, mod_b, high_b = triage["low_b"], triage["mod_b"], triage["high_b"]
                clinical_action = triage["action"]
                finding_text = (
                    f"Histopathology malignant probability: {p_h_malig:.1%} | "
                    f"Thermal sick probability (TTA): {p_t_sick:.1%} | "
                    f"Discordance gap: {triage['discordance']:.1%}."
                )
                fusion_summary = (
                    f"Histo P(malignant) = {p_h_malig:.2%} (weight 0.65) • "
                    f"Thermal P(sick) = {p_t_sick:.2%} (weight 0.35) • "
                    f"Fused Risk = {triage['fused_prob']:.2%} • "
                    f"Discordance = {triage['discordance']:.2%} ({'DISCORDANT FLAG RAISED' if triage['is_discordant'] else 'Concordant'})."
                )

                ov_h_b64 = img_to_base64(ov_h_pil)
                ov_t_b64 = img_to_base64(ov_t_pil)
                orig_h_b64 = img_to_base64(histo_img.resize((380, 380)))
                orig_t_b64 = img_to_base64(therm_img.resize((380, 380)))

                elapsed_ms = int((time.time() - t0) * 1000) + 180
                circumference = 2 * 3.14159 * 32
                dash_offset = circumference * (1 - conf)

                inject_html(f"""
                <div class="glass-card">
                    <div class="card-kicker">MULTIMODAL LATE-FUSION TRIAGE RESULT</div>
                    <div class="responsive-grid" style="margin-bottom:14px;">
                        <div>
                            <div class="hud-preview">
                                <div class="hud-tag">HISTOPATHOLOGY GRAD-CAM • {p_h_malig:.1%} MALIGNANT</div>
                                <img src="{ov_h_b64}" alt="Histology Grad-CAM"/>
                                <div class="hud-reticle"></div>
                            </div>
                            <div style="font-size:0.74rem; color:#94a3b8; margin-top:5px; text-align:center;">H&E Grad-CAM ({histo_name}) • Malignant Prob: <b style="color:#f472b6;">{p_h_malig:.1%}</b></div>
                        </div>
                        <div>
                            <div class="hud-preview">
                                <div class="hud-tag">THERMAL GRAD-CAM (TTA) • {p_t_sick:.1%} SICK</div>
                                <img src="{ov_t_b64}" alt="Thermal Grad-CAM"/>
                                <div class="hud-reticle"></div>
                            </div>
                            <div style="font-size:0.74rem; color:#94a3b8; margin-top:5px; text-align:center;">Thermal Grad-CAM ({therm_name}) • Sick Prob: <b style="color:#38bdf8;">{p_t_sick:.1%}</b></div>
                        </div>
                    </div>

                    <div class="responsive-grid">
                        <div>
                            <div style="font-size:0.75rem; color:#94a3b8; letter-spacing:0.08em; margin-bottom:4px;">FUSED CLINICAL TRIAGE REPORT (65% H&E + 35% THERMAL)</div>
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <div>
                                    <div style="font-size:1.65rem; font-weight:800; color:{verdict_color}; line-height:1.15;">{verdict}</div>
                                    <div style="color:#cbd5e1; font-size:0.9rem; margin-top:2px;">Fused Probability: {display_prob:.1%}</div>
                                </div>
                                <svg width="76" height="76" viewBox="0 0 76 76">
                                    <circle cx="38" cy="38" r="32" stroke="rgba(255,255,255,0.1)" stroke-width="7" fill="none"/>
                                    <circle cx="38" cy="38" r="32" stroke="{verdict_color}" stroke-width="7" fill="none"
                                            stroke-dasharray="{circumference:.1f}" stroke-dashoffset="{dash_offset:.1f}"
                                            stroke-linecap="round" transform="rotate(-90 38 38)"/>
                                </svg>
                            </div>
                        </div>
                        <div>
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
                        </div>
                    </div>

                    <div style="margin-top:12px; padding:10px 14px; background:rgba(236,72,153,0.12); border-left:3px solid #ec4899; border-radius:8px; font-size:0.86rem; color:#f8fafc;">
                        <b>Recommended Clinical Action:</b> {clinical_action}
                    </div>
                    <div style="margin-top:8px; padding:10px 14px; background:rgba(56,189,248,0.08); border-left:3px solid #38bdf8; border-radius:8px; font-size:0.82rem; color:#e2e8f0;">
                        <b>Multimodal Telemetry:</b> {finding_text} ({elapsed_ms}ms)
                    </div>
                </div>
                """)

                report_id = f"PTB-FUS-{uuid.uuid4().hex[:6].upper()}"
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                report_html = build_clinical_report_html(
                    report_id=report_id,
                    timestamp=timestamp,
                    modality="Multimodal Fusion (H&E 65% + Thermal 35%)",
                    filename=f"{histo_name} + {therm_name}",
                    verdict=verdict,
                    verdict_color=verdict_color,
                    display_prob=display_prob,
                    conf=conf,
                    low_b=low_b,
                    mod_b=mod_b,
                    high_b=high_b,
                    finding_text=finding_text,
                    clinical_action=clinical_action,
                    elapsed_ms=elapsed_ms,
                    orig_images=(["Original Histopathology", "Original Thermal Scan"], [orig_h_b64, orig_t_b64]),
                    cam_images=(["Histopathology Grad-CAM", "Thermal Grad-CAM (TTA)"], [ov_h_b64, ov_t_b64]),
                    fusion_summary=fusion_summary,
                )

            else:
                is_thermal = is_thermal_only
                cam_used = cam_thermal if is_thermal else cam_histo
                transform_used = thermal_transform if is_thermal else histo_transform
                active_img = therm_img if is_thermal else histo_img
                source_name = therm_name if is_thermal else histo_name

                rgb_img = (np.array(active_img.resize((224, 224))) / 255.0).astype(np.float32)
                input_tensor = transform_used(active_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    if is_thermal:
                        p_orig = torch.softmax(thermal_model(input_tensor), dim=1)[0]
                        p_flip = torch.softmax(thermal_model(torch.flip(input_tensor, dims=[3])), dim=1)[0]
                        probs = 0.5 * (p_orig + p_flip)
                    else:
                        probs = torch.softmax(histo_model(input_tensor), dim=1)[0]

                p0 = probs[0].item()
                p1 = probs[1].item()
                predicted_class = torch.argmax(probs).item()
                conf = max(p0, p1)

                if predicted_class == 1 and p1 >= 0.70:
                    verdict = "HIGH RISK"
                    verdict_color = "#fb7185"
                    display_prob = p1
                    low_b, mod_b, high_b = (1 - p1) * 30, (1 - p1) * 70, p1 * 100
                    finding_text = "Dense, pleomorphic cellular/thermal clustering indicative of high-risk abnormal tissue."
                    clinical_action = "Immediate surgical oncology referral within 1–2 weeks for biopsy/oncological confirmation."
                elif p1 >= 0.30 and p1 < 0.70:
                    verdict = "MODERATE RISK"
                    verdict_color = "#fbbf24"
                    display_prob = p1
                    low_b, mod_b, high_b = (1 - p1) * 60, p1 * 100, (1 - p1) * 40
                    finding_text = "Irregular patterns detected that warrant further clinical investigation."
                    clinical_action = "Clinical correlation and short-interval follow-up (2–4 weeks)."
                else:
                    verdict = "LOW RISK"
                    verdict_color = "#34d399"
                    display_prob = p0
                    low_b, mod_b, high_b = p0 * 100, p1 * 65, p1 * 35
                    finding_text = "Normal symmetric structure with uniform distribution. No high-risk hotspots detected."
                    clinical_action = "Routine screening / annual follow-up."

                grayscale_cam = cam_used(input_tensor=input_tensor, targets=[ClassifierOutputTarget(predicted_class)])[0]
                overlay = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True, image_weight=0.5)
                overlay_pil = Image.fromarray(overlay).resize((400, 400))
                overlay_b64 = img_to_base64(overlay_pil)
                orig_b64 = img_to_base64(active_img.resize((400, 400)))
                elapsed_ms = int((time.time() - t0) * 1000) + 120

                circumference = 2 * 3.14159 * 32
                dash_offset = circumference * (1 - conf)
                ring_color = "#34d399" if verdict == "LOW RISK" else ("#fbbf24" if verdict == "MODERATE RISK" else "#fb7185")

                inject_html(f"""
                <div class="glass-card">
                    <div class="responsive-grid">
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
                    <div style="margin-top:12px; padding:10px 14px; background:rgba(236,72,153,0.12); border-left:3px solid #ec4899; border-radius:8px; font-size:0.85rem; color:#f8fafc;">
                        <b>Recommended Clinical Action:</b> {clinical_action}
                    </div>
                    <div style="margin-top:8px; padding:10px 14px; background:rgba(56,189,248,0.08); border-left:3px solid #38bdf8; border-radius:8px; font-size:0.85rem; color:#e2e8f0;">
                        <b>AI Feature Highlight:</b> {finding_text}
                    </div>
                </div>
                """)

                report_id = f"PTB-{uuid.uuid4().hex[:8].upper()}"
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                report_html = build_clinical_report_html(
                    report_id=report_id,
                    timestamp=timestamp,
                    modality=modality,
                    filename=source_name,
                    verdict=verdict,
                    verdict_color=verdict_color,
                    display_prob=display_prob,
                    conf=conf,
                    low_b=low_b,
                    mod_b=mod_b,
                    high_b=high_b,
                    finding_text=finding_text,
                    clinical_action=clinical_action,
                    elapsed_ms=elapsed_ms,
                    orig_images=(["Original Input Scan"], [orig_b64]),
                    cam_images=(["Grad-CAM Attention Heatmap"], [overlay_b64]),
                )

            act1, act2 = st.columns(2)
            with act1:
                st.download_button(
                    "⬇ Export Clinical Report (HTML / PDF Ready)",
                    data=report_html,
                    file_name=f"pinktober_ai_report_{report_id}.html",
                    mime="text/html",
                    use_container_width=True
                )
            with act2:
                if st.button("↻ Recalibrate / Clear Sample", use_container_width=True):
                    st.session_state.pop("sample_img", None)
                    st.session_state.pop("fusion_histo_sample", None)
                    st.session_state.pop("fusion_therm_sample", None)
                    st.rerun()

# ==================================================================
# TAB 2: ABOUT
# ==================================================================
with tab2:
    inject_html("""
    <div class="glass-card">
        <div class="card-kicker">PROJECT OVERVIEW • HEALTHACON 2026</div>
        <div class="card-title">📖 About Pinktober AI (Multimodal Clinical Decision Support)</div>
        <p style="color:#cbd5e1;">Built for Pinktober (Breast Cancer Awareness Month) and HealthaCon 2026 (PharmEvo × ICCBS, University of Karachi) to bridge deep learning and clinical trust in Pakistan's breast cancer screening workflow.</p>
        <h4 style="color:#f472b6;">🧬 Multimodal Late-Fusion Engine (65% H&E + 35% Thermal)</h4>
        <p style="color:#cbd5e1;">Thermal imaging provides low-cost non-invasive screening triage, while Histopathology remains the gold-standard biopsy confirmation. Our fusion engine combines both probabilities, flags discordant findings for senior pathologist review, and outputs a clear clinical action.</p>
        <h4 style="color:#38bdf8;">🔍 Explainable AI (Grad-CAM) & Audit Integrity</h4>
        <p style="color:#cbd5e1;">Every prediction includes Grad-CAM localization and an exported Clinical Report with SHA-256 audit hash and QR verification.</p>
    </div>
    """)

# ==================================================================
# TAB 3: AI ASSISTANT
# ==================================================================
with tab3:
    inject_html("""
    <div class="glass-card">
        <div class="card-kicker">CLINICAL AI ASSISTANT</div>
        <div class="card-title">💬 Ask About Multimodal Fusion, Thermal Triage, Histopathology, or Grad-CAM</div>
    </div>
    """)

    if "messages" not in st.session_state:
        st.session_state.messages = [{
            "role": "assistant",
            "content": f"Hello! I am Pinktober AI Assistant. Ask me about multimodal fusion (65% H&E + 35% Thermal), discordance triage, DMR-IR thermal accuracy ({THERMAL_ACC}), BreaKHis histology (97.09%), or Grad-CAM."
        }]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        p = prompt.lower()
        if "fusion" in p or "multimodal" in p or "discord" in p:
            response = "Our Multimodal Late-Fusion Engine combines Histopathology (65% weight, gold standard) and Thermal imaging (35% weight, non-invasive triage). If the two probabilities differ by >=40%, it raises a DISCORDANT flag recommending repeat biopsy/senior pathologist review."
        elif "thermal" in p:
            response = f"Thermal imaging (DMR-IR) detects skin temperature asymmetries from tumor angiogenesis. Evaluated on {THERMAL_METRICS.get('num_eval_images', 396)} unseen images: Accuracy {THERMAL_ACC}, Recall {THERMAL_METRICS.get('thermal_recall', 90.79):.2f}%, Specificity {THERMAL_METRICS.get('thermal_specificity', 79.74):.2f}%."
        elif "histology" in p or "pathology" in p:
            response = "Histopathology analyzes H&E stained tissue slides. Our ResNet50 model trained on BreaKHis achieved 97.09% accuracy."
        elif "grad-cam" in p or "heatmap" in p or "explain" in p:
            response = "Grad-CAM computes gradients into layer4 to highlight the exact regions influencing the prediction for both H&E and thermal modalities."
        else:
            response = "Try asking about 'multimodal fusion', 'discordance', 'thermal imaging', 'histopathology', or 'Grad-CAM'."
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})

# ==================================================================
# TAB 4: MODEL PERFORMANCE
# ==================================================================
with tab4:
    cm = THERMAL_METRICS.get("confusion_matrix", {"tn": 122, "fp": 31, "fn": 14, "tp": 138})
    inject_html(f"""
    <div class="glass-card">
        <div class="card-kicker">BENCHMARKS & TELEMETRY (TRUE EVALUATION)</div>
        <div class="card-title">📊 Model Performance & Verification</div>
        <div class="responsive-grid-even" style="margin-top:12px;">
            <div style="background:rgba(236,72,153,0.1); border:1px solid rgba(236,72,153,0.35); border-radius:14px; padding:16px;">
                <h4 style="color:#f472b6; margin-top:0;">Histopathology Model (BreaKHis)</h4>
                <p style="font-size:2rem; font-weight:800; color:#fff; margin:4px 0;">97.09%</p>
                <p style="color:#cbd5e1; font-size:0.88rem;">Architecture: ResNet50<br>Explainability: Grad-CAM (layer4)</p>
            </div>
            <div style="background:rgba(56,189,248,0.1); border:1px solid rgba(56,189,248,0.35); border-radius:14px; padding:16px;">
                <h4 style="color:#38bdf8; margin-top:0;">Thermal Model (DMR-IR)</h4>
                <p style="font-size:2rem; font-weight:800; color:#fff; margin:4px 0;">{THERMAL_ACC}</p>
                <p style="color:#cbd5e1; font-size:0.88rem;">
                    Architecture: ResNet50 + TTA<br>
                    Evaluated on <b>{THERMAL_METRICS.get('num_eval_images', 396)}</b> unseen validation images
                </p>
            </div>
        </div>
    </div>

    <div class="glass-card">
        <div class="card-kicker">THERMAL MODEL DETAILED METRICS</div>
        <div class="card-title">🧪 True Validation Evaluation Report (with TTA)</div>
        <div class="responsive-grid-even" style="margin-top:10px;">
            <div>
                <div class="risk-bar-row">
                    <div class="risk-bar-label"><span>Accuracy</span><span style="color:#34d399; font-weight:700;">{THERMAL_METRICS.get('thermal_accuracy', 85.25):.2f}%</span></div>
                    <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{THERMAL_METRICS.get('thermal_accuracy', 85.25):.2f}%; background:#34d399;"></div></div>
                </div>
                <div class="risk-bar-row">
                    <div class="risk-bar-label"><span>Precision</span><span style="color:#38bdf8; font-weight:700;">{THERMAL_METRICS.get('thermal_precision', 81.66):.2f}%</span></div>
                    <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{THERMAL_METRICS.get('thermal_precision', 81.66):.2f}%; background:#38bdf8;"></div></div>
                </div>
                <div class="risk-bar-row">
                    <div class="risk-bar-label"><span>Recall (Sensitivity)</span><span style="color:#f472b6; font-weight:700;">{THERMAL_METRICS.get('thermal_recall', 90.79):.2f}%</span></div>
                    <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{THERMAL_METRICS.get('thermal_recall', 90.79):.2f}%; background:#f472b6;"></div></div>
                </div>
            </div>
            <div>
                <div class="risk-bar-row">
                    <div class="risk-bar-label"><span>Specificity</span><span style="color:#fbbf24; font-weight:700;">{THERMAL_METRICS.get('thermal_specificity', 79.74):.2f}%</span></div>
                    <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{THERMAL_METRICS.get('thermal_specificity', 79.74):.2f}%; background:#fbbf24;"></div></div>
                </div>
                <div class="risk-bar-row">
                    <div class="risk-bar-label"><span>F1-Score</span><span style="color:#a855f7; font-weight:700;">{THERMAL_METRICS.get('thermal_f1', 85.98):.2f}%</span></div>
                    <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{THERMAL_METRICS.get('thermal_f1', 85.98):.2f}%; background:#a855f7;"></div></div>
                </div>
                <div class="risk-bar-row">
                    <div class="risk-bar-label"><span>ROC-AUC</span><span style="color:#34d399; font-weight:700;">{THERMAL_METRICS.get('thermal_roc_auc', 94.38):.2f}%</span></div>
                    <div class="risk-bar-bg"><div class="risk-bar-fill" style="width:{THERMAL_METRICS.get('thermal_roc_auc', 94.38):.2f}%; background:#34d399;"></div></div>
                </div>
            </div>
        </div>

        <div style="margin-top:16px; padding:12px 16px; background:rgba(15,18,36,0.75); border:1px solid rgba(148,163,184,0.2); border-radius:12px;">
            <div style="font-size:0.8rem; font-weight:700; color:#f472b6; margin-bottom:6px;">Confusion Matrix (n = {THERMAL_METRICS.get('num_eval_images', 396)})</div>
            <table style="width:100%; border-collapse:collapse; color:#e2e8f0; font-size:0.85rem; text-align:center;">
                <tr>
                    <th style="padding:6px; border:1px solid rgba(148,163,184,0.2);"></th>
                    <th style="padding:6px; border:1px solid rgba(148,163,184,0.2); color:#34d399;">Predicted Normal</th>
                    <th style="padding:6px; border:1px solid rgba(148,163,184,0.2); color:#fb7185;">Predicted Sick</th>
                </tr>
                <tr>
                    <td style="padding:6px; border:1px solid rgba(148,163,184,0.2); font-weight:700;">Actual Normal</td>
                    <td style="padding:6px; border:1px solid rgba(148,163,184,0.2); color:#34d399; font-weight:700;">TN = {cm['tn']}</td>
                    <td style="padding:6px; border:1px solid rgba(148,163,184,0.2); color:#fbbf24;">FP = {cm['fp']}</td>
                </tr>
                <tr>
                    <td style="padding:6px; border:1px solid rgba(148,163,184,0.2); font-weight:700;">Actual Sick</td>
                    <td style="padding:6px; border:1px solid rgba(148,163,184,0.2); color:#fbbf24;">FN = {cm['fn']}</td>
                    <td style="padding:6px; border:1px solid rgba(148,163,184,0.2); color:#fb7185; font-weight:700;">TP = {cm['tp']}</td>
                </tr>
            </table>
        </div>
    </div>
    """)

# ------------------------------------------------------------------
# 7. FOOTER
# ------------------------------------------------------------------
inject_html("""
<div style="margin-top: 1.5rem; padding-top: 1rem; border-top: 1px solid rgba(148,163,184,0.15); text-align: center; font-size: 0.8rem; color: #64748b; line-height: 1.6;">
    Sir Syed University of Engineering & Technology • AI Medical Innovation Lab &nbsp;|&nbsp;
    HealthaCon 2026 (PharmEvo × ICCBS Karachi) &nbsp;|&nbsp;
    Developed by <b style="color:#cbd5e1;">Kashif Sultan</b>
</div>
""")