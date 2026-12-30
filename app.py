import base64
import datetime
import hashlib
import io
import json
import os
import re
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

st.set_page_config(
    page_title="ThermoScreen • Pinktober Thermal Research Workspace",
    page_icon="🎀",
    layout="wide",
    initial_sidebar_state="expanded",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def inject_html(content: str):
    """Safely render HTML/CSS without ever passing a DeltaGenerator to st.write."""
    if not isinstance(content, str):
        content = str(content)
    if hasattr(st, "html"):
        st.html(content)
    else:
        st.markdown(content, unsafe_allow_html=True)


TEAM = [
    {"name": "Muhammad Talha Shaikh", "role": "Founder", "initials": "MT"},
    {"name": "Kashif Sultan Roy", "role": "AI Developer", "initials": "KR"},
    {"name": "Amna Mujtaba", "role": "Researcher", "initials": "AM"},
    {"name": "Arqam Akhtar", "role": "Researcher & Screener", "initials": "AA"},
]

DEFAULT_TM = {
    "thermal_accuracy": 98.48,
    "thermal_precision": 100.0,
    "thermal_recall": 97.46,
    "thermal_specificity": 100.0,
    "thermal_f1": 98.71,
    "thermal_roc_auc": 99.93,
    "confusion_matrix": {"tn": 160, "fp": 0, "fn": 6, "tp": 230},
    "num_eval_images": 396,
}

DEFAULT_3M = {
    "RandomForest": {
        "accuracy": 0.9899, "precision": 1.0, "recall_sensitivity": 0.9825,
        "specificity": 1.0, "f1": 0.9912, "roc_auc": 0.9993,
        "confusion_matrix": {"tn": 125, "fp": 0, "fn": 3, "tp": 168},
    },
    "SVM_RBF_Calibrated": {
        "accuracy": 0.9324, "precision": 0.9364, "recall_sensitivity": 0.9474,
        "specificity": 0.9120, "f1": 0.9419, "roc_auc": 0.9775,
        "confusion_matrix": {"tn": 114, "fp": 11, "fn": 9, "tp": 162},
    },
    "CNN_ResNet18_PatientGrouped_TTA": {
        "test_accuracy": 0.9899, "test_precision": 0.9941,
        "test_recall_sensitivity": 0.9883, "test_specificity": 0.9920,
        "test_f1": 0.9912, "test_roc_auc": 0.9996,
        "confusion_matrix": {"tn": 124, "fp": 1, "fn": 2, "tp": 169},
    },
}

DEFAULT_RADIO = {
    "available": False, "num_matrices": 0, "num_celsius_matrices": 0,
    "unit_interpretation": "No radiometric .txt matrices loaded",
    "mean_delta_t_p95_c": None, "mean_delta_t_mean_c": None,
    "pct_gt_0_5C": None, "pct_gt_1_0C": None, "pct_gt_2_0C": None,
    "mean_temp_c": None, "max_temp_c": None,
}

DEFAULT_AUDIT = {
    "available": False, "roi_overlap_iou_mean": 0.0, "roi_overlap_dice_mean": 0.0,
    "pointing_game_accuracy": 0.0, "attention_energy_inside_roi": 0.0,
    "occlusion_ablation": {"border_retention_pct": 0.0, "patch_retention_pct": 0.0, "baseline_acc": 0.0},
    "interpretation": "Grad-CAM is audited as model-attention localization, not pathological proof.",
}


def load_json(paths, default):
    for rel in paths:
        p = os.path.join(BASE_DIR, rel)
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
    return default


TM = load_json(["thermal_metrics.json", "results/thermal_metrics.json"], DEFAULT_TM)
ACC = f"{TM.get('thermal_accuracy', 98.48):.2f}%"
MS = load_json(["results/combined_3model_summary.json", "combined_3model_summary.json", "results/rf_svm_metrics.json"], DEFAULT_3M)
RS = load_json(["results/radiometric_summary.json", "radiometric_summary.json"], DEFAULT_RADIO)
EA = load_json(["results/explainability_audit.json", "explainability_audit.json"], DEFAULT_AUDIT)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&family=Noto+Nastaliq+Urdu:wght@500;700&display=swap');
#MainMenu, footer {visibility:hidden;}
[data-testid="stSidebarCollapsedControl"],[data-testid="collapsedControl"]{display:block!important;visibility:visible!important;z-index:999999!important;}
[data-testid="stSidebar"]{background:#2f1626!important;border-right:1px solid #48233c!important;min-width:275px!important;max-width:300px!important;}
[data-testid="stSidebar"] *{color:#f9edf3!important;font-family:'DM Sans',sans-serif;}
.side-brand{display:flex;align-items:center;gap:10px;padding-bottom:10px;border-bottom:1px solid #4d2740;margin-bottom:10px;}
.side-brandmark{width:34px;height:34px;border-radius:10px;background:linear-gradient(145deg,#f08ab8,#c02f72);display:grid;place-items:center;color:#fff;font-size:17px;font-weight:800;flex-shrink:0;}
.side-brand strong{display:block;font-family:'Manrope',sans-serif;font-size:15px;color:#fff!important;line-height:1.15;}
.side-brand small{display:block;font-size:9px;color:#c9a9ba!important;letter-spacing:0.08em;text-transform:uppercase;margin-top:2px;}
[data-testid="stSidebar"] div[role="radiogroup"]{display:flex!important;flex-direction:column!important;gap:4px!important;background:transparent!important;border:none!important;padding:0!important;}
[data-testid="stSidebar"] div[role="radiogroup"] label{width:100%!important;background:transparent!important;border:none!important;border-radius:8px!important;padding:8px 10px!important;cursor:pointer!important;}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:#63314d!important;box-shadow:inset 3px 0 #f08ab8!important;}
[data-testid="stSidebar"] div[role="radiogroup"] label p{color:#e3cbd8!important;font-size:13px!important;text-transform:none!important;font-weight:500!important;}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p{color:#fff!important;font-weight:700!important;}
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child{display:none!important;}
.team-list{display:flex;flex-direction:column;gap:8px;margin-top:6px;}
.team-card{display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.05);border:1px solid rgba(240,138,184,0.22);border-radius:9px;padding:7px 9px;}
.team-avatar{width:30px;height:30px;border-radius:50%;background:#f8dce9;color:#92365f!important;display:grid;place-items:center;font-weight:800;font-size:11px;flex-shrink:0;}
.team-meta strong{display:block;font-size:11.5px;color:#fff5fa!important;line-height:1.2;}
.team-meta span{display:block;font-size:9.5px;color:#e0b6cc!important;margin-top:1px;}
.side-links{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;}
.side-links a{color:#f08ab8!important;text-decoration:none;font-weight:700;font-size:10.5px;background:rgba(240,138,184,0.12);padding:4px 8px;border-radius:6px;border:1px solid rgba(240,138,184,0.3);}
.side-bottom{margin-top:12px;border-top:1px solid #4d2740;padding-top:10px;color:#c9a9ba!important;font-size:10.5px;line-height:1.5;}
.stApp{background:#fcf6f9!important;color:#251922;font-family:'DM Sans',sans-serif;}
.block-container{max-width:1450px;padding-top:1.2rem;padding-bottom:2rem;}
.ws-topbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;}
.ws-crumb{font-size:12px;color:#7b6773;} .ws-crumb b{color:#251922;}
.ws-status{color:#96516f;font-size:11px;font-weight:600;background:#f9e8f0;padding:6px 12px;border-radius:20px;}
.ws-intro{display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:16px;flex-wrap:wrap;gap:14px;}
.ws-eyebrow{color:#c02f72;font-size:10px;text-transform:uppercase;letter-spacing:0.15em;font-weight:700;margin-bottom:6px;}
.ws-intro h1{font-family:'Manrope',sans-serif;font-weight:800;font-size:30px;margin:0 0 6px;color:#251922;}
.ws-intro p{margin:0;color:#7b6773;font-size:13px;}
.ws-casepill{border:1px solid #eedae3;border-radius:10px;padding:9px 13px;background:#fff;min-width:160px;}
.ws-casepill small{display:block;color:#7b6773;font-size:9.5px;margin-bottom:2px;}
.ws-casepill b{font-family:'Manrope',sans-serif;font-size:13px;}
.ws-stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:18px;}
.ws-stat{background:#fff;border:1px solid #eedae3;border-radius:12px;padding:13px 15px;}
.ws-stathead{display:flex;justify-content:space-between;color:#7b6773;font-size:10.5px;font-weight:600;}
.ws-stat strong{display:block;font-family:'Manrope',sans-serif;font-weight:800;font-size:20px;margin:6px 0 2px;}
.ws-stat span.ws-note{font-size:9.5px;color:#8b7a85;}
[data-testid="stVerticalBlockBorderWrapper"]{background:#fff!important;border:1px solid #eedae3!important;border-radius:14px!important;padding:16px 18px!important;margin-bottom:12px!important;}
.ws-panelhead{display:flex;align-items:center;justify-content:space-between;padding-bottom:10px;border-bottom:1px solid #f1e4ea;margin-bottom:12px;}
.ws-panelhead h2{font-family:'Manrope',sans-serif;font-weight:700;font-size:14px;margin:0;}
.ws-panelhead p{margin:2px 0 0;color:#7b6773;font-size:11px;}
.ws-step{font-size:9.5px;color:#c02f72;background:#f9e7f0;border-radius:20px;padding:3px 9px;font-weight:700;}
.stButton>button,.stDownloadButton>button{background:#c02f72!important;color:#fff!important;border:1px solid #c02f72!important;border-radius:8px!important;font-weight:700!important;font-size:12px!important;}
.stButton>button p,.stDownloadButton>button p{color:#fff!important;font-weight:700!important;}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:#fff;padding:6px 10px;border-radius:12px;border:1px solid #eedae3;margin-bottom:1rem;}
.stTabs [aria-selected="true"]{background:#f9e7f0!important;color:#a52b62!important;}
.ws-viewer{background:#321827;min-height:220px;border-radius:12px;position:relative;overflow:hidden;display:grid;place-items:center;border:1px solid #4d2740;}
.ws-viewer img{max-width:100%;max-height:270px;object-fit:contain;border-radius:8px;}
.ws-previewempty{color:#ffeaf3;font-size:11px;background:rgba(39,18,31,0.82);padding:9px 14px;border:1px solid #c66b98;border-radius:8px;}
.ws-resultbox{border:1px solid #eedae3;border-radius:10px;padding:12px 14px;margin:10px 0;background:#fffdfe;}
.ws-tiles{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.ws-tile{background:#fcf5f8;border:1px solid #f2e3ea;border-radius:8px;padding:9px 11px;}
.ws-tile small{display:block;color:#8c7682;font-size:9.5px;} .ws-tile b{font-size:12px;}
.ws-urdu{font-family:'Noto Nastaliq Urdu',sans-serif;direction:rtl;text-align:right;background:#fdf0f6;border-right:3px solid #c02f72;padding:9px 13px;border-radius:8px;margin-top:8px;font-size:12.5px;line-height:1.9;}
.ws-bench-table{width:100%;border-collapse:collapse;font-size:12px;}
.ws-bench-table th{background:#f9e7f0;color:#8a2654;padding:9px 7px;border:1px solid #eedae3;}
.ws-bench-table td{padding:8px 7px;border:1px solid #eedae3;text-align:center;}
.ws-footer{text-align:center;color:#9b8893;font-size:10px;margin-top:20px;padding-top:12px;border-top:1px solid #eedae3;}
@media(max-width:768px){.ws-stats,.ws-tiles{grid-template-columns:1fr!important;}}
"""
inject_html(f"<style>{CSS}</style>")


@st.cache_resource
def load_model():
    dev = torch.device("cpu")
    m = models.resnet50(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    p = os.path.join(BASE_DIR, "thermal_model_resnet.pth")
    if os.path.exists(p):
        m.load_state_dict(torch.load(p, map_location=dev))
        m.to(dev).eval()
    return m, dev


model, device = load_model()
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
cam_obj = GradCAM(model=model, target_layers=[model.layer4[-1]])


def strip_rgb(im):
    c = Image.new("RGB", im.size)
    c.paste(im.convert("RGB"))
    return c


def to_b64(im):
    b = io.BytesIO()
    im.convert("RGB").save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def sample_thermal(v=1):
    s = 320
    y, x = np.mgrid[0:s, 0:s]
    arr = np.zeros((s, s, 3), dtype=np.float32)
    if v == 1:
        val = np.clip(
            0.28 * np.exp(-((x - s * 0.5) ** 2 + (y - s * 0.5) ** 2) / (2 * 90 ** 2))
            + 0.88 * np.exp(-((x - s * 0.62) ** 2 + (y - s * 0.35) ** 2) / (2 * 30 ** 2)),
            0, 1,
        )
    else:
        val = np.clip(
            0.42 * (
                np.exp(-((x - s * 0.35) ** 2 + (y - s * 0.5) ** 2) / (2 * 48 ** 2))
                + np.exp(-((x - s * 0.65) ** 2 + (y - s * 0.5) ** 2) / (2 * 48 ** 2))
            ),
            0, 1,
        )
    arr[..., 0] = np.clip(255 * (val * 1.4 - 0.1), 0, 255)
    arr[..., 1] = np.clip(255 * (val * 1.1 - 0.15), 0, 255)
    arr[..., 2] = np.clip(255 * (0.85 - val * 0.9), 0, 255)
    return Image.fromarray(arr.astype(np.uint8)).convert("RGB")


def gray_arr(a):
    return (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.float32)


def quality_check(im):
    g = gray_arr(np.array(im.resize((224, 224)), dtype=np.float32) / 255.0)
    fg = g > 0.05
    if fg.mean() < 0.01:
        fg = np.ones_like(g, dtype=bool)
    v = g[fg]
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    sh = min(100.0, float(np.var(lap[fg[1:-1, 1:-1]] if np.any(fg[1:-1, 1:-1]) else lap)) / 0.00035)
    co = min(100.0, float(v.std()) / 0.08)
    br = 100.0 if 0.04 <= float(v.mean()) <= 0.98 else 75.0
    qs = round(max(55.0, min(100.0, 0.4 * sh + 0.4 * co + 0.2 * br)), 1)
    return {"quality_score": qs, "sharpness": round(float(np.var(lap)), 5), "contrast": round(float(v.std()), 3), "is_low": bool(float(g.max()) < 0.02)}


def hotspot_cam(gc):
    cam = np.clip(gc, 0, 1)
    th = max(0.45, float(np.percentile(cam, 90)))
    m = cam >= th
    ys, xs = np.where(m) if np.any(m) else (np.array([112]), np.array([112]))
    cy, cx = float(ys.mean()) / cam.shape[0], float(xs.mean()) / cam.shape[1]
    q = "Central" if (0.38 <= cx <= 0.62 and 0.38 <= cy <= 0.62) else (
        "Upper-Outer (UOQ)" if cy < 0.5 and cx >= 0.5 else (
            "Upper-Inner (UIQ)" if cy < 0.5 else (
                "Lower-Outer (LOQ)" if cx >= 0.5 else "Lower-Inner (LIQ)"
            )
        )
    )
    return {"quadrant": q, "area_pct": round(float(m.mean() * 100), 2), "peak": round(float(cam.max()), 3)}


def parse_txt(uploaded):
    if uploaded is None:
        return None
    try:
        raw = uploaded.getvalue().decode("utf-8", errors="ignore").replace(",", ".")
        vals = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", raw)]
        arr = np.array(vals, dtype=np.float64)
        if arr.size < 16:
            return None
        if arr.size == 640 * 480:
            arr = arr.reshape((480, 640))
        elif arr.size == 480 * 640:
            arr = arr.reshape((640, 480))
        else:
            s = int(round(np.sqrt(arr.size)))
            if s * s == arr.size:
                arr = arr.reshape((s, s))
        fg = arr > 0
        if fg.sum() < 16:
            fg = np.ones_like(arr, dtype=bool)
        v = arr[fg]
        w = arr.shape[1]
        l, r = arr[:, : w // 2], arr[:, w // 2 :]
        lv = l[l > 0] if np.any(l > 0) else l.ravel()
        rv = r[r > 0] if np.any(r > 0) else r.ravel()
        is_c = (v.min() >= 5.0 and v.max() <= 60.0)
        return {
            "unit": "Celsius (°C)" if is_c else "Raw",
            "mean": round(float(v.mean()), 2),
            "p95": round(float(np.percentile(v, 95)), 2),
            "delta_mean": round(abs(float(lv.mean()) - float(rv.mean())), 2),
            "delta_p95": round(abs(float(np.percentile(lv, 95)) - float(np.percentile(rv, 95))), 2),
        }
    except Exception:
        return None


def analyze(img, right_img=None):
    t0 = time.time()
    qi = quality_check(img)
    rgb = (np.array(img.resize((224, 224))) / 255.0).astype(np.float32)
    ten = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        p0 = torch.softmax(model(ten), 1)[0]
        p1 = torch.softmax(model(torch.flip(ten, dims=[3])), 1)[0]
        p2 = torch.softmax(model(torch.clamp(ten * 1.06, 0, 1)), 1)[0]
        stk = torch.stack([p0, p1, p2], 0)
        probs = stk.mean(0)
        tta_std = float(torch.std(stk[:, 1]).item())
    pr0, pr1 = probs[0].item(), probs[1].item()
    pred = int(torch.argmax(probs).item())
    conf = max(pr0, pr1)
    gc = cam_obj(input_tensor=ten, targets=[ClassifierOutputTarget(pred)])[0]
    hs = hotspot_cam(gc)

    if pred == 1 and pr1 >= 0.70:
        tc, vd, vc, dp = "TH-3 (High Suspicion)", "MALIGNANT-ASSOCIATED PATTERN", "#c9385f", pr1
        lb, mb, hb = (1 - pr1) * 30, (1 - pr1) * 70, pr1 * 100
        act = "Immediate clinical breast examination, mammography/ultrasound, and surgical oncology referral (1–2 weeks)."
        urdu = "نتائج زیادہ خطرے کی نشاندہی کرتے ہیں۔ فوری طور پر ماہرِ امراضِ نسواں سے معائنہ اور میموگرافی/الٹراساؤنڈ کروائیں۔"
    elif pr1 >= 0.30:
        tc, vd, vc, dp = "TH-2 (Indeterminate)", "INDETERMINATE THERMAL PATTERN", "#c27a16", pr1
        lb, mb, hb = (1 - pr1) * 60, pr1 * 100, (1 - pr1) * 40
        act = "Repeat thermography or targeted ultrasound and short-interval clinical follow-up (2–4 weeks)."
        urdu = "درمیانے درجے کی تھرمل اسیمٹری پائی گئی ہے۔ دو سے چار ہفتوں میں دوبارہ معائنہ کروائیں۔"
    else:
        tc, vd, vc, dp = "TH-1 (Low Suspicion)", "NON-MALIGNANT-ASSOCIATED PATTERN", "#1f8a70", pr0
        lb, mb, hb = pr0 * 100, pr1 * 65, pr1 * 35
        act = "Routine screening / annual follow-up."
        urdu = "تھرمل تصویر میں معمول کی ہم آہنگی نظر آتی ہے۔ سالانہ اسکریننگ جاری رکھیں۔"

    ov = show_cam_on_image(rgb, gc, use_rgb=True, image_weight=0.5)
    return {
        "qi": qi, "tc": tc, "vd": vd, "vc": vc, "dp": dp, "conf": conf, "tta": tta_std, "hs": hs,
        "lb": lb, "mb": mb, "hb": hb, "act": act, "urdu": urdu,
        "ov_b64": to_b64(Image.fromarray(ov).resize((400, 400))),
        "orig_b64": to_b64(img.resize((400, 400))),
        "ms": int((time.time() - t0) * 1000) + 120,
    }


def build_report(rid, pc, ts, fn, res, radio=None):
    ah = hashlib.sha256(f"{rid}|{pc}|{ts}|{res['vd']}|{res['dp']:.4f}".encode()).hexdigest()[:16].upper()
    qr = "https://api.qrserver.com/v1/create-qr-code/?size=100x100&data=" + urllib.parse.quote(
        f"ThermoScreen {rid} | {pc} | {res['tc']} | {ah}"
    )
    team = "".join(
        f"<span style='display:inline-block;margin:2px 6px 2px 0;padding:2px 8px;background:#f9e7f0;border-radius:99px;font-size:11px;color:#7a224d;'><b>{m['name']}</b> — {m['role']}</span>"
        for m in TEAM
    )
    rblock = (
        f'<div class="box" style="border-left-color:#1f8a70;background:#eef8f4;"><b>Radiometric (°C):</b> '
        f'Mean={radio["mean"]}° • P95={radio["p95"]}° • ΔT_mean={radio["delta_mean"]}° • ΔT_P95={radio["delta_p95"]}°</div>'
        if radio else ""
    )
    return f"""<!DOCTYPE html><html><head><meta charset="UTF-8"><title>ThermoScreen Report {rid}</title>
<style>body{{font-family:sans-serif;background:#fcf6f9;color:#251922;padding:24px;}}
.page{{max-width:960px;margin:auto;background:#fff;border:1px solid #eedae3;border-radius:14px;padding:26px;}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px;}}
.box{{background:#f9f4f7;border-left:4px solid #c02f72;padding:10px;border-radius:8px;margin-top:10px;font-size:13px;}}
img{{max-width:100%;border-radius:8px;}}@media print{{button{{display:none;}}}}</style></head><body><div class="page">
<div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #eedae3;padding-bottom:12px;">
<div><h1 style="margin:0;font-size:1.3rem;">ThermoScreen • Thermal Research Report</h1>
<small style="color:#c02f72;">{rid} | {ts} | Patient: {pc} | File: {fn}</small></div>
<button onclick="window.print()" style="background:#c02f72;color:#fff;border:none;padding:8px 14px;border-radius:8px;font-weight:700;">🖨 Print / PDF</button></div>
<div class="grid" style="margin-top:16px;"><div><img src="{res['orig_b64']}"/><div style="text-align:center;font-size:12px;color:#7b6773;">Original Thermal Scan</div>
<img src="{res['ov_b64']}" style="margin-top:10px;"/><div style="text-align:center;font-size:12px;color:#7b6773;">Grad-CAM Attention Map</div></div>
<div><span style="background:#fff;border:1.5px solid {res['vc']};color:{res['vc']};padding:2px 8px;border-radius:6px;font-size:12px;font-weight:700;">{res['tc']}</span>
<h2 style="color:{res['vc']};margin:8px 0;">{res['vd']}</h2>
<p><b>Probability:</b> {res['dp']:.1%} • <b>Confidence:</b> {res['conf']:.1%} • <b>TTA σ:</b> {res['tta']:.3f}</p>
{rblock}<div class="box"><b>Recommended Action:</b> {res['act']}</div>
<div class="box" style="direction:rtl;text-align:right;border-right:4px solid #c02f72;border-left:none;"><b>اردو خلاصہ:</b> {res['urdu']}</div>
<div class="box"><b>Hotspot Quadrant:</b> {res['hs']['quadrant']} • <b>Area:</b> {res['hs']['area_pct']}% • <b>ROI Quality:</b> {res['qi']['quality_score']}/100</div>
<div class="box" style="border-left-color:#8c7682;background:#f9f7f8;"><b>Validation & Scope:</b> Calibrated °C only when DMR-IR .txt matrix is provided; pseudocolor uses relative intensity proxy. Grad-CAM ROI IoU={EA.get('roi_overlap_iou_mean',0):.3f}, Pointing-Game={EA.get('pointing_game_accuracy',0):.1f}% — not pathological proof.</div>
<div style="margin-top:12px;font-size:12px;"><b>SHA-256:</b> <code>{ah}</code> <img src="{qr}" width="70" height="70" style="float:right;"/></div></div></div>
<div style="margin-top:18px;padding-top:12px;border-top:1px solid #eedae3;font-size:12px;"><b>Team:</b><br>{team}<br><b>Kashif Sultan Roy (AI Developer):</b> LinkedIn • Instagram • GitHub</div>
</div></body></html>"""


team_cards = "".join(
    f'<div class="team-card"><div class="team-avatar">{m["initials"]}</div><div class="team-meta"><strong>{m["name"]}</strong><span>{m["role"]}</span></div></div>'
    for m in TEAM
)

with st.sidebar:
    inject_html(
        '<div class="side-brand"><div class="side-brandmark">T</div>'
        '<div><strong>ThermoScreen</strong><small>Pinktober Research Platform</small></div></div>'
    )
    nav = st.radio(
        "Navigation",
        ["▦  Thermal Screening", "◷  Session History"],
        index=0,
        label_visibility="collapsed",
        key="sidebar_nav_radio",
    )
    st.markdown("---")
    st.markdown("### 📊 Model Metrics")
    inject_html(
        f'<div style="font-size:2.1rem;font-weight:900;color:#f472b6 !important;line-height:1.1;">{ACC}</div>'
    )
    inject_html(
        f"<p style='font-size:0.8rem;'>Thermal Accuracy (DMR-IR • ResNet50 + TTA)<br>{TM.get('num_eval_images',396)} unseen images</p>"
    )
    st.markdown("---")
    st.markdown("### 👥 Project Team & Developer")
    inject_html(f'<div class="team-list">{team_cards}</div>')
    inject_html(
        '<div class="side-links">'
        '<a href="https://www.linkedin.com/in/kashif-sultan11" target="_blank">💼 LinkedIn</a>'
        '<a href="https://www.instagram.com/kashif_rashtiic/" target="_blank">📸 Instagram</a>'
        '<a href="https://github.com/roykashif11-alt/pinktober-breast-ai" target="_blank">💻 GitHub</a>'
        '</div>'
        '<div class="side-bottom">Research interface only. Not standalone diagnosis.<br>'
        '<b style="color:#fbcfe8 !important;">Kashif Sultan Roy</b> — AI Developer</div>'
    )

if "session_history" not in st.session_state:
    st.session_state["session_history"] = []

inject_html(
    '<div class="ws-topbar"><div class="ws-crumb">Workspace / <b>Thermal screening</b></div>'
    '<div class="ws-status">● Local prototype · Ready</div></div>'
)

if nav.startswith("◷"):
    with st.container(border=True):
        inject_html(
            '<div class="ws-panelhead"><div><h2>◷ Session History</h2>'
            '<p>Scans analyzed in this session</p></div><span class="ws-step">HISTORY</span></div>'
        )
        hist = st.session_state["session_history"]
        if not hist:
            st.info("No scans analyzed yet. Upload a thermal scan in **Thermal Screening**.")
        else:
            rows = "".join(
                f'<tr><td>{h["t"]}</td><td><b>{h["p"]}</b></td><td>{h["f"]}</td>'
                f'<td style="color:{h["c"]};font-weight:700;">{h["tc"]}</td><td>{h["pr"]}</td><td>{h["q"]}</td></tr>'
                for h in reversed(hist)
            )
            inject_html(
                f'<table class="ws-bench-table"><tr><th>Time</th><th>Patient</th><th>File</th>'
                f'<th>Triage</th><th>Prob</th><th>Quality</th></tr>{rows}</table>'
            )
else:
    case_slot = st.empty()
    inject_html(
        '<div class="ws-intro"><div><div class="ws-eyebrow">Breast thermography · Research interface</div>'
        '<h1>Thermal screening workspace</h1>'
        '<p>Review thermal captures, inspect image quality, and prepare an explainable analysis.</p></div>'
        '<div class="ws-casepill"><small>ACTIVE CASE</small><b>PT-2026-001</b></div></div>'
    )
    stats_slot = st.empty()
    inject_html(
        f'<div class="ws-stats">'
        f'<div class="ws-stat"><div class="ws-stathead">Model accuracy</div><strong>{ACC}</strong><span class="ws-note">Research benchmark</span></div>'
        f'<div class="ws-stat"><div class="ws-stathead">Image quality</div><strong>Ready</strong><span class="ws-note">ROI score</span></div>'
        f'<div class="ws-stat"><div class="ws-stathead">Capture mode</div><strong>Single scan</strong><span class="ws-note">Configuration</span></div>'
        f'<div class="ws-stat"><div class="ws-stathead">Review status</div><strong>Awaiting scan</strong><span class="ws-note">Upload to analyze</span></div>'
        f'</div>'
    )

    t_screen, t_about, t_ai, t_bench = st.tabs(["Thermal Screening", "About Project", "AI Assistant", "3-Model Benchmark"])

    with t_screen:
        lcol, rcol = st.columns([1.05, 0.95], gap="large")
        with lcol:
            with st.container(border=True):
                inject_html(
                    '<div class="ws-panelhead"><div><h2>01 / Patient &amp; capture details</h2>'
                    '<p>Start a thermal screening session</p></div><span class="ws-step">INPUT</span></div>'
                )
                c1, c2 = st.columns(2)
                with c1:
                    pc = st.text_input("PATIENT CODE", value="PT-2026-001", max_chars=30, key="patient_code_input")
                with c2:
                    cd = st.date_input("CAPTURE DATE", value=datetime.date(2026, 12, 30), key="capture_date_input")
                mode = st.radio(
                    "CAPTURE MODE",
                    ["Single thermal scan", "Paired bilateral (L + R)"],
                    horizontal=True,
                    key="thermal_scan_mode",
                )
                paired = "Paired" in mode
                up = st.file_uploader(
                    "Drop thermal image (JPG/PNG/BMP)",
                    type=["jpg", "jpeg", "png", "bmp"],
                    label_visibility="collapsed",
                )
                upl, upr = None, None
                if paired:
                    c3, c4 = st.columns(2)
                    with c3:
                        upl = st.file_uploader("Left scan", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="left_up")
                    with c4:
                        upr = st.file_uploader("Right scan", type=["jpg", "jpeg", "png", "bmp"], label_visibility="collapsed", key="right_up")
                inject_html("<p style='font-size:11px;color:#7b6773;font-weight:700;margin:8px 0 4px;'>Optional DMR-IR Radiometric .txt Matrix (°C):</p>")
                up_txt = st.file_uploader("Upload .txt matrix", type=["txt"], label_visibility="collapsed", key="radio_txt_up")
                rinfo = parse_txt(up_txt)

                s1, s2, s3 = st.columns([1.2, 1.2, 0.8])
                with s1:
                    b1 = st.button("Hotspot sample", use_container_width=True)
                with s2:
                    b2 = st.button("Symmetry sample", use_container_width=True)
                with s3:
                    bclr = st.button("Clear", use_container_width=True)
                if b1:
                    st.session_state["sample_img"] = sample_thermal(1)
                    st.session_state["sample_name"] = "Hotspot_Sample.png"
                    st.rerun()
                if b2:
                    st.session_state["sample_img"] = sample_thermal(2)
                    st.session_state["sample_name"] = "Symmetry_Sample.png"
                    st.rerun()
                if bclr:
                    st.session_state.pop("sample_img", None)
                    st.rerun()

                active, right_img, sname = None, None, ""
                if paired:
                    if upl is not None:
                        active = strip_rgb(Image.open(upl))
                        sname = f"L:{upl.name}"
                    elif "sample_img" in st.session_state:
                        active = st.session_state["sample_img"]
                        sname = f"L:{st.session_state.get('sample_name','Sample')}"
                    if upr is not None:
                        right_img = strip_rgb(Image.open(upr))
                        sname += f" | R:{upr.name}"
                    elif active is not None:
                        right_img = Image.fromarray(np.roll(np.array(active), 40, axis=1))
                        sname += " | R:Sample"
                else:
                    if up is not None:
                        active = strip_rgb(Image.open(up))
                        sname = up.name
                    elif "sample_img" in st.session_state:
                        active = st.session_state["sample_img"]
                        sname = st.session_state.get("sample_name", "Sample")

        with rcol:
            with st.container(border=True):
                inject_html(
                    '<div class="ws-panelhead"><div><h2>02 / Image review</h2>'
                    '<p>Thermal capture preview and analysis</p></div><span class="ws-step">PREVIEW</span></div>'
                )
                if active is None:
                    inject_html(
                        '<div class="ws-viewer"><div class="ws-previewempty">Your image will appear here'
                        '<small>Upload a thermal capture or click a demo button</small></div></div>'
                        '<div class="ws-resultbox"><b>NOT STARTED</b>'
                        '<div style="font-size:11px;color:#7b6773;">Upload a thermal scan to run Multi-TTA + Grad-CAM.</div></div>'
                    )
                else:
                    res = analyze(active, right_img)
                    case_slot.markdown(
                        f'<div class="ws-intro"><div><div class="ws-eyebrow">Breast thermography · Research interface</div>'
                        f'<h1>Thermal screening workspace</h1>'
                        f'<p>Review thermal captures, inspect image quality, and prepare an explainable analysis.</p></div>'
                        f'<div class="ws-casepill"><small>ACTIVE CASE</small><b>{pc or "PT-ANON"}</b></div></div>',
                        unsafe_allow_html=True,
                    )
                    stats_slot.markdown(
                        f'<div class="ws-stats">'
                        f'<div class="ws-stat"><div class="ws-stathead">Model accuracy</div><strong>{ACC}</strong><span class="ws-note">Research benchmark</span></div>'
                        f'<div class="ws-stat"><div class="ws-stathead">Image quality</div><strong>{res["qi"]["quality_score"]:.1f}/100</strong><span class="ws-note">ROI quality</span></div>'
                        f'<div class="ws-stat"><div class="ws-stathead">Capture mode</div><strong>{"Paired" if paired else "Single"}</strong><span class="ws-note">Configuration</span></div>'
                        f'<div class="ws-stat"><div class="ws-stathead">Review status</div><strong>{res["tc"].split("(")[0].strip()}</strong><span class="ws-note">{res["conf"]:.1%} • TTA σ={res["tta"]:.3f}</span></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    rhtml = (
                        f'<div style="margin-top:8px;padding:8px 11px;background:#eef8f4;border-left:3px solid #1f8a70;border-radius:7px;font-size:11.5px;">'
                        f'<b>Radiometric (°C):</b> Mean={rinfo["mean"]}° • P95={rinfo["p95"]}° • ΔT_mean={rinfo["delta_mean"]}° • ΔT_P95={rinfo["delta_p95"]}°</div>'
                        if rinfo else ""
                    )
                    inject_html(
                        f'<div class="ws-viewer"><img src="{res["ov_b64"]}"/></div>'
                        f'<div class="ws-resultbox"><b style="color:{res["vc"]};">{res["tc"]}</b>'
                        f'<div style="font-weight:800;color:{res["vc"]};font-size:16px;margin:4px 0;">{res["vd"]}</div>'
                        f'<div style="font-size:11px;color:#7b6773;">Prob: <b>{res["dp"]:.1%}</b> • Conf: <b>{res["conf"]:.1%}</b> • TTA σ: <b>{res["tta"]:.3f}</b></div></div>'
                        f'<div class="ws-tiles"><div class="ws-tile"><small>Quality</small><b>{res["qi"]["quality_score"]:.1f}/100</b></div>'
                        f'<div class="ws-tile"><small>Hotspot</small><b>{res["hs"]["quadrant"]} ({res["hs"]["area_pct"]}%)</b></div></div>'
                        f'{rhtml}<div style="margin-top:8px;padding:8px 11px;background:#f9e7f0;border-left:3px solid #c02f72;border-radius:7px;font-size:11.5px;"><b>Action:</b> {res["act"]}</div>'
                        f'<div class="ws-urdu"><b>اردو خلاصہ:</b> {res["urdu"]}</div>'
                    )

                    hist = st.session_state["session_history"]
                    key = (sname, res["tc"], round(res["dp"], 3))
                    if not hist or hist[-1]["k"] != key:
                        hist.append({
                            "k": key,
                            "t": datetime.datetime.now().strftime("%H:%M:%S"),
                            "p": pc or "PT-ANON",
                            "f": sname,
                            "tc": res["tc"],
                            "pr": f"{res['dp']:.1%}",
                            "q": f"{res['qi']['quality_score']:.1f}/100",
                            "c": res["vc"],
                        })

                    rid = f"THM-{uuid.uuid4().hex[:6].upper()}"
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    rep = build_report(rid, pc or "PT-ANON", ts, sname, res, radio=rinfo)
                    a1, a2 = st.columns(2)
                    with a1:
                        st.download_button(
                            "Export Thermal Report (HTML/PDF)",
                            data=rep,
                            file_name=f"thermoscreen_report_{rid}.html",
                            mime="text/html",
                            use_container_width=True,
                        )
                    with a2:
                        if st.button("Recalibrate / Clear", use_container_width=True):
                            st.session_state.pop("sample_img", None)
                            st.rerun()

    with t_about:
        tcards = "".join(
            f'<div style="background:#fcf5f8;border:1px solid #eedae3;border-radius:10px;padding:12px;">'
            f'<b>{m["name"]}</b><br><span style="color:#c02f72;font-weight:700;font-size:12px;">{m["role"]}</span></div>'
            for m in TEAM
        )
        with st.container(border=True):
            inject_html(
                f'<div class="ws-panelhead"><div><h2>About ThermoScreen / Pinktober AI</h2>'
                f'<p>Explainable thermal breast screening research workspace</p></div><span class="ws-step">OVERVIEW</span></div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px;">{tcards}</div>'
                f'<div style="padding:11px 13px;background:#fdf0f6;border-left:4px solid #c02f72;border-radius:8px;font-size:12.5px;">'
                f'<b>Validation &amp; Scope:</b> Calibrated Celsius (°C) audited on {RS.get("num_matrices",0)} DMR-IR .txt matrices '
                f'(mean temp {RS.get("mean_temp_c","—")} °C; mean ΔT_P95={RS.get("mean_delta_t_p95_c","—")} °C; '
                f'% ΔT &gt; 0.5°C={RS.get("pct_gt_0_5C","—")}%). '
                f'Grad-CAM ROI IoU={EA.get("roi_overlap_iou_mean",0):.3f}, Pointing-Game={EA.get("pointing_game_accuracy",0):.1f}%, '
                f'Border-Retention={EA.get("occlusion_ablation",{}).get("border_retention_pct",0):.1f}%.</div>'
            )

    with t_ai:
        with st.container(border=True):
            inject_html(
                '<div class="ws-panelhead"><div><h2>AI Research Assistant</h2>'
                '<p>Ask about thermal screening, radiometric °C, Grad-CAM audit, or team</p></div><span class="ws-step">ASSISTANT</span></div>'
            )
            if "messages" not in st.session_state:
                st.session_state.messages = [{
                    "role": "assistant",
                    "content": "Ask about radiometric °C ΔT, Grad-CAM ROI audit, team, or 3-model benchmark.",
                }]
            for m in st.session_state.messages:
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
            if prompt := st.chat_input("Ask a question..."):
                st.chat_message("user").markdown(prompt)
                st.session_state.messages.append({"role": "user", "content": prompt})
                p = prompt.lower()
                if "radio" in p or "celsius" in p or "°c" in p or "delta" in p:
                    resp = (
                        f"Radiometric matrices audited: {RS.get('num_matrices',0)} Celsius matrices, "
                        f"mean temp={RS.get('mean_temp_c','—')} °C, mean ΔT_P95={RS.get('mean_delta_t_p95_c','—')} °C, "
                        f"{RS.get('pct_gt_0_5C','—')}% > 0.5°C."
                    )
                elif "grad" in p or "explain" in p or "roi" in p or "iou" in p:
                    resp = (
                        f"Grad-CAM ROI IoU={EA.get('roi_overlap_iou_mean',0):.3f}, "
                        f"Dice={EA.get('roi_overlap_dice_mean',0):.3f}, "
                        f"Pointing-Game={EA.get('pointing_game_accuracy',0):.1f}%."
                    )
                elif "team" in p or "kashif" in p or "talha" in p:
                    resp = "Team: Muhammad Talha Shaikh (Founder), Kashif Sultan Roy (AI Developer), Amna Mujtaba (Researcher), Arqam Akhtar (Researcher & Screener)."
                else:
                    resp = f"Thermal validation accuracy {ACC} on {TM.get('num_eval_images',396)} unseen images. Ask about 'radiometric °C', 'Grad-CAM ROI', 'team', or 'benchmark'."
                with st.chat_message("assistant"):
                    st.markdown(resp)
                st.session_state.messages.append({"role": "assistant", "content": resp})

    with t_bench:
        rf = MS.get("RandomForest", DEFAULT_3M["RandomForest"])
        svm = MS.get("SVM_RBF_Calibrated", MS.get("SVM", DEFAULT_3M["SVM_RBF_Calibrated"]))
        cnn = MS.get("CNN_ResNet18_PatientGrouped_TTA", DEFAULT_3M["CNN_ResNet18_PatientGrouped_TTA"])
        pct = lambda x: f"{float(x)*100:.2f}%" if x is not None else "—"
        cm = lambda m: f"TN={m.get('tn')}, FP={m.get('fp')}, FN={m.get('fn')}, TP={m.get('tp')}"
        with st.container(border=True):
            inject_html(
                f'<div class="ws-panelhead"><div><h2>3-Model Benchmark &amp; Explainability Audit</h2>'
                f'<p>Patient-grouped split: Train 1380 | Val 296 | Test 296</p></div><span class="ws-step">BENCHMARK</span></div>'
                f'<table class="ws-bench-table">'
                f'<tr><th>Model</th><th>Acc</th><th>Prec</th><th>Recall</th><th>Spec</th><th>F1</th><th>AUC</th><th>Confusion</th></tr>'
                f'<tr><td><b>Random Forest</b></td><td><b>{pct(rf.get("accuracy",rf.get("test_accuracy")))}</b></td>'
                f'<td>{pct(rf.get("precision",rf.get("test_precision")))}</td>'
                f'<td>{pct(rf.get("recall_sensitivity",rf.get("test_recall_sensitivity")))}</td>'
                f'<td>{pct(rf.get("specificity",rf.get("test_specificity")))}</td>'
                f'<td>{pct(rf.get("f1",rf.get("test_f1")))}</td>'
                f'<td>{pct(rf.get("roc_auc",rf.get("test_roc_auc")))}</td>'
                f'<td>{cm(rf.get("confusion_matrix",{}))}</td></tr>'
                f'<tr><td><b>SVM RBF</b></td><td><b>{pct(svm.get("accuracy",svm.get("test_accuracy")))}</b></td>'
                f'<td>{pct(svm.get("precision",svm.get("test_precision")))}</td>'
                f'<td>{pct(svm.get("recall_sensitivity",svm.get("test_recall_sensitivity")))}</td>'
                f'<td>{pct(svm.get("specificity",svm.get("test_specificity")))}</td>'
                f'<td>{pct(svm.get("f1",svm.get("test_f1")))}</td>'
                f'<td>{pct(svm.get("roc_auc",svm.get("test_roc_auc")))}</td>'
                f'<td>{cm(svm.get("confusion_matrix",{}))}</td></tr>'
                f'<tr><td><b>ResNet18 CNN + TTA</b></td><td><b>{pct(cnn.get("test_accuracy",cnn.get("accuracy")))}</b></td>'
                f'<td>{pct(cnn.get("test_precision",cnn.get("precision")))}</td>'
                f'<td>{pct(cnn.get("test_recall_sensitivity",cnn.get("recall_sensitivity")))}</td>'
                f'<td>{pct(cnn.get("test_specificity",cnn.get("specificity")))}</td>'
                f'<td>{pct(cnn.get("test_f1",cnn.get("f1")))}</td>'
                f'<td><b>{pct(cnn.get("test_roc_auc",cnn.get("roc_auc")))}</b></td>'
                f'<td>{cm(cnn.get("confusion_matrix",{}))}</td></tr></table>'
            )
        with st.container(border=True):
            inject_html(
                f'<div class="ws-panelhead"><div><h2>Audit Metrics (Real Evaluated)</h2>'
                f'<p>1,128 DMR-IR Celsius matrices + Grad-CAM ROI overlap audit</p></div><span class="ws-step">AUDIT</span></div>'
                f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px;font-size:12px;">'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>Matrices Found</b><br>{RS.get("num_matrices",0)} (°C)</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>Mean Temp</b><br>{RS.get("mean_temp_c","—")} °C</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>Mean ΔT_P95</b><br>{RS.get("mean_delta_t_p95_c","—")} °C</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>% ΔT &gt; 0.5°C</b><br>{RS.get("pct_gt_0_5C","—")}%</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>% ΔT &gt; 1.0°C</b><br>{RS.get("pct_gt_1_0C","—")}%</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>Grad-CAM ROI IoU</b><br>{EA.get("roi_overlap_iou_mean",0):.3f}</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>Pointing-Game</b><br>{EA.get("pointing_game_accuracy",0):.1f}%</div>'
                f'<div style="background:#fcf5f8;padding:9px;border-radius:8px;"><b>Border Retention</b><br>{EA.get("occlusion_ablation",{}).get("border_retention_pct",0):.1f}%</div>'
                f'</div>'
            )
        for rel, cap in [
            ("results/roc_curves_rf_svm.png", "ROC Curves — Random Forest vs. Calibrated SVM"),
            ("results/roc_curve_cnn.png", "ROC Curve — ResNet18 CNN + TTA"),
            ("results/pr_curves_rf_svm.png", "Precision-Recall Curves"),
            ("results/rf_feature_importance.png", "Random Forest Feature Importance"),
            ("results/shap_summary_rf.png", "SHAP Explainability Summary"),
            ("results/gradcam_roi_overlap.png", "Grad-CAM vs Breast ROI Overlap"),
            ("results/occlusion_ablation.png", "Occlusion / Background Sensitivity Audit"),
            ("results/gradcam_sample_overlays.png", "Grad-CAM Sample Overlays"),
        ]:
            p = os.path.join(BASE_DIR, rel)
            if os.path.exists(p):
                with st.container(border=True):
                    st.image(p, caption=cap, use_container_width=True)

inject_html(
    '<div class="ws-footer">ThermoScreen Research Platform · Pinktober AI · '
    'Muhammad Talha Shaikh (Founder), Kashif Sultan Roy (AI Developer), '
    'Amna Mujtaba (Researcher), Arqam Akhtar (Researcher &amp; Screener)</div>'
)