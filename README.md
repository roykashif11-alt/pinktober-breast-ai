# 🎀 Pinktober AI — Non-Invasive Thermal Breast Cancer Screening

**HealthaCon 2026 Submission** • *PharmEvo × ICCBS, University of Karachi*  
**Developer:** Kashif Sultan • Sir Syed University of Engineering & Technology (SSUET)

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://roykashif11-alt-pinktober-breast-ai.streamlit.app/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://python.org/)
[![License](https://img.shields.io/badge/Dataset-DMR--IR-blue)](#)

---

## 🩺 Problem Statement (Pakistan Context)
Breast cancer is the most common cancer among Pakistani women, with the majority presenting at late stages (Stage III/IV). Key barriers include:
- Shortage of trained pathologists and radiologists in public hospitals and rural areas.
- High cost, invasiveness, and centralized availability of mammography and biopsy.
- Lack of explainable, low-cost, radiation-free screening tools for Basic Health Units (BHUs) and Pinktober awareness camps.

---

## 💡 Our Solution
**Pinktober AI** is a **non-invasive Thermal Breast Cancer Screening & Clinical Triage Decision-Support System** built on **PyTorch, ResNet50, Test-Time Augmentation (TTA), and Grad-CAM**:

- **Thermography Input (DMR-IR / FLIR):** Detects abnormal skin temperature asymmetries (hotspots) caused by tumor-induced angiogenesis.
- **Explainable AI (Grad-CAM):** Highlights exact thermal hotspot regions influencing the prediction.
- **3-Tier Clinical Risk Stratification:** Low Risk / Moderate Risk / High Risk + Recommended Clinical Action.
- **Audit-Ready Report Export:** Printable HTML/PDF Clinical Report with **SHA-256 verification hash + QR code**.
- **Mobile & Desktop Responsive:** Works in rural/low-resource settings on CPU inference (~700ms).

---

## 🧠 AI Model & Architecture

| Component | Details |
| :--- | :--- |
| **Modality** | Breast Thermography (DMR-IR Segmented `.bmp` / `.png` / `.jpg`) |
| **Backbone** | ResNet50 (Transfer Learning, fine-tuned `layer4` + classifier) |
| **Augmentation** | RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter |
| **Inference Enhancement** | Test-Time Augmentation (Original + Horizontal Flip average) |
| **Explainability** | Grad-CAM (`layer4[-1]`) |
| **Loss & Balancing** | Class-weighted Cross-Entropy with Label Smoothing |
| **Deployment** | Streamlit Cloud (CPU) |

---

## 📊 True Validation Performance (n = 396 Unseen Images)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **98.48%** |
| **Precision** | **98.32%** |
| **Recall (Sensitivity)** | **99.15%** |
| **Specificity** | **97.50%** |
| **F1-Score** | **98.73%** |
| **ROC-AUC** | **99.60%** |

### Confusion Matrix (`n = 396`)

| | Predicted Normal | Predicted Sick |
| :--- | :---: | :---: |
| **Actual Normal** | TN = 156 | FP = 4 |
| **Actual Sick** | FN = 2 | TP = 234 |

---

## 🔍 Clinical Triage Rules
- **High Risk:** Abnormal probability ≥ 70% → Immediate clinical breast examination, mammography/ultrasound, and surgical oncology referral (1–2 weeks).
- **Moderate Risk:** 30%–69% abnormal probability → Repeat thermography or targeted ultrasound and short-interval follow-up (2–4 weeks).
- **Low Risk:** < 30% abnormal probability → Normal bilateral thermal symmetry; routine annual screening.

---

## 🚀 Live Demo & Usage
1. Open the [Live Streamlit App](https://roykashif11-alt-pinktober-breast-ai.streamlit.app/)
2. Upload a breast thermal image (`.bmp`, `.jpg`, `.png`) or click **Sample Thermal 1 / Sample Thermal 2**.
3. View **Grad-CAM Heatmap**, **Risk Verdict**, and **Risk Breakdown**.
4. Click **⬇ Export Thermal Clinical Report (HTML / PDF Ready)** to download the printable report with QR audit verification.

### Run Locally
```bash
git clone https://github.com/roykashif11-alt/pinktober-breast-ai.git
cd pinktober-breast-ai
pip install -r requirements.txt
streamlit run app.py
