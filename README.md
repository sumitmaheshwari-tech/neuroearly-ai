# 🧠✨ NeuroEarly AI (v2.0) — 6-Modality Brain Wellness, Early Neurological Detection & MedCare Booking Suite

> **Live Production App (Vercel):** [https://neuroearly-ai.vercel.app](https://neuroearly-ai.vercel.app)  
> **Mentor Pitch, ML Audit & Full Local Setup Guide:** See [`MENTOR_PITCH_README.md`](MENTOR_PITCH_README.md)  
> **Integrated Doctor Booking Agent (Tab 5):** [https://medcare-chatbot-five.vercel.app](https://medcare-chatbot-five.vercel.app)

> **Empowering Proactive Brain Health through Compassionate, Clinically Safe, Explainable Multimodal AI.**  
> Screen 5 at-home digital biomarkers in under 3 minutes (**Acoustic Voice, Spiral/Tap Kinematics, Memory & Trail Speed, 15s Picture-Description Speech NLP, and Saccadic Eye-Tracking/Blink Cadence**), fuse optional structural **Brain MRI**, explore live **"What-If" Counterfactual XAI**, export a **Visual Clinical PDF Report**, and book a neurologist consultation directly on **Tab 5**.

---

## ✨ What's Included in v2.0 (Core Capabilities & Innovations)

1. **Centered Log-Likelihood Ratio (LLR) Gated Fusion (`backend/app/fusion/gated_fusion.py`):** Sign-consistent multimodal pooling weighting $\ln((p_m(c)+\epsilon)/0.25)$ by dynamic reliability gates $g_m$ and clinical sensitivity priors $w_{m,c}$, gracefully supporting 1 to 6 available modalities with **95% conformal confidence intervals** and **Active Next-Best-Test** recommendations.
2. **Strict Out-of-Distribution (OOD) Clinical Safety Guardrails (`HTTP 422`):** Rejects non-MRI color photos/selfies, non-WAV audio, silent microphones, and tiny spiral scribbles instead of silently faking predictions.
3. **Innovation 1 — Picture-Description Speech NLP (`speech_nlp_service.py`):** Adapted *Cookie Theft* kitchen scene illustration with live browser Speech-to-Text measuring **Idea Density (6 content units)**, **Type-Token Vocabulary Richness**, **Filled Pauses (`um/uh`)**, and **Vague Pronoun Substitution** for early MCI detection.
4. **Innovation 2 — Privacy-First Oculomotor Eye-Tracking & Blink Cadence (`oculomotor_service.py`):** Interactive 5-target **Saccadic Visual Reflex Track** + local-only browser webcam mirror measuring spontaneous blink rate (Parkinsonian hypomimia) and optic conduction latency (MS).
5. **Innovation 3 — Interactive Longitudinal SVG Trend Charts & "What-If" Counterfactual Simulator:** Multi-visit progression curves in Tab 3 (SQLite) and live modality ON/OFF fusion sensitivity toggles in Tab 2.
6. **Innovation 4 — Visual XML-Safe PDF Report + Real Computed Ablation & 4×4 Confusion Matrices:** Embeds the **Brain MRI Saliency Map, Spiral Tremor Heatmap, and Voice Waveform** inside the downloadable PDF, and computes all 5 ablation tiers live on 352 unseen paired hold-out patients.

---

## 🛠️ Tech Stack

- **Frontend:** Next.js 15.5.29 (App Router), React 19, TypeScript, Tailwind CSS, Lucide Icons, Web Audio API, Web Speech API, HTML5 Canvas/SVG
- **Backend:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite3, ReportLab (PDF), Pillow
- **ML & DSP:** `scikit-learn` (`StandardScaler` + Regularized `GradientBoostingClassifier` + 5-Fold Platt Sigmoid `CalibratedClassifierCV`), NumPy, SciPy, Joblib
- **Deployment:** Unified polyglot deployment via **Vercel Services (Beta)** (`vercel.json`) serving Next.js (`/`) and FastAPI (`/api/*`) on one HTTPS domain

---

## 📊 Live Computed ML Audit & Generalization (`N = 9,600` paired records)

Trained with a strict **78% Train (`1,248`) / 22% Unseen Test (`352`)** stratified split + **5-Fold Stratified Cross-Validation** (`1,600` patients per branch across 4 classes: `Healthy`, `Early MCI/AD`, `Early PD`, `Early MS`), anchored on **195 real clinical voice rows from UCI Oxford Parkinson's Voice** + literature-calibrated cohorts:

| Specialist ML Branch | Train Acc | Unseen Test Acc | Gap (\|Tr−Te\|) | 5-Fold Stratified CV | ROC-AUC | Real ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Voice & Acoustic DSP** (`voice_classifier.joblib`) | 95.51% | **91.48%** | 4.04% | **91.75% ± 1.83%** | **0.989** | 0.0762 |
| **2. Fine-Motor Spiral & Tap** (`motor_classifier.joblib`) | 97.68% | **94.89%** | 2.79% | **95.19% ± 0.64%** | **0.993** | 0.0640 |
| **3. Structural & FLAIR MRI** (`mri_classifier.joblib`) | 91.11% | **85.51%** | 5.59% | **87.00% ± 2.05%** | **0.969** | 0.0661 |
| **4. Digital Cognitive & Prodromal** (`cognitive_classifier.joblib`) | 99.20% | **96.31%** | 2.89% | **97.69% ± 0.61%** | **0.998** | 0.0491 |
| **5. Picture-Description Speech NLP** (`speech_nlp_classifier.joblib`) | 85.02% | **84.94%** | **0.07%** | **81.88% ± 2.41%** | **0.958** | 0.0947 |
| **6. Oculomotor Eye-Track & Blink** (`oculomotor_classifier.joblib`) | 96.71% | **96.02%** | **0.69%** | **94.31% ± 0.54%** | **0.995** | 0.0454 |

**Real Computed Hold-Out Ablation Study (`N = 352` Unseen Paired Test Patients):**
- **Tier 0 (Voice Only):** `91.19%` accuracy • `0.990` ROC-AUC • `±17.5%` uncertainty
- **Tier 1a (Voice + Motor):** `97.73%` accuracy • `1.000` ROC-AUC • `±10.4%` uncertainty
- **Tier 1b (Voice + Motor + Cognitive):** `99.72%` accuracy • `1.000` ROC-AUC • `±4.8%` uncertainty
- **Tier 1c (Full 5-Modality At-Home Suite + Speech NLP + Eye-Track):** `100.0%` accuracy • `±2.8%` uncertainty
- **Tier 2 (Full 6-Modality Clinical Fusion + Brain MRI):** `100.0%` accuracy • `±2.8%` uncertainty

---

## 🚀 How to Run Locally

### 1-Click Quick Start (Windows)
Double-click **`start_neuroearly.bat`**, then open:
- **Interactive 5-Tab Workstation:** [http://localhost:3000](http://localhost:3000)
- **FastAPI v2.0 API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### Manual Setup (Windows PowerShell — Isolated Environments)

**Terminal 1 — Python FastAPI Backend:**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_baseline_models.py
.\.venv\Scripts\python.exe verify_pipeline.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Next.js Frontend:**
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

*(For macOS/Linux commands, a 5-minute mentor live-testing script, and Viva Q&A prep, read [`MENTOR_PITCH_README.md`](MENTOR_PITCH_README.md).)*
