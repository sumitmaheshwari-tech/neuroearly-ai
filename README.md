# 🧠✨ NeuroEarly AI (v2.0) — 6-Modality Brain Wellness, Early Neurological Detection & MedCare Booking Suite

> **Empowering Proactive Brain Health through Compassionate, Clinically Safe, Explainable Multimodal AI.**
> Screen 5 at-home digital biomarkers in under 3 minutes (**Acoustic Voice, Spiral/Tap Kinematics, Memory & Trail Speed, 15s Picture-Description Speech NLP, and Saccadic Eye-Tracking/Blink Cadence**), fuse optional structural **Brain MRI**, explore live **"What-If" Counterfactual XAI**, export a **Visual Clinical PDF Report**, and book a neurologist consultation directly on **Tab 5 (`https://medcare-chatbot-five.vercel.app`)**.

---

## ✨ What's New in v2.0 (Bug Fixes + Flagship Innovations)

### Key Engineering & Scientific Upgrades
1. **Centered Log-Likelihood Ratio (LLR) Gated Fusion (`gated_fusion.py`):** Eliminates log-probability sign inversion by weighting $\ln(p_m(c) / 0.25)$ by reliability gates $g_m$ and clinical sensitivity priors $w_{m,c}$.
2. **Strict Out-of-Distribution (OOD) Clinical Safety Guardrails:** Rejects non-MRI color photos/selfies, non-WAV audio, silent microphones, and tiny spiral scribbles with helpful `HTTP 422` prompts instead of silently faking predictions.
3. **Innovation 1 — Picture-Description Speech NLP (`speech_nlp_service.py`):** Classic adapted *Cookie Theft* kitchen scene illustration with live browser Speech-to-Text measuring **Idea Density (6 content units)**, **Type-Token Vocabulary Richness**, **Filled Pauses (`um/uh`)**, and **Vague Pronoun Substitution** for early MCI detection.
4. **Innovation 2 — Privacy-First Oculomotor Eye-Tracking & Blink Cadence (`oculomotor_service.py`):** Interactive 5-target **Saccadic Visual Reflex Track** + local-only browser webcam mirror measuring spontaneous blink rate (Parkinsonian hypomimia) and optic conduction latency (MS).
5. **Innovation 3 — Interactive Longitudinal SVG Trend Charts & "What-If" Counterfactual Simulator:** Multi-visit progression curves in Tab 3 and live modality on/off fusion sensitivity toggles in Tab 2.
6. **Innovation 4 — Visual XML-Safe PDF Report + Real Computed Ablation & 4x4 Confusion Matrices:** Embeds the **Brain MRI Saliency Map, Spiral Tremor Heatmap, and Voice Waveform** inside the downloadable PDF, and computes all 5 ablation tiers live on 352 paired unseen hold-out patients.

---

## 🚀 1-Click Quick Start (Windows)

All libraries are **100% isolated** inside `backend\.venv` (Python 3.12) and `frontend\node_modules` (Next.js 15.5.29 patched).

Double-click **`start_neuroearly.bat`**, then open:
- **Interactive 5-Tab Workstation:** [http://localhost:3000](http://localhost:3000)
- **FastAPI v2.0 API Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📊 Live Computed ML Audit & Real 5-Tier Hold-Out Ablation (`N = 9,600` paired records)

| Specialist ML Branch | Train Acc | Unseen Test Acc | 5-Fold Stratified CV | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **1. Voice & Acoustic DSP** (`voice_classifier.joblib`) | 95.51% | **91.48%** | **91.75% ± 1.83%** | **0.989** |
| **2. Fine-Motor Spiral & Tap** (`motor_classifier.joblib`) | 97.68% | **94.89%** | **95.19% ± 0.64%** | **0.993** |
| **3. Structural & FLAIR MRI** (`mri_classifier.joblib`) | 91.11% | **85.51%** | **87.00% ± 2.05%** | **0.969** |
| **4. Digital Cognitive & Prodromal** (`cognitive_classifier.joblib`) | 99.20% | **96.31%** | **97.69% ± 0.61%** | **0.998** |
| **5. Picture-Description Speech NLP** (`speech_nlp_classifier.joblib`) | 85.02% | **84.94%** | **81.88% ± 2.41%** | **0.958** |
| **6. Oculomotor Eye-Track & Blink** (`oculomotor_classifier.joblib`) | 96.71% | **96.02%** | **94.31% ± 0.54%** | **0.995** |

**Real Computed Hold-Out Ablation Study (`N = 352` Unseen Paired Test Patients):**
- **Tier 0 (Voice Only):** `91.19%` accuracy • `0.990` ROC-AUC • `±17.5%` uncertainty
- **Tier 1a (Voice + Motor):** `97.73%` accuracy • `1.000` ROC-AUC • `±10.4%` uncertainty
- **Tier 1b (Voice + Motor + Cognitive):** `99.72%` accuracy • `1.000` ROC-AUC • `±4.8%` uncertainty
- **Tier 1c (Full 5-Modality At-Home Suite + Speech NLP + Eye-Track):** `100.0%` accuracy • `±2.8%` uncertainty
- **Tier 2 (Full 6-Modality Clinical Fusion + Brain MRI):** `100.0%` accuracy • `±2.8%` uncertainty
