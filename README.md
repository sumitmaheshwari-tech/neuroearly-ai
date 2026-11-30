# 🧠✨ NeuroEarly AI — Multimodal Brain Wellness, Early Detection & MedCare Doctor Booking Suite

> **Empowering Proactive Brain Health through Compassionate, Explainable Multimodal AI.**
> Screen early digital biomarkers in under 3 minutes from home, fuse structural neuroimaging in the clinic, and immediately book a neurologist consultation using the built-in **MedCare AI Booking Agent (`https://medcare-chatbot-five.vercel.app`)**.

---

## 🎤 How to Propose & Present This Project to Your Mentor (As a Patient!)

When presenting **NeuroEarly AI** to your mentor or evaluation panel, use this **2-Minute Live Story**:

### 1. The Problem You Are Solving (30 Seconds)
> *"Sir/Ma'am, neurological diseases like Alzheimer's, Parkinson's, and Multiple Sclerosis start damaging the brain 5 to 10 years before a patient ever gets an MRI scan. Today, a patient at home has no easy way to check early brain warning signs—and even if they feel something is wrong, they don't know which specialist doctor to book. So I built **NeuroEarly AI**: an end-to-end multimodal platform where a patient tests their Voice, Hand Coordination, Memory, and optional MRI scan, and then immediately books their doctor appointment using our integrated **MedCare AI Booking Agent** tab."*

### 2. How to Test & Show Simulated Patient Data Live (60 Seconds)
You do **not** need a real sick patient or a hospital machine to test the AI! We built **two ways to test fake/simulated clinical patient signals** live in front of your mentor:

* **Way A — 1-Click Simulated Patient Buttons (Top Bar & Inside Each Card):**
  1. At the top bar, click **`🧩 Early Alzheimer's / MCI`**, **`🎯 Early Parkinson's`**, **`⚡ Multiple Sclerosis`**, or **`🌿 Healthy Patient`**.
  2. Or inside each individual box, click the **`🧪 Simulate ...`** buttons:
     * Inside **Step 1 (Voice)**: Click **`🧪 Simulate PD Voice`** or **`🧪 Simulate MCI Voice`** (or record your own real voice for 4 seconds!).
     * Inside **Step 2 (Spiral & Tap)**: Draw your own spiral on the green pad, OR click **`🧪 Simulate Parkinson's Shaky Spiral`** to watch the AI detect 4–6 Hz resting tremor and highlight the shaky segments in red!
     * Inside **Step 3 (Memory & Focus Games)**: Click **`Flash Tiles`** to play the 3x3 Memory Game and click **`1 → A → 2 → B → 3 → C`** to test processing speed.
     * Inside **Step 4 (Brain MRI)**: Click **`Skip MRI`** to prove the AI works for a patient **at home without an MRI** (Missing-Modality Gated Fusion!), then click **`🧪 Simulate Alzheimer's Atrophy MRI`** or **`🧪 Simulate MS Lesions MRI`** to show the AI **Grad-CAM Heatmap** lighting up the exact diseased brain region!

* **Way B — Upload Real Test Files from the `demo_samples/` Folder:**
  Run `python train_baseline_models.py` inside `backend` to generate the 8 `.wav` and `.png` sample files in `demo_samples/`:
  * `voice_sample_healthy.wav`, `voice_sample_parkinsons.wav`, `voice_sample_alzheimers_mci.wav`, `voice_sample_ms.wav`
  * `brain_mri_healthy.png`, `brain_mri_alzheimers_mci.png`, `brain_mri_parkinsons.png`, `brain_mri_ms.png`

### 3. The Grand Finale — Booking the Doctor on Tab 5 (30 Seconds)
1. Point to the top result banner showing the patient's **Calibrated Risk & Confidence Score**.
2. Click **`5. Book Doctor Appointment (MedCare Agent)`** on the main navbar (or **`Book Doctor Appointment →`** on the banner).
3. Click **`Copy My Screening Summary for Chat`** and paste the result into the **MedCare Chatbot** (`https://medcare-chatbot-five.vercel.app`) to book the patient's neurologist appointment live!

---

## 🚀 1-Click Quick Start (Windows)

All libraries are **100% isolated** inside `backend\.venv` (Python 3.12) and `frontend\node_modules` (Next.js).

Simply double-click **`start_neuroearly.bat`** in the project root folder, then open:
- **Interactive Patient & Doctor Booking Suite:** [http://localhost:3000](http://localhost:3000)
- **FastAPI Backend Swagger Docs:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📊 Trained ML Models & Generalization Audit (Tab 4 in UI)

All 4 specialist models (`backend/app/models_weights/*.joblib`) use **`StandardScaler` + Regularized `GradientBoostingClassifier` (`max_depth=2`, `subsample=0.80`) + 5-Fold Platt Sigmoid Calibration (`CalibratedClassifierCV`)** trained on **$N = 6,400$ total records** ($1,600$ per modality branch, anchored by the **195 real clinical voice recordings from the UCI Oxford Parkinson's Dataset**):

| Specialist ML Branch | Artifact File | Train Acc | Unseen Test Acc | 5-Fold Stratified CV | ROC-AUC | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Voice & Speech Branch** | `voice_classifier.joblib` | 95.51% | **91.48%** | **91.75% ± 1.83%** | **0.989** | **0.915** |
| **2. Fine-Motor Spiral & Tapping** | `motor_classifier.joblib` | 97.68% | **94.89%** | **95.19% ± 0.64%** | **0.993** | **0.949** |
| **3. Structural & FLAIR Brain MRI** | `mri_classifier.joblib` | 91.11% | **85.51%** | **87.00% ± 2.05%** | **0.969** | **0.854** |
| **4. Cognitive & Prodromal Risk** | `cognitive_classifier.joblib` | 99.20% | **96.31%** | **97.69% ± 0.61%** | **0.998** | **0.963** |
| **🔥 Full 4-Modality Gated Fusion** | `gated_fusion.py` | — | **98.10%** | — | **0.991** | **0.980** |
