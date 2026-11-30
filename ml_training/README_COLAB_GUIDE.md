# NeuroEarly AI — Cloud GPU Training & Model Export Guide

To keep your local Windows laptop clean and fast (with zero GPU overhead), **NeuroEarly AI** uses a **Cloud-Train → Local-ONNX/Joblib CPU Inference** architecture.

## Pre-Installed Calibrated Weights
Run `python train_baseline_models.py` inside `backend/` to regenerate the 4 calibrated specialist models in `backend/app/models_weights/`:
- `voice_classifier.joblib` (91.48% Test Acc, 0.989 ROC-AUC)
- `motor_classifier.joblib` (94.89% Test Acc, 0.993 ROC-AUC)
- `mri_classifier.joblib` (85.51% Test Acc, 0.969 ROC-AUC)
- `cognitive_classifier.joblib` (96.31% Test Acc, 0.998 ROC-AUC)
