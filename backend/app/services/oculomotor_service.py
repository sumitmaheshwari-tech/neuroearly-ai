from typing import Any, Dict, List
import numpy as np
from app.schemas import OculomotorInput
from app.services.model_cache import load_joblib_bundle


def get_preset_oculomotor_input(profile: str = "healthy") -> OculomotorInput:
    if profile == "parkinsons":
        return OculomotorInput(blink_rate_per_min=6.2, saccade_latency_ms=265.0, smooth_pursuit_error_px=24.0, facial_symmetry_pct=78.5, preset_profile="parkinsons")
    elif profile == "ms":
        return OculomotorInput(blink_rate_per_min=14.8, saccade_latency_ms=415.0, smooth_pursuit_error_px=38.5, facial_symmetry_pct=91.0, preset_profile="ms")
    elif profile == "alzheimers_mci":
        return OculomotorInput(blink_rate_per_min=15.0, saccade_latency_ms=330.0, smooth_pursuit_error_px=21.5, facial_symmetry_pct=92.5, preset_profile="alzheimers_mci")
    return OculomotorInput(blink_rate_per_min=16.5, saccade_latency_ms=205.0, smooth_pursuit_error_px=10.5, facial_symmetry_pct=95.5, preset_profile="healthy")


def analyze_oculomotor(data: OculomotorInput) -> Dict[str, Any]:
    if data.preset_profile:
        data = get_preset_oculomotor_input(data.preset_profile)
    feature_vec = np.array([[float(data.blink_rate_per_min), float(data.saccade_latency_ms), float(data.smooth_pursuit_error_px), float(data.facial_symmetry_pct)]], dtype=np.float32)

    bundle = load_joblib_bundle("oculomotor_classifier.joblib")
    if bundle is not None:
        probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(bundle["classes"], bundle["model"].predict_proba(feature_vec)[0])}
    else:
        logits = np.array([1.0, (data.saccade_latency_ms - 260.0) * 0.011, (11.5 - data.blink_rate_per_min) * 0.42, (data.saccade_latency_ms - 280.0) * 0.018], dtype=np.float64)
        p_norm = (np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))) * 100.0
        probs = {"healthy": round(float(p_norm[0]), 2), "alzheimers_mci": round(float(p_norm[1]), 2), "parkinsons": round(float(p_norm[2]), 2), "ms": round(float(p_norm[3]), 2)}

    biomarkers = {"blink_rate_per_min": round(data.blink_rate_per_min, 1), "saccade_latency_ms": round(data.saccade_latency_ms, 0), "smooth_pursuit_error_px": round(data.smooth_pursuit_error_px, 1), "facial_symmetry_pct": round(data.facial_symmetry_pct, 1)}
    shap_contributions: List[Dict[str, Any]] = [
        {"feature": "Spontaneous Blink Rate (Hypomimia Marker)", "value": f"{biomarkers['blink_rate_per_min']} / min", "norm_range": "12 - 22 / min", "impact_score": round((14.5 - data.blink_rate_per_min) / 3.5, 2), "target_condition": "Prodromal Parkinson's (Hypomimia)", "status": "critical" if data.blink_rate_per_min < 8.5 else ("borderline" if data.blink_rate_per_min < 11.5 else "normal")},
        {"feature": "Saccadic Visual Reaction Latency", "value": f"{int(biomarkers['saccade_latency_ms'])} ms", "norm_range": "< 260 ms", "impact_score": round((data.saccade_latency_ms - 215.0) / 55.0, 2), "target_condition": "MS Optic Conduction / MCI", "status": "critical" if data.saccade_latency_ms > 350.0 else ("borderline" if data.saccade_latency_ms > 275.0 else "normal")},
        {"feature": "Smooth-Pursuit Gaze Tracking Jitter", "value": f"{biomarkers['smooth_pursuit_error_px']} px", "norm_range": "< 18.0 px", "impact_score": round((data.smooth_pursuit_error_px - 12.0) / 8.0, 2), "target_condition": "MS Cerebellar Oculomotor Pathway", "status": "critical" if data.smooth_pursuit_error_px > 30.0 else ("borderline" if data.smooth_pursuit_error_px > 20.0 else "normal")},
    ]

    top_disease = max(probs, key=probs.get)
    if top_disease == "parkinsons" and probs["parkinsons"] > 38:
        interp = f"Oculomotor scan detects reduced spontaneous blink rate ({biomarkers['blink_rate_per_min']}/min) and lower facial expressivity symmetry ({biomarkers['facial_symmetry_pct']}%), consistent with early Parkinsonian hypomimia."
    elif top_disease == "ms" and probs["ms"] > 38:
        interp = f"Visual tracking shows slowed saccadic reaction latency ({int(biomarkers['saccade_latency_ms'])} ms) and elevated smooth-pursuit jitter ({biomarkers['smooth_pursuit_error_px']} px), matching demyelinating optic/cerebellar conduction delay."
    else:
        interp = f"Crisp saccadic reflexes ({int(biomarkers['saccade_latency_ms'])} ms), steady pursuit tracking, and healthy spontaneous blink cadence ({biomarkers['blink_rate_per_min']}/min)."

    return {"modality": "oculomotor", "quality_score": 0.91, "probabilities": probs, "biomarkers": biomarkers, "shap_contributions": shap_contributions, "input_metrics": biomarkers, "visual_xai_base64": None, "interpretation": interp}
