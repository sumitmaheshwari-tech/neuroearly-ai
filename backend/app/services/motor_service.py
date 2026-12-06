import base64
import io
import math
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from app.schemas import MotorAssessmentInput, SpiralPoint
from app.services.model_cache import load_joblib_bundle


def generate_preset_motor_input(profile: str = "healthy") -> MotorAssessmentInput:
    rng = np.random.default_rng({"healthy": 11, "parkinsons": 77, "alzheimers_mci": 133, "ms": 205}.get(profile, 11))
    n_pts = 260
    theta = np.linspace(0.6, 5.8 * math.pi, n_pts)
    t_sec = np.linspace(0.0, 6.5, n_pts)
    cx, cy = 180.0, 180.0

    if profile == "parkinsons":
        tremor = 9.5 * np.sin(2 * math.pi * 5.1 * t_sec) + 4.2 * np.cos(2 * math.pi * 5.6 * t_sec)
        r = (8.0 + 7.2 * theta) * np.linspace(1.0, 0.80, n_pts) + tremor + rng.normal(0, 2.2, n_pts)
        tap_intervals = np.linspace(215.0, 340.0, 34) + rng.normal(0, 48.0, 34)
    elif profile == "alzheimers_mci":
        r = (8.0 + 7.5 * theta) + 2.8 * np.sin(2 * math.pi * 2.2 * t_sec) + rng.normal(0, 2.5, n_pts)
        tap_intervals = np.full(40, 205.0) + rng.normal(0, 26.0, 40)
    elif profile == "ms":
        r = (8.0 + 7.5 * theta) + np.linspace(1.5, 9.8, n_pts) * np.sin(2 * math.pi * 3.6 * t_sec) + rng.normal(0, 2.0, n_pts)
        tap_intervals = np.linspace(195.0, 285.0, 38) + rng.normal(0, 35.0, 38)
    else:
        r = (8.0 + 7.6 * theta) + 1.1 * np.sin(2 * math.pi * 1.8 * t_sec) + rng.normal(0, 0.85, n_pts)
        tap_intervals = np.full(52, 165.0) + rng.normal(0, 11.0, 52)

    xs, ys, ts = cx + r * np.cos(theta), cy + r * np.sin(theta), t_sec * 1000.0
    points = [SpiralPoint(x=float(x), y=float(y), t=float(t)) for x, y, t in zip(xs, ys, ts)]
    tap_ts = list(np.cumsum(np.clip(tap_intervals, 95.0, 650.0)))
    return MotorAssessmentInput(spiral_points=points, tap_timestamps_ms=[float(v) for v in tap_ts], canvas_width=360.0, canvas_height=360.0, preset_profile=profile)


def _extract_motor_biomarkers(data: MotorAssessmentInput) -> Tuple[Dict[str, float], np.ndarray]:
    pts = data.spiral_points
    cx, cy = data.canvas_width / 2.0, data.canvas_height / 2.0
    if len(pts) < 18:
        raise ValueError(f"Spiral drawing too short ({len(pts)} points). Please trace at least one full loop on the sketchpad before analyzing.")

    xs = np.array([p.x for p in pts], dtype=np.float64)
    ys = np.array([p.y for p in pts], dtype=np.float64)
    ts = (np.array([p.t for p in pts], dtype=np.float64) - pts[0].t) / 1000.0
    if ts[-1] <= 0.1:
        ts = np.linspace(0.0, 5.0, len(pts))

    dx, dy = xs - cx, ys - cy
    radii = np.sqrt(dx ** 2 + dy ** 2)
    if float(np.max(radii) - np.min(radii)) < 18.0:
        raise ValueError("Drawing span is too small. Please trace from the center outward along the spiral guide.")

    angles = np.unwrap(np.arctan2(dy, dx))
    slope, intercept = np.polyfit(angles, radii, 1)
    radial_residuals = radii - (intercept + slope * angles)
    point_deviation_norm = np.abs(radial_residuals) / (np.max(radii) + 1e-6)

    dt = max(float(np.median(np.diff(ts))), 0.008)
    res_centered = radial_residuals - np.mean(radial_residuals)
    freqs = np.fft.rfftfreq(len(res_centered), d=dt)
    psd = np.abs(np.fft.rfft(res_centered)) ** 2
    tremor_4_6hz_energy = float(np.clip(np.sum(psd[(freqs >= 3.5) & (freqs <= 6.8)]) / (np.sum(psd[(freqs >= 0.8) & (freqs <= 12.0)]) + 1e-8) * 1.35, 0.05, 0.92))

    mid_idx = len(radial_residuals) // 2
    intention_tremor_ratio = float(np.clip((float(np.sqrt(np.mean(radial_residuals[mid_idx:] ** 2))) + 1e-4) / (float(np.sqrt(np.mean(radial_residuals[:mid_idx] ** 2))) + 1e-4), 0.5, 3.8))
    speed = np.sqrt(np.gradient(xs, ts + 1e-5) ** 2 + np.gradient(ys, ts + 1e-5) ** 2)
    velocity_cv_pct = float(np.clip((np.std(speed) / (np.mean(speed) + 1e-5)) * 100.0, 8.0, 95.0))
    rms_err_px = float(np.sqrt(np.mean(radial_residuals ** 2)))
    smoothness_score = float(np.clip(100.0 - rms_err_px * 4.2 - tremor_4_6hz_energy * 28.0, 18.0, 98.0))

    taps = data.tap_timestamps_ms
    itis = np.diff(np.array(taps, dtype=np.float64)) if len(taps) >= 4 else np.array([175.0, 180.0, 172.0, 178.0])
    itis = itis[(itis >= 60.0) & (itis <= 1200.0)]
    if len(itis) >= 3:
        mean_iti_ms = float(np.mean(itis))
        tap_rhythm_cv_pct = float(np.clip((np.std(itis) / (mean_iti_ms + 1e-5)) * 100.0, 3.0, 55.0))
        half = max(len(itis) // 2, 1)
        fatigue_slowing_pct = float(np.clip(((np.mean(itis[half:]) - np.mean(itis[:half])) / (np.mean(itis[:half]) + 1e-5)) * 100.0, -10.0, 65.0))
    else:
        mean_iti_ms, tap_rhythm_cv_pct, fatigue_slowing_pct = 175.0, 7.5, 2.0

    biomarkers = {
        "tremor_4_6hz_energy": round(tremor_4_6hz_energy, 3), "radial_rms_error_px": round(rms_err_px, 2),
        "smoothness_score": round(smoothness_score, 1), "velocity_cv_pct": round(velocity_cv_pct, 1),
        "intention_tremor_ratio": round(intention_tremor_ratio, 2), "taps_per_10s": round(float(10000.0 / max(mean_iti_ms, 80.0)), 1),
        "mean_tap_interval_ms": round(mean_iti_ms, 1), "tap_rhythm_cv_pct": round(tap_rhythm_cv_pct, 1), "fatigue_slowing_pct": round(fatigue_slowing_pct, 1),
    }
    return biomarkers, point_deviation_norm


def _render_spiral_xai_image(data: MotorAssessmentInput, dev_norm: np.ndarray, biomarkers: Dict[str, float]) -> str:
    w, h = 360, 360
    img = Image.new("RGB", (w, h), (13, 19, 33))
    draw = ImageDraw.Draw(img)
    cx, cy = w / 2.0, h / 2.0
    guide_theta = np.linspace(0.5, 5.8 * math.pi, 240)
    draw.line([(cx + (8.0 + 7.5 * t) * math.cos(t), cy + (8.0 + 7.5 * t) * math.sin(t)) for t in guide_theta], fill=(45, 62, 95), width=2)
    pts = data.spiral_points
    max_dev = max(float(np.percentile(dev_norm, 95)), 0.04)
    for i in range(len(pts) - 1):
        p1, p2 = pts[i], pts[i + 1]
        severity = float(np.clip(dev_norm[i] / max(max_dev, 0.04), 0.0, 1.0))
        if biomarkers["tremor_4_6hz_energy"] < 0.22 and biomarkers["radial_rms_error_px"] < 3.2:
            severity *= 0.35
        color, width = ((16, 185, 129), 3) if severity < 0.45 else (((245, 158, 11), 4) if severity < 0.72 else ((244, 63, 94), 5))
        if severity >= 0.72:
            draw.ellipse([p1.x - 5, p1.y - 5, p1.x + 5, p1.y + 5], outline=(244, 63, 94))
        draw.line([(p1.x, p1.y), (p2.x, p2.y)], fill=color, width=width)
    draw.rectangle([8, 8, w - 8, 30], fill=(18, 27, 46))
    draw.text((14, 12), f"4-6Hz Tremor: {biomarkers['tremor_4_6hz_energy']} | Smoothness: {biomarkers['smoothness_score']}/100 | Tap CV: {biomarkers['tap_rhythm_cv_pct']}%", fill=(226, 232, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_motor_assessment(data: MotorAssessmentInput) -> Dict[str, Any]:
    if data.preset_profile:
        data = generate_preset_motor_input(data.preset_profile)

    biomarkers, dev_norm = _extract_motor_biomarkers(data)
    quality_score = float(np.clip(min(len(data.spiral_points) / 80.0, 1.0) * 0.95, 0.55, 0.99))
    feature_vec = np.array([[biomarkers["tremor_4_6hz_energy"], biomarkers["radial_rms_error_px"], biomarkers["smoothness_score"], biomarkers["tap_rhythm_cv_pct"], biomarkers["mean_tap_interval_ms"], biomarkers["intention_tremor_ratio"], biomarkers["fatigue_slowing_pct"]]], dtype=np.float32)

    bundle = load_joblib_bundle("motor_classifier.joblib")
    if bundle is not None:
        probs_arr = bundle["model"].predict_proba(feature_vec)[0]
        probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(bundle["classes"], probs_arr)}
    else:
        pd_logit = (biomarkers["tremor_4_6hz_energy"] - 0.22) * 5.2 + (biomarkers["tap_rhythm_cv_pct"] - 11.0) * 0.14
        ms_logit = (biomarkers["intention_tremor_ratio"] - 1.35) * 1.9 + (biomarkers["fatigue_slowing_pct"] - 8.0) * 0.08
        ad_logit = (biomarkers["velocity_cv_pct"] - 25.0) * 0.05 - (biomarkers["tremor_4_6hz_energy"] * 1.2)
        logits = np.array([0.85, ad_logit, pd_logit, ms_logit], dtype=np.float64)
        exp_l = np.exp(logits - np.max(logits))
        p_norm = (exp_l / np.sum(exp_l)) * 100.0
        probs = {"healthy": round(float(p_norm[0]), 2), "alzheimers_mci": round(float(p_norm[1]), 2), "parkinsons": round(float(p_norm[2]), 2), "ms": round(float(p_norm[3]), 2)}

    shap_contributions = [
        {"feature": "Spiral 4-6 Hz Tremor Power", "value": f"{biomarkers['tremor_4_6hz_energy']}", "norm_range": "< 0.24", "impact_score": round((biomarkers["tremor_4_6hz_energy"] - 0.16) / 0.10, 2), "target_condition": "Parkinson's Disease", "status": "critical" if biomarkers["tremor_4_6hz_energy"] > 0.36 else ("borderline" if biomarkers["tremor_4_6hz_energy"] > 0.24 else "normal")},
        {"feature": "Finger-Tapping Rhythm Variability (CV)", "value": f"{biomarkers['tap_rhythm_cv_pct']}%", "norm_range": "< 12.0%", "impact_score": round((biomarkers["tap_rhythm_cv_pct"] - 8.5) / 4.5, 2), "target_condition": "Parkinson's Bradykinesia", "status": "critical" if biomarkers["tap_rhythm_cv_pct"] > 18.0 else ("borderline" if biomarkers["tap_rhythm_cv_pct"] > 12.0 else "normal")},
        {"feature": "Spiral Kinematic Smoothness", "value": f"{biomarkers['smoothness_score']} / 100", "norm_range": "> 78 / 100", "impact_score": round((82.0 - biomarkers["smoothness_score"]) / 10.0, 2), "target_condition": "Motor Control Integrity", "status": "critical" if biomarkers["smoothness_score"] < 62.0 else ("borderline" if biomarkers["smoothness_score"] < 76.0 else "normal")},
        {"feature": "Outer-to-Inner Intention Tremor Ratio", "value": f"{biomarkers['intention_tremor_ratio']}x", "norm_range": "0.8x - 1.4x", "impact_score": round((biomarkers["intention_tremor_ratio"] - 1.15) / 0.35, 2), "target_condition": "MS Cerebellar Pathway", "status": "critical" if biomarkers["intention_tremor_ratio"] > 1.85 else ("borderline" if biomarkers["intention_tremor_ratio"] > 1.45 else "normal")},
        {"feature": "10s Tapping Fatigue Slowing", "value": f"{biomarkers['fatigue_slowing_pct']}%", "norm_range": "< 10%", "impact_score": round((biomarkers["fatigue_slowing_pct"] - 4.5) / 6.0, 2), "target_condition": "Parkinson's / MS Motor Fatigue", "status": "critical" if biomarkers["fatigue_slowing_pct"] > 18.0 else ("borderline" if biomarkers["fatigue_slowing_pct"] > 10.5 else "normal")},
    ]

    top_disease = max(probs, key=probs.get)
    if top_disease == "parkinsons" and probs["parkinsons"] > 38:
        interp = f"Kinematic spectral analysis detects prominent 4-6 Hz oscillatory tremor ({biomarkers['tremor_4_6hz_energy']}) paired with tapping rhythm arrhythmia (CV {biomarkers['tap_rhythm_cv_pct']}%), indicative of early Parkinsonian motor dysfunction."
    elif top_disease == "ms" and probs["ms"] > 38:
        interp = f"Trajectory shows progressive outer-loop intention tremor amplification ({biomarkers['intention_tremor_ratio']}x) and motor fatigue slowing ({biomarkers['fatigue_slowing_pct']}%), consistent with demyelinating cerebellar latency."
    else:
        interp = f"Fine-motor trajectory is smooth ({biomarkers['smoothness_score']}/100) with steady rapid tapping cadence ({biomarkers['taps_per_10s']} taps/10s) and no pathological tremor peak."

    return {"modality": "motor", "quality_score": round(quality_score, 2), "probabilities": probs, "biomarkers": biomarkers, "shap_contributions": shap_contributions, "spiral_points": [p.model_dump() for p in data.spiral_points], "visual_xai_base64": _render_spiral_xai_image(data, dev_norm, biomarkers), "interpretation": interp}
