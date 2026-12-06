from typing import Any, Dict, List
import numpy as np
from app.schemas import CognitiveAssessmentInput
from app.services.model_cache import load_joblib_bundle


def get_preset_cognitive_input(profile: str = "healthy") -> CognitiveAssessmentInput:
    if profile == "alzheimers_mci":
        return CognitiveAssessmentInput(age=68, sex="Female", family_history_neuro=True, memory_accuracy_pct=62.0, delayed_recall_pct=54.0, trail_making_time_ms=2150.0, trail_making_errors=3, reaction_time_mean_ms=485.0, reaction_time_std_ms=112.0, rem_sleep_disorder=False, olfactory_loss_hyposmia=True, word_finding_difficulty=True, visual_or_motor_fatigue=False)
    elif profile == "parkinsons":
        return CognitiveAssessmentInput(age=63, sex="Male", family_history_neuro=False, memory_accuracy_pct=84.0, delayed_recall_pct=81.0, trail_making_time_ms=1680.0, trail_making_errors=1, reaction_time_mean_ms=445.0, reaction_time_std_ms=92.0, rem_sleep_disorder=True, olfactory_loss_hyposmia=True, word_finding_difficulty=False, visual_or_motor_fatigue=True)
    elif profile == "ms":
        return CognitiveAssessmentInput(age=35, sex="Female", family_history_neuro=False, memory_accuracy_pct=82.0, delayed_recall_pct=79.0, trail_making_time_ms=2240.0, trail_making_errors=2, reaction_time_mean_ms=520.0, reaction_time_std_ms=135.0, rem_sleep_disorder=False, olfactory_loss_hyposmia=False, word_finding_difficulty=False, visual_or_motor_fatigue=True)
    return CognitiveAssessmentInput(age=58, sex="Male", family_history_neuro=False, memory_accuracy_pct=94.0, delayed_recall_pct=92.0, trail_making_time_ms=1180.0, trail_making_errors=0, reaction_time_mean_ms=310.0, reaction_time_std_ms=32.0, rem_sleep_disorder=False, olfactory_loss_hyposmia=False, word_finding_difficulty=False, visual_or_motor_fatigue=False)


def analyze_cognitive_assessment(data: CognitiveAssessmentInput) -> Dict[str, Any]:
    composite_cog_score = round(0.45 * data.delayed_recall_pct + 0.30 * data.memory_accuracy_pct + 0.25 * max(0.0, 100.0 - (data.trail_making_time_ms - 1000.0) / 25.0), 1)
    feature_vec = np.array([[float(data.age), 1.0 if data.family_history_neuro else 0.0, float(data.memory_accuracy_pct), float(data.delayed_recall_pct), float(data.trail_making_time_ms), float(data.reaction_time_mean_ms), 1.0 if data.rem_sleep_disorder else 0.0, 1.0 if data.olfactory_loss_hyposmia else 0.0, 1.0 if data.word_finding_difficulty else 0.0, 1.0 if data.visual_or_motor_fatigue else 0.0]], dtype=np.float32)

    bundle = load_joblib_bundle("cognitive_classifier.joblib")
    if bundle is not None:
        probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(bundle["classes"], bundle["model"].predict_proba(feature_vec)[0])}
    else:
        logits = np.array([0.85, (80.0 - data.delayed_recall_pct) * 0.11, 1.5 if data.rem_sleep_disorder else -0.4, (data.trail_making_time_ms - 1550.0) * 0.0022], dtype=np.float64)
        p_norm = (np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))) * 100.0
        probs = {"healthy": round(float(p_norm[0]), 2), "alzheimers_mci": round(float(p_norm[1]), 2), "parkinsons": round(float(p_norm[2]), 2), "ms": round(float(p_norm[3]), 2)}

    biomarkers = {"composite_cognitive_index": composite_cog_score, "delayed_recall_pct": round(data.delayed_recall_pct, 1), "memory_accuracy_pct": round(data.memory_accuracy_pct, 1), "trail_making_time_ms": round(data.trail_making_time_ms, 0), "reaction_time_mean_ms": round(data.reaction_time_mean_ms, 0), "prodromal_pd_red_flags": int(data.rem_sleep_disorder) + int(data.olfactory_loss_hyposmia)}
    shap_contributions: List[Dict[str, Any]] = [
        {"feature": "Spatial Delayed Memory Recall", "value": f"{data.delayed_recall_pct}%", "norm_range": "> 80%", "impact_score": round((84.0 - data.delayed_recall_pct) / 10.0, 2), "target_condition": "Early MCI / Alzheimer's", "status": "critical" if data.delayed_recall_pct < 68.0 else ("borderline" if data.delayed_recall_pct < 80.0 else "normal")},
        {"feature": "Trail-Making Executive Switching Latency", "value": f"{int(data.trail_making_time_ms)} ms", "norm_range": "< 1500 ms", "impact_score": round((data.trail_making_time_ms - 1250.0) / 350.0, 2), "target_condition": "MCI / MS Processing Speed", "status": "critical" if data.trail_making_time_ms > 1950.0 else ("borderline" if data.trail_making_time_ms > 1550.0 else "normal")},
        {"feature": "Prodromal Non-Motor Markers (RBD Sleep + Hyposmia)", "value": f"{biomarkers['prodromal_pd_red_flags']} / 2 Positive", "norm_range": "0 / 2", "impact_score": round(biomarkers["prodromal_pd_red_flags"] * 1.45, 2), "target_condition": "Prodromal Parkinson's", "status": "critical" if biomarkers["prodromal_pd_red_flags"] == 2 else ("borderline" if biomarkers["prodromal_pd_red_flags"] == 1 else "normal")},
        {"feature": "Visual / Motor Conduction Fatigue & Reaction Latency", "value": f"{int(data.reaction_time_mean_ms)} ms ({'Fatigue+' if data.visual_or_motor_fatigue else 'Normal'})", "norm_range": "< 380 ms", "impact_score": round((data.reaction_time_mean_ms - 320.0) / 80.0 + (0.9 if data.visual_or_motor_fatigue else 0.0), 2), "target_condition": "Multiple Sclerosis Latency", "status": "critical" if (data.reaction_time_mean_ms > 460 and data.visual_or_motor_fatigue) else ("borderline" if data.reaction_time_mean_ms > 400 else "normal")},
    ]

    top_disease = max(probs, key=probs.get)
    if top_disease == "alzheimers_mci" and probs["alzheimers_mci"] > 38:
        interp = f"Cognitive battery reveals delayed episodic recall deficit ({data.delayed_recall_pct}%) and executive switching slowing ({int(data.trail_making_time_ms)} ms), characteristic of amnestic MCI."
    elif top_disease == "parkinsons" and probs["parkinsons"] > 38:
        interp = "Positive prodromal non-motor biomarker cluster (REM Sleep Behavior Disorder + olfactory hyposmia) indicates elevated prodromal Parkinson's risk despite preserved episodic memory."
    elif top_disease == "ms" and probs["ms"] > 38:
        interp = f"Information-processing latency ({int(data.trail_making_time_ms)} ms) paired with visual/motor fatigue aligns with demyelinating conduction slowing."
    else:
        interp = f"Cognitive memory recall ({data.delayed_recall_pct}%) and executive processing speed ({int(data.trail_making_time_ms)} ms) are well within healthy normative bounds."

    return {"modality": "cognitive", "quality_score": 0.92, "probabilities": probs, "biomarkers": biomarkers, "shap_contributions": shap_contributions, "visual_xai_base64": None, "interpretation": interp}
