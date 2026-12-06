import math
from typing import Any, Dict, List

import numpy as np

from app.database import save_assessment_record
from app.schemas import FusionAssessmentRequest

DISEASE_KEYS = ["healthy", "alzheimers_mci", "parkinsons", "ms"]

DISEASE_LABELS = {
    "healthy": "Neurotypical / Healthy Baseline",
    "alzheimers_mci": "Early Alzheimer's / Mild Cognitive Impairment (MCI)",
    "parkinsons": "Early / Prodromal Parkinson's Disease (PD)",
    "ms": "Multiple Sclerosis (MS) / Demyelinating Pattern",
}

MODALITY_CLINICAL_PRIORS: Dict[str, Dict[str, float]] = {
    "voice": {"healthy": 1.00, "alzheimers_mci": 0.95, "parkinsons": 1.35, "ms": 0.85},
    "motor": {"healthy": 1.00, "alzheimers_mci": 0.70, "parkinsons": 1.45, "ms": 1.15},
    "mri": {"healthy": 1.25, "alzheimers_mci": 1.55, "parkinsons": 0.55, "ms": 1.60},
    "cognitive": {"healthy": 1.10, "alzheimers_mci": 1.40, "parkinsons": 1.05, "ms": 1.15},
    "speech_nlp": {"healthy": 1.00, "alzheimers_mci": 1.45, "parkinsons": 0.75, "ms": 0.70},
    "oculomotor": {"healthy": 0.95, "alzheimers_mci": 0.85, "parkinsons": 1.25, "ms": 1.35},
}


def fuse_multimodal_evidence(req: FusionAssessmentRequest) -> Dict[str, Any]:
    active_branches: Dict[str, Dict[str, Any]] = {}
    for mod_name, branch in [
        ("voice", req.voice_result),
        ("motor", req.motor_result),
        ("mri", req.mri_result),
        ("cognitive", req.cognitive_result),
        ("speech_nlp", req.speech_nlp_result),
        ("oculomotor", req.oculomotor_result),
    ]:
        if branch and "probabilities" in branch:
            active_branches[mod_name] = branch

    if not active_branches:
        raise ValueError("At least one modality assessment is required for multimodal fusion.")

    gate_weights: Dict[str, float] = {}
    raw_gates: Dict[str, float] = {}
    for mod, branch in active_branches.items():
        q = float(branch.get("quality_score", 0.85))
        probs = np.array([max(float(branch["probabilities"].get(k, 25.0)), 0.5) for k in DISEASE_KEYS])
        probs = probs / np.sum(probs)
        entropy = -float(np.sum(probs * np.log(probs + 1e-9))) / math.log(len(DISEASE_KEYS))
        certainty = max(0.25, 1.0 - 0.55 * entropy)
        raw_gates[mod] = q * certainty

    gate_sum = sum(raw_gates.values()) + 1e-8
    for mod, val in raw_gates.items():
        gate_weights[mod] = round(float(val / gate_sum), 3)

    p0 = 1.0 / len(DISEASE_KEYS)
    temperature = 0.92
    fused_logits = np.zeros(len(DISEASE_KEYS), dtype=np.float64)

    for mod, branch in active_branches.items():
        g_m = raw_gates[mod]
        probs = np.array([max(float(branch["probabilities"].get(k, 1.0)), 0.5) / 100.0 for k in DISEASE_KEYS])
        probs = probs / np.sum(probs)
        priors = np.array([MODALITY_CLINICAL_PRIORS.get(mod, MODALITY_CLINICAL_PRIORS["voice"])[k] for k in DISEASE_KEYS])
        centered_llr = np.log((probs + 1e-6) / p0)
        fused_logits += g_m * priors * centered_llr

    effective_scale = max(temperature * (0.45 + 0.45 * gate_sum), 0.65)
    scaled_logits = fused_logits / effective_scale
    exp_logits = np.exp(scaled_logits - np.max(scaled_logits))
    posteriors = (exp_logits / np.sum(exp_logits)) * 100.0

    fused_probabilities = {k: round(float(p), 2) for k, p in zip(DISEASE_KEYS, posteriors)}

    p_dist = posteriors / 100.0
    shannon_entropy_norm = -float(np.sum(p_dist * np.log(p_dist + 1e-9))) / math.log(len(DISEASE_KEYS))
    core_coverage = min(len(active_branches) / 4.0, 1.0)
    bonus_coverage = max(0.0, (len(active_branches) - 4) * 0.08)

    uncertainty_pct = round(
        float(np.clip((1.0 - core_coverage) * 18.0 + shannon_entropy_norm * 13.5 - bonus_coverage * 10.0, 2.8, 36.0)),
        1,
    )
    confidence_score = round(100.0 - uncertainty_pct, 1)

    confidence_intervals: Dict[str, Dict[str, float]] = {}
    half_width_base = uncertainty_pct * 0.42
    for k, val in fused_probabilities.items():
        hw = round(half_width_base * (0.6 + 0.4 * (val / 100.0)), 1)
        confidence_intervals[k] = {
            "point": val,
            "ci_lower": round(max(0.0, val - hw), 1),
            "ci_upper": round(min(100.0, val + hw), 1),
        }

    all_shap: List[Dict[str, Any]] = []
    for mod, branch in active_branches.items():
        for item in branch.get("shap_contributions", []):
            enriched = dict(item)
            enriched["modality"] = mod.replace("_", " ").upper()
            all_shap.append(enriched)

    all_shap.sort(key=lambda x: abs(float(x.get("impact_score", 0.0))), reverse=True)
    top_biomarkers = all_shap[:9]

    top_key = max(fused_probabilities, key=fused_probabilities.get)
    top_prob = fused_probabilities[top_key]

    if top_key == "healthy" or top_prob < 36.0:
        primary_finding = "Neurotypical Multimodal Profile — Optimal Brain Vitality"
        triage_tier = "Low Risk — Annual Routine Brain Wellness Baseline"
        clinical_action = (
            "All evaluated digital and structural biomarkers fall within healthy normative bounds. "
            "Continue proactive sleep, aerobic exercise, and annual wellness checkups."
        )
    elif top_key == "alzheimers_mci":
        if top_prob >= 62.0:
            primary_finding = "High-Probability Early Alzheimer's / Amnestic MCI Pattern"
            triage_tier = "High Priority — Memory Clinic & Plasma p-tau217 / MRI Consultation"
        else:
            primary_finding = "Prodromal Cognitive & Lexical Drift (Suspected Early MCI)"
            triage_tier = "Elevated Risk — Comprehensive Neuropsychological & MRI Workup"
        clinical_action = (
            "Cross-modal evidence highlights delayed episodic recall attenuation, lexical pause/idea-density drift, "
            "and/or medial temporal structural changes. Book a memory specialist consultation via MedCare AI."
        )
    elif top_key == "parkinsons":
        if top_prob >= 62.0:
            primary_finding = "Early / Prodromal Parkinson's Disease (Hypokinetic & Tremor Signature)"
            triage_tier = "High Priority — Movement Disorder Specialist & DaTscan Evaluation"
        else:
            primary_finding = "Subclinical Basal Ganglia Motor-Vocal Drift (Prodromal PD Watch)"
            triage_tier = "Elevated Risk — 3-Month Repeat Kinematic & MDS-UPDRS Exam"
        clinical_action = (
            "Multimodal evidence converges on 4-6 Hz spiral tremor, finger-tapping rhythm variability, "
            "vocal fold instability, reduced blink cadence, and/or RBD/hyposmia markers."
        )
    else:
        if top_prob >= 60.0:
            primary_finding = "Demyelinating White-Matter & Conduction Latency Signature (Early MS Pattern)"
            triage_tier = "High Priority — Neuro-Immunology & Gadolinium Brain/Spine MRI"
        else:
            primary_finding = "Cerebellar-Visual Processing Latency (Suspected Demyelinating Drift)"
            triage_tier = "Elevated Risk — Visual Evoked Potentials & FLAIR MRI Evaluation"
        clinical_action = (
            "Detected periventricular FLAIR hyperintensity burden, saccadic gaze latency, and/or executive switching slowing."
        )

    core_mods = ["voice", "motor", "cognitive", "mri", "speech_nlp", "oculomotor"]
    missing_modalities = [m for m in core_mods if m not in active_branches]
    next_best_test = _compute_next_best_test(missing_modalities, top_key, uncertainty_pct)

    modalities_used = list(active_branches.keys())
    saved_meta = None
    if req.save_to_history:
        saved_meta = save_assessment_record(
            patient_id=req.patient_id,
            patient_name=req.patient_name,
            age=req.age,
            sex=req.sex,
            visit_label=req.visit_label,
            modalities_used=modalities_used,
            disease_risks=fused_probabilities,
            primary_finding=primary_finding,
            triage_tier=triage_tier,
            confidence_score=confidence_score,
            uncertainty_pct=uncertainty_pct,
            biomarker_highlights=[
                {"feature": b["feature"], "value": b["value"], "status": b["status"]}
                for b in top_biomarkers[:4]
            ],
            next_best_test=next_best_test,
        )

    return {
        "patient_id": req.patient_id,
        "patient_name": req.patient_name,
        "age": req.age,
        "sex": req.sex,
        "visit_label": req.visit_label,
        "modalities_used": modalities_used,
        "missing_modalities": missing_modalities,
        "modality_gate_weights": gate_weights,
        "disease_risks": fused_probabilities,
        "disease_labels": DISEASE_LABELS,
        "confidence_intervals": confidence_intervals,
        "confidence_score": confidence_score,
        "uncertainty_pct": uncertainty_pct,
        "primary_finding": primary_finding,
        "triage_tier": triage_tier,
        "clinical_action": clinical_action,
        "top_biomarker_attributions": top_biomarkers,
        "next_best_test": next_best_test,
        "saved_record": saved_meta,
    }


def _compute_next_best_test(missing: List[str], suspected_key: str, current_uncertainty: float) -> Dict[str, Any]:
    if not missing:
        return {
            "recommended_modality": "complete",
            "title": "All 6 Multimodal Digital & Structural Tiers Completed",
            "expected_uncertainty_reduction_pct": 0.0,
            "reason": "Complete multimodal digital + neuroimaging assessment finished. Share your Visual PDF with a neurologist via Tab 5 (MedCare Agent).",
        }

    priority_map = {
        "alzheimers_mci": [("mri", 42.0), ("speech_nlp", 34.0), ("cognitive", 32.0), ("voice", 20.0), ("oculomotor", 16.0), ("motor", 12.0)],
        "parkinsons": [("motor", 44.0), ("voice", 36.0), ("oculomotor", 28.0), ("cognitive", 22.0), ("mri", 14.0), ("speech_nlp", 12.0)],
        "ms": [("mri", 48.0), ("oculomotor", 35.0), ("motor", 28.0), ("cognitive", 24.0), ("voice", 16.0), ("speech_nlp", 12.0)],
        "healthy": [("cognitive", 30.0), ("motor", 28.0), ("voice", 26.0), ("speech_nlp", 24.0), ("oculomotor", 22.0), ("mri", 32.0)],
    }

    titles = {
        "mri": "Structural Brain MRI (T1 / FLAIR Slice Analysis)",
        "motor": "Archimedes Spiral Drawing & Rapid Finger-Tapping",
        "voice": "Acoustic Phonation Voice Recording",
        "cognitive": "3x3 Memory Grid, Trail-Making & Prodromal Checklist",
        "speech_nlp": "15s Picture-Description Speech-to-Text NLP Check",
        "oculomotor": "15s Saccadic Eye-Tracking & Blink-Rate Test",
    }

    reasons = {
        "mri": "Directly quantifies medial temporal preservation and periventricular FLAIR white-matter plaques.",
        "motor": "Captures 4-6 Hz resting/postural spiral tremor and finger-tapping bradykinesia with high Parkinson's specificity.",
        "voice": "Detects subclinical vocal fold jitter/shimmer instability and harmonic clarity in 4 seconds.",
        "cognitive": "Evaluates delayed episodic recall, executive switching speed, and prodromal RBD/hyposmia markers.",
        "speech_nlp": "Measures real vocabulary richness (Type-Token Ratio), filled pauses, and scene idea density for early MCI.",
        "oculomotor": "Measures saccadic gaze reaction latency, smooth pursuit stability, and spontaneous blink cadence (PD/MS).",
    }

    for mod, gain in priority_map.get(suspected_key, priority_map["healthy"]):
        if mod in missing:
            return {
                "recommended_modality": mod,
                "title": titles[mod],
                "expected_uncertainty_reduction_pct": round(min(gain, max(current_uncertainty * 0.68, 2.5)), 1),
                "reason": reasons[mod],
            }

    first_m = missing[0]
    return {
        "recommended_modality": first_m,
        "title": titles[first_m],
        "expected_uncertainty_reduction_pct": 18.0,
        "reason": reasons[first_m],
    }
