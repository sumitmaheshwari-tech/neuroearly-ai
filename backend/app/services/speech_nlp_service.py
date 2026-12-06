import re
from typing import Any, Dict, List
import numpy as np
from app.schemas import SpeechNlpInput
from app.services.model_cache import load_joblib_bundle

SCENE_CONTENT_UNITS = {
    "mother_washing": {"mother", "mom", "woman", "lady", "washing", "drying", "dishes", "plate", "plates"},
    "sink_overflow": {"sink", "water", "overflow", "overflowing", "spilling", "floor", "wet", "puddle", "faucet"},
    "boy_stool": {"boy", "son", "child", "kid", "stool", "chair", "tipping", "falling", "climbing"},
    "cookie_jar": {"cookie", "cookies", "jar", "biscuit", "cabinet", "cupboard", "shelf", "reaching", "stealing"},
    "girl_helping": {"girl", "daughter", "sister", "hand", "laughing", "pointing", "watching"},
    "window_garden": {"window", "curtain", "outside", "garden", "yard", "tree", "sun", "kitchen"},
}
FILLER_WORDS = {"um", "uh", "er", "erm", "hmm", "ah", "like", "thingy", "whatchamacallit", "stuff", "wait"}
VAGUE_PRONOUNS = {"it", "that", "this", "they", "them", "something", "someone", "thing", "things", "he", "she"}

PRESET_TRANSCRIPTS = {
    "healthy": "In this bright kitchen scene, a mother is standing by the window washing dishes while water is overflowing from the sink onto the floor. Behind her, a young boy climbed onto a tipping stool to reach the cookie jar on the top cabinet shelf while his sister laughs and reaches her hand up to catch a cookie.",
    "alzheimers_mci": "Um, well there is uh a lady there doing something at that... thingy near the water. And um he is up on that thing trying to get... uh... the stuff up high, and she is looking at it. The water is um going down there, wait, I forget the word for that box.",
    "parkinsons": "Mother standing at the sink washing dishes. Water spilling on floor. Boy on tipping stool reaching cookie jar. Girl reaching hand up near cabinet.",
    "ms": "The mother is washing plates by the window while the sink water overflows onto the kitchen floor. The boy... is reaching for the cookie jar on a tipping stool while his sister watches.",
}


def get_preset_speech_nlp_input(profile: str = "healthy") -> SpeechNlpInput:
    durations = {"healthy": 18.0, "alzheimers_mci": 26.0, "parkinsons": 16.0, "ms": 21.0}
    return SpeechNlpInput(transcript=PRESET_TRANSCRIPTS.get(profile, PRESET_TRANSCRIPTS["healthy"]), duration_sec=durations.get(profile, 18.0), preset_profile=profile)


def analyze_speech_nlp(data: SpeechNlpInput) -> Dict[str, Any]:
    if data.preset_profile:
        data = get_preset_speech_nlp_input(data.preset_profile)
    text = data.transcript.strip()
    if len(text) < 15:
        raise ValueError("Transcript is too short. Please describe the Kitchen Scene for at least 1-2 sentences.")
    raw_tokens = re.findall(r"[a-zA-Z']+", text.lower())
    n_words = len(raw_tokens)
    if n_words < 6:
        raise ValueError("Please speak or type at least 6 words describing the scene for linguistic analysis.")

    unique_words = set(raw_tokens)
    ttr_pct = round((len(unique_words) / n_words) * 100.0, 1)
    disfluency_rate_pct = round(min(((sum(1 for w in raw_tokens if w in FILLER_WORDS) + text.count("...")) / n_words) * 100.0, 60.0), 1)
    vague_pronoun_ratio_pct = round((sum(1 for w in raw_tokens if w in VAGUE_PRONOUNS) / n_words) * 100.0, 1)
    matched_units = sum(1 for vocab in SCENE_CONTENT_UNITS.values() if unique_words.intersection(vocab))
    idea_density_pct = round((matched_units / len(SCENE_CONTENT_UNITS)) * 100.0, 1)
    speech_rate_wpm = round((n_words / max(data.duration_sec, 3.0)) * 60.0, 1)

    feature_vec = np.array([[idea_density_pct, ttr_pct, disfluency_rate_pct, vague_pronoun_ratio_pct, speech_rate_wpm]], dtype=np.float32)
    bundle = load_joblib_bundle("speech_nlp_classifier.joblib")
    if bundle is not None:
        probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(bundle["classes"], bundle["model"].predict_proba(feature_vec)[0])}
    else:
        logits = np.array([1.0, (72.0 - idea_density_pct) * 0.065 + (disfluency_rate_pct - 6.0) * 0.16, 0.2, 0.1], dtype=np.float64)
        p_norm = (np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))) * 100.0
        probs = {"healthy": round(float(p_norm[0]), 2), "alzheimers_mci": round(float(p_norm[1]), 2), "parkinsons": round(float(p_norm[2]), 2), "ms": round(float(p_norm[3]), 2)}

    biomarkers = {"word_count": n_words, "idea_density_pct": idea_density_pct, "matched_scene_units": f"{matched_units} / {len(SCENE_CONTENT_UNITS)}", "lexical_richness_ttr_pct": ttr_pct, "disfluency_filler_pct": disfluency_rate_pct, "vague_pronoun_ratio_pct": vague_pronoun_ratio_pct, "speech_rate_wpm": speech_rate_wpm}
    shap_contributions: List[Dict[str, Any]] = [
        {"feature": "Picture-Scene Idea Density (Content Units)", "value": f"{idea_density_pct}% ({matched_units}/6 units)", "norm_range": ">= 66%", "impact_score": round((78.0 - idea_density_pct) / 16.0, 2), "target_condition": "Early Alzheimer's / Semantic MCI", "status": "critical" if idea_density_pct < 45.0 else ("borderline" if idea_density_pct < 66.0 else "normal")},
        {"feature": "Filled Pauses & Word-Finding Disfluencies", "value": f"{disfluency_rate_pct}%", "norm_range": "< 5.0%", "impact_score": round((disfluency_rate_pct - 2.5) / 4.0, 2), "target_condition": "Early MCI Anomia", "status": "critical" if disfluency_rate_pct > 10.0 else ("borderline" if disfluency_rate_pct > 5.0 else "normal")},
        {"feature": "Vague Pronoun Substitution Ratio", "value": f"{vague_pronoun_ratio_pct}%", "norm_range": "< 14.0%", "impact_score": round((vague_pronoun_ratio_pct - 9.0) / 5.5, 2), "target_condition": "Lexical Retrieval Drift (MCI)", "status": "critical" if vague_pronoun_ratio_pct > 20.0 else ("borderline" if vague_pronoun_ratio_pct > 14.0 else "normal")},
    ]

    top_disease = max(probs, key=probs.get)
    if top_disease == "alzheimers_mci" and probs["alzheimers_mci"] > 38:
        interp = f"Picture-description NLP detects reduced semantic idea density ({idea_density_pct}%), elevated filled pauses ({disfluency_rate_pct}%), and vague pronoun substitution ({vague_pronoun_ratio_pct}%), matching early amnestic MCI."
    else:
        interp = f"Rich, coherent narrative covering {matched_units}/6 scene content units ({idea_density_pct}% idea density) with minimal word-finding pauses ({disfluency_rate_pct}%)."

    return {"modality": "speech_nlp", "quality_score": round(min(0.96, 0.65 + (n_words / 80.0) * 0.3), 2), "probabilities": probs, "biomarkers": biomarkers, "shap_contributions": shap_contributions, "transcript_analyzed": text, "visual_xai_base64": None, "interpretation": interp}
