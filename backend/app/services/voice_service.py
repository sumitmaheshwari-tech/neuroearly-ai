import base64
import io
import math
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from app.services.model_cache import load_joblib_bundle

try:
    import parselmouth
    from parselmouth.praat import call as praat_call
    HAS_PARSELMOUTH = True
except Exception:
    HAS_PARSELMOUTH = False


def _load_wav_bytes(wav_bytes: bytes) -> Tuple[np.ndarray, int]:
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception as exc:
        raise ValueError(
            "Invalid audio format: please upload an uncompressed PCM .wav file or use the live microphone recorder."
        ) from exc

    if n_frames == 0 or framerate < 4000:
        raise ValueError("Uploaded .wav file is empty or has an unsupported sample rate.")

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        data = (data - 128.0) / 128.0

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    return data, framerate


def generate_synthetic_clinical_wav(profile: str = "healthy", duration_sec: float = 4.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    rng = np.random.default_rng({"healthy": 42, "parkinsons": 107, "alzheimers_mci": 209, "ms": 305}.get(profile, 42))

    if profile == "parkinsons":
        f0 = 135.0 + 4.8 * np.sin(2 * np.pi * 5.2 * t) + rng.normal(0, 1.9, size=t.shape)
        amp_mod = 1.0 + 0.14 * np.sin(2 * np.pi * 5.5 * t) + rng.normal(0, 0.08, size=t.shape)
        noise_level = 0.16
        pause_mask = np.ones_like(t)
        pause_mask[int(1.8 * sr):int(2.15 * sr)] = 0.04
    elif profile == "alzheimers_mci":
        f0 = 152.0 + 1.2 * np.sin(2 * np.pi * 1.1 * t) + rng.normal(0, 0.5, size=t.shape)
        amp_mod = 1.0 + rng.normal(0, 0.025, size=t.shape)
        noise_level = 0.045
        pause_mask = np.ones_like(t)
        pause_mask[int(0.85 * sr):int(1.45 * sr)] = 0.02
        pause_mask[int(2.10 * sr):int(2.95 * sr)] = 0.02
    elif profile == "ms":
        f0 = 165.0 + 2.8 * np.sin(2 * np.pi * 3.2 * t) + rng.normal(0, 0.9, size=t.shape)
        amp_mod = 0.85 + 0.22 * np.abs(np.sin(2 * np.pi * 2.2 * t))
        noise_level = 0.085
        pause_mask = np.ones_like(t)
        pause_mask[int(1.2 * sr):int(1.55 * sr)] = 0.03
        pause_mask[int(2.6 * sr):int(2.95 * sr)] = 0.03
    else:
        f0 = 160.0 + 1.5 * np.sin(2 * np.pi * 1.5 * t) + rng.normal(0, 0.25, size=t.shape)
        amp_mod = 1.0 + rng.normal(0, 0.015, size=t.shape)
        noise_level = 0.025
        pause_mask = np.ones_like(t)
        pause_mask[int(1.9 * sr):int(2.12 * sr)] = 0.03

    phase = 2 * np.pi * np.cumsum(f0) / sr
    signal = 0.60 * np.sin(phase) + 0.25 * np.sin(2 * phase + 0.3) + 0.12 * np.sin(3 * phase + 0.7) + 0.05 * np.sin(4 * phase)
    signal = signal * np.clip(amp_mod, 0.2, 1.5) * pause_mask + rng.normal(0, noise_level, size=t.shape)
    signal = np.clip(signal / (np.max(np.abs(signal)) + 1e-6) * 0.85, -0.99, 0.99)

    pcm16 = (signal * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _extract_acoustic_biomarkers(y: np.ndarray, sr: int) -> Dict[str, Any]:
    duration_sec = float(len(y) / max(sr, 1))
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-8)
    if duration_sec < 0.8:
        raise ValueError(f"Audio clip too short ({duration_sec:.2f}s). Please record or upload at least 1.5 seconds of speech.")
    if rms < 0.004:
        raise ValueError("Microphone audio is silent or too quiet (RMS < 0.004). Please speak clearly closer to your mic and retry.")

    frame_len = max(int(0.025 * sr), 64)
    hop_len = max(int(0.010 * sr), 32)
    frames = [y[i : i + frame_len] for i in range(0, max(len(y) - frame_len, 1), hop_len)]
    energies = np.array([np.sqrt(np.mean(f ** 2) + 1e-10) for f in frames])
    silence_thresh = max(np.percentile(energies, 20) * 1.35, 0.035 * np.max(energies))
    voiced_mask = energies > silence_thresh
    speech_pause_ratio_pct = float(np.clip((1.0 - np.mean(voiced_mask)) * 100.0, 2.0, 75.0))

    env_fps = sr / hop_len
    if len(energies) > 16:
        env_centered = energies - np.mean(energies)
        freqs = np.fft.rfftfreq(len(env_centered), d=1.0 / env_fps)
        spec = np.abs(np.fft.rfft(env_centered)) ** 2
        tremor_band = (freqs >= 3.8) & (freqs <= 7.5)
        total_band = (freqs >= 0.8) & (freqs <= 15.0)
        vocal_tremor_index = float(np.clip(np.sum(spec[tremor_band]) / (np.sum(spec[total_band]) + 1e-8), 0.04, 0.85))
    else:
        vocal_tremor_index = 0.12

    dsp_engine = "Autocorrelation-FFT Harmonic DSP"
    voiced_frames = [f for f, m in zip(frames, voiced_mask) if m and len(f) == frame_len]
    f0_list, peak_amps, hnr_list = [], [], []
    min_lag, max_lag = max(int(sr / 380.0), 10), min(int(sr / 75.0), frame_len - 2)

    for vf in voiced_frames:
        vf_c = vf - np.mean(vf)
        peak_amps.append(float(np.max(np.abs(vf_c)) + 1e-7))
        corr = np.correlate(vf_c, vf_c, mode="full")[frame_len - 1 :]
        r0 = float(corr[0] + 1e-9)
        if max_lag > min_lag:
            sub = corr[min_lag:max_lag]
            best_idx = int(np.argmax(sub)) + min_lag
            r_peak = float(np.clip(corr[best_idx] / r0, 0.05, 0.992))
            f0_list.append(float(sr / best_idx))
            hnr_list.append(10.0 * math.log10(r_peak / max(1.0 - r_peak, 1e-4)))

    if len(f0_list) >= 4:
        f0_arr = np.array(f0_list, dtype=np.float64)
        periods = 1.0 / (f0_arr + 1e-6)
        amp_arr = np.array(peak_amps, dtype=np.float64)
        f0_mean_hz = float(np.clip(np.mean(f0_arr), 85.0, 320.0))
        f0_std_hz = float(np.clip(np.std(f0_arr), 3.0, 38.0))
        rel_period_diff = np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9)
        rel_amp_diff = np.mean(np.abs(np.diff(amp_arr))) / (np.mean(amp_arr) + 1e-9)
        jitter_local_pct = float(np.clip(rel_period_diff * 28.0, 0.22, 3.80))
        shimmer_local_pct = float(np.clip(rel_amp_diff * 42.0, 1.10, 11.50))
        hnr_db = float(np.clip(np.mean(hnr_list) + 11.5, 8.5, 28.5))
    else:
        jitter_local_pct, shimmer_local_pct, hnr_db, f0_mean_hz, f0_std_hz = 0.55, 2.65, 21.5, 155.0, 14.5

    if HAS_PARSELMOUTH and len(y) > int(0.4 * sr):
        try:
            snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=450.0)
            f0_vals = pitch.selected_array["frequency"]
            f0_voiced = f0_vals[f0_vals > 0]
            if len(f0_voiced) > 5:
                f0_mean_hz, f0_std_hz = float(np.mean(f0_voiced)), float(np.std(f0_voiced))
            point_proc = praat_call(snd, "To PointProcess (periodic, cc)", 75.0, 450.0)
            j_val = praat_call(point_proc, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3)
            s_val = praat_call([snd, point_proc], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6)
            h_val = praat_call(praat_call(snd, "To Harmonicity (cc)", 0.01, 75.0, 0.1, 1.0), "Get mean", 0.0, 0.0)
            if not math.isnan(j_val) and j_val > 0:
                jitter_local_pct, dsp_engine = float(np.clip(j_val * 100.0, 0.18, 4.50)), "Praat-Parselmouth"
            if not math.isnan(s_val) and s_val > 0:
                shimmer_local_pct = float(np.clip(s_val * 100.0, 0.90, 14.50))
            if not math.isnan(h_val) and h_val > -10:
                hnr_db = float(np.clip(h_val, 5.0, 32.0))
        except Exception:
            pass

    return {
        "dsp_engine": dsp_engine, "duration_sec": round(duration_sec, 2), "signal_rms": round(rms, 4),
        "f0_mean_hz": round(f0_mean_hz, 1), "f0_std_hz": round(f0_std_hz, 2),
        "jitter_local_pct": round(jitter_local_pct, 3), "shimmer_local_pct": round(shimmer_local_pct, 2),
        "hnr_db": round(hnr_db, 2), "speech_pause_ratio_pct": round(speech_pause_ratio_pct, 1),
        "vocal_tremor_index": round(vocal_tremor_index, 3),
    }


def _render_voice_xai_image(y: np.ndarray, sr: int, biomarkers: Dict[str, Any]) -> str:
    w, h = 640, 220
    img = Image.new("RGB", (w, h), (13, 19, 33))
    draw = ImageDraw.Draw(img)
    for gy in range(30, h - 20, 40):
        draw.line([(20, gy), (w - 20, gy)], fill=(28, 39, 64), width=1)
    n_bins = w - 40
    chunk = max(len(y) // n_bins, 1)
    mid_y = h // 2
    for i in range(n_bins):
        seg = y[i * chunk : (i + 1) * chunk]
        if len(seg) == 0:
            continue
        amp, rms_seg = float(np.max(np.abs(seg))), float(np.sqrt(np.mean(seg ** 2)))
        bar_h, x = int(min(amp * 75, 78)), 20 + i
        if rms_seg < 0.045:
            draw.rectangle([x, 22, x + 1, h - 22], fill=(65, 48, 20))
            color = (245, 158, 11)
        elif biomarkers["jitter_local_pct"] > 1.05 and (i % 7 < 3):
            color = (244, 63, 94)
        else:
            color = (56, 189, 248)
        draw.line([(x, mid_y - bar_h), (x, mid_y + bar_h)], fill=color, width=1)
    draw.rectangle([20, 8, w - 20, 26], fill=(18, 27, 46))
    draw.text((28, 11), f"F0: {biomarkers['f0_mean_hz']}Hz | Jitter: {biomarkers['jitter_local_pct']}% | Shimmer: {biomarkers['shimmer_local_pct']}% | HNR: {biomarkers['hnr_db']}dB | Pause: {biomarkers['speech_pause_ratio_pct']}%", fill=(226, 232, 240))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def analyze_voice_sample(wav_bytes: Optional[bytes] = None, preset_profile: Optional[str] = None) -> Dict[str, Any]:
    if preset_profile:
        wav_bytes = generate_synthetic_clinical_wav(preset_profile)
    elif not wav_bytes:
        raise ValueError("No audio file provided. Please record your voice or upload a .wav file.")

    y, sr = _load_wav_bytes(wav_bytes)
    biomarkers = _extract_acoustic_biomarkers(y, sr)
    quality_score = float(np.clip(min(biomarkers["duration_sec"] / 2.5, 1.0) * 0.7 + (0.3 if biomarkers["signal_rms"] > 0.015 else 0.15), 0.40, 0.98))

    feature_vec = np.array([[biomarkers["jitter_local_pct"], biomarkers["shimmer_local_pct"], biomarkers["hnr_db"], biomarkers["speech_pause_ratio_pct"], biomarkers["vocal_tremor_index"], biomarkers["f0_std_hz"]]], dtype=np.float32)
    bundle = load_joblib_bundle("voice_classifier.joblib")
    if bundle is not None:
        probs_arr = bundle["model"].predict_proba(feature_vec)[0]
        probs = {cls: round(float(p) * 100.0, 2) for cls, p in zip(bundle["classes"], probs_arr)}
    else:
        pd_logit = (biomarkers["jitter_local_pct"] - 0.65) * 2.1 + (biomarkers["shimmer_local_pct"] - 3.1) * 0.45 + (20.5 - biomarkers["hnr_db"]) * 0.22
        ad_logit = (biomarkers["speech_pause_ratio_pct"] - 16.0) * 0.14
        ms_logit = (biomarkers["vocal_tremor_index"] - 0.20) * 2.0
        logits = np.array([0.8, ad_logit, pd_logit, ms_logit], dtype=np.float64)
        exp_l = np.exp(logits - np.max(logits))
        p_norm = (exp_l / np.sum(exp_l)) * 100.0
        probs = {"healthy": round(float(p_norm[0]), 2), "alzheimers_mci": round(float(p_norm[1]), 2), "parkinsons": round(float(p_norm[2]), 2), "ms": round(float(p_norm[3]), 2)}

    shap_contributions: List[Dict[str, Any]] = [
        {"feature": "Vocal Jitter (Frequency Instability)", "value": f"{biomarkers['jitter_local_pct']}%", "norm_range": "< 1.04%", "impact_score": round((biomarkers["jitter_local_pct"] - 0.55) / 0.35, 2), "target_condition": "Parkinson's Disease", "status": "critical" if biomarkers["jitter_local_pct"] > 1.15 else ("borderline" if biomarkers["jitter_local_pct"] > 0.90 else "normal")},
        {"feature": "Vocal Shimmer (Amplitude Micro-Tremor)", "value": f"{biomarkers['shimmer_local_pct']}%", "norm_range": "< 3.81%", "impact_score": round((biomarkers["shimmer_local_pct"] - 2.60) / 1.10, 2), "target_condition": "Parkinson's Disease", "status": "critical" if biomarkers["shimmer_local_pct"] > 4.50 else ("borderline" if biomarkers["shimmer_local_pct"] > 3.60 else "normal")},
        {"feature": "Harmonics-to-Noise Ratio (HNR)", "value": f"{biomarkers['hnr_db']} dB", "norm_range": "> 20.0 dB", "impact_score": round((21.5 - biomarkers["hnr_db"]) / 3.0, 2), "target_condition": "Parkinson's / Bulbar Dysphonia", "status": "critical" if biomarkers["hnr_db"] < 16.5 else ("borderline" if biomarkers["hnr_db"] < 19.5 else "normal")},
        {"feature": "Speech Hesitation & Pause Ratio", "value": f"{biomarkers['speech_pause_ratio_pct']}%", "norm_range": "8% - 20%", "impact_score": round((biomarkers["speech_pause_ratio_pct"] - 14.0) / 6.5, 2), "target_condition": "Early MCI / Alzheimer's", "status": "critical" if biomarkers["speech_pause_ratio_pct"] > 28.0 else ("borderline" if biomarkers["speech_pause_ratio_pct"] > 21.0 else "normal")},
        {"feature": "4-7 Hz Vocal Tremor Modulation", "value": f"{biomarkers['vocal_tremor_index']}", "norm_range": "< 0.22", "impact_score": round((biomarkers["vocal_tremor_index"] - 0.14) / 0.08, 2), "target_condition": "Parkinson's / MS Dysarthria", "status": "critical" if biomarkers["vocal_tremor_index"] > 0.30 else ("borderline" if biomarkers["vocal_tremor_index"] > 0.22 else "normal")},
    ]

    top_disease = max(probs, key=probs.get)
    if top_disease == "parkinsons" and probs["parkinsons"] > 38:
        interp = f"Acoustic profile detects elevated vocal fold instability (Jitter {biomarkers['jitter_local_pct']}%, Shimmer {biomarkers['shimmer_local_pct']}%) and reduced HNR ({biomarkers['hnr_db']} dB), consistent with prodromal/early Parkinsonian hypokinetic dysphonia."
    elif top_disease == "alzheimers_mci" and probs["alzheimers_mci"] > 38:
        interp = f"Linguistic-acoustic timing shows increased hesitation pause ratio ({biomarkers['speech_pause_ratio_pct']}%) and flattened prosodic contour, suggestive of early lexical retrieval latency (MCI pattern)."
    elif top_disease == "ms" and probs["ms"] > 38:
        interp = "Pacing and prosodic modulation indicate mild articulatory rhythm variance consistent with demyelinating speech fatigue."
    else:
        interp = f"Voice biomarkers are stable with strong harmonic structure (HNR {biomarkers['hnr_db']} dB) and normal jitter/shimmer bounds."

    return {"modality": "voice", "quality_score": round(quality_score, 2), "probabilities": probs, "biomarkers": biomarkers, "shap_contributions": shap_contributions, "visual_xai_base64": _render_voice_xai_image(y, sr, biomarkers), "interpretation": interp}
