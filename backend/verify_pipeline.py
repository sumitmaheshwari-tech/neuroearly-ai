"""
Comprehensive v2.0 End-to-End Verification Suite for NeuroEarly AI:
1. Centered-LLR Fusion Math Sign-Consistency Check (Higher prior = Higher probability for equal p > 0.25!)
2. OOD Safety Guardrails: Rejects non-MRI color photo, invalid audio, silent audio, and too-short spiral
3. All 6 specialist modalities (Voice, Motor, MRI, Cognitive, Speech NLP, Oculomotor) + 4 cohorts
4. XML-Safe Visual PDF Report (with '& < >' special characters + embedded PNG heatmaps)
5. Real Computed Ablation Study & 4x4 Confusion Matrices endpoint
"""
import io
import wave
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app


def run_verification() -> None:
    with TestClient(app) as client:
        # 1. Health check & cached model weights
        r_health = client.get("/api/health")
        assert r_health.status_code == 200, r_health.text
        h = r_health.json()
        assert len(h["loaded_model_artifacts"]) == 6, f"Expected 6 models, got {h['loaded_model_artifacts']}"
        print("1. Health & Cache OK:", h["engine"], "| DSP:", h["acoustic_dsp_engine"], "| Models:", len(h["loaded_model_artifacts"]))

        # 2. Verify Centered-LLR Fusion Math Sign-Consistency Fix
        # Give MRI equal 75% to AD (prior 1.55) and 75% to PD (prior 0.55) -> AD MUST beat PD!
        r_math = client.post(
            "/api/fuse",
            json={
                "patient_id": "PT-MATH",
                "patient_name": "Math & Test <Sign> Check",
                "save_to_history": False,
                "mri_result": {
                    "modality": "mri",
                    "quality_score": 0.95,
                    "probabilities": {"healthy": 10.0, "alzheimers_mci": 42.0, "parkinsons": 42.0, "ms": 6.0},
                    "shap_contributions": [],
                },
            },
        )
        assert r_math.status_code == 200, r_math.text
        risks_math = r_math.json()["disease_risks"]
        assert risks_math["alzheimers_mci"] > risks_math["parkinsons"], f"Sign inversion still present! {risks_math}"
        print(f"2. Centered-LLR Sign-Consistency Verified: AD ({risks_math['alzheimers_mci']}%) > PD ({risks_math['parkinsons']}%)")

        # 3. Verify OOD Clinical Safety Guardrails (NO silent fake fallbacks!)
        # 3a. Colorful non-MRI photo must be rejected with 422
        color_img = Image.new("RGB", (256, 256), (255, 80, 40))
        buf_img = io.BytesIO()
        color_img.save(buf_img, format="PNG")
        r_ood_mri = client.post("/api/assess/mri", files={"file": ("selfie.png", buf_img.getvalue(), "image/png")})
        assert r_ood_mri.status_code == 422, f"Expected 422 on color photo, got {r_ood_mri.status_code}"

        # 3b. Invalid audio bytes must be rejected with 422
        r_ood_wav = client.post("/api/assess/voice", files={"file": ("bad.mp3", b"not-a-wav-file", "audio/mpeg")})
        assert r_ood_wav.status_code == 422, f"Expected 422 on bad audio, got {r_ood_wav.status_code}"

        # 3c. Silent WAV must be rejected with 422
        buf_sil = io.BytesIO()
        with wave.open(buf_sil, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(32000, dtype=np.int16).tobytes())
        r_sil_wav = client.post("/api/assess/voice", files={"file": ("silent.wav", buf_sil.getvalue(), "audio/wav")})
        assert r_sil_wav.status_code == 422, f"Expected 422 on silent audio, got {r_sil_wav.status_code}"

        # 3d. Too-short spiral (<18 points) must be rejected with 422
        r_short_spiral = client.post(
            "/api/assess/motor",
            json={"spiral_points": [{"x": 180, "y": 180, "t": 0}, {"x": 182, "y": 182, "t": 100}]},
        )
        assert r_short_spiral.status_code == 422, f"Expected 422 on short spiral, got {r_short_spiral.status_code}"
        print("3. All 4 OOD Clinical Safety Guardrails Verified (Color Photo, Bad Audio, Silent Mic, Short Spiral -> 422)")

        # 4. Verify all 6 modalities across all 4 clinical cohorts
        last_full = None
        for profile in ["alzheimers_mci", "parkinsons", "ms", "healthy"]:
            r = client.post(f"/api/assess/preset-full?profile={profile}&include_mri=true")
            assert r.status_code == 200, r.text
            data = r.json()
            last_full = data
            fused = data["fusion_result"]
            top = max(fused["disease_risks"], key=fused["disease_risks"].get)
            assert top == profile, f"Expected {profile}, got {fused['disease_risks']}"
            assert len(fused["modalities_used"]) == 6
            print(f"4. 6-Modality Preset [{profile.upper()}] -> {top.upper()} ({fused['disease_risks'][top]}%, Conf {fused['confidence_score']}%)")

        # 5. Verify XML-Safe Visual PDF Report (with '& < >' in name + embedded PNG images!)
        pdf_fusion = dict(last_full["fusion_result"])
        pdf_fusion["patient_name"] = "Rohan & Priya <Clinical Test>"
        r_pdf = client.post(
            "/api/report/pdf",
            json={
                "fusion_result": pdf_fusion,
                "voice_xai_base64": last_full["voice_result"]["visual_xai_base64"],
                "motor_xai_base64": last_full["motor_result"]["visual_xai_base64"],
                "mri_xai_base64": last_full["mri_result"]["visual_xai_base64"],
            },
        )
        assert r_pdf.status_code == 200, r_pdf.text
        assert r_pdf.content[:4] == b"%PDF"
        assert len(r_pdf.content) > 15000, "Visual PDF should embed heatmaps (>15KB)"
        print(f"5. Visual XML-Safe PDF Report Verified: {len(r_pdf.content)} bytes (with 3 embedded XAI heatmaps)")

        # 6. Verify Live Computed Metrics, Confusion Matrices & Real Ablation Study
        r_met = client.get("/api/metrics")
        assert r_met.status_code == 200
        met = r_met.json()
        assert len(met["specialist_branches"]) == 6
        assert len(met["ablation_study"]) == 5
        assert len(met["specialist_branches"][0]["confusion_matrix"]) == 4
        print("6. Live Metrics, 4x4 Confusion Matrices & 5-Tier Real Ablation Verified!")


if __name__ == "__main__":
    run_verification()
