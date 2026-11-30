"""End-to-end verification test for all 4 specialist modalities, Missing-Modality Gated Fusion, SQLite history, and PDF generation."""
from fastapi.testclient import TestClient
from app.main import app


def run_verification() -> None:
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200, r_health.text
        health = r_health.json()
        print("1. Health Check:", health["status"], "| Weights:", health["loaded_model_artifacts"])

        for profile in ["alzheimers_mci", "parkinsons", "ms", "healthy"]:
            r = client.post(f"/api/assess/preset-full?profile={profile}&include_mri=true")
            assert r.status_code == 200, r.text
            data = r.json()
            fusion = data["fusion_result"]
            risks = fusion["disease_risks"]
            top_pred = max(risks, key=risks.get)
            print(f"2. Tier-2 Full Multimodal [{profile.upper()}] -> Top Predicted: {top_pred.upper()} ({risks[top_pred]}%)")
            assert top_pred == profile

        r_no_mri = client.post("/api/assess/preset-full?profile=alzheimers_mci&include_mri=false")
        assert r_no_mri.status_code == 200
        f_no_mri = r_no_mri.json()["fusion_result"]
        assert "mri" in f_no_mri["missing_modalities"]

        r_pts = client.get("/api/patients")
        assert r_pts.status_code == 200
        assert len(r_pts.json()) >= 4

        r_pdf = client.post("/api/report/pdf", json=f_no_mri)
        assert r_pdf.status_code == 200
        assert r_pdf.content[:4] == b"%PDF"
        print("All verification assertions passed!")


if __name__ == "__main__":
    run_verification()
