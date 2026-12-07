import json
import os
import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

if os.environ.get("VERCEL"):
    DB_PATH = Path(tempfile.gettempdir()) / "neuroearly_clinical.db"
else:
    DB_PATH = Path(__file__).resolve().parent.parent / "neuroearly_clinical.db"

_DB_INITIALIZED = False


def _raw_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def get_connection() -> sqlite3.Connection:
    global _DB_INITIALIZED
    if not _DB_INITIALIZED or not DB_PATH.exists():
        init_db()
    return _raw_connection()


def init_db() -> None:
    global _DB_INITIALIZED
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = _raw_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            id TEXT PRIMARY KEY,
            full_name TEXT NOT NULL,
            age INTEGER NOT NULL,
            sex TEXT NOT NULL,
            family_history INTEGER DEFAULT 0,
            clinical_notes TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            visit_label TEXT NOT NULL,
            created_at TEXT NOT NULL,
            modalities_used TEXT NOT NULL,
            disease_risks TEXT NOT NULL,
            primary_finding TEXT NOT NULL,
            triage_tier TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            uncertainty_pct REAL NOT NULL,
            biomarker_highlights TEXT NOT NULL,
            next_best_test TEXT NOT NULL,
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        )
        """
    )

    # Seed realistic longitudinal patient cohorts if database is empty
    cur.execute("SELECT COUNT(*) as cnt FROM patients")
    if cur.fetchone()["cnt"] == 0:
        _seed_demo_cohorts(cur)

    conn.commit()
    conn.close()
    _DB_INITIALIZED = True


def _seed_demo_cohorts(cur: sqlite3.Cursor) -> None:
    patients = [
        (
            "PT-101",
            "Eleanor Vance (Longitudinal MCI Cohort)",
            68,
            "Female",
            1,
            "Progressive word-finding pauses and delayed recall drift over 12 months.",
            "2025-11-15T10:00:00",
        ),
        (
            "PT-102",
            "Rajesh Sharma (Prodromal Parkinson's Cohort)",
            62,
            "Male",
            0,
            "Subtle right-hand tremor during writing, REM sleep restlessness, and mild vocal shimmer increase.",
            "2025-12-01T14:30:00",
        ),
        (
            "PT-103",
            "Maya Lin (Early MS Screening Cohort)",
            34,
            "Female",
            0,
            "Intermittent visual fatigue and executive reaction latency; FLAIR MRI evaluated.",
            "2026-03-10T09:15:00",
        ),
        (
            "PT-104",
            "David Miller (Healthy Baseline Control)",
            58,
            "Male",
            0,
            "Annual preventive cognitive and motor digital biomarker checkup.",
            "2026-06-20T11:00:00",
        ),
    ]
    cur.executemany(
        "INSERT INTO patients (id, full_name, age, sex, family_history, clinical_notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        patients,
    )

    visits = [
        # PT-101: 3 longitudinal visits showing Early MCI progression
        (
            "PT-101",
            "Visit 1 (Baseline - 12m ago)",
            "2025-11-15T10:30:00",
            json.dumps(["voice", "cognitive"]),
            json.dumps({"healthy": 54.0, "alzheimers_mci": 34.0, "parkinsons": 7.0, "ms": 5.0}),
            "Borderline Cognitive Drift (Monitor)",
            "Moderate Risk — 6-Month Digital Follow-up",
            78.5,
            21.5,
            json.dumps([
                {"feature": "Speech Pause Ratio", "value": "24.5%", "status": "borderline"},
                {"feature": "Spatial Delayed Recall", "value": "76%", "status": "borderline"},
            ]),
            json.dumps({"recommended_modality": "mri", "reason": "Structural Brain MRI recommended if recall drops further."}),
        ),
        (
            "PT-101",
            "Visit 2 (6m Follow-up)",
            "2026-05-18T11:00:00",
            json.dumps(["voice", "motor", "cognitive"]),
            json.dumps({"healthy": 31.0, "alzheimers_mci": 56.0, "parkinsons": 8.0, "ms": 5.0}),
            "Early Mild Cognitive Impairment (MCI) Signature",
            "Elevated Risk — Structural MRI & Neuro Consult Advised",
            84.2,
            15.8,
            json.dumps([
                {"feature": "Speech Pause Ratio", "value": "31.8%", "status": "elevated"},
                {"feature": "Spatial Delayed Recall", "value": "64%", "status": "elevated"},
                {"feature": "Executive Trail Latency", "value": "1920 ms", "status": "elevated"},
            ]),
            json.dumps({"recommended_modality": "mri", "reason": "Adding Structural T1 Brain MRI reduces diagnostic uncertainty by 42%."}),
        ),
        (
            "PT-101",
            "Visit 3 (Current + Brain MRI)",
            "2026-11-20T09:45:00",
            json.dumps(["voice", "motor", "cognitive", "mri"]),
            json.dumps({"healthy": 11.2, "alzheimers_mci": 78.4, "parkinsons": 6.1, "ms": 4.3}),
            "Early Alzheimer's / Amnestic MCI Pattern Confirmed",
            "High Risk — Priority Memory Clinic Referral",
            93.6,
            6.4,
            json.dumps([
                {"feature": "Medial Temporal / Hippocampal Index", "value": "0.68 (Atrophy)", "status": "critical"},
                {"feature": "Delayed Memory Recall", "value": "55%", "status": "critical"},
                {"feature": "Speech Pause Ratio", "value": "35.4%", "status": "elevated"},
            ]),
            json.dumps({"recommended_modality": "complete", "reason": "All 4 modalities captured. Recommend blood p-tau217 & specialist consult."}),
        ),
        # PT-102: 3 longitudinal visits showing Prodromal Parkinson's progression
        (
            "PT-102",
            "Visit 1 (Baseline - 9m ago)",
            "2026-02-10T14:30:00",
            json.dumps(["voice", "motor"]),
            json.dumps({"healthy": 49.0, "alzheimers_mci": 8.0, "parkinsons": 38.0, "ms": 5.0}),
            "Subclinical Fine-Motor & Vocal Tremor Drift",
            "Moderate Risk — Repeat Motor Screen in 3 Months",
            80.0,
            20.0,
            json.dumps([
                {"feature": "Vocal Shimmer (local)", "value": "4.85%", "status": "borderline"},
                {"feature": "Spiral 4-6Hz Radial Tremor", "value": "0.28", "status": "borderline"},
            ]),
            json.dumps({"recommended_modality": "cognitive", "reason": "Complete Prodromal RBD Sleep & Hyposmia checklist."}),
        ),
        (
            "PT-102",
            "Visit 2 (Current Full Digital Screen)",
            "2026-11-22T16:10:00",
            json.dumps(["voice", "motor", "cognitive"]),
            json.dumps({"healthy": 14.5, "alzheimers_mci": 7.2, "parkinsons": 72.8, "ms": 5.5}),
            "Early / Prodromal Parkinson's Disease Signature",
            "High Risk — Movement Disorder Specialist Referral",
            90.4,
            9.6,
            json.dumps([
                {"feature": "Vocal Jitter / Shimmer", "value": "1.42% / 6.90%", "status": "critical"},
                {"feature": "Spiral 4-6Hz Tremor Energy", "value": "0.64 (Elevated)", "status": "critical"},
                {"feature": "Finger-Tap Rhythm CV", "value": "24.8% (Bradykinesia)", "status": "elevated"},
            ]),
            json.dumps({"recommended_modality": "mri", "reason": "Add Structural MRI / DaTscan evaluation to rule out secondary parkinsonism."}),
        ),
        # PT-103: MS Screening
        (
            "PT-103",
            "Visit 1 (Multimodal MRI + Motor Screen)",
            "2026-11-18T11:20:00",
            json.dumps(["motor", "cognitive", "mri"]),
            json.dumps({"healthy": 16.0, "alzheimers_mci": 9.5, "parkinsons": 8.2, "ms": 66.3}),
            "Demyelinating White-Matter Hyperintensity & Latency Pattern (MS Risk)",
            "High Risk — Neuro-Immunology & Gadolinium MRI Follow-up",
            89.1,
            10.9,
            json.dumps([
                {"feature": "Periventricular WMH Lesion Index", "value": "0.61 (Elevated)", "status": "critical"},
                {"feature": "Executive Trail-Making Latency", "value": "2140 ms", "status": "elevated"},
            ]),
            json.dumps({"recommended_modality": "voice", "reason": "Add syllable repetition voice check to assess cerebellar/bulbar speech timing."}),
        ),
        # PT-104: Healthy Control
        (
            "PT-104",
            "Visit 1 (Annual Baseline)",
            "2026-11-25T10:00:00",
            json.dumps(["voice", "motor", "cognitive", "mri"]),
            json.dumps({"healthy": 88.4, "alzheimers_mci": 4.8, "parkinsons": 3.9, "ms": 2.9}),
            "Neurotypical Multimodal Profile",
            "Low Risk — Annual Routine Monitoring",
            95.2,
            4.8,
            json.dumps([
                {"feature": "Vocal HNR", "value": "23.4 dB (Optimal)", "status": "normal"},
                {"feature": "Spiral Smoothness", "value": "92.1 / 100", "status": "normal"},
                {"feature": "Spatial Memory Recall", "value": "94%", "status": "normal"},
            ]),
            json.dumps({"recommended_modality": "complete", "reason": "All biomarkers within healthy normative bounds."}),
        ),
    ]
    cur.executemany(
        """
        INSERT INTO assessments (
            patient_id, visit_label, created_at, modalities_used,
            disease_risks, primary_finding, triage_tier,
            confidence_score, uncertainty_pct, biomarker_highlights, next_best_test
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        visits,
    )


def list_patients_with_history() -> List[Dict[str, Any]]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM patients ORDER BY id ASC")
    patients = [dict(row) for row in cur.fetchall()]

    for p in patients:
        cur.execute(
            "SELECT * FROM assessments WHERE patient_id = ? ORDER BY created_at ASC",
            (p["id"],),
        )
        visits = []
        for v in cur.fetchall():
            vd = dict(v)
            vd["modalities_used"] = json.loads(vd["modalities_used"])
            vd["disease_risks"] = json.loads(vd["disease_risks"])
            vd["biomarker_highlights"] = json.loads(vd["biomarker_highlights"])
            vd["next_best_test"] = json.loads(vd["next_best_test"])
            visits.append(vd)
        p["visits"] = visits

    conn.close()
    return patients


def save_assessment_record(
    patient_id: str,
    patient_name: str,
    age: int,
    sex: str,
    visit_label: str,
    modalities_used: List[str],
    disease_risks: Dict[str, float],
    primary_finding: str,
    triage_tier: str,
    confidence_score: float,
    uncertainty_pct: float,
    biomarker_highlights: List[Dict[str, Any]],
    next_best_test: Dict[str, Any],
) -> Dict[str, Any]:
    conn = get_connection()
    cur = conn.cursor()
    now = datetime.now().isoformat(timespec="seconds")

    cur.execute("SELECT id FROM patients WHERE id = ?", (patient_id,))
    if not cur.fetchone():
        cur.execute(
            "INSERT INTO patients (id, full_name, age, sex, family_history, clinical_notes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (patient_id, patient_name, age, sex, 0, "Created via live multimodal workstation.", now),
        )

    cur.execute(
        """
        INSERT INTO assessments (
            patient_id, visit_label, created_at, modalities_used,
            disease_risks, primary_finding, triage_tier,
            confidence_score, uncertainty_pct, biomarker_highlights, next_best_test
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id,
            visit_label,
            now,
            json.dumps(modalities_used),
            json.dumps(disease_risks),
            primary_finding,
            triage_tier,
            confidence_score,
            uncertainty_pct,
            json.dumps(biomarker_highlights),
            json.dumps(next_best_test),
        ),
    )
    record_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {"assessment_id": record_id, "patient_id": patient_id, "created_at": now}
