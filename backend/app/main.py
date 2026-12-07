from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from app.database import init_db, list_patients_with_history
from app.fusion.gated_fusion import fuse_multimodal_evidence
from app.schemas import (
    CognitiveAssessmentInput,
    FusionAssessmentRequest,
    MotorAssessmentInput,
    OculomotorInput,
    PdfExportRequest,
    SpeechNlpInput,
)
from app.services.cognitive_service import analyze_cognitive_assessment, get_preset_cognitive_input
from app.services.model_cache import (
    REQUIRED_ARTIFACTS,
    ensure_models_ready,
    get_audit_report_path,
    list_loaded_artifacts,
    load_joblib_bundle,
)
from app.services.motor_service import analyze_motor_assessment, generate_preset_motor_input
from app.services.mri_service import analyze_mri_scan
from app.services.oculomotor_service import analyze_oculomotor, get_preset_oculomotor_input
from app.services.report_service import generate_clinical_pdf_report
from app.services.speech_nlp_service import analyze_speech_nlp, get_preset_speech_nlp_input
from app.services.voice_service import HAS_PARSELMOUTH, analyze_voice_sample


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    ensure_models_ready()
    # Warm-load all specialist ML artifacts into memory once at startup
    for artifact in REQUIRED_ARTIFACTS:
        load_joblib_bundle(artifact)
    yield


app = FastAPI(
    title="NeuroEarly AI — Multimodal Early Neurological Detection Engine",
    version="2.0.0",
    description="Centered-LLR Missing-Modality Gated Fusion Engine with OOD Safety Guardrails, Picture-Description NLP, Oculomotor Tracking, and Visual PDF Reports.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    weights = list_loaded_artifacts()
    return {
        "status": "ok",
        "engine": "NeuroEarly AI Centered-LLR Gated Fusion v2.0",
        "acoustic_dsp_engine": "Praat-Parselmouth" if HAS_PARSELMOUTH else "Autocorrelation-FFT Harmonic DSP",
        "parselmouth_praat_active": HAS_PARSELMOUTH,
        "loaded_model_artifacts": weights,
    }


@app.post("/api/assess/voice")
async def assess_voice(
    file: Optional[UploadFile] = File(default=None),
    preset_profile: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    wav_bytes = await file.read() if file else None
    try:
        return analyze_voice_sample(wav_bytes=wav_bytes, preset_profile=preset_profile)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/assess/motor")
def assess_motor(payload: MotorAssessmentInput) -> Dict[str, Any]:
    try:
        return analyze_motor_assessment(payload)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/assess/mri")
async def assess_mri(
    file: Optional[UploadFile] = File(default=None),
    preset_profile: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    img_bytes = await file.read() if file else None
    try:
        return analyze_mri_scan(image_bytes=img_bytes, preset_profile=preset_profile)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/assess/cognitive")
def assess_cognitive(
    payload: Optional[CognitiveAssessmentInput] = None,
    preset_profile: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if preset_profile:
        payload = get_preset_cognitive_input(preset_profile)
    elif payload is None:
        payload = get_preset_cognitive_input("healthy")
    return analyze_cognitive_assessment(payload)


@app.post("/api/assess/speech-nlp")
def assess_speech_nlp(payload: SpeechNlpInput) -> Dict[str, Any]:
    try:
        return analyze_speech_nlp(payload)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/assess/oculomotor")
def assess_oculomotor(payload: OculomotorInput) -> Dict[str, Any]:
    try:
        return analyze_oculomotor(payload)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/fuse")
def run_multimodal_fusion(req: FusionAssessmentRequest) -> Dict[str, Any]:
    try:
        return fuse_multimodal_evidence(req)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/assess/preset-full")
def run_preset_multimodal_demo(
    profile: str = Query("alzheimers_mci", description="healthy | alzheimers_mci | parkinsons | ms"),
    include_mri: bool = Query(True),
) -> Dict[str, Any]:
    voice_res = analyze_voice_sample(preset_profile=profile)
    motor_input = generate_preset_motor_input(profile)
    motor_res = analyze_motor_assessment(motor_input)
    cog_input = get_preset_cognitive_input(profile)
    cog_res = analyze_cognitive_assessment(cog_input)
    speech_nlp_input = get_preset_speech_nlp_input(profile)
    speech_nlp_res = analyze_speech_nlp(speech_nlp_input)
    oculo_input = get_preset_oculomotor_input(profile)
    oculo_res = analyze_oculomotor(oculo_input)
    mri_res = analyze_mri_scan(preset_profile=profile) if include_mri else None

    names = {
        "healthy": ("PT-DEMO-HC", "David Miller (Healthy Control)", 58, "Male"),
        "alzheimers_mci": ("PT-DEMO-MCI", "Eleanor Vance (Early MCI / Prodromal AD)", 68, "Female"),
        "parkinsons": ("PT-DEMO-PD", "Rajesh Sharma (Early / Prodromal Parkinson's)", 63, "Male"),
        "ms": ("PT-DEMO-MS", "Maya Lin (Early Multiple Sclerosis Screen)", 35, "Female"),
    }
    pid, pname, age, sex = names.get(profile, names["healthy"])

    fusion_req = FusionAssessmentRequest(
        patient_id=pid,
        patient_name=pname,
        age=age,
        sex=sex,
        visit_label=f"Clinical Benchmark ({profile.upper()})",
        save_to_history=False,
        voice_result=voice_res,
        motor_result=motor_res,
        cognitive_result=cog_res,
        speech_nlp_result=speech_nlp_res,
        oculomotor_result=oculo_res,
        mri_result=mri_res,
    )
    fused = fuse_multimodal_evidence(fusion_req)

    return {
        "profile": profile,
        "patient_meta": {"patient_id": pid, "patient_name": pname, "age": age, "sex": sex},
        "voice_result": voice_res,
        "motor_result": motor_res,
        "motor_input_points": motor_res["spiral_points"],
        "cognitive_input": cog_input.model_dump(),
        "cognitive_result": cog_res,
        "speech_nlp_input": speech_nlp_input.model_dump(),
        "speech_nlp_result": speech_nlp_res,
        "oculomotor_input": oculo_input.model_dump(),
        "oculomotor_result": oculo_res,
        "mri_result": mri_res,
        "fusion_result": fused,
    }


@app.post("/api/report/pdf")
def export_pdf_report(payload: Dict[str, Any]) -> Response:
    # Support both new PdfExportRequest wrapper (with embedded images) and legacy direct fusion_result dict
    if "fusion_result" in payload and isinstance(payload["fusion_result"], dict):
        req = PdfExportRequest(**payload)
        pdf_bytes = generate_clinical_pdf_report(
            req.fusion_result,
            voice_xai_base64=req.voice_xai_base64,
            motor_xai_base64=req.motor_xai_base64,
            mri_xai_base64=req.mri_xai_base64,
        )
    else:
        pdf_bytes = generate_clinical_pdf_report(payload)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=NeuroEarly_Visual_Clinical_Report.pdf"},
    )


@app.get("/api/patients")
def get_longitudinal_patients() -> List[Dict[str, Any]]:
    return list_patients_with_history()


@app.get("/api/metrics")
def get_model_evaluation_metrics() -> Dict[str, Any]:
    """Return 100% live computed training audit, confusion matrices, and real hold-out ablation results."""
    audit_path = get_audit_report_path()
    if audit_path.exists():
        data = json.loads(audit_path.read_text())
        return {
            "classes": data.get("classes", ["healthy", "alzheimers_mci", "parkinsons", "ms"]),
            "specialist_branches": data.get("branches", []),
            "ablation_study": data.get("ablation_study", []),
        }
    return {"classes": ["healthy", "alzheimers_mci", "parkinsons", "ms"], "specialist_branches": [], "ablation_study": []}
