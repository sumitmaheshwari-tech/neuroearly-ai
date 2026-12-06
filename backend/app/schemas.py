from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SpiralPoint(BaseModel):
    x: float
    y: float
    t: float


class MotorAssessmentInput(BaseModel):
    spiral_points: List[SpiralPoint] = Field(default_factory=list)
    tap_timestamps_ms: List[float] = Field(default_factory=list)
    canvas_width: float = 360.0
    canvas_height: float = 360.0
    preset_profile: Optional[str] = None


class CognitiveAssessmentInput(BaseModel):
    age: int = 62
    sex: str = "Male"
    family_history_neuro: bool = False
    memory_accuracy_pct: float = Field(85.0, ge=0.0, le=100.0)
    delayed_recall_pct: float = Field(82.0, ge=0.0, le=100.0)
    trail_making_time_ms: float = Field(1350.0, ge=300.0, le=15000.0)
    trail_making_errors: int = Field(0, ge=0, le=20)
    reaction_time_mean_ms: float = Field(340.0, ge=120.0, le=3000.0)
    reaction_time_std_ms: float = Field(45.0, ge=5.0, le=1000.0)
    rem_sleep_disorder: bool = False
    olfactory_loss_hyposmia: bool = False
    word_finding_difficulty: bool = False
    visual_or_motor_fatigue: bool = False


class SpeechNlpInput(BaseModel):
    transcript: str = ""
    duration_sec: float = Field(15.0, ge=2.0, le=180.0)
    preset_profile: Optional[str] = None


class OculomotorInput(BaseModel):
    blink_rate_per_min: float = Field(15.5, ge=1.0, le=60.0)
    saccade_latency_ms: float = Field(215.0, ge=100.0, le=1200.0)
    smooth_pursuit_error_px: float = Field(12.0, ge=1.0, le=120.0)
    facial_symmetry_pct: float = Field(94.0, ge=40.0, le=100.0)
    preset_profile: Optional[str] = None


class FusionAssessmentRequest(BaseModel):
    patient_id: str = "PT-LIVE-01"
    patient_name: str = "Live Screening Patient"
    age: int = 62
    sex: str = "Male"
    visit_label: str = "Live Clinical Evaluation"
    save_to_history: bool = True
    voice_result: Optional[Dict[str, Any]] = None
    motor_result: Optional[Dict[str, Any]] = None
    mri_result: Optional[Dict[str, Any]] = None
    cognitive_result: Optional[Dict[str, Any]] = None
    speech_nlp_result: Optional[Dict[str, Any]] = None
    oculomotor_result: Optional[Dict[str, Any]] = None


class PdfExportRequest(BaseModel):
    fusion_result: Dict[str, Any]
    voice_xai_base64: Optional[str] = None
    motor_xai_base64: Optional[str] = None
    mri_xai_base64: Optional[str] = None
