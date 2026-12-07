import os
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = Path(__file__).resolve().parent.parent / "models_weights"
TMP_MODELS_DIR = Path(tempfile.gettempdir()) / "neuroearly_models_weights"

REQUIRED_ARTIFACTS = [
    "voice_classifier.joblib",
    "motor_classifier.joblib",
    "mri_classifier.joblib",
    "cognitive_classifier.joblib",
    "speech_nlp_classifier.joblib",
    "oculomotor_classifier.joblib",
]

_BUILD_LOCK = threading.Lock()


def _has_all_artifacts(directory: Path) -> bool:
    return directory.exists() and all((directory / name).exists() for name in REQUIRED_ARTIFACTS)


def ensure_models_ready() -> Path:
    """Return directory containing all 6 trained .joblib artifacts, building into /tmp if missing on serverless."""
    if _has_all_artifacts(MODELS_DIR):
        return MODELS_DIR
    if _has_all_artifacts(TMP_MODELS_DIR):
        return TMP_MODELS_DIR

    with _BUILD_LOCK:
        if _has_all_artifacts(MODELS_DIR):
            return MODELS_DIR
        if _has_all_artifacts(TMP_MODELS_DIR):
            return TMP_MODELS_DIR

        if str(BACKEND_ROOT) not in sys.path:
            sys.path.insert(0, str(BACKEND_ROOT))
        from train_baseline_models import build_all

        target_dir = TMP_MODELS_DIR if os.environ.get("VERCEL") else MODELS_DIR
        build_all(weights_dir=target_dir, write_demo_samples=False)
        return target_dir


def list_loaded_artifacts() -> List[str]:
    active_dir = ensure_models_ready()
    return sorted(p.name for p in active_dir.glob("*.joblib"))


def get_audit_report_path() -> Path:
    for candidate in (MODELS_DIR / "training_audit_report.json", TMP_MODELS_DIR / "training_audit_report.json"):
        if candidate.exists():
            return candidate
    active_dir = ensure_models_ready()
    return active_dir / "training_audit_report.json"


@lru_cache(maxsize=8)
def load_joblib_bundle(filename: str) -> Optional[Dict[str, Any]]:
    """Load and cache a trained scikit-learn/joblib classifier bundle once in memory."""
    active_dir = ensure_models_ready()
    path = active_dir / filename
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        # Self-heal if pickled artifact has a cross-OS/sklearn dtype mismatch
        with _BUILD_LOCK:
            if str(BACKEND_ROOT) not in sys.path:
                sys.path.insert(0, str(BACKEND_ROOT))
            from train_baseline_models import build_all

            target_dir = TMP_MODELS_DIR if os.environ.get("VERCEL") else MODELS_DIR
            build_all(weights_dir=target_dir, write_demo_samples=False)
        healed_path = (TMP_MODELS_DIR if os.environ.get("VERCEL") else MODELS_DIR) / filename
        return joblib.load(healed_path) if healed_path.exists() else None


def clear_model_cache() -> None:
    load_joblib_bundle.cache_clear()
