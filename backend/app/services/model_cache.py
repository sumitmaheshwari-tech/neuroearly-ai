from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

MODELS_DIR = Path(__file__).resolve().parent.parent / "models_weights"


@lru_cache(maxsize=8)
def load_joblib_bundle(filename: str) -> Optional[Dict[str, Any]]:
    """Load and cache a trained scikit-learn/joblib classifier bundle once in memory."""
    path = MODELS_DIR / filename
    if not path.exists():
        return None
    return joblib.load(path)


def clear_model_cache() -> None:
    load_joblib_bundle.cache_clear()
