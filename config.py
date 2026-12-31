"""Central configuration for the local speaker-recognition prototype."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "speaker_classifier.joblib"
ROLES_PATH = BASE_DIR / "roles.json"

SAMPLE_RATE = 16_000
DURATION = 4.0
N_MFCC = 40
MIN_SAMPLES_PER_SPEAKER = 2
MIN_CONFIDENCE = 0.60
UNKNOWN_SPEAKER = "inconnu"
DEFAULT_ROLE = "guest"


def load_user_roles() -> dict[str, str]:
    """Load private role assignments from the ignored local roles.json file."""
    if not ROLES_PATH.is_file():
        return {}
    try:
        data: Any = json.loads(ROLES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Impossible de lire {ROLES_PATH}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("roles.json doit contenir un objet JSON nom: rôle.")
    return {
        str(name).strip().casefold(): str(role).strip()
        for name, role in data.items()
        if str(name).strip() and str(role).strip()
    }


USER_ROLES = load_user_roles()
