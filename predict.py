"""Local speaker prediction. A voice match is not an authentication factor."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from audio_features import extract_features
from config import (
    DEFAULT_ROLE,
    MIN_CONFIDENCE,
    MODEL_PATH,
    UNKNOWN_SPEAKER,
    USER_ROLES,
)


def _unknown() -> tuple[str, str]:
    """Fail closed: never grant a privileged role on errors or missing models."""
    return UNKNOWN_SPEAKER, DEFAULT_ROLE


def identify_speaker(audio_filepath: str | Path) -> tuple[str, str]:
    """Return (speaker, role); uncertain predictions are treated as unknown."""
    audio_path = Path(audio_filepath)
    if not audio_path.is_file() or not MODEL_PATH.is_file():
        return _unknown()

    try:
        # Only load model files created and controlled by this local project.
        artifact: Any = joblib.load(MODEL_PATH)
        if not isinstance(artifact, dict) or artifact.get("format_version") != 1:
            return _unknown()
        clf = artifact.get("model")
        threshold = float(artifact.get("min_confidence", MIN_CONFIDENCE))
        if not isinstance(clf, RandomForestClassifier):
            return _unknown()

        features = extract_features(audio_path).reshape(1, -1)
        probabilities = clf.predict_proba(features)[0]
        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])
        if confidence < threshold:
            return _unknown()

        speaker = str(clf.classes_[best_index]).casefold()
        role = USER_ROLES.get(speaker, DEFAULT_ROLE)
        return speaker, role
    except Exception:
        # Malformed/corrupt local artifacts and unreadable audio fail closed.
        return _unknown()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Identifier un locuteur depuis un fichier WAV."
    )
    parser.add_argument("audio", type=Path, help="Chemin du fichier audio")
    args = parser.parse_args()
    speaker, role = identify_speaker(args.audio)
    print(f"Locuteur : {speaker} | Rôle : {role}")
    if speaker == UNKNOWN_SPEAKER:
        print(
            "Identification non fiable : ne pas utiliser pour autoriser "
            "une action sensible."
        )


if __name__ == "__main__":
    main()
