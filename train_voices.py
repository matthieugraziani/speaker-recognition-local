"""Train a lightweight Random Forest speaker classifier from local WAV files."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from audio_features import extract_features
from config import (
    DATASET_DIR,
    MIN_SAMPLES_PER_SPEAKER,
    MIN_CONFIDENCE,
    MODEL_PATH,
    MODELS_DIR,
)


def train_model() -> RandomForestClassifier:
    """Train and save a model; require multiple speakers and enough samples."""
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            f"Dossier dataset absent: {DATASET_DIR}. Enregistrez d'abord des voix."
        )

    features: list[np.ndarray] = []
    labels: list[str] = []
    skipped: list[str] = []

    for speaker_dir in sorted(p for p in DATASET_DIR.iterdir() if p.is_dir()):
        speaker = speaker_dir.name.casefold()
        speaker_files = sorted(speaker_dir.glob("*.wav"))
        valid_count = 0
        for audio_file in speaker_files:
            try:
                features.append(extract_features(audio_file))
                labels.append(speaker)
                valid_count += 1
            except (OSError, ValueError) as exc:
                skipped.append(f"{audio_file}: {exc}")
        if valid_count < MIN_SAMPLES_PER_SPEAKER:
            raise ValueError(
                f"{speaker}: {valid_count} enregistrement(s) valide(s); "
                f"minimum requis: {MIN_SAMPLES_PER_SPEAKER}."
            )

    counts = Counter(labels)
    if len(counts) < 2:
        raise ValueError("Au moins deux locuteurs distincts sont nécessaires.")
    if not features:
        raise ValueError("Aucun enregistrement audio exploitable.")

    classifier = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    classifier.fit(np.vstack(features), np.asarray(labels))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": 1,
            "model": classifier,
            "min_confidence": MIN_CONFIDENCE,
            "speakers": sorted(counts),
        },
        MODEL_PATH,
    )
    print(f"Modèle enregistré : {MODEL_PATH}")
    print(f"Locuteurs : {dict(counts)}")
    if skipped:
        print(f"Enregistrements ignorés : {len(skipped)}")
    print(
        "Attention : cette étape ne mesure pas la précision réelle. "
        "Évaluez le modèle sur des enregistrements indépendants."
    )
    return classifier


if __name__ == "__main__":
    train_model()
