"""Shared audio preprocessing used by training and inference."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from config import DURATION, N_MFCC, SAMPLE_RATE


def extract_features(file_path: str | Path) -> np.ndarray:
    """Return one fixed-size MFCC feature vector for an audio file.

    Raises ValueError for empty, silent, or unusable recordings.
    """
    audio, sample_rate = librosa.load(
        str(file_path), sr=SAMPLE_RATE, mono=True, duration=DURATION
    )
    if audio.size == 0:
        raise ValueError(f"Fichier audio vide: {file_path}")
    if not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < 1e-5:
        raise ValueError(f"Enregistrement silencieux ou invalide: {file_path}")

    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=N_MFCC)
    vector = np.mean(mfcc, axis=1).astype(np.float32)
    if vector.shape != (N_MFCC,) or not np.isfinite(vector).all():
        raise ValueError(f"Caractéristiques MFCC invalides: {file_path}")
    return vector
