from __future__ import annotations

import numpy as np
import pytest

import audio_features


def test_extract_features_returns_fixed_vector(monkeypatch, tmp_path):
    monkeypatch.setattr(
        audio_features.librosa,
        "load",
        lambda *args, **kwargs: (np.ones(1600, dtype=np.float32), 16000),
    )
    monkeypatch.setattr(
        audio_features.librosa.feature,
        "mfcc",
        lambda **kwargs: np.ones((40, 10), dtype=np.float32),
    )

    result = audio_features.extract_features(tmp_path / "sample.wav")

    assert result.shape == (40,)
    assert np.isfinite(result).all()


def test_extract_features_rejects_silence(monkeypatch, tmp_path):
    monkeypatch.setattr(
        audio_features.librosa,
        "load",
        lambda *args, **kwargs: (np.zeros(1600, dtype=np.float32), 16000),
    )

    with pytest.raises(ValueError, match="silencieux"):
        audio_features.extract_features(tmp_path / "silent.wav")
