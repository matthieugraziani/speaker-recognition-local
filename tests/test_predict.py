from __future__ import annotations

import predict


def test_missing_model_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "MODEL_PATH", tmp_path / "missing.joblib")

    assert predict.identify_speaker(tmp_path / "voice.wav") == ("inconnu", "guest")


def test_missing_audio_fails_closed(monkeypatch, tmp_path):
    model_path = tmp_path / "model.joblib"
    model_path.touch()
    monkeypatch.setattr(predict, "MODEL_PATH", model_path)

    assert predict.identify_speaker(tmp_path / "missing.wav") == ("inconnu", "guest")
