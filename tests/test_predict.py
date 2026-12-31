from __future__ import annotations

import predict


def test_missing_model_fails_closed(monkeypatch, tmp_path):
    missing_model = tmp_path / "missing.joblib"
    missing_audio = tmp_path / "voice.wav"
    monkeypatch.setattr(predict, "MODEL_PATH", missing_model)

    result = predict.identify_speaker(missing_audio)

    assert result == ("inconnu", "guest")


def test_missing_audio_fails_closed(monkeypatch, tmp_path):
    model_path = tmp_path / "model.joblib"
    missing_audio = tmp_path / "missing.wav"
    model_path.touch()
    monkeypatch.setattr(predict, "MODEL_PATH", model_path)

    result = predict.identify_speaker(missing_audio)

    assert result == ("inconnu", "guest")
