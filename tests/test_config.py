from __future__ import annotations

import json

import pytest

import config


def test_load_user_roles_returns_empty_when_file_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ROLES_PATH", tmp_path / "roles.json")

    assert config.load_user_roles() == {}


def test_load_user_roles_normalizes_names_and_roles(monkeypatch, tmp_path):
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(
        json.dumps({" Speaker_A ": " admin "}),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "ROLES_PATH", roles_path)

    assert config.load_user_roles() == {"speaker_a": "admin"}


def test_load_user_roles_rejects_invalid_json_shape(monkeypatch, tmp_path):
    roles_path = tmp_path / "roles.json"
    roles_path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    monkeypatch.setattr(config, "ROLES_PATH", roles_path)

    with pytest.raises(ValueError, match="objet JSON"):
        config.load_user_roles()
