from __future__ import annotations

from pathlib import Path

import pytest

from evaluate_model import collect_sessions, split_by_session


def test_collect_sessions_reads_session_folders(tmp_path: Path):
    speaker = tmp_path / "alice"
    for session in ("day1", "day2"):
        folder = speaker / session
        folder.mkdir(parents=True)
        (folder / "sample.wav").touch()

    sessions = collect_sessions(tmp_path)

    assert set(sessions["alice"]) == {"day1", "day2"}


def test_collect_sessions_rejects_flat_legacy_layout(tmp_path: Path):
    speaker = tmp_path / "alice"
    speaker.mkdir()
    (speaker / "sample.wav").touch()

    with pytest.raises(ValueError, match="session_id"):
        collect_sessions(tmp_path)


def test_split_keeps_sessions_disjoint_and_each_speaker_in_both_sets(tmp_path: Path):
    sessions = {}
    for speaker in ("alice", "bob"):
        sessions[speaker] = {}
        for index in range(4):
            path = tmp_path / speaker / f"session{index}" / "sample.wav"
            path.parent.mkdir(parents=True)
            path.touch()
            sessions[speaker][f"session{index}"] = [path]

    train, test = split_by_session(sessions, 0.25, 42)

    assert {label for label, _ in train} == {"alice", "bob"}
    assert {label for label, _ in test} == {"alice", "bob"}
    assert {path.parent.name for _, path in train}.isdisjoint(
        {path.parent.name for _, path in test}
    )
