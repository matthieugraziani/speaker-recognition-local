"""Session-independent benchmark for MFCC and optional ECAPA-TDNN embeddings.

Expected layout:
dataset/<speaker>/<session_id>/*.wav

Each speaker must have at least two independent recording sessions. Files from
one session are kept together to prevent train/test leakage.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import librosa
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from audio_features import extract_features
from config import DATASET_DIR, DURATION, SAMPLE_RATE

AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg"}


def load_ecapa_encoder() -> Callable[[Path], np.ndarray]:
    """Load the pretrained SpeechBrain ECAPA-TDNN encoder on demand."""
    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as exc:
        raise RuntimeError(
            'Le backend ECAPA nécessite les extras : pip install -e ".[ecapa]"'
        ) from exc

    encoder = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
    )

    def encode(path: Path) -> np.ndarray:
        waveform, _ = librosa.load(
            str(path), sr=SAMPLE_RATE, mono=True, duration=DURATION
        )
        if waveform.size == 0 or not np.isfinite(waveform).all():
            raise ValueError(f"Audio vide ou invalide : {path}")
        if float(np.max(np.abs(waveform))) < 1e-5:
            raise ValueError(f"Enregistrement silencieux : {path}")
        signal = torch.tensor(waveform, dtype=torch.float32).unsqueeze(0)
        embedding = encoder.encode_batch(signal).squeeze().detach().cpu().numpy()
        return np.asarray(embedding, dtype=np.float32).reshape(-1)

    return encode


def collect_sessions(dataset_dir: Path) -> dict[str, dict[str, list[Path]]]:
    """Collect audio paths by speaker and session directory."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset introuvable : {dataset_dir}")

    sessions: dict[str, dict[str, list[Path]]] = defaultdict(dict)
    speaker_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    for speaker_dir in speaker_dirs:
        session_dirs = sorted(
            path for path in speaker_dir.iterdir() if path.is_dir()
        )
        for session_dir in session_dirs:
            files = sorted(
                path for path in session_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
            )
            if files:
                sessions[speaker_dir.name.casefold()][session_dir.name] = files

    if not sessions:
        raise ValueError(
            "Aucune session trouvée. Organisez les données ainsi : "
            "dataset/<locuteur>/<session_id>/*.wav. "
            "Les anciens dossiers avec WAV directement sous le locuteur "
            "ne permettent pas une séparation fiable par session."
        )
    insufficient = [name for name, items in sessions.items() if len(items) < 2]
    if insufficient:
        raise ValueError(
            "Chaque locuteur doit avoir au moins deux sessions indépendantes : "
            + ", ".join(insufficient)
        )
    return dict(sessions)


def split_by_session(
    sessions: dict[str, dict[str, list[Path]]], test_fraction: float, seed: int
) -> tuple[list[tuple[str, Path]], list[tuple[str, Path]]]:
    """Hold out complete sessions for every speaker."""
    rng = np.random.default_rng(seed)
    train: list[tuple[str, Path]] = []
    test: list[tuple[str, Path]] = []
    for speaker, speaker_sessions in sorted(sessions.items()):
        session_names = np.asarray(sorted(speaker_sessions))
        rng.shuffle(session_names)
        test_count = max(1, int(round(len(session_names) * test_fraction)))
        test_count = min(test_count, len(session_names) - 1)
        test_sessions = set(session_names[:test_count])
        for session, files in speaker_sessions.items():
            destination = test if session in test_sessions else train
            destination.extend((speaker, path) for path in files)
    return train, test


def evaluate_backend(
    backend: str,
    train_items: list[tuple[str, Path]],
    test_items: list[tuple[str, Path]],
    speakers: list[str],
) -> dict:
    """Fit a classifier on one feature backend and report held-out metrics."""
    if backend == "mfcc":
        extractor = extract_features
    elif backend == "ecapa":
        extractor = load_ecapa_encoder()
    else:
        raise ValueError(f"Backend inconnu : {backend}")

    def matrix(items: list[tuple[str, Path]]) -> tuple[np.ndarray, np.ndarray]:
        vectors: list[np.ndarray] = []
        labels: list[str] = []
        errors: list[str] = []
        for label, path in items:
            try:
                vector = extractor(path)
                if vector.size == 0 or not np.isfinite(vector).all():
                    raise ValueError("vecteur invalide")
                vectors.append(vector)
                labels.append(label)
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        if errors:
            print(f"{backend}: {len(errors)} fichier(s) ignoré(s).")
        if not vectors:
            raise ValueError(f"Aucun échantillon exploitable pour {backend}.")
        return np.vstack(vectors), np.asarray(labels)

    x_train, y_train = matrix(train_items)
    x_test, y_test = matrix(test_items)
    if set(y_train) != set(speakers) or set(y_test) != set(speakers):
        raise ValueError(
            f"{backend}: chaque locuteur doit rester présent dans train et test."
        )

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    classifier.fit(x_train, y_train)
    predictions = classifier.predict(x_test)
    return {
        "backend": backend,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "classification_report": classification_report(
            y_test, predictions, labels=speakers, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=speakers
        ).tolist(),
        "labels": speakers,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare MFCC/Random Forest et ECAPA-TDNN sur des sessions isolées."
    )
    parser.add_argument(
        "--backend", choices=("mfcc", "ecapa", "both"), default="both"
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("evaluation_results.json"))
    args = parser.parse_args()
    if not 0.0 < args.test_fraction < 1.0:
        parser.error("--test-fraction doit être compris entre 0 et 1.")

    sessions = collect_sessions(args.dataset)
    speakers = sorted(sessions)
    train_items, test_items = split_by_session(
        sessions, args.test_fraction, args.seed
    )
    backends = ("mfcc", "ecapa") if args.backend == "both" else (args.backend,)
    results = {
        "split_strategy": "session_holdout_per_speaker",
        "seed": args.seed,
        "speakers": speakers,
        "sessions_per_speaker": {
            speaker: len(items) for speaker, items in sessions.items()
        },
        "results": [
            evaluate_backend(backend, train_items, test_items, speakers)
            for backend in backends
        ],
        "limitations": [
            "Résultats valables uniquement pour ce dataset et ce découpage.",
            "La séparation par session évite la fuite entre fichiers "
            "d'une même session.",
            "La précision du Random Forest n'est pas une probabilité calibrée.",
            "FAR/FRR nécessitent un protocole de vérification avec essais imposteurs "
            "et seuils dédiés ; ils ne sont pas estimés par cette "
            "classification fermée.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for result in results["results"]:
        print(
            f"{result['backend']}: accuracy={result['accuracy']:.3f}, "
            f"macro-F1={result['macro_f1']:.3f}, "
            f"test={result['test_samples']}"
        )
    print(f"Résultats détaillés : {args.output}")


if __name__ == "__main__":
    main()
