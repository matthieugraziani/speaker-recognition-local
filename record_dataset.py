"""Record local speaker samples using the computer microphone."""

from __future__ import annotations

import re
import time
from datetime import datetime

import sounddevice as sd
from scipy.io.wavfile import write

from config import DATASET_DIR, DURATION, SAMPLE_RATE

PHRASES = [
    "NOVA, allume la lumière du salon.",
    "NOVA, éteins la lampe.",
    "NOVA, ouvre les volets s'il te plaît.",
    "NOVA, ferme les volets du salon.",
    "NOVA, quelle heure est-il ?",
    "NOVA, je suis fatigué ou fatiguée.",
    "Parle moins fort s'il te plaît.",
    "NOVA, éteins tout.",
    "J'ai besoin d'aide.",
    "Bonne nuit NOVA.",
    "Oui.",
    "Non.",
    "Merci NOVA.",
    "Attends.",
    "C'est bon.",
]


def record_dataset() -> None:
    print("Enregistrement du jeu de données vocal local")
    speaker = (
        input("Identifiant du locuteur (lettres, chiffres, _ ou -) : ")
        .strip()
        .casefold()
    )
    if not re.fullmatch(r"[a-z0-9_-]{1,32}", speaker):
        raise ValueError("Identifiant invalide. Utilisez 1 à 32 caractères simples.")

    session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
    output_dir = DATASET_DIR / speaker / session_id
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Les fichiers seront enregistrés dans {output_dir}.")
    input("Appuyez sur Entrée pour commencer...")

    for index, phrase in enumerate(PHRASES, start=1):
        print(f"Phrase {index}/{len(PHRASES)} : {phrase}")
        input("Appuyez sur Entrée puis parlez...")
        recording = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
        )
        sd.wait()
        write(output_dir / f"sample_{index:02d}.wav", SAMPLE_RATE, recording)
        time.sleep(0.2)

    print(f"Session terminée : {len(PHRASES)} fichiers enregistrés.")


if __name__ == "__main__":
    record_dataset()
