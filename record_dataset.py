import os
import time
import sounddevice as sd
from scipy.io.wavfile import write
from config import DATASET_DIR, SAMPLE_RATE, DURATION

PHRASES = [
    "NOVA, allume la lumière du salon.",
    "NOVA, éteins la lampe.",
    "NOVA, ouvre les volets s'il te plaît.",
    "NOVA, ferme les volets du salon.",
    "NOVA, quelle heure est-il ?",
    "NOVA, je suis fatiguée...",
    "Parle moins fort s'il te plaît.",
    "NOVA, éteins tout.",
    "J'ai besoin d'aide.",
    "Bonne nuit NOVA.",
    "Oui.",
    "Non.",
    "Merci NOVA.",
    "Attends.",
    "C'est bon.",
    "La météo de demain s'annonce compliquée.",
    "Est-ce que tu peux lancer ma playlist préférée ?",
    "Il fait un peu trop chaud dans cette pièce.",
    "Rappelle-moi de prendre mon traitement dans une heure.",
    "C'est une magnifique journée aujourd'hui."
]

def record_dataset():
    print("🎙️ =================================================")
    print("    Outil d'enregistrement du Dataset Vocal")
    print("=====================================================\n")
    
    user_name = input("Entrez le prénom de la personne (ex: elisa, matthieu) : ").strip().lower()
    if not user_name:
        print("❌ Nom invalide. Arrêt.")
        return

    save_dir = os.path.join(DATASET_DIR, user_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n📁 Enregistrements sauvegardés dans : {save_dir}/")
    print(f"📋 Ce parcours comporte {len(PHRASES)} phrases.\n")
    input("👉 Appuyez sur [Entrée] pour commencer...")

    for i, phrase in enumerate(PHRASES, 1):
        print(f"\n-------------------------------------------------")
        print(f"🗣️ Phrase {i}/{len(PHRASES)} : \"{phrase}\"")
        input("➡️ Appuyez sur [Entrée] puis parlez immédiatement...")
        
        print("🔴 [ENREGISTREMENT]...")
        audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
        sd.wait()
        print("✅ Capturé.")

        filename = os.path.join(save_dir, f"sample_{i:02d}.wav")
        write(filename, SAMPLE_RATE, audio)
        time.sleep(0.3)

    print(f"\n🎉 Session terminée pour '{user_name}' !")

if __name__ == "__main__":
    record_dataset()