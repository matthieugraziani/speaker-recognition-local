import os
import joblib
import numpy as np
import librosa
from config import MODEL_PATH, USER_ROLES, SAMPLE_RATE, DURATION

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return mfccs_scaled.reshape(1, -1)
    except Exception as e:
        print(f"❌ Erreur d'analyse audio : {e}")
        return None

def identify_speaker(audio_filepath: str):
    """Analyse l'audio et renvoie : (nom_utilisateur, role)"""
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ Modèle introuvable ({MODEL_PATH}). Mode fallback (matthieu/admin).")
        return "matthieu", "admin"

    try:
        clf = joblib.load(MODEL_PATH)
        features = extract_features(audio_filepath)
        
        if features is None:
            return "inconnu", "child"

        predicted_user = clf.predict(features)[0]
        role = USER_ROLES.get(predicted_user.lower(), "child")
        
        return predicted_user.lower(), role

    except Exception as e:
        print(f"❌ Erreur d'identification : {e}")
        return "inconnu", "child"

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        user, role = identify_speaker(sys.argv[1])
        print(f"✨ Résultat => Utilisateur : {user.capitalize()} | Rôle : {role}")
    else:
        print("Usage: python predict.py chemin_audio.wav")