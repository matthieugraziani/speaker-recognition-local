import os
import glob
import librosa
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from config import DATASET_DIR, MODEL_PATH, MODELS_DIR, SAMPLE_RATE, DURATION

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"❌ Erreur lecture {file_path}: {e}")
        return None

def train_model():
    print("🧠 [Speaker ID] Entraînement du modèle en cours...")
    features, labels = [], []
    
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)
        print(f"⚠️ Le dossier '{DATASET_DIR}' est vide.")
        return

    user_folders = [f for f in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, f))]
    
    for user_name in user_folders:
        user_path = os.path.join(DATASET_DIR, user_name)
        audio_files = glob.glob(os.path.join(user_path, "*.wav"))
        print(f"📁 Profil : {user_name.capitalize()} ({len(audio_files)} fichiers)")

        for file in audio_files:
            feat = extract_features(file)
            if feat is not None:
                features.append(feat)
                labels.append(user_name)

    if not features:
        print("❌ Pas assez de données audio pour l'entraînement.")
        return

    X, y = np.array(features), np.array(labels)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"\n🎉 Modèle sauvegardé avec succès dans '{MODEL_PATH}' !")

if __name__ == "__main__":
    train_model()