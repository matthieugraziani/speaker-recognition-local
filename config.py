import os

# Chemins absolus du projet
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "speaker_classifier.pkl")

# Paramètres audio
SAMPLE_RATE = 16000
DURATION = 4.0

# Correspondance des utilisateurs et de leurs rôles (permissions de la maison)
USER_ROLES = {
    "elisa":    "adult pmr",        # Prioritaire, bienveillance maximale
    "matthieu": "admin",            # Tous les droits
    "léo":      "adult",            # Adulte standard
    "lilly":    "child",            # Restreint (déclenche les réponses taquines)
    "lou":      "child"             # Restreint (déclenche les réponses taquines)
}