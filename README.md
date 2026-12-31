# Speaker Recognition Local

[![CI](https://github.com/matthieugraziani/speaker-recognition-local/actions/workflows/ci.yml/badge.svg)](https://github.com/matthieugraziani/speaker-recognition-local/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

Prototype local et léger d'identification de locuteurs à partir d'enregistrements audio. Le pipeline utilise **Librosa** pour extraire des MFCC et **scikit-learn** pour entraîner un classifieur Random Forest.

> **Limite de sécurité importante :** ce projet est un prototype d'identification, pas un système d'authentification. Une voix peut être imitée, rejouée ou synthétisée. N'utilisez jamais le résultat seul pour déverrouiller un accès, autoriser un paiement, désactiver une alarme ou exécuter une action sensible. Prévoyez une confirmation indépendante.

## Fonctionnalités

- Traitement audio et inférence sur la machine locale.
- Enregistrement de fichiers WAV depuis un microphone.
- Extraction MFCC partagée entre entraînement et prédiction.
- Prédiction prudente : fichier absent, modèle absent, erreur ou confiance insuffisante donnent `inconnu / guest`, jamais un rôle administrateur.
- Rôles personnalisés conservés dans un fichier local ignoré par Git.
- Tests automatisés et vérifications Ruff via GitHub Actions.

## Architecture

```text
speaker-recognition-local/
├── audio_features.py      # Prétraitement audio et MFCC communs
├── config.py              # Paramètres et chargement de la configuration locale
├── record_dataset.py      # Enregistrement des échantillons WAV
├── train_voices.py        # Entraînement et sauvegarde du classifieur
├── predict.py             # Identification avec seuil de confiance
├── tests/                 # Tests unitaires
├── .github/workflows/     # CI
├── requirements.txt       # Dépendances d'exécution
├── pyproject.toml         # Configuration des outils de développement
├── roles.example.json     # Exemple de configuration des rôles
├── dataset/               # Données vocales locales (non versionnées)
└── models/                # Modèles entraînés locaux (non versionnés)
```

## Installation

Python 3.10 ou plus récent est recommandé.

```bash
git clone https://github.com/matthieugraziani/speaker-recognition-local.git
cd speaker-recognition-local

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configuration locale des rôles

Copiez `roles.example.json` vers `roles.json`, puis adaptez les noms et rôles à vos profils locaux. **Ne commitez jamais ce fichier** : il est exclu par `.gitignore`.

```json
{
  "speaker_1": "guest",
  "speaker_2": "user"
}
```

Si aucun rôle n'est configuré, les locuteurs reconnus reçoivent le rôle neutre `guest`. La configuration des rôles n'est pas une preuve d'identité.

## Utilisation

### 1. Enregistrer des échantillons

```bash
python record_dataset.py
```

Saisissez un identifiant simple (lettres non accentuées, chiffres, tiret ou underscore). Répétez l'enregistrement dans des conditions variées : distance au microphone, volume et environnement sonore. Enregistrez plusieurs sessions indépendantes par locuteur.

### 2. Entraîner le modèle

```bash
python train_voices.py
```

Le script exige au moins deux locuteurs et au moins deux fichiers WAV exploitables par locuteur. Le modèle est écrit dans `models/speaker_classifier.joblib`. Les fichiers peuvent être rangés directement dans `dataset/<locuteur>/` ou par sessions dans `dataset/<locuteur>/<session_id>/`.

### 3. Identifier un locuteur

```bash
python predict.py chemin/vers/enregistrement.wav
```

Une prédiction sous le seuil de confiance configuré retourne `inconnu / guest`. Le score du Random Forest n'est pas une probabilité d'identité calibrée : le seuil est un garde-fou heuristique, pas une garantie.

## Évaluation et comparaison MFCC / ECAPA-TDNN

Pour une évaluation honnête, créez plusieurs sessions indépendantes par locuteur. Le format recommandé est :

```text
dataset/
├── alice/
│   ├── session_01/*.wav
│   ├── session_02/*.wav
│   └── session_03/*.wav
└── bob/
    ├── session_01/*.wav
    ├── session_02/*.wav
    └── session_03/*.wav
```

Le script d'enregistrement crée automatiquement un dossier de session horodaté à chaque nouvelle capture. L'évaluateur conserve des sessions entières hors entraînement afin d'éviter que deux extraits d'une même session se retrouvent des deux côtés. Les anciens fichiers directement sous `dataset/<locuteur>/` restent compatibles avec l'entraînement, mais ne permettent pas cette évaluation indépendante.

```bash
# Baseline MFCC + Random Forest
python evaluate_model.py --backend mfcc

# Comparaison MFCC et embeddings ECAPA-TDNN pré-entraînés
pip install -e ".[ecapa]"
python evaluate_model.py --backend both
```

Le rapport JSON contient accuracy, macro-F1, rapport par classe et matrice de confusion. ECAPA utilise un encodeur pré-entraîné SpeechBrain, puis le même classifieur Random Forest pour comparer les représentations. Le premier lancement télécharge le modèle pré-entraîné.

**Limites :** la classification fermée ne mesure pas à elle seule les fausses acceptations/rejets (FAR/FRR). Ces métriques exigent un protocole de vérification avec essais imposteurs et seuils dédiés. N'interprétez pas le score du Random Forest comme une probabilité calibrée. Aucune précision n'est revendiquée avant mesure sur vos propres sessions indépendantes.

## Confidentialité et sécurité

- Les fichiers audio et les modèles sont locaux et ignorés par Git.
- Vérifiez toujours `.gitignore` avant tout commit ; ne publiez pas d'enregistrements vocaux.
- Les fichiers `joblib` reposent sur la sérialisation Python : **ne chargez jamais un modèle provenant d'une source non fiable**, car son chargement peut exécuter du code.
- La reconnaissance vocale est vulnérable aux attaques par rejeu et aux voix synthétiques. Utilisez un second facteur indépendant pour toute décision de sécurité.
- Informez les personnes enregistrées et obtenez leur consentement avant de collecter ou traiter leurs données vocales.

## Développement

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

La CI exécute ces contrôles sur chaque push et pull request vers `main`.

## Licence

Ce projet est distribué sous licence [MIT](LICENSE).
