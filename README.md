# Speaker Recognition Local (Machine Learning)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Un module léger, rapide et 100% local de reconnaissance vocale (Speaker Identification) propulsé par **Python**, **Librosa** et **Scikit-Learn (Random Forest)**. Conçu à l'origine pour identifier les membres d'une famille dans le cadre d'un assistant vocal intelligent (pour futur projet NOVA).


## 🚀 Fonctionnalités
- **100% Local & Privé :** Aucune donnée audio ne quitte votre machine.
- **Léger et Rapide :** Tourne sans carte graphique (GPU) sur n'importe quel mini-PC ou ordinateur standard.
- **Gestion des rôles :** Associe automatiquement chaque voix reconnue à un profil et à un niveau de permissions.



## 🧠 Quel modèle de Machine Learning est utilisé et pourquoi ?

Contrairement aux solutions lourdes basées sur le *Deep Learning* (réseaux de neurones profonds nécessitant des téraoctets de données et une carte graphique puissante), ce projet utilise une approche de **Machine Learning classique** particulièrement adaptée aux environnements domestiques :

1. **Extraction de caractéristiques (MFCC) :** 
   Le script utilise la bibliothèque **Librosa** pour analyser l'empreinte acoustique de la voix. Il extrait les *Mel-Frequency Cepstral Coefficients* (MFCC), qui agissent comme une "carte d'identité mathématique" du timbre vocal (hauteur, harmoniques, résonance).
2. **Classification (Random Forest) :** 
   Le modèle repose sur un **Random Forest** (Forêt d'arbres décisionnels) de la bibliothèque **Scikit-Learn**. Il analyse les tableaux de coefficients pour tracer des frontières logiques et deviner quel utilisateur est en train de parler.

### Pourquoi ce choix technique ?
* **Efficacité avec peu de données :** Le Deep Learning exige des heures d'enregistrement par personne. Ici, une vingtaine de courtes phrases suffisent pour atteindre une excellente précision (+95%).
* **Ressources matérielles minimes :** L'entraînement prend seulement quelques secondes et l'inférence est instantanée, même sur un mini-PC d'entrée de gamme (type Intel N100).
* **Maintenance simple :** Pas de dépendances complexes, pas de téléchargement de poids de modèles géants. Tout est transparent et modifiable localement.



## 📂 Structure du Projet

```text
speaker-recognition-local/
│
├── README.md                # Documentation du projet
├── requirements.txt         # Dépendances Python
├── config.py                # Configuration centralisée (chemins, rôles)
├── record_dataset.py        # Outil interactif d'enregistrement vocal
├── train_voices.py          # Script d'entraînement du modèle Machine Learning
├── predict.py               # Module d'inférence pour la reconnaissance en direct
├── dataset/                 # Dossier des échantillons audio (ignoré par Git)
└── models/                  # Dossier de sauvegarde du modèle (ignoré par Git)
    └── speaker_classifier.pkl
```
## 🛠️ Installation
1. Clonez le dépôt :

```Bash
git clone [https://github.com/matthieugraziani/speaker-recognition-local.git](https://github.com/matthieugraziani/speaker-recognition-local.git)
cd speaker-recognition-local
```
2. Installez les dépendances :
```Bash
pip install -r requirements.txt
```
## 🎙️ Utilisation

### Étape 1 : Enregistrer les voix de référence
Lancez l'outil interactif pour enregistrer un panel de phrases pour chaque personne :

```Bash
python record_dataset.py
```
(Entrez le prénom de l'utilisateur, puis lisez les phrases affichées à l'écran).

### Étape 2 : Entraîner le modèle
Une fois que vous avez enregistré les profils dans le dossier dataset/, lancez l'entraînement :

```Bash
python train_voices.py
```
Cela générera le fichier de modèle décisionnel dans models/speaker_classifier.pkl.

### Étape 3 : Tester la prédiction
Vous pouvez tester l'identification sur n'importe quel fichier audio .wav :

```Bash
python predict.py dataset/elisa/sample_01.wav
```
## ⚙️ Configuration
Vous pouvez modifier les prénoms, les rôles de sécurité ou les paramètres audio directement dans le fichier config.py.

```Python
USER_ROLES = {
    "elisa": "pmr",
    "matthieu": "adult",
    "enfants": "child"
}
```
## 📜 Licence
Projet open-source sous licence MIT.

## License

This project is licensed under the [MIT License](LICENSE).
