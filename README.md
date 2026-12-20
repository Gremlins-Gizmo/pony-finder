```markdown
# Pony Finder

Projet de vision par ordinateur combinant **classification d'images (CNN)** et **détection d'objets (YOLOv8)**.

## Structure du projet

```text
Pony finder/
├── .gitignore
├── README.md
├── requirements.txt
├── scripts/              # Outils de préparation et gestion du dataset
│   ├── __init__.py
│   ├── clean_dataset.py
│   ├── creation_dataset.py
│   ├── inspect_similarity.py
│   ├── read_dataset.py
│   └── rename_images.py
└── src/
    ├── __init__.py
    ├── CNNpony/          # Pipeline de classification (CNN)
    │   ├── __init__.py
    │   ├── cnnpony.py
    │   ├── evaluate.py
    │   ├── predict.py
    │   └── train.py
    └── YOLOpony/         # Module de détection (YOLOv8)
        ├── __init__.py
        └── yolov8pony.py
```

Les dossiers `.venvPony/`, `data/`, `models/`, les caches `__pycache__/` ainsi que le fichier `.env` sont exclus du dépôt via `.gitignore`.

## Installation

1. Cloner le dépôt :
   ```bash
   git clone git@github.com:Gremlins-Gizmo/pony-finder.git
   cd pony-finder
   ```

2. Créer et activer l'environnement virtuel :
   ```bash
   python -m venv .venvPony
   # Windows (PowerShell)
   .venvPony\Scripts\Activate.ps1
   # Linux / macOS
   source .venvPony/bin/activate
   ```

3. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

## Utilisation

### 1. Préparation du dataset (`scripts/`)
* **Création du dataset :** `python scripts/creation_dataset.py`
* **Nettoyage :** `python scripts/clean_dataset.py`
* **Renommage des images :** `python scripts/rename_images.py`
* **Inspection des similarités :** `python scripts/inspect_similarity.py`
* **Lecture / vérification :** `python scripts/read_dataset.py`

### 2. Classification CNN (`src/CNNpony/`)
* **Entraînement :** `python src/CNNpony/train.py`
* **Évaluation :** `python src/CNNpony/evaluate.py`
* **Prédiction :** `python src/CNNpony/predict.py`

### 3. Détection YOLOv8 (`src/YOLOpony/`)
* **Script principal :** `python src/YOLOpony/yolov8pony.py`

## Prochaines étapes

* Refactorisation des chemins de fichiers avec `pathlib` pour assurer la portabilité multi-environnement.
* Intégration complète du module `YOLOpony` et amélioration de la stabilité du modèle CNN.
```