# Détection des lésions mammaires sur IRM par Deep Learning

Projet semestriel 4 — 5ᵉ année Génie Informatique (Data Science) — **Sujet 3**
Encadrante : Dr. Ing. Rihab LAAJILI — AU 2026/2027

> ⚠️ **Prototype académique : ne remplace pas un diagnostic médical.**
> Les images IRM sont confidentielles : elles ne sont **pas** dans ce dépôt (voir `.gitignore`).

Pipeline complet : annotation des lésions par bounding boxes (CVAT), contrôle qualité automatique,
séparation des données par patient, trois approches de détection (**YOLO**, **Faster R-CNN**,
**amélioration** mesurée par ablation), évaluation commune et application **Streamlit**.

## Correspondance avec le cahier des charges

| Cahier des charges | Où |
|---|---|
| A.1 Exploration | `notebooks/01_exploration_donnees.ipynb` |
| A.2–A.4 Annotation CVAT, format YOLO, structure de la base | `docs/protocole_annotation.md`, `notebooks/02_construction_ground_truth.ipynb` |
| A.5 Contrôle qualité + script de validation | `scripts/validate_annotations.py` (`src/validation.py`), notebook 02 |
| B Prétraitement, augmentation, split par patient | `notebooks/03_preparation_donnees.ipynb` |
| C.1 YOLO | `notebooks/04_approche1_yolo.ipynb` |
| C.2 Faster R-CNN | `notebooks/05_approche2_faster_rcnn.ipynb` |
| C.3 Amélioration (ablation) | `notebooks/06_approche3_amelioration.ipynb` |
| D Évaluation, comparaison, seuils, erreurs, test final | `notebooks/07_evaluation_comparaison.ipynb`, `docs/protocole_evaluation.md` |
| E Traçabilité | MLflow (`mlflow.db`) + registre `results/experiments.csv` (`src/tracking.py`) |
| F Application | `app/app.py` |

## Structure

```
config.yaml                 tous les chemins et hyperparamètres (à adapter ici seulement)
notebooks/01 … 07           à exécuter dans l'ordre
src/
  common.py                 conventions : lecture images/labels, patient, dessin
  validation.py             contrôle qualité de la base annotée
  metrics.py                protocole d'évaluation (P, R, F1, IoU, mAP@50, mAP@50:95, erreurs)
  frcnn.py                  Faster R-CNN : dataset YOLO, augmentations, entraînement
  yolo_train.py             entraînement YOLO tracé
  predictors.py             interface unique de prédiction (YOLO .pt / Faster R-CNN .pth)
  evaluation.py, plots.py, tracking.py
scripts/validate_annotations.py
app/app.py                  application Streamlit
docs/                       protocoles d'annotation et d'évaluation
tools/make_synthetic_data.py   fausses images pour tester le code (jamais pour le rapport)
data/  models/  results/    non versionnés (sauf fichiers d'explication)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

**Google Colab (GPU recommandé pour l'entraînement)** : copier le dossier du projet sur Google Drive,
puis décommenter les trois lignes en tête de chaque notebook (montage du Drive, `cd`, `pip install`).
Exécution → Modifier le type d'exécution → GPU T4. Le Drive doit être un espace autorisé pour ces données.

## Utilisation

1. Copier les images reçues dans `data/raw/ACR5/`. Renseigner `groupe`, `paths.gt_root` et
   `patient.regex` dans `config.yaml` (la regex extrait l'identifiant patient du nom de fichier ;
   sinon fournir un CSV `image,patient_id` dans `patient.mapping_csv`).
2. `01` : exploration. Vérifier le découpage par patient.
3. Annoter dans CVAT (local) selon `docs/protocole_annotation.md`, exporter en *Ultralytics YOLO Detection 1.0*
   (→ `data/cvat_export/yolo/`) et en *CVAT for images 1.1* (→ `data/cvat_export/native/`).
4. `02` : construit `data/Groupe_XX_ACR5/` et la valide. Corriger dans CVAT tant que la base n'est pas valide.
5. `03` : split par patient (`data/dataset_split/`).
6. `04`, `05`, `06` : entraînements. Chaque run est enregistré dans MLflow et `results/experiments.csv`.
7. `07` : comparaison sur la validation, choix du modèle et du seuil, analyse des erreurs. Passer
   `EVALUER_TEST = True` **une seule fois** à la fin pour l'évaluation sur le test.
8. Application :
   ```bash
   streamlit run app/app.py
   ```
   Elle charge `models/final_model.*` (écrit par le notebook 07) sans réentraînement.

Suivi des expériences : `mlflow ui --backend-store-uri sqlite:///mlflow.db` puis http://localhost:5000.

Validation de la base en ligne de commande :
```bash
python scripts/validate_annotations.py --root data/Groupe_XX_ACR5 --patient-regex "^([^_\-]+)"
```

### Tester le code sans les vraies données
```bash
python tools/make_synthetic_data.py --out /tmp/demo     # fausses images + faux export CVAT
cp config.yaml /tmp/demo/ && export PROJECT_CONFIG=/tmp/demo/config.yaml
# réduire epochs/imgsz dans /tmp/demo/config.yaml, puis exécuter les notebooks
```

## Livrables (rendu Google Classroom, 1er janvier 2027)
- Base annotée `data/Groupe_XX_ACR5/` complète (images, labels, export CVAT, overlays, data.yaml,
  annotations.csv, README) + `scripts/validate_annotations.py` + `docs/protocole_annotation.md`
  → lien Google Drive **privé** accessible à l'enseignante (pas sur GitHub).
- Code (ce dépôt), rapport technique, poids `models/final_model.*` + `final_model.json`
  (Drive si trop volumineux), application fonctionnelle.

## Références
- Ren et al., *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*, 2015 — https://arxiv.org/abs/1506.01497
- Redmon et al., *You Only Look Once: Unified, Real-Time Object Detection*, 2016 — https://arxiv.org/abs/1506.02640
- Ultralytics YOLO, documentation — https://docs.ultralytics.com/
- CVAT, documentation — https://docs.cvat.ai/
