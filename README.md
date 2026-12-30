# Détection des lésions mammaires sur IRM par Deep Learning

Projet semestriel 4 - 5e année Génie Informatique (Data Science) - Sujet 3
Encadrante : Dr. Ing. Rihab LAAJILI - Année universitaire 2026/2027
Auteure : Hedil Rouatbi

> **Prototype académique : ne remplace pas un diagnostic médical.**
> Les annotations d'entraînement sont des références pédagogiques non validées par un expert.
> Les images IRM sont confidentielles : elles ne figurent pas dans ce dépôt (voir `.gitignore`).

Ce dépôt contient le pipeline complet du projet : annotation des lésions par boîtes englobantes (CVAT, en local),
contrôle qualité automatique, séparation des données par patiente, trois approches de détection (YOLO11,
Faster R-CNN et une amélioration mesurée), une évaluation commune, la traçabilité des expériences (MLflow) et
une application de démonstration (Streamlit).

## Résultats principaux

Base ACR5 : 2 041 images de 9 patientes, 1 167 boîtes « lésion », 878 images sans lésion.
Séparation par patiente : 7 patientes pour l'apprentissage, ACR5_1 pour la validation, ACR5_24 pour le test.

| Modèle (annotations corrigées) | Précision | Rappel | mAP@50 | mAP@50:95 | Temps / image (GPU T4) |
|---|---|---|---|---|---|
| YOLO11s (A1), seuil 0,25, validation | 0,900 | 0,353 | 0,586 | 0,290 | 50 ms |
| Faster R-CNN R50-FPN v2 (A2), seuil 0,25, validation | 0,286 | 0,784 | 0,735 | 0,363 | 111 ms |
| **Modèle final : A2, seuil 0,76, validation** | **0,814** | **0,686** | **0,735** | **0,363** | |
| Modèle final : A2, seuil 0,76, **test** | 0,308 | 0,099 | 0,071 | 0,020 | |

Le modèle final est choisi sur la validation (meilleur mAP@50:95), avec le seuil qui maximise le F1.
Le test n'est utilisé qu'à la fin. L'écart entre la validation et le test montre que le modèle généralise mal
à une nouvelle patiente : avec 7 patientes en apprentissage, la base est trop petite. Le rapport technique
détaille cette analyse, l'effet de la correction des annotations et le résultat négatif de l'approche 3.

## Correspondance avec le cahier des charges

| Cahier des charges | Emplacement |
|---|---|
| A.1 Exploration | `notebooks/01_exploration_donnees.ipynb` |
| A.2 à A.4 Annotation CVAT, format YOLO, structure de la base | `docs/protocole_annotation.md`, `notebooks/02_construction_ground_truth.ipynb` |
| A.5 Contrôle qualité et script de validation | `scripts/validate_annotations.py` (`src/validation.py`), notebook 02 |
| B Prétraitement, augmentations, séparation par patiente | `notebooks/03_preparation_donnees.ipynb` |
| C.1 YOLO | `notebooks/04_approche1_yolo.ipynb` |
| C.2 Faster R-CNN | `notebooks/05_approche2_faster_rcnn.ipynb` |
| C.3 Amélioration | `notebooks/06_approche3_amelioration.ipynb` |
| D Évaluation, comparaison, seuils, erreurs, test final | `notebooks/07_evaluation_comparaison.ipynb`, `docs/protocole_evaluation.md` |
| E Traçabilité | MLflow (`mlflow.db`) et registre `results/experiments.csv` (`src/tracking.py`), `config.yaml` |
| F Application | `app/app.py` |

Versions Kaggle (GPU) des notebooks d'entraînement et d'évaluation, utilisées quand le quota GPU de Colab
était épuisé : `04_05_reentrainement_KAGGLE.ipynb`, `06_approche3_amelioration_KAGGLE.ipynb`,
`07_evaluation_KAGGLE.ipynb`. Le code et le protocole sont identiques à ceux des versions Colab.

## Structure du dépôt

```
config.yaml                 chemins, découpage, hyperparamètres et seuils (seul fichier à adapter)
notebooks/01 ... 07         à exécuter dans l'ordre
src/
  common.py                 lecture des images et des labels, identifiant patiente, dessin des boîtes
  validation.py             contrôle qualité de la base annotée
  metrics.py                protocole d'évaluation (P, R, F1, IoU, mAP@50, mAP@50:95, types d'erreurs)
  frcnn.py                  Faster R-CNN : dataset, augmentations, entraînement
  yolo_train.py             entraînement YOLO tracé
  predictors.py             interface unique de prédiction (YOLO .pt, Faster R-CNN .pth)
  evaluation.py, plots.py, tracking.py
scripts/validate_annotations.py
app/app.py                  application Streamlit
.streamlit/config.toml      thème de l'application
docs/                       protocoles d'annotation et d'évaluation
tools/make_synthetic_data.py   fausses images pour tester le code (jamais pour le rapport)
data/  models/  results/    non versionnés (sauf fichiers d'explication)
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 ou plus récent. L'installation de PyTorch télécharge environ 1 à 2 Go.

**Google Colab** : copier le dossier du projet dans « Mon Drive » (`Projet4_Sujet3_Detection_IRM`), avec les
images dans `data/raw/ACR5/`. La première cellule de chaque notebook monte le Drive, installe les dépendances
et trouve les chemins automatiquement. Pour l'entraînement : Exécution, Modifier le type d'exécution, GPU T4.

**Kaggle** : créer un dataset **privé** contenant `src/`, `config.yaml` et `data/dataset_split/`, puis
l'ajouter en input du notebook Kaggle (GPU T4 x2, Internet activé).

## Utilisation

1. Copier les images reçues dans `data/raw/ACR5/` et renseigner `groupe` dans `config.yaml`.
   L'identifiant patiente est extrait du nom de fichier par `patient.regex` (`^(ACR\d+_\d+)_`).
2. Notebook `01` : exploration des données.
3. Annoter dans CVAT, installé en local, selon `docs/protocole_annotation.md`. Exporter en
   « Ultralytics YOLO Detection 1.0 » (dans `data/cvat_export/yolo/`) et en « CVAT for images 1.1 »
   (dans `data/cvat_export/native/`).
4. Notebook `02` : construit et valide la base `data/Groupe_XX_ACR5/`. Corriger dans CVAT tant qu'elle n'est pas valide.
5. Notebook `03` : séparation par patiente (`data/dataset_split/`).
6. Notebooks `04`, `05`, `06` : entraînements. Chaque run est enregistré dans MLflow et `results/experiments.csv`.
7. Notebook `07` : comparaison sur la validation, choix du modèle et du seuil, analyse des erreurs.
   Passer `EVALUER_TEST = True` une seule fois, à la fin, pour l'évaluation sur le test.

Suivi des expériences : `mlflow ui --backend-store-uri sqlite:///mlflow.db`, puis ouvrir http://localhost:5000.

Validation de la base en ligne de commande :

```bash
python scripts/validate_annotations.py --root data/Groupe_XX_ACR5 --patient-regex "^(ACR\d+_\d+)_"
```

## Application de démonstration

Placer les poids du modèle final dans `models/` :

```
models/
  final_model.pth           poids du modèle final (Faster R-CNN), environ 165 Mo
  final_model.json          description : modèle source, seuil de confiance, métriques validation et test
```

Les poids ne sont pas dans ce dépôt (taille et confidentialité). Ils sont fournis par lien Google Drive
privé avec le rendu. Lancer ensuite, depuis la racine du projet :

```bash
streamlit run app/app.py
```

L'application charge le modèle déjà entraîné, sans réentraînement. Elle permet de :

- charger une image IRM et afficher les boîtes prédites avec leur score de confiance ;
- régler le seuil de confiance (0,76 par défaut, choisi sur la validation) et le seuil de NMS ;
- comparer avec la vérité terrain si l'on fournit le fichier d'annotation YOLO (.txt) de l'image ;
- comparer plusieurs modèles sur la même image ;
- télécharger l'image annotée.

## Tester le code sans les vraies données

```bash
python tools/make_synthetic_data.py --out /tmp/demo
cp config.yaml /tmp/demo/ && export PROJECT_CONFIG=/tmp/demo/config.yaml
```

Réduire `epochs` et `imgsz` dans `/tmp/demo/config.yaml`, puis exécuter les notebooks.

## Confidentialité

- Aucune image, aucune annotation et aucun poids de modèle ne sont versionnés.
- Les sorties des notebooks (qui contiennent des images) sont retirées automatiquement avant chaque commit
  grâce à `nbstripout`.
- La base annotée complète est remise à l'enseignante par lien Google Drive privé, jamais sur GitHub.

## Livrables (rendu Google Classroom, 1er janvier 2027)

- Base annotée `data/Groupe_XX_ACR5/` complète (images, labels, export CVAT, superpositions, `data.yaml`,
  `annotations.csv`, README), script de validation et protocole d'annotation : lien Google Drive privé.
- Code source : ce dépôt.
- Rapport technique (PDF).
- Poids `final_model.pth` et `final_model.json` : lien Google Drive privé.
- Application fonctionnelle : démonstration lors de la soutenance.

## Outils et usage de l'IA générative

Outils open source : Ultralytics, PyTorch et torchvision, Albumentations, OpenCV, MLflow, Streamlit et CVAT.
Une IA générative (Claude, Anthropic) a servi d'assistant pour générer et relire une partie du code et
des notebooks. Le code a été exécuté, vérifié et compris par l'auteure. Les annotations et les choix
expérimentaux sont les siens.

## Références

- Ren, S., He, K., Girshick, R., Sun, J. (2015). Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. https://arxiv.org/abs/1506.01497
- Redmon, J., Divvala, S., Girshick, R., Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. https://arxiv.org/abs/1506.02640
- Gui, H. et al. (2024). Breast Tumor Detection and Diagnosis Using an Improved Faster R-CNN in DCE-MRI. Bioengineering, 11(12), 1217. https://doi.org/10.3390/bioengineering11121217
- Raimundo, J. N. C. et al. (2023). An Innovative Faster R-CNN-Based Framework for Breast Cancer Detection in MRI. Journal of Imaging, 9(9), 169. https://doi.org/10.3390/jimaging9090169
- Zhang, Y. et al. (2020). Automatic Detection and Segmentation of Breast Cancer on MRI Using Mask R-CNN Trained on Non-Fat-Sat Images and Tested on Fat-Sat Images. Academic Radiology. https://pmc.ncbi.nlm.nih.gov/articles/PMC8192591
- Ultralytics YOLO, documentation. https://docs.ultralytics.com/
- CVAT, documentation. https://docs.cvat.ai/
