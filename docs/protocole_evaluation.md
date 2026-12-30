# Protocole d'évaluation

Implémentation : `src/metrics.py`. Toutes les approches (YOLO, Faster R-CNN, amélioration) sont évaluées
par ce même code, à partir de leurs prédictions brutes. Les métriques internes des frameworks ne servent
qu'au suivi pendant l'entraînement. Le calcul du mAP a été vérifié identique à `pycocotools`
(mAP@50, mAP@75 et mAP@50:95) sur un jeu de prédictions de test.

## Données
- **Validation** : sélection des hyperparamètres, du modèle final et du seuil de confiance.
- **Test** : patients jamais vus, utilisé **une seule fois** pour le modèle final figé
  (notebook 07, `EVALUER_TEST = True`).
- Séparation par patient (aucun patient dans deux ensembles), stratifiée selon la présence de lésions.

## Prédictions
- Seuil de confiance très bas (0.001) pour tracer la courbe précision-rappel et calculer l'AP.
- NMS à IoU 0.5 (étudiée à 0.3 / 0.5 / 0.7 dans le notebook 07), 100 détections maximum par image.

## Appariement prédiction ↔ vérité terrain (par image)
Prédictions triées par score décroissant ; chacune est associée à la boîte de vérité terrain non encore
utilisée avec laquelle elle a le plus grand IoU. Si cet IoU ≥ seuil (0.5 par défaut) : vrai positif (TP).
Sinon : faux positif (FP). Toute boîte de vérité terrain non associée : faux négatif (FN).

## Métriques
| Métrique | Définition |
|---|---|
| IoU | aire(intersection) / aire(union) de deux boîtes |
| Precision | TP / (TP + FP), au seuil de confiance de fonctionnement |
| Recall | TP / (TP + FN), au seuil de confiance de fonctionnement |
| F1 | moyenne harmonique de Precision et Recall |
| IoU moyen | moyenne des IoU des vrais positifs (qualité de localisation) |
| AP@t | aire sous la courbe précision-rappel à l'IoU t, interpolation 101 points (COCO) |
| mAP@50 | AP@0.50 (une seule classe : mAP = AP) |
| mAP@50:95 | moyenne des AP pour t = 0.50, 0.55, …, 0.95 |

## Décomposition des erreurs
- **FP localisation** : prédiction qui recouvre une lésion avec 0.1 ≤ IoU < 0.5 (lésion trouvée mais boîte mal placée).
- **FP doublon** : IoU ≥ 0.5 avec une lésion déjà détectée par une prédiction de meilleur score.
- **FP fond** : IoU < 0.1 avec toute lésion (fausse alarme).
- **FN** : lésion annotée non détectée ; analysée selon la taille de la lésion.
- Niveau image : images avec lésion où au moins une lésion est détectée ; images sans lésion sans fausse alarme.

## Règles de sélection (fixées avant de voir le test)
1. Modèle final = meilleur **mAP@50:95 de validation** ; si l'écart est < 0.01, le plus rapide.
2. Seuil de confiance = celui qui **maximise le F1 sur la validation**.
3. Le test est évalué une fois, avec ce modèle et ce seuil, sans modification ultérieure.
