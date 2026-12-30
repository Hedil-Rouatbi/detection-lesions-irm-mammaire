# Protocole d'annotation — détection des lésions sur IRM mammaire

> Document à compléter avec les consignes de l'enseignante **avant** de commencer l'annotation,
> puis à joindre à la base annotée et au rapport. Les passages entre crochets [ ] sont à remplir.

## 1. Cadre
- **Lot annoté** : [Groupe_XX], catégorie [ACR3 / ACR4 / ACR5], [N] images, [N] patients.
- **Annotateur(s)** : [nom], formation préalable : tutoriels CVAT, vidéos d'IRM mammaire et BI-RADS.
- **Outil** : CVAT Community [version], installé **en local** (Docker). Aucune image envoyée sur une
  plateforme en ligne.
- **Statut** : références pédagogiques candidates, **non validées par un radiologue**. La catégorie
  ACR du lot n'est jamais utilisée pour déduire la présence ou la position d'une lésion.

## 2. Ce qui est annoté
- **Classe unique** : `lesion` (identifiant 0).
- **Une boîte par lésion** identifiable selon les consignes : [décrire les critères donnés : prise de
  contraste focale, masse, rehaussement non-masse si demandé, etc.].
- **Ne sont pas annotés** : [vaisseaux, ganglions axillaires, rehaussement de fond du parenchyme,
  artefacts, mamelon, … selon les consignes].

## 3. Comment tracer la boîte
- Outil **Rectangle** de CVAT, boîte **la plus ajustée possible** : les bords touchent les limites
  visibles de la lésion, sans marge volontaire.
- Limites floues : la boîte englobe [la zone de rehaussement nette / toute la zone anormale].
- Lésions **contiguës** : [une boîte par lésion distincte / une boîte commune si indissociables].
- Lésion **coupée par le bord** de l'image : boîte limitée à la partie visible.
- Lésion visible sur **plusieurs coupes** : chaque coupe est annotée indépendamment, uniquement si la
  lésion y est identifiable.

## 4. Images sans lésion
- Aucune boîte n'est tracée ; l'image est conservée et reçoit un fichier `.txt` **vide**
  (convention vérifiée par le script de validation).

## 5. Cas ambigus
- Décision par défaut : [ne pas annoter / annoter et marquer].
- Chaque cas ambigu est noté dans le tableau ci-dessous (également utile pour l'analyse des erreurs).

| Image | Doute | Décision |
|---|---|---|
| [P012_slice04.png] | [rehaussement diffus, lésion ou parenchyme ?] | [non annoté] |

## 6. Contrôle qualité
1. Relecture complète de toutes les images dans CVAT après la première passe.
2. Exports : *Ultralytics YOLO Detection 1.0* et *CVAT for images 1.1* (export natif reprenable).
3. Script automatique : `python scripts/validate_annotations.py --root data/Groupe_XX_ACR5`
   (correspondance image/label, classes, coordonnées, limites, doublons, boîtes anormalement petites ou grandes).
4. Relecture visuelle des superpositions `overlays/`, en priorité celles signalées par un avertissement.
5. Corrections dans CVAT, ré-export, nouvelle validation jusqu'à « BASE VALIDE ».

## 7. Format livré
```
Groupe_XX_ACR/
  images/            images originales attribuées
  labels/            un .txt YOLO par image : "0 x_center y_center width height" (normalisés 0-1)
  cvat_annotations/  export natif CVAT
  overlays/          images + boîtes (vert)
  data.yaml          classes
  annotations.csv    image, label, patient, dimensions, nombre de boîtes, statut du contrôle
  README.md          description + ce protocole
```
