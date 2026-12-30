"""Contrôle qualité automatique de la base annotée (partie A.5 du cahier des charges).

Vérifications effectuées sur Groupe_XX_ACR/images + labels :
  1. chaque image a un fichier label, et chaque label a son image (pas d'orphelin) ;
  2. chaque image est lisible (non corrompue) ;
  3. chaque ligne YOLO a 5 champs numériques, une classe valide ;
  4. coordonnées normalisées dans [0, 1], largeur et hauteur strictement positives ;
  5. la boîte ne dépasse pas les limites de l'image ;
  6. avertissements : boîtes minuscules, boîtes géantes, doublons (IoU > 0.9) ;
  7. inventaire des images sans lésion (fichier .txt vide = convention du projet).
Produit annotations.csv, validation_report.json et les superpositions de contrôle.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (PatientResolver, draw_boxes, list_images, load_gt_xyxy, parse_yolo_file,
                     read_image, save_rgb, image_info)
from .metrics import box_iou

TOL = 1e-6


def validate_dataset(gt_root: Path, n_classes: int = 1, patient: PatientResolver | None = None,
                     min_box_px: float = 4.0, max_box_frac: float = 0.5,
                     write_overlays: bool = True) -> tuple[pd.DataFrame, dict]:
    gt_root = Path(gt_root)
    img_dir, lbl_dir = gt_root / "images", gt_root / "labels"
    patient = patient or PatientResolver()
    images = list_images(img_dir)
    img_stems = {p.stem for p in images}
    label_files = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
    orphans = [p.name for p in label_files if p.stem not in img_stems]

    rows = []
    for path in images:
        errors, warnings = [], []
        lbl = lbl_dir / f"{path.stem}.txt"
        info = image_info(path)
        if not info["lisible"]:
            rows.append({"image": path.name, "label": lbl.name, "patient_id": patient(path),
                         "statut": "ERREUR", "problemes": "image illisible ou corrompue", "n_boxes": 0})
            continue
        W, H = info["largeur"], info["hauteur"]
        n_boxes = 0
        if not lbl.exists():
            errors.append("fichier label manquant")
        else:
            boxes, fmt_err = parse_yolo_file(lbl)
            errors += fmt_err
            n_boxes = len(boxes)
            for k, (c, xc, yc, w, h) in enumerate(boxes, start=1):
                if not 0 <= c < n_classes:
                    errors.append(f"boîte {k} : classe {c} invalide (attendu 0..{n_classes - 1})")
                if not all(-TOL <= v <= 1 + TOL for v in (xc, yc, w, h)):
                    errors.append(f"boîte {k} : coordonnée hors [0,1]")
                if w <= 0 or h <= 0:
                    errors.append(f"boîte {k} : largeur/hauteur non positive")
                if xc - w / 2 < -TOL or yc - h / 2 < -TOL or xc + w / 2 > 1 + TOL or yc + h / 2 > 1 + TOL:
                    errors.append(f"boîte {k} : dépasse les limites de l'image")
                if 0 < w * W < min_box_px or 0 < h * H < min_box_px:
                    warnings.append(f"boîte {k} : très petite ({w * W:.0f}x{h * H:.0f} px)")
                if w * h > max_box_frac:
                    warnings.append(f"boîte {k} : couvre {w * h:.0%} de l'image")
            gt = load_gt_xyxy(lbl, W, H)
            if len(gt) > 1:
                iou = box_iou(gt, gt)
                np.fill_diagonal(iou, 0)
                if (iou > 0.9).any():
                    warnings.append("boîtes en double probable (IoU > 0.9)")
            if write_overlays:
                save_rgb(gt_root / "overlays" / f"{path.stem}.png",
                         draw_boxes(read_image(path), gt=gt, label_gt=True))
        statut = "ERREUR" if errors else ("AVERTISSEMENT" if warnings else "OK")
        rows.append({"image": path.name, "label": lbl.name if lbl.exists() else "",
                     "patient_id": patient(path), "largeur": W, "hauteur": H, "dtype": info["dtype"],
                     "n_boxes": n_boxes, "sans_lesion": lbl.exists() and n_boxes == 0 and not errors,
                     "statut": statut, "problemes": " | ".join(errors + warnings)})

    df = pd.DataFrame(rows)
    report = {
        "dossier": str(gt_root), "n_images": len(images), "n_labels": len(label_files),
        "n_patients": int(df["patient_id"].nunique()) if len(df) else 0,
        "n_boxes": int(df["n_boxes"].sum()) if len(df) else 0,
        "n_images_sans_lesion": int(df.get("sans_lesion", pd.Series(dtype=bool)).fillna(False).sum()),
        "n_ok": int((df["statut"] == "OK").sum()) if len(df) else 0,
        "n_avertissements": int((df["statut"] == "AVERTISSEMENT").sum()) if len(df) else 0,
        "n_erreurs": int((df["statut"] == "ERREUR").sum()) if len(df) else 0,
        "labels_orphelins": orphans,
    }
    report["valide"] = report["n_erreurs"] == 0 and not orphans and len(images) > 0
    df.to_csv(gt_root / "annotations.csv", index=False)
    (gt_root / "validation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    return df, report
