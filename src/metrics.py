"""Protocole d'évaluation commun à YOLO et Faster R-CNN.

On n'utilise PAS les métriques internes de chaque framework pour comparer les modèles :
elles ne sont pas calculées de la même façon. Les deux détecteurs produisent des
prédictions brutes (boîtes + scores), puis ce module calcule toutes les métriques avec
exactement les mêmes règles :

* Appariement : les prédictions d'une image sont triées par score décroissant ; chacune est
  associée à la boîte vérité terrain (GT) non encore utilisée de plus grand IoU. Si cet
  IoU >= seuil, c'est un vrai positif (TP), sinon un faux positif (FP). Une GT jamais
  associée est un faux négatif (FN).
* AP : aire sous la courbe précision-rappel, interpolation 101 points (convention COCO).
  Une seule classe « lesion » => mAP = AP.
* mAP@50 : AP au seuil IoU 0.50 ; mAP@50:95 : moyenne des AP aux seuils 0.50, 0.55, ..., 0.95.
* Precision / Recall / F1 / IoU moyen : calculés au point de fonctionnement (seuil de
  confiance fixé sur la validation).

Un « record » = un dict par image : {"name", "gt": (N,4), "boxes": (M,4), "scores": (M,)}
en pixels, format xyxy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrice IoU (len(a), len(b)) entre boîtes xyxy."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def match_image(boxes, scores, gt, iou_thr: float):
    """Appariement glouton d'une image.
    Renvoie : tp (bool par prédiction, ordre d'origine), iou_tp (IoU de chaque TP, sinon nan),
    gt_matched (bool par GT), best_iou (IoU max de chaque prédiction avec une GT quelconque)."""
    boxes = np.asarray(boxes).reshape(-1, 4)
    scores = np.asarray(scores).reshape(-1)
    gt = np.asarray(gt).reshape(-1, 4)
    tp = np.zeros(len(boxes), dtype=bool)
    iou_tp = np.full(len(boxes), np.nan)
    gt_matched = np.zeros(len(gt), dtype=bool)
    ious = box_iou(boxes, gt)
    best_iou = ious.max(axis=1) if len(gt) else np.zeros(len(boxes))
    for i in np.argsort(-scores, kind="stable"):
        if len(gt) == 0:
            break
        cand = np.where(~gt_matched, ious[i], -1.0)
        j = int(np.argmax(cand))
        if cand[j] >= iou_thr:
            tp[i] = True
            iou_tp[i] = cand[j]
            gt_matched[j] = True
    return tp, iou_tp, gt_matched, best_iou


def _filter(rec, conf):
    keep = np.asarray(rec["scores"]) >= conf
    return np.asarray(rec["boxes"]).reshape(-1, 4)[keep], np.asarray(rec["scores"])[keep]


def pr_curve(records, iou_thr: float = 0.5):
    """Courbe précision-rappel en balayant tous les scores. Renvoie (recall, precision, scores, n_gt)."""
    all_scores, all_tp, n_gt = [], [], 0
    for r in records:
        tp, *_ = match_image(r["boxes"], r["scores"], r["gt"], iou_thr)
        all_scores.append(np.asarray(r["scores"]).reshape(-1))
        all_tp.append(tp)
        n_gt += len(np.asarray(r["gt"]).reshape(-1, 4))
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    tps = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    tps, scores = tps[order], scores[order]
    ctp = np.cumsum(tps)
    cfp = np.cumsum(~tps)
    recall = ctp / max(n_gt, 1)
    precision = ctp / np.maximum(ctp + cfp, 1)
    return recall, precision, scores, n_gt


def average_precision(records, iou_thr: float = 0.5) -> float:
    """AP par interpolation 101 points (COCO). nan s'il n'y a aucune GT."""
    recall, precision, _, n_gt = pr_curve(records, iou_thr)
    if n_gt == 0:
        return float("nan")
    if len(recall) == 0:
        return 0.0
    # enveloppe : précision rendue décroissante de droite à gauche
    prec = np.maximum.accumulate(precision[::-1])[::-1]
    ap = 0.0
    for r in np.linspace(0, 1, 101):
        idx = np.searchsorted(recall, r, side="left")
        ap += prec[idx] if idx < len(prec) else 0.0
    return float(ap / 101)


def operating_point(records, conf: float = 0.25, iou_thr: float = 0.5) -> dict:
    """Métriques au seuil de confiance choisi + décomposition des erreurs."""
    TP = FP = FN = 0
    fp_loc = fp_dup = fp_bg = 0
    ious = []
    img_pos = img_pos_detected = img_neg = img_neg_clean = 0
    for r in records:
        b, s = _filter(r, conf)
        gt = np.asarray(r["gt"]).reshape(-1, 4)
        tp, iou_tp, gt_m, best = match_image(b, s, gt, iou_thr)
        TP += int(tp.sum())
        FN += int((~gt_m).sum())
        ious.extend(iou_tp[tp].tolist())
        for k in np.where(~tp)[0]:
            FP += 1
            if best[k] >= iou_thr:
                fp_dup += 1        # recouvre une GT déjà détectée : doublon
            elif best[k] >= 0.1:
                fp_loc += 1        # touche une lésion mais mal localisée
            else:
                fp_bg += 1         # fausse alarme sur du tissu sans lésion
        if len(gt):
            img_pos += 1
            img_pos_detected += int(tp.any())
        else:
            img_neg += 1
            img_neg_clean += int(len(b) == 0)
    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else float("nan")
    F1 = 2 * P * R / (P + R) if (P + R) and not np.isnan(R) else 0.0
    return {
        "precision": P, "recall": R, "f1": F1,
        "iou_moyen_tp": float(np.mean(ious)) if ious else float("nan"),
        "TP": TP, "FP": FP, "FN": FN,
        "FP_localisation": fp_loc, "FP_doublon": fp_dup, "FP_fond": fp_bg,
        "images_avec_lesion": img_pos, "images_avec_lesion_detectee": img_pos_detected,
        "images_sans_lesion": img_neg, "images_sans_lesion_sans_fausse_alarme": img_neg_clean,
    }


def evaluate(records, conf: float = 0.25, iou_thr: float = 0.5) -> dict:
    """Toutes les métriques demandées par le cahier des charges."""
    aps = {f"AP@{t:.2f}": average_precision(records, t) for t in IOU_THRESHOLDS}
    out = {"mAP50": aps["AP@0.50"], "mAP50_95": float(np.nanmean(list(aps.values()))),
           "mAP75": aps["AP@0.75"], "conf_threshold": conf, "iou_match": iou_thr}
    out.update(operating_point(records, conf, iou_thr))
    out["ap_par_seuil_iou"] = aps
    return out


def conf_sweep(records, iou_thr: float = 0.5, thresholds=None) -> pd.DataFrame:
    """Effet du seuil de confiance sur P, R, F1."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2) if thresholds is None else thresholds
    rows = []
    for c in thresholds:
        m = operating_point(records, float(c), iou_thr)
        rows.append({"conf": float(c), "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "FP": m["FP"], "FN": m["FN"]})
    return pd.DataFrame(rows)


def best_conf_threshold(records, iou_thr: float = 0.5) -> float:
    """Seuil qui maximise le F1 (à choisir sur la VALIDATION, jamais sur le test)."""
    df = conf_sweep(records, iou_thr, np.round(np.arange(0.05, 0.96, 0.01), 2))
    return float(df.loc[df["f1"].idxmax(), "conf"])


def per_image_table(records, conf: float = 0.25, iou_thr: float = 0.5) -> pd.DataFrame:
    rows = []
    for r in records:
        b, s = _filter(r, conf)
        gt = np.asarray(r["gt"]).reshape(-1, 4)
        tp, iou_tp, gt_m, _ = match_image(b, s, gt, iou_thr)
        rows.append({"image": r["name"], "n_gt": len(gt), "n_pred": len(b), "TP": int(tp.sum()),
                     "FP": int((~tp).sum()), "FN": int((~gt_m).sum()),
                     "iou_moyen": float(np.nanmean(iou_tp)) if tp.any() else np.nan,
                     "score_max": float(s.max()) if len(s) else 0.0})
    return pd.DataFrame(rows)


def recall_by_size(records, conf: float = 0.25, iou_thr: float = 0.5, n_bins: int = 3) -> pd.DataFrame:
    """Rappel selon la taille des lésions (racine de l'aire de la boîte, en pixels)."""
    sizes, found = [], []
    for r in records:
        b, s = _filter(r, conf)
        gt = np.asarray(r["gt"]).reshape(-1, 4)
        if not len(gt):
            continue
        _, _, gt_m, _ = match_image(b, s, gt, iou_thr)
        sizes.extend(np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])).tolist())
        found.extend(gt_m.tolist())
    if not sizes:
        return pd.DataFrame(columns=["taille", "n_lesions", "recall"])
    df = pd.DataFrame({"taille_px": sizes, "detectee": found})
    df["taille"] = pd.qcut(df["taille_px"], q=min(n_bins, df["taille_px"].nunique()), duplicates="drop")
    return (df.groupby("taille", observed=True)
              .agg(n_lesions=("detectee", "size"), recall=("detectee", "mean")).reset_index())
