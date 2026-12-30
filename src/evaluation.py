"""Évaluation d'un modèle entraîné sur un split, avec le protocole commun de metrics.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import evaluate
from .predictors import Detector, collect_records


def _to_jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def evaluate_on_split(weights: Path, split: str, cfg: dict, conf: float | None = None,
                      nms_iou: float | None = None, save_as: str | None = None, detector: Detector | None = None):
    """Prédit toutes les images du split puis calcule les métriques.
    Renvoie (métriques, records, detector)."""
    ev = cfg["evaluation"]
    conf = ev["conf_threshold"] if conf is None else conf
    nms_iou = ev["nms_iou"] if nms_iou is None else nms_iou
    detector = detector or Detector(weights)
    t0 = time.time()
    records = collect_records(detector, Path(cfg["paths"]["split_root"]) / split, conf=0.001,
                              nms_iou=nms_iou, max_det=ev["max_det"])
    dt = (time.time() - t0) / max(len(records), 1)
    m = evaluate(records, conf=conf, iou_thr=ev["iou_match"])
    m.update({"modele": Path(weights).stem, "type": detector.kind, "split": split, "n_images": len(records),
              "nms_iou": nms_iou, "temps_par_image_ms": round(dt * 1000, 1),
              "taille_modele_Mo": round(Path(weights).stat().st_size / 2**20, 1)})
    if save_as:
        out = Path(cfg["paths"]["results"]) / "metrics" / f"{save_as}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(m, indent=2, ensure_ascii=False, default=_to_jsonable), encoding="utf-8")
    return m, records, detector


MAIN_COLS = ["modele", "type", "split", "precision", "recall", "f1", "iou_moyen_tp", "mAP50", "mAP75",
             "mAP50_95", "TP", "FP", "FN", "FP_localisation", "FP_doublon", "FP_fond",
             "conf_threshold", "temps_par_image_ms", "taille_modele_Mo"]


def metrics_table(metrics_list: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(metrics_list)
    return df[[c for c in MAIN_COLS if c in df.columns]]
