"""Figures réutilisées dans les notebooks (courbes d'apprentissage, PR, seuils, galeries)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import draw_boxes, read_image
from .metrics import IOU_THRESHOLDS, pr_curve


def savefig(fig, path: Path | None):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")


def image_grid(paths, titles=None, ncols=4, size=3.2, boxes=None):
    n = len(paths)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size))
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if k < n:
            img = read_image(paths[k])
            if boxes is not None:
                img = draw_boxes(img, gt=boxes[k])
            ax.imshow(img)
            if titles:
                ax.set_title(titles[k], fontsize=8)
    fig.tight_layout()
    return fig


def plot_yolo_history(df: pd.DataFrame, title: str = ""):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for c, lab in [("train/box_loss", "train box"), ("train/cls_loss", "train cls"), ("train/dfl_loss", "train dfl"),
                   ("val/box_loss", "val box"), ("val/cls_loss", "val cls"), ("val/dfl_loss", "val dfl")]:
        if c in df:
            ax[0].plot(df["epoch"], df[c], ls="-" if c.startswith("train") else "--", label=lab)
    ax[0].set_title("Losses (train : trait plein, val : pointillés)")
    for c, lab in [("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]:
        ax[1].plot(df["epoch"], df[c], label=lab)
    ax[1].set_title("Precision / Recall (validation)")
    for c, lab in [("metrics/mAP50(B)", "mAP@50"), ("metrics/mAP50-95(B)", "mAP@50:95")]:
        ax[2].plot(df["epoch"], df[c], label=lab)
    ax[2].set_title("mAP (validation)")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_frcnn_history(df: pd.DataFrame, title: str = ""):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for c in ["loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"]:
        if c in df:
            ax[0].plot(df["epoch"], df[c], label=c)
    ax[0].set_title("Composantes de la loss (train)")
    ax[1].plot(df["epoch"], df["loss"], label="train")
    ax[1].plot(df["epoch"], df["val_loss"], "--", label="validation")
    ax[1].set_title("Loss totale")
    ax[2].plot(df["epoch"], df["val_mAP50"], label="mAP@50")
    ax[2].plot(df["epoch"], df["val_mAP50_95"], label="mAP@50:95")
    ax[2].set_title("mAP (validation)")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_pr_curves(records_by_model: dict, iou_thr: float = 0.5):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, recs in records_by_model.items():
        r, p, _, _ = pr_curve(recs, iou_thr)
        if len(r):
            p = np.maximum.accumulate(p[::-1])[::-1]
            ax.plot(np.r_[0, r], np.r_[1, p], label=name)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title=f"Courbes précision-rappel (IoU = {iou_thr})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return fig


def plot_conf_sweeps(sweeps: dict):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for name, df in sweeps.items():
        for a, col in zip(ax, ["precision", "recall", "f1"]):
            a.plot(df["conf"], df[col], label=name)
            a.set(title=f"{col} selon le seuil de confiance", xlabel="seuil de confiance", ylim=(0, 1.02))
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_ap_vs_iou(metrics_by_model: dict):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, m in metrics_by_model.items():
        ax.plot(IOU_THRESHOLDS, [m["ap_par_seuil_iou"][f"AP@{t:.2f}"] for t in IOU_THRESHOLDS], "o-", label=name)
    ax.set(xlabel="seuil d'IoU", ylabel="AP", title="AP selon l'exigence de localisation", ylim=(0, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return fig


def gallery(records: list[dict], names: list[str], conf: float, ncols: int = 4, size: float = 3.6, title: str = ""):
    """Vert = vérité terrain, rouge = prédictions au-dessus du seuil."""
    by_name = {r["name"]: r for r in records}
    names = [n for n in names if n in by_name]
    if not names:
        print("(aucune image à afficher)")
        return None
    ncols = min(ncols, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(max(ncols, 2) * size, nrows * size + 0.6))
    for k, ax in enumerate(np.atleast_1d(axes).ravel()):
        ax.axis("off")
        if k >= len(names):
            continue
        r = by_name[names[k]]
        keep = r["scores"] >= conf
        ax.imshow(draw_boxes(read_image(r["path"]), gt=r["gt"], pred=r["boxes"][keep], scores=r["scores"][keep]))
        ax.set_title(f"{r['name']}\nGT={len(r['gt'])} préd={int(keep.sum())}", fontsize=8)
    fig.suptitle(title + "  (vert = vérité terrain, rouge = prédiction)")
    fig.tight_layout()
    return fig
