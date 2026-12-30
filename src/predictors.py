"""Interface unique de prédiction pour YOLO (.pt Ultralytics) et Faster R-CNN (.pth du projet).
Utilisée par l'évaluation (notebook 07) ET par l'application, pour que les résultats
affichés soient produits exactement de la même façon que ceux du rapport."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .common import list_images, load_gt_xyxy, read_image


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Detector:
    def __init__(self, weights: str | Path, device: torch.device | None = None, imgsz: int | None = None):
        self.weights = Path(weights)
        self.device = device or default_device()
        if self.weights.suffix == ".pt":
            from ultralytics import YOLO
            self.kind = "yolo"
            self.model = YOLO(str(self.weights))
            train_args = (getattr(self.model, "ckpt", None) or {}).get("train_args", {}) or {}
            self.imgsz = imgsz or int(train_args.get("imgsz", 640))
            self.name = f"YOLO ({self.weights.parent.parent.name if self.weights.parent.name == 'weights' else self.weights.stem})"
        elif self.weights.suffix == ".pth":
            from .frcnn import load_checkpoint
            self.kind = "frcnn"
            self.model, self.ckpt = load_checkpoint(self.weights, self.device)
            self.imgsz = self.ckpt["min_size"]
            self.name = f"Faster R-CNN ({self.ckpt['arch']})"
        else:
            raise ValueError("Poids attendus : .pt (YOLO) ou .pth (Faster R-CNN du projet)")

    def predict(self, img_rgb: np.ndarray, conf: float = 0.001, nms_iou: float = 0.5, max_det: int = 100):
        """Renvoie (boxes xyxy en pixels (N,4), scores (N,)) pour une image RGB uint8."""
        if self.kind == "yolo":
            res = self.model.predict(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), conf=conf, iou=nms_iou,
                                     imgsz=self.imgsz, max_det=max_det, verbose=False,
                                     device=0 if self.device.type == "cuda" else "cpu")[0]
            return res.boxes.xyxy.cpu().numpy().reshape(-1, 4), res.boxes.conf.cpu().numpy().reshape(-1)
        from .frcnn import predict_images
        return predict_images(self.model, [img_rgb], self.device, conf, nms_iou, max_det)[0]


def collect_records(detector: Detector, split_dir: Path, conf: float = 0.001, nms_iou: float = 0.5,
                    max_det: int = 100) -> list[dict]:
    """Prédictions brutes (seuil très bas) + vérité terrain pour chaque image d'un split.
    Le seuil bas est nécessaire au calcul de la courbe précision-rappel et du mAP ;
    le seuil de fonctionnement est appliqué ensuite par metrics.py."""
    split_dir = Path(split_dir)
    records = []
    for path in list_images(split_dir / "images"):
        img = read_image(path)
        h, w = img.shape[:2]
        boxes, scores = detector.predict(img, conf, nms_iou, max_det)
        records.append({"name": path.name, "path": str(path), "width": w, "height": h,
                        "gt": load_gt_xyxy(split_dir / "labels" / f"{path.stem}.txt", w, h),
                        "boxes": boxes, "scores": scores})
    return records
