"""Faster R-CNN (torchvision) : jeu de données YOLO, augmentations, entraînement, sauvegarde.

Faster R-CNN est un détecteur À DEUX ÉTAPES :
  1. un Region Proposal Network (RPN) propose des régions candidates sur la carte de
     caractéristiques du backbone (ResNet-50 + FPN) ;
  2. une tête RoI classe chaque région (lesion / fond) et affine sa boîte.
YOLO, lui, prédit boîtes et classes en UNE SEULE passe dense sur une grille.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import albumentations as A
import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .common import list_images, load_gt_xyxy, read_image


# ----------------------------------------------------------------- données
def build_transforms(aug: dict | None, train: bool):
    """Augmentations appliquées de façon cohérente à l'image ET aux boîtes."""
    if not train or not aug:
        return None
    t = [
        A.HorizontalFlip(p=aug.get("hflip", 0.5)),
        A.Affine(scale=tuple(aug.get("scale", [0.9, 1.1])),
                 translate_percent=(-aug.get("translate", 0.05), aug.get("translate", 0.05)),
                 rotate=(-aug.get("rotate", 10), aug.get("rotate", 10)), p=aug.get("affine_p", 0.5)),
        A.RandomBrightnessContrast(0.2, 0.2, p=aug.get("brightness_contrast_p", 0.5)),
    ]
    return A.Compose(t, bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"],
                                                 min_visibility=0.3, clip=True))


class YoloDetectionDataset(Dataset):
    """Lit images/ + labels/ au format YOLO et renvoie le format attendu par torchvision :
    image tensor float [0,1] (3,H,W) et cible {"boxes" (N,4) xyxy pixels, "labels" (N,)}.
    Classe 0 YOLO (« lesion ») -> label 1 (0 = fond, réservé par torchvision)."""

    def __init__(self, split_dir: Path, transforms=None):
        self.images = list_images(Path(split_dir) / "images")
        self.labels_dir = Path(split_dir) / "labels"
        self.transforms = transforms

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        img = read_image(path)
        h, w = img.shape[:2]
        boxes = load_gt_xyxy(self.labels_dir / f"{path.stem}.txt", w, h)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        labels = np.ones(len(boxes), dtype=np.int64)
        if self.transforms is not None:
            out = self.transforms(image=img, bboxes=boxes.tolist(), labels=labels.tolist())
            img = out["image"]
            boxes = np.asarray(out["bboxes"], dtype=np.float32).reshape(-1, 4)
            labels = np.asarray(out["labels"], dtype=np.int64)
        keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
        boxes, labels = boxes[keep], labels[keep]
        tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.as_tensor(labels, dtype=torch.int64),
                  "image_id": torch.tensor(idx)}
        return tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------- modèle
def build_model(arch: str = "resnet50_fpn_v2", num_classes: int = 2, pretrained: bool = True,
                trainable_backbone_layers: int = 3, min_size: int = 640, max_size: int = 640):
    """Faster R-CNN préentraîné COCO dont la tête de classification est remplacée
    pour 2 classes (fond + lesion)."""
    builders = {
        "resnet50_fpn_v2": torchvision.models.detection.fasterrcnn_resnet50_fpn_v2,
        "resnet50_fpn": torchvision.models.detection.fasterrcnn_resnet50_fpn,
        "mobilenet_v3_large_fpn": torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn,
    }
    model = builders[arch](weights="DEFAULT" if pretrained else None,
                           weights_backbone=None,
                           trainable_backbone_layers=trainable_backbone_layers if pretrained else None,
                           min_size=min_size, max_size=max_size)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def _bn_eval(model):
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.SyncBatchNorm)):
            m.eval()


def train_one_epoch(model, loader, optimizer, device, scaler=None, warmup_iters: int = 0, epoch: int = 0):
    model.train()
    totals, n = {}, 0
    for it, (images, targets) in enumerate(loader):
        if epoch == 0 and warmup_iters and it < warmup_iters:      # warm-up linéaire du LR
            for g in optimizer.param_groups:
                base = g.setdefault("initial_lr", g["lr"])
                g["lr"] = base * (it + 1) / warmup_iters
        images = [i.to(device) for i in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"Loss non finie : {losses}")
        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v.item()
        totals["loss"] = totals.get("loss", 0.0) + loss.item()
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def compute_val_loss(model, loader, device) -> float:
    """Loss sur la validation : torchvision ne renvoie les pertes qu'en mode train, on
    passe donc en train() en figeant les BatchNorm (pas de mise à jour des statistiques)."""
    model.train()
    _bn_eval(model)
    total, n = 0.0, 0
    for images, targets in loader:
        images = [i.to(device) for i in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        total += sum(model(images, targets).values()).item()
        n += 1
    model.eval()
    return total / max(n, 1)


@torch.no_grad()
def predict_images(model, images_rgb: list[np.ndarray], device, conf: float = 0.001,
                   nms_iou: float = 0.5, max_det: int = 100):
    model.eval()
    model.roi_heads.score_thresh = conf
    model.roi_heads.nms_thresh = nms_iou
    model.roi_heads.detections_per_img = max_det
    tensors = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div(255).to(device)
               for im in images_rgb]
    outs = model(tensors)
    return [(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy()) for o in outs]


def save_checkpoint(path: Path, model, cfg: dict, extra: dict | None = None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"framework": "torchvision_fasterrcnn", "arch": cfg["arch"],
                "min_size": cfg["min_size"], "max_size": cfg["max_size"],
                "num_classes": 2, "class_names": ["__background__", "lesion"],
                "state_dict": model.state_dict(), "config": cfg, "extra": extra or {},
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}, path)


def load_checkpoint(path: Path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"], ckpt["num_classes"], pretrained=False,
                        min_size=ckpt["min_size"], max_size=ckpt["max_size"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
