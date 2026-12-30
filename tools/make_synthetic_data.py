#!/usr/bin/env python3
"""UNIQUEMENT POUR TESTER LE CODE : génère de fausses « IRM » et un faux export CVAT.

Ces images n'ont rien de médical (bruit + ellipses claires). Elles servent à vérifier
que tous les notebooks s'exécutent de bout en bout avant de recevoir les vraies données.
Aucun résultat obtenu sur ces données ne doit figurer dans le rapport.

    python tools/make_synthetic_data.py --out /tmp/demo_projet
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def fake_mri(rng, W=384, H=320):
    img = np.zeros((H, W), np.float32)
    for cx in (W * 0.28, W * 0.72):                     # deux « seins »
        cv2.ellipse(img, (int(cx), int(H * 0.55)), (int(W * 0.22), int(H * 0.38)), 0, 180, 360, 0.35, -1)
    img = cv2.GaussianBlur(img + rng.normal(0, 0.06, img.shape).astype(np.float32), (0, 0), 3)
    boxes = []
    for _ in range(rng.choice([0, 1, 1, 2], p=[0.3, 0.4, 0.2, 0.1])):
        r = rng.integers(7, 22)
        cx = int(rng.choice([W * 0.28, W * 0.72]) + rng.integers(-50, 50))
        cy = int(rng.integers(H * 0.3, H * 0.75))
        blob = np.zeros_like(img)
        cv2.circle(blob, (cx, cy), int(r), 0.55, -1)
        img += cv2.GaussianBlur(blob, (0, 0), 2)
        boxes.append((max(cx - r - 2, 0), max(cy - r - 2, 0), min(cx + r + 2, W - 1), min(cy + r + 2, H - 1)))
    img = np.clip(img + rng.normal(0, 0.03, img.shape), 0, 1)
    return (img * 255).astype(np.uint8), boxes, W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="racine du projet de test")
    ap.add_argument("--patients", type=int, default=24)
    ap.add_argument("--slices", type=int, default=4)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    root = Path(a.out)
    raw = root / "data/raw/ACR5"
    exp = root / "data/cvat_export/yolo"
    for d in (raw, exp / "images/train", exp / "labels/train", root / "data/cvat_export/native"):
        d.mkdir(parents=True, exist_ok=True)
    for p in range(1, a.patients + 1):
        for s in range(1, a.slices + 1):
            name = f"P{p:03d}_slice{s:02d}"
            img, boxes, W, H = fake_mri(rng)
            cv2.imwrite(str(raw / f"{name}.png"), img)
            shutil.copy(raw / f"{name}.png", exp / "images/train" / f"{name}.png")
            lines = [f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                     for x1, y1, x2, y2 in boxes]
            if lines or rng.random() < 0.5:   # certaines images vides n'ont pas de .txt (cas à gérer)
                (exp / "labels/train" / f"{name}.txt").write_text("\n".join(lines))
    (exp / "data.yaml").write_text("names:\n  0: lesion\npath: .\ntrain: train.txt\n")
    (root / "data/cvat_export/native/annotations.xml").write_text("<annotations><!-- factice --></annotations>")
    print("Données factices écrites dans", root / "data")


if __name__ == "__main__":
    main()
