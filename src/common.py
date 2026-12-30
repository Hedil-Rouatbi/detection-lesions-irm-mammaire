"""Fonctions partagées par tous les notebooks, le script de validation et l'application.

Les conventions du projet sont définies ici, à un seul endroit :
  * une image et son label portent le même nom : images/X.png <-> labels/X.txt ;
  * label YOLO : une ligne par boîte « class_id x_center y_center width height » (normalisés 0-1) ;
  * image sans lésion = fichier .txt VIDE (présent mais sans ligne) ;
  * identifiant patient extrait du nom de fichier (regex) ou d'un CSV de correspondance.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- configuration
def load_config(path: str | os.PathLike | None = None) -> dict:
    """Charge config.yaml (ou le fichier indiqué par la variable PROJECT_CONFIG) et
    convertit les chemins relatifs en chemins absolus depuis la racine du projet."""
    path = Path(path or os.environ.get("PROJECT_CONFIG", PROJECT_ROOT / "config.yaml"))
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.resolve().parent
    cfg["root"] = root
    cfg["paths"] = {k: (root / v).resolve() for k, v in cfg["paths"].items()}
    return cfg


def _dir_with_most_images(folder: Path) -> tuple[Path | None, int]:
    """Dossier (folder ou un de ses sous-dossiers) contenant le plus d'images."""
    counts: dict[Path, int] = {}
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() in IMG_EXTS and p.is_file():
            counts[p.parent] = counts.get(p.parent, 0) + 1
    if not counts:
        return None, 0
    best = max(counts, key=counts.get)
    return best, counts[best]


def resolve_runtime_paths(cfg: dict, local_split: bool = False, verbose: bool = True) -> dict:
    """Corrige les chemins à l'exécution, sans toucher à config.yaml :
    * images brutes : si le dossier configuré n'existe pas ou ne contient pas directement
      les images, cherche dans data/raw/ puis dans le Drive (dossier ACR*) le dossier qui
      contient le plus d'images ;
    * local_split=True (notebooks d'entraînement, sur Colab) : copie le split enregistré sur
      le Drive vers /content/dataset_split, beaucoup plus rapide à lire à chaque epoch."""
    P = cfg["paths"]
    raw = Path(P["raw_images"])
    if not raw.exists() or not list_images(raw):
        candidates = [raw] if raw.exists() else []
        candidates += [Path(cfg["root"]) / "data" / "raw"]
        drive = Path("/content/drive/MyDrive")
        if drive.exists():
            candidates += sorted(p for p in drive.glob("**/ACR*") if p.is_dir())
        for cand in candidates:
            if cand.exists():
                best, n = _dir_with_most_images(cand)
                if best is not None:
                    P["raw_images"] = best
                    break
    if verbose:
        print("Images brutes :", P["raw_images"], f"({len(list_images(P['raw_images']))} images)")

    dst = Path(os.environ.get("LOCAL_SPLIT_DIR", "/content/dataset_split"))
    if local_split and dst.parent.exists():
        src = Path(P["split_root"])
        if src.exists() and src != dst:
            import shutil
            stale = dst.exists() and (not (dst / "split_manifest.csv").exists() or
                                      file_sha256(dst / "split_manifest.csv") != file_sha256(src / "split_manifest.csv"))
            if stale:                       # le split du Drive a été refait (notebook 03) : recopier
                shutil.rmtree(dst)
            if not dst.exists():
                if verbose:
                    print("Copie du split sur le disque local de Colab…")
                shutil.copytree(src, dst)
                y = yaml.safe_load((dst / "data.yaml").read_text(encoding="utf-8"))
                y["path"] = str(dst)
                (dst / "data.yaml").write_text(yaml.safe_dump(y, sort_keys=False, allow_unicode=True),
                                               encoding="utf-8")
            P["split_root"] = dst
            if verbose:
                print("Split utilisé pour l'entraînement :", dst)
    return cfg


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ----------------------------------------------------------------- fichiers
def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def label_path_for(image_path: Path, labels_dir: Path | None = None) -> Path:
    """images/X.png -> labels/X.txt (convention Ultralytics)."""
    image_path = Path(image_path)
    labels_dir = Path(labels_dir) if labels_dir else image_path.parent.parent / "labels"
    return labels_dir / (image_path.stem + ".txt")


def file_sha256(path: Path, n: int = 12) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


# ----------------------------------------------------------------- patients
class PatientResolver:
    """Donne l'identifiant patient d'une image, par CSV de correspondance ou par regex."""

    def __init__(self, regex: str = r"^([^_\-]+)", mapping_csv: str | Path | None = None):
        self.regex = re.compile(regex)
        self.mapping = None
        if mapping_csv:
            df = pd.read_csv(mapping_csv)
            self.mapping = {Path(str(r.image)).stem: str(r.patient_id) for r in df.itertuples()}

    @classmethod
    def from_config(cls, cfg: dict) -> "PatientResolver":
        csv = cfg["patient"].get("mapping_csv")
        if csv:
            csv = Path(cfg["root"]) / csv
        return cls(cfg["patient"]["regex"], csv)

    def __call__(self, image_path: Path | str) -> str:
        stem = Path(image_path).stem
        if self.mapping is not None:
            if stem not in self.mapping:
                raise KeyError(f"Image absente du CSV patient : {stem}")
            return self.mapping[stem]
        m = self.regex.search(stem)
        return m.group(1) if m else stem


# ----------------------------------------------------------------- images
def read_image(path: Path) -> np.ndarray:
    """Lit une image 8 ou 16 bits, niveaux de gris ou couleur, et renvoie un uint8 RGB.
    Une image 16 bits est ramenée sur 0-255 par min-max (normalisation par image)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Image illisible ou corrompue : {path}")
    return to_rgb_uint8(img)


def decode_image(data: bytes) -> np.ndarray:
    """Même conversion que read_image, pour une image reçue en mémoire (application)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError("Image illisible")
    return to_rgb_uint8(img)


def to_rgb_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        lo, hi = float(img.min()), float(img.max())
        img = ((img - lo) / (hi - lo + 1e-8) * 255.0).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def image_info(path: Path) -> dict:
    """Caractéristiques brutes d'une image (sans conversion)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return {"lisible": False}
    channels = 1 if img.ndim == 2 else img.shape[2]
    gray = img if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    return {
        "lisible": True, "hauteur": img.shape[0], "largeur": img.shape[1], "canaux": channels,
        "dtype": str(img.dtype), "format": Path(path).suffix.lower().lstrip("."),
        "intensite_min": float(gray.min()), "intensite_max": float(gray.max()),
        "intensite_moy": float(gray.mean()), "intensite_std": float(gray.std()),
        "taille_ko": round(Path(path).stat().st_size / 1024, 1),
    }


# ----------------------------------------------------------------- labels YOLO
def parse_yolo_file(path: Path) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Renvoie (boîtes, erreurs de format). Fichier vide = image sans lésion."""
    boxes, errors = [], []
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return boxes, errors
    for i, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            errors.append(f"ligne {i} : {len(parts)} champs au lieu de 5")
            continue
        try:
            cls_f = float(parts[0])
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            errors.append(f"ligne {i} : valeur non numérique")
            continue
        if cls_f != int(cls_f):
            errors.append(f"ligne {i} : identifiant de classe non entier ({parts[0]})")
            continue
        boxes.append((int(cls_f), xc, yc, w, h))
    return boxes, errors


def yolo_to_xyxy(xc, yc, w, h, width, height) -> list[float]:
    return [(xc - w / 2) * width, (yc - h / 2) * height, (xc + w / 2) * width, (yc + h / 2) * height]


def xyxy_to_yolo(x1, y1, x2, y2, width, height) -> list[float]:
    return [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]


def load_gt_xyxy(label_path: Path, width: int, height: int) -> np.ndarray:
    """Boîtes vérité terrain en pixels (N, 4). Label absent ou vide -> (0, 4)."""
    label_path = Path(label_path)
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    boxes, _ = parse_yolo_file(label_path)
    arr = [yolo_to_xyxy(b[1], b[2], b[3], b[4], width, height) for b in boxes]
    return np.asarray(arr, dtype=np.float32).reshape(-1, 4)


# ----------------------------------------------------------------- visualisation
GT_COLOR = (0, 200, 0)      # vert = vérité terrain
PRED_COLOR = (230, 40, 40)  # rouge = prédiction


def draw_boxes(img: np.ndarray, gt: np.ndarray | None = None, pred: np.ndarray | None = None,
               scores: np.ndarray | None = None, label_gt: bool = False) -> np.ndarray:
    out = img.copy()
    t = max(1, round(min(out.shape[:2]) / 320))
    fs = 0.4 * t
    if gt is not None:
        for x1, y1, x2, y2 in np.asarray(gt).reshape(-1, 4):
            cv2.rectangle(out, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), GT_COLOR, t)
            if label_gt:
                cv2.putText(out, "GT", (int(x1), max(10, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, fs, GT_COLOR, t)
    if pred is not None:
        for k, (x1, y1, x2, y2) in enumerate(np.asarray(pred).reshape(-1, 4)):
            cv2.rectangle(out, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), PRED_COLOR, t)
            if scores is not None:
                cv2.putText(out, f"{scores[k]:.2f}", (int(x1), max(10, int(y1) - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, PRED_COLOR, t)
    return out


def save_rgb(path: Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
