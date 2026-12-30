"""Entraînement YOLO (Ultralytics) traçé dans MLflow + registre CSV.
Utilisé par l'approche 1 (notebook 04) et l'approche 3 (notebook 06)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import torch

from .tracking import ExperimentRun


def read_yolo_results(run_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(Path(run_dir) / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return df


def train_yolo(cfg: dict, exp: dict, approche: str) -> dict:
    """Entraîne un YOLO préentraîné sur la base annotée et renvoie les chemins utiles."""
    from ultralytics import YOLO, settings
    settings.update({"mlflow": False})          # on trace nous-mêmes, une seule fois par run

    data_yaml = Path(cfg["paths"]["split_root"]) / "data.yaml"
    project = Path(cfg["paths"]["results"]) / "runs" / "yolo"
    params = {k: v for k, v in exp.items() if k not in ("run_name", "description")}
    with ExperimentRun(cfg, exp["run_name"], approche, params, exp.get("description", "")) as run:
        model = YOLO(exp["model"])
        model.train(data=str(data_yaml), epochs=exp["epochs"], imgsz=exp["imgsz"], batch=exp["batch"],
                    patience=exp["patience"], optimizer=exp.get("optimizer", "auto"), lr0=exp.get("lr0", 0.01),
                    cos_lr=exp.get("cos_lr", False), seed=cfg["seed"], deterministic=True,
                    single_cls=True, project=str(project), name=exp["run_name"], exist_ok=True,
                    device=0 if torch.cuda.is_available() else "cpu", plots=True, verbose=False,
                    **exp.get("augment", {}))
        run_dir = Path(model.trainer.save_dir)
        hist = read_yolo_results(run_dir)
        for _, row in hist.iterrows():                     # courbes d'apprentissage dans MLflow
            run.log_metrics({k.replace("/", "_").replace("(B)", ""): row[k] for k in hist.columns
                             if k != "epoch"}, step=int(row["epoch"]))
        best = run_dir / "weights" / "best.pt"
        dest = Path(cfg["paths"]["models"]) / f"{exp['run_name']}.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best, dest)
        run.log_artifact(run_dir / "results.csv")
        run.log_artifact(run_dir / "args.yaml")
        for png in ("results.png", "labels.jpg", "train_batch0.jpg"):
            run.log_artifact(run_dir / png)
        best_row = hist.loc[hist["metrics/mAP50-95(B)"].idxmax()]
        run.log_metrics({"ultralytics_best_epoch": float(best_row["epoch"]),
                         "ultralytics_val_mAP50": float(best_row["metrics/mAP50(B)"]),
                         "ultralytics_val_mAP50_95": float(best_row["metrics/mAP50-95(B)"])})
    return {"run_dir": run_dir, "weights": dest, "history": hist}
