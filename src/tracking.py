"""Traçabilité des expérimentations (partie E du cahier des charges).

Chaque run est enregistré à DEUX endroits :
  * MLflow (si activé dans config.yaml) : paramètres, métriques, courbes, artefacts ;
  * results/experiments.csv : registre plat, lisible sans MLflow, joint au rapport.
Chaque run note aussi l'empreinte (hash) du fichier de split, pour savoir sur quelle
version exacte des données il a été entraîné.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .common import file_sha256


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _git_commit(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "n/a"


def log_eval_metrics(cfg: dict, run_name: str, metrics: dict, prefix: str = "protocole_val_"):
    """Ajoute des métriques d'évaluation (protocole commun) au run d'entraînement déjà
    enregistré : dans MLflow et dans la dernière ligne du registre CSV pour ce run."""
    clean = {f"{prefix}{k}": float(v) for k, v in metrics.items()
             if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) and v == v}
    if cfg["tracking"].get("mlflow"):
        try:
            import mlflow
            os.chdir(cfg["root"])
            mlflow.set_tracking_uri(cfg["tracking"]["tracking_uri"])
            runs = mlflow.search_runs(experiment_names=[cfg["tracking"]["experiment"]],
                                      filter_string=f"tags.mlflow.runName = '{run_name}'",
                                      order_by=["start_time DESC"])
            if len(runs):
                with mlflow.start_run(run_id=runs.run_id.iloc[0]):
                    mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in clean.items()})
        except Exception as e:
            print(f"MLflow indisponible ({e}) : métriques enregistrées seulement dans experiments.csv")
    registry = Path(cfg["paths"]["results"]) / "experiments.csv"
    if registry.exists():
        df = pd.read_csv(registry)
        idx = df.index[df["run"] == run_name]
        if len(idx):
            for k, v in clean.items():
                df.loc[idx[-1], k] = v
            df.to_csv(registry, index=False)


class ExperimentRun:
    def __init__(self, cfg: dict, run_name: str, approche: str, params: dict, description: str = ""):
        self.cfg, self.run_name, self.approche = cfg, run_name, approche
        self.params = _flatten(params)
        self.description = description
        self.metrics: dict = {}
        self.artifacts: list[str] = []
        manifest = Path(cfg["paths"]["split_root"]) / "split_manifest.csv"
        self.data_version = file_sha256(manifest) if manifest.exists() else "n/a"
        self.use_mlflow = bool(cfg["tracking"].get("mlflow", False))
        self.mlflow = None

    def __enter__(self):
        self.t0 = time.time()
        if self.use_mlflow:
            try:
                import mlflow
                os.chdir(self.cfg["root"])  # base sqlite relative à la racine du projet
                mlflow.set_tracking_uri(self.cfg["tracking"]["tracking_uri"])
                mlflow.set_experiment(self.cfg["tracking"]["experiment"])
                mlflow.start_run(run_name=self.run_name)
                mlflow.set_tags({"approche": self.approche, "data_version": self.data_version,
                                 "git_commit": _git_commit(self.cfg["root"]), "description": self.description})
                mlflow.log_params({k: str(v)[:500] for k, v in self.params.items()})
                self.mlflow = mlflow
            except Exception as e:      # MLflow indisponible : le registre CSV reste rempli
                print(f"MLflow désactivé pour ce run ({e}). Le run est enregistré dans results/experiments.csv")
                self.mlflow = None
        return self

    def log_metrics(self, metrics: dict, step: int | None = None):
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and v == v}
        if step is None:
            self.metrics.update(clean)
        if self.mlflow:
            self.mlflow.log_metrics({k.replace("@", "_at_").replace(":", "_"): v for k, v in clean.items()},
                                    step=step)

    def log_artifact(self, path: str | Path):
        self.artifacts.append(str(path))
        if self.mlflow and Path(path).exists():
            self.mlflow.log_artifact(str(path))

    def __exit__(self, exc_type, exc, tb):
        duration = round((time.time() - self.t0) / 60, 2)
        status = "echec" if exc_type else "termine"
        if self.mlflow:
            self.mlflow.log_metric("duree_min", duration)
            self.mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        registry = Path(self.cfg["paths"]["results"]) / "experiments.csv"
        registry.parent.mkdir(parents=True, exist_ok=True)
        row = {"date": time.strftime("%Y-%m-%d %H:%M"), "run": self.run_name, "approche": self.approche,
               "description": self.description, "statut": status, "duree_min": duration,
               "data_version": self.data_version, "params": json.dumps(self.params, default=str),
               **{f"val_{k}": v for k, v in self.metrics.items()}, "artefacts": ";".join(self.artifacts)}
        df = pd.read_csv(registry) if registry.exists() else pd.DataFrame()
        pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(registry, index=False)
        return False
