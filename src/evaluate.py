"""Best logged model ko MLflow se load karke test set par EK DAFA jaanchna.
Run: python -m src.evaluate
"""
import json
import os
import sys

os.environ.setdefault("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", "true")  # apna hi model hai

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch

from .features import arrays
from .model import AQI_NOW
from .train import TRACKING_URI, load_split
from .tune import ARTIFACTS


def scores(y, p):
    error = p - y
    return {"MAE": float(np.abs(error).mean()), "RMSE": float(np.sqrt((error ** 2).mean())),
            "R2": float(1 - (error * 2).sum() / ((y - y.mean()) * 2).sum())}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ARTIFACTS / name, dpi=150)
    plt.close(fig)


if _name_ == "_main_":
    metrics_file = ARTIFACTS / "metrics.json"
    if metrics_file.exists():
        sys.exit("metrics.json pehle se hai: test set ek dafa score ho chuka.")
    mlflow.set_tracking_uri(TRACKING_URI)
    best = json.loads((ARTIFACTS / "best_run.json").read_text())
    model = mlflow.pytorch.load_model("models:/airpulse-mlp/latest")
    model.eval()

    test = load_split()[2]
    X, Y = arrays(test)
    with torch.no_grad():
        P = np.clip(model(torch.tensor(X.copy())).numpy(), 0, 500)
    N = np.repeat(X[:, [AQI_NOW]], Y.shape[1], axis=1)   # persistence baseline

    report = {"run": best["run"], "test_rows": len(test),
              "model": scores(Y, P), "persistence": scores(Y, N),
              "horizon_mae": [float(v) for v in np.abs(P - Y).mean(axis=0)],
              "horizon_mae_persistence": [float(v) for v in np.abs(N - Y).mean(axis=0)]}