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


if __name__ == "__main__":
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

    hours = range(1, 25)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hours, report["horizon_mae"], marker="o", label="MLP")
    ax.plot(hours, report["horizon_mae_persistence"], marker="o", label="Persistence")
    ax.set(xlabel="Hours ahead", ylabel="Test MAE", title="Error by forecast horizon")
    ax.legend()
    save(fig, "horizon_mae.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(Y.ravel(), P.ravel(), s=2, alpha=0.1)
    ax.plot([0, 500], [0, 500], "r--")
    ax.set(xlabel="Actual AQI", ylabel="Predicted AQI", title="Actual vs predicted (test)")
    save(fig, "actual_vs_predicted.png")

    residual = (Y - P).ravel()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    a.scatter(P.ravel(), residual, s=2, alpha=0.1)
    a.axhline(0, color="red", linestyle="--")
    a.set(xlabel="Predicted AQI", ylabel="Actual - predicted", title="Residuals")
    b.hist(residual, bins=60)
    b.set(xlabel="Residual", title=f"Residual spread (mean {residual.mean():.1f})")
    save(fig, "residuals.png")

    # dashboard ke liye: asal aur predicted (1 aur 24 ghante aage)
    sample = [{"city": c, "origin": o.isoformat(), "actual_1": float(y[0]), "pred_1": float(p[0]),
               "actual_24": float(y[23]), "pred_24": float(p[23])}
              for c, o, y, p in zip(test.city, test.origin, Y, P)]
    (ARTIFACTS / "test_sample.json").write_text(json.dumps(sample))

    client = mlflow.MlflowClient()
    history = {key: [m.value for m in sorted(client.get_metric_history(best["run_id"], key),
                                             key=lambda m: m.step)]
               for key in ["train_loss", "val_loss"]}
    (ARTIFACTS / "history.json").write_text(json.dumps(history))
    metrics_file.write_text(json.dumps(report, indent=2))

    with mlflow.start_run(run_id=best["run_id"]):   # usi best run mein test metrics
        mlflow.log_metrics({f"test_{k}": v for k, v in report["model"].items()})
        for name in ["metrics.json", "horizon_mae.png", "actual_vs_predicted.png", "residuals.png"]:
            mlflow.log_artifact(str(ARTIFACTS / name), "evaluation")

    print(f"Best run: {best['run']} | test rows: {len(test)}")
    for name in ["model", "persistence"]:
        print(f"{name:12s}", {k: round(v, 3) for k, v in report[name].items()})
    for h in (1, 6, 12, 24):
        print(f"t+{h:<2d} MAE: model {report['horizon_mae'][h - 1]:.2f} | "
              f"persistence {report['horizon_mae_persistence'][h - 1]:.2f}")