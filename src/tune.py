"""Manual hyperparameter search. Faisla sirf VALIDATION par; test set use nahi hota.
Run: python -m src.tune
"""
import json

import mlflow
import torch

from .data import ROOT
from .train import BASELINE, EXPERIMENT, TRACKING_URI, load_split, train_run

ARTIFACTS = ROOT / "artifacts"   # yeh folder GitHub par jayega, deployed app isay parhegi

# naam -> BASELINE se kya badla
EXPERIMENTS = {
    "01-baseline": {},
    "02-lr-0.0003": {"lr": 3e-4},
    "03-lr-0.003": {"lr": 3e-3},
    "04-batch-32": {"batch_size": 32},
    "05-batch-256": {"batch_size": 256},
    "06-layers-64-32": {"hidden": [64, 32]},
    "07-layers-256-128": {"hidden": [256, 128]},
    "08-dropout-0.2": {"dropout": 0.2},
    "09-weight-decay": {"weight_decay": 1e-3},
    "10-delta": {"delta": True},
    "11-delta-dropout": {"delta": True, "dropout": 0.2, "lr": 3e-4},
    "12-delta-small": {"delta": True, "hidden": [64, 32], "weight_decay": 1e-3, "lr": 3e-4},
}

if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    train, val, _ = load_split()
    results, best = [], None

    for name, change in EXPERIMENTS.items():
        config = {**BASELINE, **change}
        model, run_id, val_mae = train_run(config, train, val, name)
        results.append({"run": name, "run_id": run_id, "val_mae": round(val_mae, 3), **config})
        if best is None or val_mae < best[0]:
            best = (val_mae, name, run_id, config, model.state_dict())

    val_mae, name, run_id, config, state = best
    ARTIFACTS.mkdir(exist_ok=True)
    torch.save(state, ARTIFACTS / "model.pt")
    (ARTIFACTS / "best_run.json").write_text(json.dumps(
        {"run": name, "run_id": run_id, "val_mae": val_mae, "config": config}, indent=2))
    (ARTIFACTS / "experiments.json").write_text(json.dumps(results, indent=2))
    version = mlflow.register_model(f"runs:/{run_id}/model", "airpulse-mlp").version

    print("\nRun                    val MAE")
    for r in sorted(results, key=lambda r: r["val_mae"]):
        print(f"{r['run']:22s} {r['val_mae']:.2f}")
    print(f"\nBest: {name} | registered as airpulse-mlp version {version}")
