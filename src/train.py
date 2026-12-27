"""Manual training loop + MLflow.
Run: python -m src.train
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from torch import nn

from .data import DATA_END, ROOT, load
from .features import arrays, make_dataset, split
from .model import AQI_NOW, MLP, SEED, make_loader

OUT = ROOT / "outputs"
TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
EXPERIMENT = "airpulse-aqi"
BASELINE = {"hidden": [128, 64], "lr": 1e-3, "batch_size": 64, "epochs": 60,
            "dropout": 0.0, "weight_decay": 0.0, "delta": False, "patience": 10}


def evaluate_loss(model, loader, loss_fn):
    """Validation: weights bilkul update nahi hote."""
    model.eval()                      # dropout band
    total, abs_error, count = 0.0, 0.0, 0
    with torch.no_grad():             # gradients ka hisaab band
        for xb, yb in loader:
            pred = model(xb)
            total += loss_fn(pred, yb).item() * len(xb)
            abs_error += (pred - yb).abs().mean(dim=1).sum().item()
            count += len(xb)
    return total / count, abs_error / count


def train_run(config, train, val, run_name):
    torch.manual_seed(SEED)
    model = MLP(config["hidden"], config["dropout"], config["delta"])
    X, Y = arrays(train)
    model.fit_scaler(X.copy(), Y.copy())          # sirf train data
    train_loader = make_loader(train, config["batch_size"], shuffle=True)
    val_loader = make_loader(val, config["batch_size"])
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 weight_decay=config["weight_decay"])

    X_val, Y_val = arrays(val)
    naive_mae = float(np.abs(Y_val - X_val[:, [AQI_NOW]]).mean())  # "AQI wahi rahega"

    OUT.mkdir(exist_ok=True)
    checkpoint = OUT / "best_checkpoint.pt"
    history, best_loss, best_epoch, best_mae = [], float("inf"), 0, 0.0
