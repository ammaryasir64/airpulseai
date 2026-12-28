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

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**config, "optimizer": "Adam", "loss": "MSELoss", "seed": SEED})
        for epoch in range(1, config["epochs"] + 1):
            model.train()                         # training mode
            total = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()             # 1. purane gradients saaf
                pred = model(xb)                  # 2. forward pass
                loss = loss_fn(pred, yb)          # 3. loss
                loss.backward()                   # 4. backward pass
                optimizer.step()                  # 5. weights update
                total += loss.item() * len(xb)
            train_loss = total / len(train_loader.dataset)
            val_loss, val_mae = evaluate_loss(model, val_loader, loss_fn)
            history.append((train_loss, val_loss))
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss,
                                "val_mae": val_mae}, step=epoch)
            print(f"epoch {epoch:3d}  train {train_loss:9.1f}  val {val_loss:9.1f}  val MAE {val_mae:6.2f}")
            if val_loss < best_loss:              # best checkpoint save
                best_loss, best_epoch, best_mae = val_loss, epoch, val_mae
                torch.save(model.state_dict(), checkpoint)
            elif epoch - best_epoch >= config["patience"]:
                print("Early stopping")
                break

        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        model.eval()
        mlflow.log_metrics({"best_val_loss": best_loss, "best_val_mae": best_mae,
                            "best_epoch": best_epoch, "naive_val_mae": naive_mae})

        fig, ax = plt.subplots(figsize=(8, 5))
        epochs = range(1, len(history) + 1)
        ax.plot(epochs, [h[0] for h in history], label="Training loss")
        ax.plot(epochs, [h[1] for h in history], label="Validation loss")
        ax.axvline(best_epoch, linestyle="--", color="grey", label=f"Best epoch {best_epoch}")
        ax.set(title=run_name, xlabel="Epoch", ylabel="MSE")
        ax.legend()
        fig.savefig(OUT / "loss_curve.png", dpi=150)
        plt.close(fig)
        (OUT / "config.json").write_text(json.dumps(config, indent=2))
        for name in ["loss_curve.png", "config.json", "best_checkpoint.pt"]:
            mlflow.log_artifact(str(OUT / name))
        mlflow.pytorch.log_model(model, name="model", code_paths=[str(ROOT / "src")],
                                 input_example=X_val[:2].copy(), serialization_format="pickle")

    print(f"\n{run_name}: best epoch {best_epoch}, val MAE {best_mae:.2f} (naive {naive_mae:.2f})")
    return model, run.info.run_id, best_mae


def load_split():
    return split(make_dataset(load(until=DATA_END)))


if __name__ == "__main__":
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    train, val, _ = load_split()   # test set yahan use nahi hota
    train_run(BASELINE, train, val, "baseline-128-64")
