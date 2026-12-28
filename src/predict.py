"""24 ghante ka forecast.
python -m src.predict Lahore            (artifacts/model.pt se)
python -m src.predict Lahore --mlflow   (MLflow ke logged model se, viva demo)
"""
import json
import os
import sys

import pandas as pd
import torch

from .data import ROOT, load
from .features import FEATURES, origin_features
from .model import MLP

ARTIFACTS = ROOT / "artifacts"


def pakistan_now():
    return pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)


def load_model():
    """Saved weights load karta hai; training bilkul nahi hoti."""
    config = json.loads((ARTIFACTS / "best_run.json").read_text())["config"]
    model = MLP(config["hidden"], config["dropout"], config["delta"])
    model.load_state_dict(torch.load(ARTIFACTS / "model.pt", weights_only=True))
    return model.eval()


def recent(cities):
    """Sirf pichle 4 din (t-24 lag ke liye kaafi)."""
    since = (pakistan_now() - pd.Timedelta(days=4)).isoformat(timespec="seconds")
    return load(cities, since=since)


def forecast(df, model):
    """Ek city ka df -> (origin time, 24 rows)."""
    rows = origin_features(df)
    if rows.empty:
        raise ValueError("Forecast ke liye pichle 24 ghanton ki readings poori nahi.")
    last = rows.sort_values("origin").iloc[[-1]]
    x = torch.tensor(last[FEATURES].to_numpy("float32").copy())
    with torch.no_grad():
        pred = model(x)[0].clamp(0, 500).numpy()
    origin = last["origin"].iloc[0]
    times = [origin + pd.Timedelta(hours=h) for h in range(1, 25)]
    return origin, pd.DataFrame({"hours_ahead": range(1, 25), "time": times, "aqi": pred.round()})


if __name__ == "__main__":
    city = next((a for a in sys.argv[1:] if not a.startswith("-")), "Lahore")
    if "--mlflow" in sys.argv:
        os.environ.setdefault("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")
        os.environ.setdefault("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", "true")
        import mlflow.pytorch
        mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
        net = mlflow.pytorch.load_model("models:/airpulse-mlp/latest").eval()
        print("Model MLflow registry se load hua")
    else:
        net = load_model()
    origin, table = forecast(recent([city]), net)
    print(f"{city}: readings {origin} tak (Pakistan time)")
    print(table.to_string(index=False))