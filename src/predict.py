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