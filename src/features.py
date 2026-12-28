"""Features (24 inputs), targets (24 outputs) aur chronological split.
Test: python -m src.features
"""
import numpy as np
import pandas as pd

from .data import CITIES, DATA_END, load

LAGS = [0, 1, 2, 24]  # 0 = abhi ki reading (T)
HORIZON = 24
BASE = ["pm2_5", "pm10", "aqi"]
FEATURES = ([f"{c}_lag{k}" for c in BASE for k in LAGS]
            + [f"city_{c}" for c in CITIES]
            + ["hour_sin", "hour_cos", "day_sin", "day_cos"])
TARGETS = [f"aqi_t+{h}" for h in range(1, HORIZON + 1)]

TRAIN_BEFORE = pd.Timestamp("2026-12-07")  # train ke targets is se pehle
VAL_START, VAL_BEFORE = pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-16")
TEST_START = pd.Timestamp("2026-12-17")


def hourly(group: pd.DataFrame) -> pd.DataFrame:
    """Har ghante ki ek row; gayab ghante NaN rehte hain, taake lag sahi ghante se aaye."""
    return group.set_index("time").sort_index()[BASE].astype(float).asfreq("h")


def origin_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sirf time T tak ki maloomat. Dashboard bhi yehi function use karega."""
    parts = []
    for city, group in df.groupby("city"):
        g = hourly(group)
        f = pd.DataFrame(index=g.index)
        for column in BASE:
            for k in LAGS:
                f[f"{column}_lag{k}"] = g[column].shift(k)  # peeche ki taraf
        for name in CITIES:
            f[f"city_{name}"] = float(name == city)
        hour, day = 2 * np.pi * g.index.hour / 24, 2 * np.pi * g.index.day_of_week / 7
        f["hour_sin"], f["hour_cos"] = np.sin(hour), np.cos(hour)
        f["day_sin"], f["day_cos"] = np.sin(day), np.cos(day)
        f.insert(0, "city", city)
        parts.append(f.dropna().rename_axis("origin").reset_index())
    return pd.concat(parts, ignore_index=True)


def make_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Features ke sath T+1 se T+24 tak ka asal AQI."""
    x = origin_features(df)
    targets = []
    for city, group in df.groupby("city"):
        aqi = hourly(group)["aqi"]
        t = pd.DataFrame({name: aqi.shift(-h) for h, name in enumerate(TARGETS, 1)})
        t.insert(0, "city", city)
        targets.append(t.rename_axis("origin").reset_index())
    data = x.merge(pd.concat(targets), on=["city", "origin"]).dropna()
    return data.sort_values(["origin", "city"]).reset_index(drop=True)


def split(data: pd.DataFrame):
    last_target = data["origin"] + pd.Timedelta(hours=HORIZON)
    train = data[last_target < TRAIN_BEFORE]
    val = data[(data["origin"] >= VAL_START) & (last_target < VAL_BEFORE)]
    test = data[data["origin"] >= TEST_START]
    return train, val, test


def arrays(part: pd.DataFrame):
    return (part[FEATURES].to_numpy("float32"), part[TARGETS].to_numpy("float32"))


if __name__ == "__main__":
    for name, part in zip(["train", "validation", "test"], split(make_dataset(load(until=DATA_END)))):
        X, Y = arrays(part)
        print(f"{name:11s} X={X.shape} Y={Y.shape}  origins {part.origin.min()} -> {part.origin.max()}")