import numpy as np
import pandas as pd

from src.data import CITIES, clean
from src.features import HORIZON, make_dataset, origin_features, split


def fake():
    time = pd.date_range("2026-10-30", "2026-12-26", freq="h")
    value = np.arange(len(time), dtype=float)
    return pd.concat([pd.DataFrame({"city": c, "time": time, "pm2_5": value, "pm10": value, "aqi": value % 400})
                      for c in CITIES[:2]], ignore_index=True)


def test_forecast_rows_removed():
    row = {"city": "Lahore", "fetched_at": "2026-12-26T01:00:00+00:00", "pm2_5": 9, "pm10": 0}
    rows = [dict(row, time="2026-12-26T05:00:00"), dict(row, time="2026-12-26T07:00:00")]
    assert len(clean(rows)) == 1


def test_future_cannot_change_features():
    df, cut = fake(), pd.Timestamp("2026-12-01")
    changed = df.copy()
    changed.loc[changed.time > cut, ["pm2_5", "pm10", "aqi"]] = 999
    a, b = origin_features(df), origin_features(changed)
    pd.testing.assert_frame_equal(a[a.origin <= cut], b[b.origin <= cut])


def test_target_alignment_and_split_gaps():
    df = fake()
    data = make_dataset(df)
    row = data.iloc[100]
    aqi = df[df.city == row.city].set_index("time")["aqi"]
    for h in (1, HORIZON):
        assert row[f"aqi_t+{h}"] == aqi[row.origin + pd.Timedelta(hours=h)]
    train, val, test = split(data)
    day = pd.Timedelta(hours=HORIZON)
    assert train.origin.max() + day < val.origin.min()
    assert val.origin.max() + day < test.origin.min()