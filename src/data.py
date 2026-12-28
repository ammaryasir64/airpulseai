"""Supabase se data sirf PARHTA hai (koi insert, update ya delete nahi).
Test: python -m src.data
"""
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

TABLE = "openweather_air_quality"
CITIES = ["Faisalabad", "Islamabad", "Karachi", "Lahore", "Multan", "Peshawar", "Quetta", "Rawalpindi"]
DATA_END = "2026-12-26T14:00:00"  # training data yahan tak, taake results dobara ban sakein

# Wahi EPA table jo Project 1 ke transform.py mein hai
PM25_BP = [(0, 9, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
           (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
PM10_BP = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
           (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)]


class Reading(BaseModel):
    city: str
    time: datetime
    fetched_at: datetime
    pm2_5: float | None = Field(None, ge=0)
    pm10: float | None = Field(None, ge=0)


def sub_index(conc, breakpoints):
    if pd.isna(conc):
        return float("nan")
    for c_low, c_high, i_low, i_high in breakpoints:
        if conc <= c_high:
            conc = max(conc, c_low)
            return round((i_high - i_low) / (c_high - c_low) * (conc - c_low) + i_low)
    return 500


def clean(rows: list[dict]) -> pd.DataFrame:
    """Validate karo, forecast aur duplicate rows hatao, AQI ek hi formula se banao."""
    good = []
    for row in rows:
        try:
            good.append(Reading.model_validate(row).model_dump())
        except ValidationError:
            pass
    print(f"Rows mili: {len(rows)}, invalid: {len(rows) - len(good)}")
    df = pd.DataFrame(good)
    # time Pakistan time hai; fetched_at UTC hai, is liye usay bhi Pakistan time banao
    df["time"] = pd.to_datetime(df["time"])
    df["fetched_at"] = (pd.to_datetime(df["fetched_at"], utc=True)
                        .dt.tz_convert("Asia/Karachi").dt.tz_localize(None))
    df = df[df["time"] <= df["fetched_at"]].copy()  # baad wale ghante forecast thay
    df = (df.sort_values(["city", "time", "fetched_at"])
            .drop_duplicates(["city", "time"], keep="last")
            .reset_index(drop=True))
    df["aqi"] = pd.concat([df["pm2_5"].apply(sub_index, breakpoints=PM25_BP),
                           df["pm10"].apply(sub_index, breakpoints=PM10_BP)], axis=1).max(axis=1)
    return df[["city", "time", "pm2_5", "pm10", "aqi"]]


def load(cities=None, since=None, until=None) -> pd.DataFrame:
    """Sirf zaroori rows: dashboard ek city aur recent `since` de sakta hai."""
    from supabase import create_client

    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("SUPABASE_URL aur SUPABASE_KEY .env mein likhein.")
    client = create_client(url, key)
    rows, last_id = [], 0
    while True:  # 1000-1000 ke batches
        query = (client.table(TABLE).select("id,city,time,fetched_at,pm2_5,pm10")
                 .in_("city", cities or CITIES).gt("id", last_id))
        if since:
            query = query.gte("time", since)
        if until:
            query = query.lte("time", until)
        page = query.order("id").limit(1000).execute().data
        if not page:
            break
        rows += page
        last_id = page[-1]["id"]
    if not rows:
        raise RuntimeError("Koi row nahi mili.")
    return clean(rows)


if __name__ == "__main__":
    df = load(until=DATA_END)
    print(df.groupby("city").agg(rows=("time", "size"), first=("time", "min"), last=("time", "max")))
    print("Total:", len(df), "| Duplicates:", int(df.duplicated(["city", "time"]).sum()),
          "| Missing AQI:", int(df["aqi"].isna().sum()))
