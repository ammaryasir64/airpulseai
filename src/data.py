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
