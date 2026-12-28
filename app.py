import json
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AirPulse AI", layout="wide")
for name in ("SUPABASE_URL", "SUPABASE_KEY"):  # Streamlit Cloud secrets
    try:
        os.environ.setdefault(name, st.secrets[name])
    except Exception:
        pass

from src.data import CITIES, load
from src.predict import ARTIFACTS, forecast, load_model, pakistan_now, recent

st.markdown("""<style>
.stApp {background:radial-gradient(circle at 15% 0%,#1f2a68 0,#070b1a 45%)}
header[data-testid="stHeader"] {background:transparent}
[data-testid="stStatusWidget"] {display:none}
.block-container {max-width:1100px}
.hero {padding:24px 30px;border-radius:22px;background:linear-gradient(120deg,#1e2a6b,#0b3b47);border:1px solid #2b4a85;margin-bottom:16px}
.hero h1 {margin:0;padding:0;font-size:2.3rem;letter-spacing:3px}
.card {border:1px solid var(--c);border-radius:20px;padding:18px 20px;background:rgba(22,28,55,.8);box-shadow:0 0 24px -10px var(--c);min-height:145px;margin-bottom:10px;animation:up .6s ease;transition:transform .2s}
.card:hover {transform:translateY(-6px);box-shadow:0 8px 30px -8px var(--c)}
.card b {display:block;font-size:2.4rem;line-height:1.25;color:var(--c)}
.card small {color:#a3aed0}
@keyframes up {from {opacity:0;transform:translateY(18px)} to {opacity:1}}
.stButton button {border-radius:999px}
button[kind="primary"] {background:linear-gradient(90deg,#6366f1,#06b6d4);border:0;transition:transform .2s,box-shadow .2s;animation:pulse 2s infinite}
button[kind="primary"]:hover {transform:scale(1.06);box-shadow:0 0 28px #22d3ee}
@keyframes pulse {0% {box-shadow:0 0 0 0 #6366f199} 100% {box-shadow:0 0 0 14px #6366f100}}
.loader {display:flex;flex-direction:column;align-items:center;padding:40px}
.ring {width:80px;height:80px;margin-bottom:14px;border-radius:50%;border:6px solid #1e2b45;border-top-color:#22d3ee;border-right-color:#818cf8;animation:spin .9s linear infinite}
@keyframes spin {to {transform:rotate(360deg)}}
</style>""", unsafe_allow_html=True)

BANDS = [(50, "Good", "#22c55e"), (100, "Moderate", "#eab308"), (150, "Unhealthy for sensitive groups", "#f97316"),
         (200, "Unhealthy", "#ef4444"), (300, "Very unhealthy", "#a855f7"), (500, "Hazardous", "#f43f5e")]


def band(v):
    return next((n, c) for top, n, c in BANDS if v <= top)


def card(col, label, value, note, color="#38bdf8"):
    col.markdown(f"<div class='card' style='--c:{color}'><small>{label}</small><b>{value}</b><small>{note}</small></div>",
                 unsafe_allow_html=True)


def chart(fig, height=360):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(l=40, r=40, t=80, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    st.plotly_chart(fig)


def read(name):
    return json.loads((ARTIFACTS / name).read_text())


@st.cache_data(ttl=900, show_spinner=False)
def recent_data(city=None):
    return recent([city] if city else CITIES)


@st.cache_data(ttl=3600, show_spinner=False)
def history_data(city):
    return load([city])


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()