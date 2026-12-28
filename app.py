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


ADVICE = {"Good": "Air quality is good. Enjoy outdoor activities.",
          "Moderate": "Sensitive people should watch for symptoms.",
          "Unhealthy for sensitive groups": "Children and asthma patients should limit long outdoor activity.",
          "Unhealthy": "Limit outdoor exertion and consider a mask.",
          "Very unhealthy": "Stay indoors where possible and keep windows closed.",
          "Hazardous": "Avoid going outside."}


def loader(slot, text):
    slot.markdown(f"<div class='loader'><div class='ring'></div><b>{text}</b></div>", unsafe_allow_html=True)


@st.dialog("Forecast ready")
def summary(city, table):
    peak = table.loc[table.aqi.idxmax()]
    name, color = band(peak.aqi)
    card(st, f"Highest forecast in {city}", f"{peak.aqi:.0f}", f"{name}, {peak.time:%d %b %H:%M}", color)
    st.info(ADVICE[name])
    if st.button("See full forecast", type="primary", width="stretch"):
        st.rerun()


@st.dialog("Health advice")
def health(value):
    name, color = band(value)
    card(st, "Current AQI", f"{value:.0f}", name, color)
    st.write(ADVICE[name])


@st.dialog("City comparison", width="large")
def comparison():
    last = recent_data().sort_values("time").groupby("city").tail(1).sort_values("aqi")
    chart(px.bar(last, x="aqi", y="city", orientation="h", color="aqi",
                 color_continuous_scale="Turbo", hover_data=["time"]), 420)


def performance_section():
    m = read("metrics.json")
    for col, key in zip(st.columns(3), ["MAE", "RMSE", "R2"]):
        card(col, f"Test {key}", f"{m['model'][key]:.2f}", f"Persistence: {m['persistence'][key]:.2f}")
    chart(px.line(pd.DataFrame({"hours ahead": range(1, 25), "MLP": m["horizon_mae"],
                                "Persistence": m["horizon_mae_persistence"]}),
                  x="hours ahead", y=["MLP", "Persistence"], title="Test MAE by horizon"))
    worse = [h for h, (p, n) in enumerate(zip(m["horizon_mae"], m["horizon_mae_persistence"]), 1) if p > n]
    if worse:
        st.warning(f"The model is worse than persistence at these hours ahead: {worse}")
    loss = pd.DataFrame(read("history.json"))
    loss.index += 1
    chart(px.line(loss, title="Training and validation loss (best run)"))
    for image in ["actual_vs_predicted.png", "residuals.png"]:
        st.image(str(ARTIFACTS / image))


def mlflow_section():
    runs = pd.DataFrame(read("experiments.json")).sort_values("val_mae")
    best = read("best_run.json")
    st.success(f"Best run: {best['run']} (validation MAE {best['val_mae']:.2f}), chosen on validation only.")
    chart(px.bar(runs, x="run", y="val_mae", title="Validation MAE per run"))
    st.dataframe(runs.drop(columns="run_id").astype({"hidden": str}), hide_index=True)
    st.caption("Summary exported from MLflow. The full MLflow UI runs locally.")


@st.dialog("Model performance", width="large")
def performance_dialog():
    performance_section()


@st.dialog("MLflow experiments", width="large")
def mlflow_dialog():
    mlflow_section()


st.markdown("<div class='hero'><h1>AIRPULSE AI</h1>24-hour air quality forecasting with a PyTorch neural network</div>",
            unsafe_allow_html=True)

left, right = st.columns([3, 1], vertical_alignment="bottom")
city = left.selectbox("Select your city", CITIES, index=CITIES.index("Lahore"))
clicked = right.button("Predict", type="primary", width="stretch")

slot = st.empty()
loader(slot, "Reading the air...")
try:
    df = recent_data(city).sort_values("time")
    history = history_data(city).set_index("time")
except Exception as e:
    slot.empty()
    st.error(f"Data is unavailable: {e}")
    st.stop()
slot.empty()

popup = None
now = df.iloc[-1]
age = (pakistan_now() - now.time).total_seconds() / 3600
name, color = band(now.aqi)

st.subheader("Current air quality")
st.caption(f"Last data: {now.time:%d %b, %H:%M} Pakistan time ({age:.0f} hours ago)")
a, b, c, d = st.columns(4)
card(a, "Current AQI", f"{now.aqi:.0f}", "US AQI scale", color)
card(b, "PM2.5", f"{now.pm2_5:.1f}", "µg/m³")
card(c, "PM10", f"{now.pm10:.1f}", "µg/m³")
card(d, "Category", name.replace(" for sensitive groups", " (sensitive)"), "Based on current AQI", color)
if a.button("Health advice", width="stretch"):
    popup = lambda: health(now.aqi)

st.subheader("24-hour AQI forecast")
if clicked:
    st.session_state.pop("result", None)
    if age > 24:
        st.error("Readings are more than 24 hours old, so no forecast is shown.")
    else:
        busy = st.empty()
        loader(busy, f"Forecasting {city}...")
        try:
            origin, table = forecast(df, get_model())
            st.session_state["result"] = (city, origin, table)
            st.toast(f"Forecast ready for {city}")
            popup = lambda: summary(city, table)
        except Exception as e:
            st.error(f"Forecast failed: {e}")
        busy.empty()

saved = st.session_state.get("result")
if not saved or saved[0] != city:
    st.info("Press Predict to see the next 24 hours.")
else:
    _, origin, table = saved
    hour = st.select_slider("Hours ahead", list(range(1, 25)), 1, format_func=lambda h: f"+{h} h")
    point, peak = table.iloc[hour - 1], table.loc[table.aqi.idxmax()]
    low = table.loc[table.aqi.idxmin()]
    a, b, c = st.columns(3)
    card(a, f"Predicted AQI, +{hour} h", f"{point.aqi:.0f}", f"{band(point.aqi)[0]}, {point.time:%H:%M}", band(point.aqi)[1])
    card(b, "Highest in 24 hours", f"{peak.aqi:.0f}", f"{peak.time:%d %b, %H:%M}", band(peak.aqi)[1])
    card(c, "Lowest in 24 hours", f"{low.aqi:.0f}", f"{low.time:%d %b, %H:%M}", band(low.aqi)[1])

    line_col, gauge_col = st.columns([2, 1])
    past = df[df.time <= origin].tail(48)
    current = past.aqi.iloc[-1]
    fig = go.Figure()
    fig.add_scatter(x=past.time, y=past.aqi, name="Actual", line=dict(color="#e2e8f0", width=3))
    fig.add_scatter(x=table.time, y=table.aqi, name="Predicted", mode="lines+markers",
                    line=dict(color="#22d3ee", dash="dash"))
    fig.add_hline(y=current, line_dash="dot", line_color="#eab308", annotation_text=f"Current {current:.0f}")
    fig.update_layout(title="Current AQI and next 24 hours")
    with line_col:
        chart(fig)
    steps = [{"range": [lo, x[0]], "color": x[2]} for lo, x in zip([0] + [x[0] for x in BANDS], BANDS)]
    with gauge_col:
        chart(go.Figure(go.Indicator(mode="gauge+number", value=float(point.aqi), title={"text": "Forecast gauge"},
                                     gauge={"axis": {"range": [0, 500]}, "bar": {"color": "white"}, "steps": steps})))
    with st.expander("Hourly forecast table", expanded=True):
        st.dataframe(pd.DataFrame({"Hours ahead": table.hours_ahead, "Time": table.time.dt.strftime("%d %b %H:%M"),
                                   "Predicted AQI": table.aqi.astype(int),
                                   "Category": [band(v)[0] for v in table.aqi]}), hide_index=True, height=320)

st.subheader("Historical trends")
daily = history[["aqi", "pm2_5", "pm10"]].resample("D").mean()
left, right = st.columns(2)
with left:
    chart(px.area(daily["aqi"], title="Daily average AQI"))
with right:
    chart(px.line(daily[["pm2_5", "pm10"]], title="Daily PM2.5 and PM10"))
with left:
    chart(px.line(history["aqi"].resample("W").mean(), title="Weekly average AQI", markers=True))
with right:
    chart(px.bar(history.groupby(history.index.hour)["aqi"].mean(), title="Average AQI by hour of day"))

st.subheader("Explore")
for col, (label, action) in zip(st.columns(3), [("City comparison", comparison),
                                                 ("Model performance", performance_dialog),
                                                 ("MLflow experiments", mlflow_dialog)]):
    if col.button(label, width="stretch"):
        popup = action
if popup:
    try:
        popup()
    except Exception as e:
        st.error(f"Unavailable: {e}")