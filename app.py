import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AirPulse AI", page_icon="🛰️", layout="wide")
for name in ("SUPABASE_URL", "SUPABASE_KEY"):  # Streamlit Cloud secrets
    try:
        os.environ.setdefault(name, st.secrets[name])
    except Exception:
        pass

from src.data import CITIES
from src.predict import forecast, load_model, pakistan_now, recent

BANDS = [(50, "Good", "#22c55e", "Great day to be outside."),
         (100, "Moderate", "#eab308", "Sensitive people should watch for symptoms."),
         (150, "Unhealthy for sensitive groups", "#f97316", "Children and asthma patients should limit long outdoor activity."),
         (200, "Unhealthy", "#ef4444", "Limit outdoor exertion and consider a mask."),
         (300, "Very unhealthy", "#a855f7", "Stay indoors where possible and keep windows closed."),
         (500, "Hazardous", "#f43f5e", "Avoid going outside.")]

st.markdown("""<style>
.stApp {background:radial-gradient(circle at 15% 0%,#12315a 0,#060d1f 45%)}
header[data-testid="stHeader"] {background:transparent}
[data-testid="stStatusWidget"] {display:none}
.block-container {max-width:1100px}
.hero {padding:22px 28px;border-radius:22px;background:linear-gradient(120deg,#0f2a4a,#0b3b37);border:1px solid #1f4a63;margin-bottom:14px}
.hero h1 {margin:0;padding:0;font-size:2.2rem;letter-spacing:3px}
.card {border-radius:20px;padding:18px 20px;background:rgba(20,34,62,.75);border:1px solid var(--c);box-shadow:0 0 24px -10px var(--c);min-height:148px;margin-bottom:8px;animation:up .6s ease;transition:transform .2s}
.card:hover {transform:translateY(-6px);box-shadow:0 8px 30px -8px var(--c)}
.card b {display:block;font-size:2.8rem;line-height:1.2;color:var(--c)}
.card small {color:#9fb0cc}
@keyframes up {from {opacity:0;transform:translateY(18px)} to {opacity:1}}
.stButton button {border-radius:999px}
button[kind="primary"] {background:linear-gradient(90deg,#16a34a,#0891b2);border:0;padding:.8rem 1rem;transition:transform .25s cubic-bezier(.3,1.8,.5,1),box-shadow .25s;animation:pulse 2s infinite}
button[kind="primary"]:hover {transform:scale(1.12);box-shadow:0 0 30px #22d3ee}
@keyframes pulse {0% {box-shadow:0 0 0 0 #16a34a99} 100% {box-shadow:0 0 0 14px #16a34a00}}
.loader {display:flex;flex-direction:column;align-items:center;padding:50px}
.ring {width:90px;height:90px;margin-bottom:16px;border-radius:50%;border:6px solid #1e2b45;border-top-color:#22d3ee;border-right-color:#22c55e;animation:spin .9s linear infinite}
@keyframes spin {to {transform:rotate(360deg)}}
.st-key-hours {background:rgba(20,34,62,.75);border:1px solid #1f4a63;border-radius:20px;padding:14px 26px 18px;box-shadow:0 0 24px -12px #22d3ee}
.st-key-hours [data-baseweb="slider"] > div > div {height:10px;border-radius:10px}
.st-key-hours [role="slider"] {width:24px;height:24px;background:#fff;border:5px solid #22d3ee;box-shadow:0 0 14px #22d3ee}
.stApp {background:radial-gradient(circle at 10% -10%,#3b2a7a 0,transparent 40%),radial-gradient(circle at 95% 5%,#0e5a66 0,transparent 35%),#060918}
.hero {padding:34px 36px;border:1px solid rgba(255,255,255,.14);background:linear-gradient(120deg,rgba(99,102,241,.28),rgba(20,184,166,.18));backdrop-filter:blur(14px);box-shadow:0 20px 60px -25px #6366f1}
.hero h1 {font-size:2.8rem;letter-spacing:5px;background:linear-gradient(90deg,#fff,#a5b4fc,#5eead4);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.card {background:linear-gradient(160deg,rgba(255,255,255,.08),rgba(255,255,255,.02));backdrop-filter:blur(14px);border:1px solid rgba(255,255,255,.12);border-top:3px solid var(--c);box-shadow:0 18px 40px -22px var(--c)}
button[kind="primary"] {background:linear-gradient(90deg,#7c3aed,#0d9488);animation:none;box-shadow:0 10px 30px -10px #7c3aed}
.st-key-hours {background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.12)}
/* secondary buttons aur city box */
button[kind="secondary"] {background:linear-gradient(120deg,#1b2050,#11343f);border:1px solid #4f5bd5;color:#fff;transition:transform .2s,box-shadow .2s}
button[kind="secondary"]:hover {border-color:#5eead4;color:#fff;transform:translateY(-3px);box-shadow:0 10px 24px -10px #5eead4}
[data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] div:has(> input[role="combobox"]) {background:linear-gradient(120deg,#1b2050,#11343f);border:1px solid #4f5bd5;border-radius:14px}
</style>""", unsafe_allow_html=True)


def band(v):
    return next(b[1:] for b in BANDS if v <= b[0])


def loader(slot, text):
    slot.markdown(f"<div class='loader'><div class='ring'></div><b>{text}</b></div>", unsafe_allow_html=True)


def card(col, label, value, note, color="#38bdf8"):
    col.markdown(f"<div class='card' style='--c:{color}'><small>{label}</small><b>{value}</b><small>{note}</small></div>",
                 unsafe_allow_html=True)


def chart(fig, height=360):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
                      margin=dict(l=40, r=40, t=90, b=10),
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    st.plotly_chart(fig)


@st.cache_data(ttl=900, show_spinner=False)
def recent_data(city=None):
    return recent([city] if city else CITIES)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.dialog("Forecast ready")
def summary(city, table):
    peak = table.loc[table.aqi.idxmax()]
    name, color, advice = band(peak.aqi)
    card(st, f"Highest forecast in {city}", f"{peak.aqi:.0f}", f"{name}, {peak.time:%d %b %H:%M}", color)
    st.info(advice)
    if st.button("See full forecast", type="primary", width="stretch"):
        st.rerun()


@st.dialog("Health advice")
def health(value):
    name, color, advice = band(value)
    card(st, "Current AQI", f"{value:.0f}", name, color)
    st.write(advice)


@st.dialog("Pollutants", width="large")
def pollutants(df, now):
    a, b = st.columns(2)
    card(a, "PM2.5", f"{now.pm2_5:.1f}", "µg/m³")
    card(b, "PM10", f"{now.pm10:.1f}", "µg/m³")
    chart(px.area(df, x="time", y="pm2_5", title="PM2.5, last 4 days"))
    chart(px.line(df, x="time", y="pm10", title="PM10, last 4 days"))


@st.dialog("City comparison", width="large")
def cities():
    last = recent_data().sort_values("time").groupby("city").tail(1).sort_values("aqi")
    chart(px.bar(last, x="aqi", y="city", orientation="h", color="aqi",
                 color_continuous_scale="Turbo", hover_data=["time"]), 420)


st.markdown("<div class='hero'><h1>🛰️ AIRPULSE AI</h1>Predict tomorrow's air quality, hour by hour</div>",
            unsafe_allow_html=True)
left, right = st.columns([3, 1], vertical_alignment="bottom")
city = left.selectbox("🧭 Select your city", CITIES, index=CITIES.index("Lahore"))
clicked = right.button("🚀 Forecast 24 hours", type="primary", width="stretch")

slot = st.empty()
loader(slot, "Reading the air...")
try:
    df = recent_data(city).sort_values("time")
except Exception as e:
    slot.empty()
    st.error(f"Data is unavailable: {e}")
    st.stop()
slot.empty()

popup = None
now = df.iloc[-1]
age = (pakistan_now() - now.time).total_seconds() / 3600
name, color, _ = band(now.aqi)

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
ready = bool(saved) and saved[0] == city
st.caption(f"Latest reading: {now.time:%d %b, %H:%M} Pakistan time ({age:.0f} hours ago)")
a, b, c = st.columns(3)
card(a, "💨 Current AQI", f"{now.aqi:.0f}", f"{name} | PM2.5 {now.pm2_5:.0f}, PM10 {now.pm10:.0f}", color)
if a.button("❤️ Health advice", width="stretch"):
    popup = lambda: health(now.aqi)

if not ready:
    card(b, "📈 Predicted AQI", "—", "Press the forecast button")
    card(c, "🔺 24-hour peak", "—", "Press the forecast button")
else:
    origin, table = saved[1], saved[2]
    peak = table.loc[table.aqi.idxmax()]
    card(c, "🔺 24-hour peak", f"{peak.aqi:.0f}", f"at {peak.time:%d %b %H:%M}", band(peak.aqi)[1])
    hour = st.container(key="hours").select_slider("Hours ahead", list(range(1, 25)), 1,
                                                   format_func=lambda h: f"+{h} h")
    point = table.iloc[hour - 1]
    card(b, f"📈 Predicted AQI, +{hour} h", f"{point.aqi:.0f}", f"{band(point.aqi)[0]}, {point.time:%H:%M}",
         band(point.aqi)[1])

    line_col, gauge_col = st.columns([2, 1])
    past = df[df.time <= origin].tail(48)
    fig = go.Figure()
    fig.add_scatter(x=past.time, y=past.aqi, name="Actual", line=dict(color="#e2e8f0", width=3))
    fig.add_scatter(x=table.time, y=table.aqi, name="Predicted", mode="lines+markers",
                    line=dict(color="#22d3ee", dash="dash"))
    fig.update_layout(title="Actual and predicted AQI")
    with line_col:
        chart(fig, 380)
    steps = [{"range": [lo, x[0]], "color": x[2]} for lo, x in zip([0] + [x[0] for x in BANDS], BANDS)]
    with gauge_col:
        chart(go.Figure(go.Indicator(mode="gauge+number", value=float(point.aqi), title={"text": "Forecast gauge"},
                                     gauge={"axis": {"range": [0, 500]}, "bar": {"color": "white"},
                                            "steps": steps})), 380)
    with st.expander("🕒 Hourly prediction table"):
        st.dataframe(pd.DataFrame({"Ahead": "+" + table.hours_ahead.astype(str) + " h",
                                   "Time": table.time.dt.strftime("%d %b %H:%M"),
                                   "Predicted AQI": table.aqi.astype(int),
                                   "Category": [band(v)[0] for v in table.aqi]}), hide_index=True)

st.subheader("Explore")
left, right = st.columns(2)
if left.button("⚗️ Pollutants", width="stretch"):
    popup = lambda: pollutants(df, now)
if right.button("🗺️ Cities", width="stretch"):
    popup = cities
if popup:
    try:
        popup()
    except Exception as e:
        st.error(f"Unavailable: {e}")
st.caption("OpenWeather data. Forecasts are estimates, not ground-station measurements.")
