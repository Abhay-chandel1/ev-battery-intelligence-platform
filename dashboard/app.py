import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import (CYCLE_CSV, EOL_SOH, METRICS_JSON, MIN_RUL_HISTORY, RAW_CSV,  # noqa: E402
                        TEST_BATTERIES)
from src.features import coulomb_counting_soc  # noqa: E402
from src.inference import BatteryIntelligence, models_ready  # noqa: E402

st.set_page_config(page_title="EV Battery Intelligence", layout="wide")
st.title("EV Battery Intelligence Platform")

if not (RAW_CSV.exists() and CYCLE_CSV.exists() and models_ready()):
    st.error("No trained models found. Run `python run_all.py` first.")
    st.stop()


@st.cache_resource
def get_engine() -> BatteryIntelligence:
    return BatteryIntelligence()


@st.cache_data
def load_data():
    raw = pd.read_csv(RAW_CSV)
    table = pd.read_csv(CYCLE_CSV)
    return (raw[raw.battery_id.isin(TEST_BATTERIES)].reset_index(drop=True),
            table[table.battery_id.isin(TEST_BATTERIES)].reset_index(drop=True))


@st.cache_data
def scan_battery(battery: int) -> pd.DataFrame:
    eng, rows = get_engine(), []
    for c, g in raw[raw.battery_id == battery].groupby("cycle"):
        d = eng.detect_anomalies(g.current_a, g.temp_c)
        rows.append({"cycle": int(c), "flagged_samples": int(d["flags"].sum()),
                     "peak_excess_heating": round(float(d["excess_heating"].max()), 3),
                     "injected_fault": bool(g.is_anomaly.max())})
    return pd.DataFrame(rows)


engine = get_engine()
raw, table = load_data()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Controls")
    battery = st.selectbox("Battery (held-out test set)", TEST_BATTERIES)
    tb = table[table.battery_id == battery].sort_values("cycle")
    max_cycle = int(tb.cycle.max())
    default_cycle = int(tb[tb.has_fault == 1].cycle.iloc[0]) if (tb.has_fault == 1).any() else 100
    cycle = st.slider("Cycle", 1, max_cycle, min(default_cycle, max_cycle))
    delay_ms = st.slider("Delay per sample (ms)", 0, 300, 40)
    show_truth = st.checkbox("Show ground truth (simulator)", value=True)
    start = st.button("Start live stream", type="primary")

cyc = raw[(raw.battery_id == battery) & (raw.cycle == cycle)].reset_index(drop=True)
res = engine.analyze_cycle(cyc)
res["soc_true"] = cyc.soc_true.to_numpy()
res["soc_cc"] = coulomb_counting_soc(cyc.current_a.to_numpy())
res["fault_truth"] = cyc.is_anomaly.to_numpy()

prev = tb[tb.cycle < max(cycle, 2)].sort_values("cycle")
soh_hist = prev.soh_pred.to_numpy()
soh_now = float(soh_hist[-1])
rul = engine.predict_rul(soh_hist)

tab_live, tab_health, tab_anom, tab_report = st.tabs(
    ["Live monitor", "Health & degradation", "Anomaly log", "Model report"])

# ---------------- live tab ----------------
with tab_live:
    cols = st.columns(5)
    ph = {n: c.empty() for n, c in zip(["soc", "soc_err", "temp", "status", "soh"], cols)}
    c_left, c_right = st.columns(2)
    soc_chart, temp_chart = c_left.empty(), c_right.empty()
    rul_box = st.empty()

_frame = [0]   # unique chart keys (Streamlit forbids duplicates within one run)


def render(k: int) -> None:
    _frame[0] += 1
    d, now = res.iloc[: k + 1], res.iloc[k]
    x = d.time_s / 60
    ph["soc"].metric("SOC (neural net)", f"{now.soc_pred * 100:.1f} %")
    ph["soc_err"].metric("vs coulomb counting", f"{(now.soc_cc - now.soc_pred) * 100:+.1f} pts")
    ph["temp"].metric("Temperature", f"{now.temp_c:.1f} °C")
    ph["status"].metric("Thermal status",
                        "ANOMALY" if now.anomaly else ("alert earlier" if d.anomaly.any() else "normal"))
    ph["soh"].metric("SOH (last cycle)", f"{soh_now * 100:.1f} %")

    f1 = go.Figure()
    if show_truth:
        f1.add_trace(go.Scatter(x=x, y=d.soc_true * 100, name="true SOC", line=dict(color="gray", width=3)))
    f1.add_trace(go.Scatter(x=x, y=d.soc_pred * 100, name="neural net", line=dict(color="#1f77b4")))
    f1.add_trace(go.Scatter(x=x, y=d.soc_cc * 100, name="coulomb counting", line=dict(color="#ff7f0e", dash="dash")))
    f1.update_layout(title="State of Charge (%)", height=320, margin=dict(l=10, r=10, t=40, b=10),
                     xaxis=dict(range=[0, res.time_s.max() / 60], title="minutes"), yaxis=dict(range=[0, 105]))
    soc_chart.plotly_chart(f1, key=f"soc_chart_{_frame[0]}")

    f2 = go.Figure()
    f2.add_trace(go.Scatter(x=x, y=d.temp_c, name="temperature", line=dict(color="#2ca02c")))
    hit = d[d.anomaly]
    f2.add_trace(go.Scatter(x=hit.time_s / 60, y=hit.temp_c, mode="markers", name="flagged",
                            marker=dict(color="red", size=8)))
    if show_truth and d.fault_truth.any():
        f2.add_vrect(x0=d[d.fault_truth == 1].time_s.min() / 60, x1=d[d.fault_truth == 1].time_s.max() / 60,
                     fillcolor="red", opacity=0.12, line_width=0, annotation_text="injected fault")
    f2.update_layout(title="Cell temperature (°C)", height=320, margin=dict(l=10, r=10, t=40, b=10),
                     xaxis=dict(range=[0, res.time_s.max() / 60], title="minutes"),
                     yaxis=dict(range=[res.temp_c.min() - 1, res.temp_c.max() + 2]))
    temp_chart.plotly_chart(f2, key=f"temp_chart_{_frame[0]}")

    if rul:
        rul_box.info(f"Remaining useful life: **{rul['rul_cycles']:.0f} cycles** (estimated end of life "
                     f"at cycle {rul['eol_cycle_estimate']:.0f}, SOH {EOL_SOH * 100:.0f} %).")
    else:
        rul_box.info(f"RUL is available after {MIN_RUL_HISTORY} cycles of history.")


render(len(res) - 1)
if start:
    for k in range(len(res)):
        render(k)
        time.sleep(delay_ms / 1000)

# ---------------- health tab ----------------
with tab_health:
    fig = go.Figure()
    if show_truth:
        fig.add_trace(go.Scatter(x=tb.cycle, y=tb.soh_true * 100, name="true SOH", line=dict(color="gray", width=3)))
    fig.add_trace(go.Scatter(x=tb.cycle, y=tb.soh_pred * 100, name="predicted SOH", line=dict(color="#1f77b4")))
    if len(soh_hist) >= MIN_RUL_HISTORY:
        fc = engine.forecast(soh_hist, horizon=250)
        fig.add_trace(go.Scatter(x=np.arange(len(soh_hist) + 1, len(soh_hist) + 251), y=fc * 100,
                                 name="forecast", line=dict(color="#d62728", dash="dash")))
    fig.add_hline(y=EOL_SOH * 100, line_dash="dot", annotation_text="end of life (70 %)")
    fig.add_vline(x=cycle, line_dash="dot", annotation_text="selected cycle")
    fig.update_layout(height=420, xaxis_title="cycle", yaxis_title="SOH (%)", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, key="health_chart")
    if rul:
        a, b, c = st.columns(3)
        a.metric("Predicted RUL", f"{rul['rul_cycles']:.0f} cycles")
        b.metric("Predicted end of life", f"cycle {rul['eol_cycle_estimate']:.0f}")
        if show_truth:
            c.metric("Actual end of life", f"cycle {float(tb.eol_cycle.iloc[0]):.0f}")

# ---------------- anomaly tab ----------------
with tab_anom:
    scan = scan_battery(battery)
    fig = go.Figure(go.Bar(x=scan.cycle, y=scan.flagged_samples,
                           marker_color=np.where(scan.injected_fault, "#d62728", "#1f77b4")))
    fig.update_layout(height=300, xaxis_title="cycle", yaxis_title="flagged samples",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, key="anom_chart")
    st.caption("Red bars = cycles with an injected fault (ground truth).")
    st.dataframe(scan[scan.flagged_samples > 0].reset_index(drop=True))

# ---------------- report tab ----------------
with tab_report:
    if METRICS_JSON.exists():
        for section, vals in json.loads(METRICS_JSON.read_text()).items():
            st.markdown(f"**{section.upper()}**")
            st.dataframe(pd.DataFrame({"metric": list(vals), "value": [str(v) for v in vals.values()]}),
                         hide_index=True)