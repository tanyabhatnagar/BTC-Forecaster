"""
dashboard/app.py — BTC Forecaster
Palette: Mystic White / Grey Shingle / Chocolate / Delicioso / Kokushoku Black
Font: Syne (headings) + Outfit (body) + Space Mono (numbers/labels)
Layout: Bento box, glassmorphism, interactive hovers
"""

import sys, logging
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.fetcher import get_live_data
from simulation.predictor import predict_next_candle, load_prediction_history
from backtest.engine import load_backtest_results, compute_metrics

logger = logging.getLogger(__name__)

# ── Palette ────────────────────────────────────────────────────────────────
P = {
    "white":  "#ebeae9",
    "grey":   "#959190",
    "choc":   "#d1671f",
    "brown":  "#483c35",
    "dark":   "#171413",
    "black":  "#010000",
    "green":  "#5a9e72",
    "red":    "#a04444",
}

st.set_page_config(page_title="BTC Forecaster", page_icon="B",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@500;600;700;800&family=Outfit:wght@300;400;500;600&family=Space+Mono:wght@400;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Outfit', sans-serif;
    color: {P['white']};
}}

.stApp {{
    background-color: {P['black']};
    background-image: 
        radial-gradient(circle at 10% 20%, rgba(209, 103, 31, 0.05), transparent 30%),
        radial-gradient(circle at 90% 80%, rgba(72, 60, 53, 0.15), transparent 30%);
}}

[data-testid="stSidebar"] {{
    background: rgba(23, 20, 19, 0.8);
    backdrop-filter: blur(10px);
    border-right: 1px solid rgba(149, 145, 144, 0.1);
}}

/* ── Interactive Bento Cards ── */
.bento-card {{
    background: rgba(23, 20, 19, 0.5);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(149, 145, 144, 0.15);
    border-radius: 28px;
    padding: 24px;
    height: 100%;
    min-height: 140px;
    transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
    position: relative;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    justify-content: center;
}}

.bento-card::before {{
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(135deg, rgba(209,103,31,0.06) 0%, transparent 100%);
    opacity: 0;
    transition: opacity 0.4s ease;
}}

.bento-card:hover {{
    transform: translateY(-6px);
    box-shadow: 0 20px 40px rgba(0,0,0,0.5);
    border-color: rgba(209, 103, 31, 0.4);
}}
.bento-card:hover::before {{ opacity: 1; }}

/* Card Typography */
.metric-label {{
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: {P['grey']};
    margin-bottom: 12px;
    position: relative;
    z-index: 1;
}}
.metric-value {{
    font-family: 'Syne', sans-serif;
    font-size: 26px;
    font-weight: 800;
    line-height: 1.1;
    color: {P['white']};
    letter-spacing: -0.03em;
    position: relative;
    z-index: 1;
    white-space: nowrap;
}}
.metric-sub {{
    font-family: 'Outfit', sans-serif;
    font-size: 13px;
    color: {P['grey']};
    margin-top: 8px;
    position: relative;
    z-index: 1;
}}

/* Accents */
.c-green {{ color: {P['green']} !important; }}
.c-red   {{ color: {P['red']} !important; }}
.c-choc  {{ color: {P['choc']} !important; }}

/* ── Section Titles ── */
.section-title {{
    font-family: 'Syne', sans-serif;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {P['white']};
    margin: 40px 0 24px 0;
    display: flex;
    align-items: center;
    gap: 16px;
}}
.section-title::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(149, 145, 144, 0.2), transparent);
}}

/* ── Pill / Badge ── */
.pill {{
    display: inline-block;
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 6px 12px;
    border-radius: 8px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    backdrop-filter: blur(4px);
}}
.pill-calm     {{ background: rgba(90,158,114,0.15); color: {P['green']}; border: 1px solid rgba(90,158,114,0.3); }}
.pill-normal   {{ background: rgba(149,145,144,0.12); color: {P['grey']}; border: 1px solid rgba(149,145,144,0.25); }}
.pill-volatile {{ background: rgba(209,103,31,0.15); color: {P['choc']}; border: 1px solid rgba(209,103,31,0.35); }}

hr {{ border-color: rgba(149,145,144,0.15) !important; }}
</style>
""", unsafe_allow_html=True)

st_autorefresh(interval=60_000, limit=None, key="refresh")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='padding:12px 0 24px;'>
      <div style='font-family:Syne,sans-serif;font-size:24px;font-weight:800;
                  color:{P["white"]};letter-spacing:-0.02em;'>
        DEFI<span style='color:{P["choc"]};'>.CORE</span>
      </div>
      <div style='font-family:Outfit,sans-serif;font-size:12px;color:{P["grey"]};margin-top:6px;letter-spacing:0.02em;'>
        Predictive Analytics Engine
      </div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    n_sims       = st.slider("Monte Carlo Simulations", 1000, 20000, 10000, 1000)
    show_base    = st.checkbox("Show Baseline band", value=True)
    show_enh     = st.checkbox("Show Enhanced band", value=True)

    st.markdown("---")
    st.markdown(f"<div style='font-family:Space Mono,monospace;font-size:10px;font-weight:700;color:{P['grey']};letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px;'>Model Architecture</div>", unsafe_allow_html=True)
    st.caption("Student-t Distributions<br>EWMA + Rolling Blend<br>Adaptive Walk-Forward", unsafe_allow_html=True)

    st.markdown("---")
    now_utc   = datetime.now(tz=timezone.utc)
    mins_left = 60 - now_utc.minute % 60
    st.markdown(f"""
    <div style='font-family:Space Mono,monospace;font-size:12px;color:{P["grey"]};line-height:1.8;background:rgba(23,20,19,0.5);padding:12px;border-radius:12px;border:1px solid rgba(149,145,144,0.1);'>
      <span style='color:{P["white"]};'>{now_utc.strftime('%H:%M:%S')}</span> UTC<br>
      Sync in <span style='color:{P["choc"]};font-weight:700;'>{mins_left}m</span>
    </div>""", unsafe_allow_html=True)
    st.progress(now_utc.minute / 60)

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='padding:24px 0 40px;'>
  <div style='font-family:Space Mono,monospace;font-size:12px;color:{P["choc"]};letter-spacing:0.15em;text-transform:uppercase;margin-bottom:12px;'>
    Live Market Intelligence
  </div>
  <div style='font-family:Syne,sans-serif;font-size:56px;font-weight:800;
              letter-spacing:-0.04em;line-height:1;color:{P["white"]};'>
    Bitcoin Forecast <span style='color:{P["grey"]};font-weight:600;'>95% CI</span>
  </div>
</div>""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────
with st.spinner("Fetching live BTC data..."):
    try:    live_df = get_live_data(limit=500)
    except Exception as e:
        st.error(f"Failed to fetch data: {e}"); st.stop()

with st.spinner("Running Monte Carlo simulation..."):
    try:    pred = predict_next_candle(live_df)
    except Exception as e:
        st.error(f"Prediction failed: {e}"); st.stop()

bt_df   = load_backtest_results()
metrics = compute_metrics(bt_df) if not bt_df.empty else {}
enh     = metrics.get("enhanced", {})
bas     = metrics.get("baseline", {})

def streak(df):
    if df.empty or "hit_enh" not in df.columns: return 0
    s = 0
    for h in reversed(df["hit_enh"].tolist()):
        if h: s += 1
        else: break
    return s

def mape(df):
    if df.empty: return None
    mid = (df["lower_enh"] + df["upper_enh"]) / 2
    act = df["actual"]; mask = act != 0
    return float(np.mean(np.abs((act[mask]-mid[mask])/act[mask]))*100) if mask.sum() else None

def roll_cov(df, w=50):
    if df.empty or "hit_enh" not in df.columns: return pd.Series(dtype=float)
    return df["hit_enh"].astype(float).rolling(w, min_periods=10).mean()

hit_streak = streak(bt_df)
midpt_mape = mape(bt_df)
cov_series = roll_cov(bt_df)

GRID  = f"rgba(149,145,144,0.1)"
PAPER = "rgba(0,0,0,0)"
FONT  = dict(family="Outfit, sans-serif", color=P["grey"])

# ── Row 1: Prediction KPIs (Bento Box) ─────────────────────────────────────
st.markdown(f"<div class='section-title'>Real-Time Projection ↗</div>", unsafe_allow_html=True)

w_val  = pred["upper_enh"] - pred["lower_enh"]
w_pct  = w_val / pred["current_price"] * 100
badge  = {"Calm":"calm","Normal":"normal","Volatile":"volatile"}.get(pred["regime"],"normal")

c1,c2,c3,c4 = st.columns([1.2, 1, 1, 1])

with c1:
    st.markdown(f"""<div class='bento-card'>
        <div class='metric-label'>Spot Price</div>
        <div class='metric-value'>${pred['current_price']:,.2f}</div>
        <div class='metric-sub'>BTC/USDT Oracle</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class='bento-card'>
        <div class='metric-label'>Floor (2.5%)</div>
        <div class='metric-value c-green'>${pred['lower_enh']:,.0f}</div>
        <div class='metric-sub'>Support Bound</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class='bento-card'>
        <div class='metric-label'>Ceiling (97.5%)</div>
        <div class='metric-value c-red'>${pred['upper_enh']:,.0f}</div>
        <div class='metric-sub'>Resistance Bound</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class='bento-card' style='align-items:center; text-align:center;'>
        <div class='metric-label'>Market State</div>
        <div style='margin: 8px 0;'><span class='pill pill-{badge}'>{pred['regime'].upper()}</span></div>
        <div class='metric-sub'>Volatility: {pred['vol_percentile']:.0f}th pct</div>
    </div>""", unsafe_allow_html=True)

# ── Row 2: Backtest KPIs ───────────────────────────────────────────────────
st.markdown(f"<div class='section-title'>System Validation ↘</div>", unsafe_allow_html=True)

b1,b2,b3,b4,b5 = st.columns(5)
with b1:
    if enh:
        diff = enh["coverage"] - 0.95; sign = "+" if diff>=0 else ""
        col_cls = "c-green" if abs(diff)<=0.03 else ("c-choc" if abs(diff)<=0.06 else "c-red")
        st.markdown(f"""<div class='bento-card'>
            <div class='metric-label'>Coverage</div>
            <div class='metric-value {col_cls}'>{enh['coverage']:.2%}</div>
            <div class='metric-sub'>{sign}{diff:.2%} variance</div>
        </div>""", unsafe_allow_html=True)
with b2:
    if enh:
        st.markdown(f"""<div class='bento-card'>
            <div class='metric-label'>Winkler Score</div>
            <div class='metric-value c-choc'>{enh['winkler']:,.0f}</div>
            <div class='metric-sub'>Penalty index</div>
        </div>""", unsafe_allow_html=True)
with b3:
    if enh:
        st.markdown(f"""<div class='bento-card'>
            <div class='metric-label'>Avg Spread</div>
            <div class='metric-value'>${enh['avg_width']:,.0f}</div>
            <div class='metric-sub'>688 epoch median</div>
        </div>""", unsafe_allow_html=True)
with b4:
    if midpt_mape is not None:
        col_cls = "c-green" if midpt_mape<0.5 else ("c-choc" if midpt_mape<1.5 else "c-red")
        st.markdown(f"""<div class='bento-card'>
            <div class='metric-label'>Midpoint Err</div>
            <div class='metric-value {col_cls}'>{midpt_mape:.2f}%</div>
            <div class='metric-sub'>MAPE</div>
        </div>""", unsafe_allow_html=True)
with b5:
    col_cls = "c-green" if hit_streak>=5 else ("c-choc" if hit_streak>=2 else "c-red")
    st.markdown(f"""<div class='bento-card'>
        <div class='metric-label'>Streak</div>
        <div class='metric-value {col_cls}'>{hit_streak}</div>
        <div class='metric-sub'>Consecutive hits</div>
    </div>""", unsafe_allow_html=True)

# ── Price chart ────────────────────────────────────────────────────────────
st.markdown(f"<div class='section-title'>Price Trajectory</div>", unsafe_allow_html=True)

chart_df = live_df.tail(50).copy()
last_ts  = chart_df.index[-1]
next_ts  = last_ts + pd.Timedelta(hours=1)

fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=chart_df.index, open=chart_df["open"], high=chart_df["high"],
    low=chart_df["low"], close=chart_df["close"], name="BTCUSDT",
    increasing=dict(fillcolor=P["green"], line=dict(color=P["green"], width=1.5)),
    decreasing=dict(fillcolor=P["red"],   line=dict(color=P["red"],   width=1.5)),
))

if show_enh:
    fig.add_trace(go.Scatter(x=[last_ts,next_ts], y=[pred["lower_enh"]]*2,
        mode="lines", line=dict(color=P["green"],width=2,dash="dash"), name="Enhanced Lower"))
    fig.add_trace(go.Scatter(x=[last_ts,next_ts], y=[pred["upper_enh"]]*2,
        mode="lines", line=dict(color=P["red"],width=2,dash="dash"), name="Enhanced Upper",
        fill="tonexty", fillcolor="rgba(209,103,31,0.08)"))

if show_base:
    fig.add_trace(go.Scatter(x=[last_ts,next_ts], y=[pred["lower_base"]]*2,
        mode="lines", line=dict(color=P["grey"],width=1,dash="dot"), name="Baseline Lower"))
    fig.add_trace(go.Scatter(x=[last_ts,next_ts], y=[pred["upper_base"]]*2,
        mode="lines", line=dict(color=P["grey"],width=1,dash="dot"), name="Baseline Upper",
        fill="tonexty", fillcolor="rgba(149,145,144,0.03)"))

fig.add_trace(go.Scatter(x=[last_ts], y=[pred["current_price"]], mode="markers",
    marker=dict(color=P["choc"],size=12,symbol="circle",
                line=dict(color=P["white"],width=2)), name="T=0"))

fig.update_layout(
    paper_bgcolor=PAPER, plot_bgcolor=PAPER, font=FONT,
    xaxis=dict(gridcolor=GRID, rangeslider=dict(visible=False), showline=False),
    yaxis=dict(gridcolor=GRID, tickformat="$,.0f", showline=False),
    legend=dict(bgcolor=PAPER, font=dict(size=12), orientation="h",
                yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=0,r=0,t=36,b=0), height=500,
)
st.markdown("<div class='bento-card' style='padding:12px; height:auto; min-height:auto;'>", unsafe_allow_html=True)
st.plotly_chart(fig, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)

# ── Analytics Row ──────────────────────────────────────────────────────────
ca, cb, cc = st.columns([1,1,1], gap="large")

with ca:
    st.markdown(f"<div class='section-title' style='font-size:18px;'>Parameters</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame({
        "Variable": ["Regime","Sigma (σ)","Drift (μ)","Student-t (df)"],
        "Value": [pred["regime"], f"{pred['sigma']:.5f}", f"{pred['mu']:.5f}", f"{pred['df']:.1f}"],
    }), use_container_width=True, hide_index=True)

with cb:
    st.markdown(f"<div class='section-title' style='font-size:18px;'>Rolling Coverage</div>", unsafe_allow_html=True)
    if not cov_series.empty:
        fig_c = go.Figure()
        fig_c.add_hline(y=0.95, line_dash="dash", line_color=P["choc"], line_width=1.5)
        fig_c.add_trace(go.Scatter(x=cov_series.index, y=cov_series.values,
            mode="lines", line=dict(color=P["white"],width=2.5),
            fill="tozeroy", fillcolor=f"rgba(209,103,31,0.1)"))
        fig_c.update_layout(paper_bgcolor=PAPER,plot_bgcolor=PAPER,font=FONT,
            height=200,margin=dict(l=0,r=0,t=0,b=0),showlegend=False,
            yaxis=dict(gridcolor=GRID,tickformat=".0%",range=[0.7,1.05]),
            xaxis=dict(showgrid=False))
        st.plotly_chart(fig_c, use_container_width=True)
    else:
        st.info("Run backtest first.")

with cc:
    st.markdown(f"<div class='section-title' style='font-size:18px;'>Accuracy Dist</div>", unsafe_allow_html=True)
    if not bt_df.empty:
        pl   = bt_df.tail(150)
        hits = pl[pl["hit_enh"].astype(bool)]
        miss = pl[~pl["hit_enh"].astype(bool)]
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(x=hits.index,y=hits["actual"],mode="markers",
            marker=dict(color=P["green"],size=6,opacity=0.6)))
        fig_h.add_trace(go.Scatter(x=miss.index,y=miss["actual"],mode="markers",
            marker=dict(color=P["red"],size=10,symbol="x",line=dict(width=2,color=P["white"]))))
        fig_h.update_layout(paper_bgcolor=PAPER,plot_bgcolor=PAPER,font=FONT,
            height=200,margin=dict(l=0,r=0,t=0,b=0),showlegend=False,
            yaxis=dict(tickformat="$,.0f",gridcolor=GRID),
            xaxis=dict(showgrid=False))
        st.plotly_chart(fig_h, use_container_width=True)
    else:
        st.info("No data.")

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("<br><br><hr>", unsafe_allow_html=True)
now_utc = datetime.now(tz=timezone.utc)
st.markdown(f"<p style='text-align:center;font-family:Outfit,sans-serif;font-size:13px;color:{P['grey']};'>"
    f"AlphaI x Polaris &nbsp;·&nbsp; {now_utc.strftime('%Y-%m-%d %H:%M UTC')}</p>",
    unsafe_allow_html=True)
