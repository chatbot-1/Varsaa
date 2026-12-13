"""Interactive rainfall-index insurance pricing simulator."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.helpers import fit_rainfall_distributions
from src.payout import calculate_payout
from src.pricing import gamma_expected_payout, normal_expected_payout

st.set_page_config(page_title="Varsaa | Rainfall Index Insurance", layout="wide")
st.markdown("""
<style>
:root { --forest: #174c3c; --leaf: #33765d; --mint: #e6f0e9; --ink: #20332c; --muted: #65766e; }
.stApp { background: #f5f7f4; color: var(--ink); }
[data-testid="stAppViewContainer"] .main .block-container { max-width: 1480px; padding-top: 2rem; padding-bottom: 2.5rem; }
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e5ebe6; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.7rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stSlider"] span { color: #263b32 !important; opacity: 1 !important; }
header[data-testid="stHeader"] { background: rgba(245, 247, 244, .94); }
header[data-testid="stHeader"] button { color: #20332c !important; }
h1, h2, h3 { font-family: 'Avenir Next', 'Segoe UI', sans-serif !important; color: var(--forest) !important; letter-spacing: -0.035em; }
p, label, [data-testid="stMetricValue"] { font-family: 'Avenir Next', 'Segoe UI', sans-serif; }
.hero { background: linear-gradient(118deg, #173f34 0%, #24614c 58%, #34765b 100%); color: #fff; border-radius: 22px; padding: 2rem 2.2rem 1.8rem; margin: 0 0 1.2rem; box-shadow: 0 14px 32px rgba(24, 65, 50, .14); position: relative; overflow: hidden; }
.hero:after { content: ''; position: absolute; width: 240px; height: 240px; right: -65px; top: -110px; border: 1px solid rgba(255,255,255,.15); border-radius: 50%; box-shadow: 0 0 0 24px rgba(255,255,255,.035), 0 0 0 52px rgba(255,255,255,.025); }
.hero-kicker { text-transform: uppercase; letter-spacing: .14em; font-size: .72rem; font-weight: 700; color: #c8e1d2; margin-bottom: .7rem; }
.hero h1 { color: #fff !important; font-family: 'Avenir Next', 'Segoe UI', sans-serif; font-size: clamp(2rem, 3vw, 2.85rem); margin: 0 0 .4rem; line-height: 1.1; }
.hero p { color: #e0eee6; margin: .55rem 0 0; font-size: 1rem; max-width: 740px; line-height: 1.6; }
.hero-tags { display: flex; gap: .55rem; flex-wrap: wrap; margin-top: 1.1rem; }
.hero-tag { border: 1px solid rgba(255,255,255,.25); background: rgba(255,255,255,.09); color: #f2f8f3; border-radius: 99px; padding: .34rem .7rem; font-size: .75rem; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #e5ebe6; border-radius: 15px; padding: 1rem 1.1rem; box-shadow: 0 3px 12px rgba(31, 61, 47, .035); min-height: 116px; }
[data-testid="stMetricLabel"] { color: #64756d; font-size: .79rem; font-weight: 600; }
[data-testid="stMetricValue"] { color: var(--forest); font-family: 'Avenir Next', 'Segoe UI', sans-serif; font-size: 1.7rem; font-weight: 800; }
[data-testid="stMetricDelta"] { font-size: .75rem; }
[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-color: #e5ebe6 !important; border-radius: 18px; box-shadow: 0 3px 14px rgba(31, 61, 47, .035); }
[data-testid="stSlider"] [role="slider"] { background: var(--leaf) !important; border-color: #fff !important; }
[data-testid="stExpander"] { background: #fff; border: 1px solid #e5ebe6; border-radius: 14px; }
.policy-strip { background: #eaf2ec; border: 1px solid #dbe8de; border-radius: 13px; padding: .85rem 1.05rem; color: #315b48; font-size: .9rem; margin: .2rem 0 1rem; }
.section-note { color: #6b7b73; font-size: .88rem; margin-top: -.4rem; }
.small-note { color: #76847d; font-size: .78rem; line-height: 1.55; }
hr { border-color: #e3eae4 !important; }
</style>
<section class="hero">
  <div class="hero-kicker">Varsaa · Parametric insurance lab</div>
  <h1>Rainfall Index Simulator</h1>
  <p>Explore how a simple drought policy would respond to Jalaun’s monsoon rainfall, what it might pay, and how its price changes with the policy design.</p>
  <div class="hero-tags"><span class="hero-tag">Jalaun, Uttar Pradesh</span><span class="hero-tag">Kharif · June–September</span><span class="hero-tag">44 seasons · 1981–2024</span></div>
</section>
""", unsafe_allow_html=True)

rainfall_path = ROOT / "data" / "processed" / "jalaun_rainfall_cleaned.csv"
if not rainfall_path.exists():
    st.error(f"Processed rainfall data not found: {rainfall_path}")
    st.stop()

rainfall_df = pd.read_csv(rainfall_path).sort_values("year")
rainfall = rainfall_df["rainfall_mean_mm"].astype(float)
fits = fit_rainfall_distributions(rainfall)
gamma = fits["gamma"]

st.sidebar.markdown("### Policy controls")
st.sidebar.caption("Adjust the contract assumptions. The rainfall levels update from the historical distribution.")
st.sidebar.markdown("**Payout curve**")
trigger_percentile = st.sidebar.slider("Trigger percentile (p)", 5.0, 40.0, 17.5, 0.5, format="%.1f", help="Rainfall below this level starts a payout.")
exit_percentile = st.sidebar.slider("Exit percentile (p)", 1.0, 15.0, 5.0, 0.5, format="%.1f", help="At or below this rainfall level, the policy pays the full limit.")
if exit_percentile >= trigger_percentile:
    st.sidebar.error("Exit percentile must be lower than trigger percentile.")
    st.stop()
st.sidebar.markdown("**Coverage and pricing**")
insured_limit = st.sidebar.slider("Insured limit", min_value=100, max_value=5000, value=1000, step=100, help="Maximum payout per insured unit.")
loading = st.sidebar.slider("Premium loading", min_value=0.0, max_value=75.0, value=27.5, step=2.5, format="%.1f%%", help="Added to expected payout to form the illustrative gross premium.") / 100

trigger_mm = float(rainfall.quantile(trigger_percentile / 100))
exit_mm = float(rainfall.quantile(exit_percentile / 100))
historical_payouts = calculate_payout(rainfall, trigger_mm, exit_mm, insured_limit)
historical_pure = float(np.mean(historical_payouts))
expected_payout = gamma_expected_payout(
    gamma["shape"], gamma["scale"], trigger_mm, exit_mm, insured_limit
)
normal_expected = normal_expected_payout(
    fits["normal"]["mean"], fits["normal"]["sd"], trigger_mm, exit_mm, insured_limit
)
premium = expected_payout * (1 + loading)
probability_any = float(stats.gamma.cdf(
    trigger_mm, gamma["shape"], loc=0, scale=gamma["scale"]
))
probability_full = float(stats.gamma.cdf(
    exit_mm, gamma["shape"], loc=0, scale=gamma["scale"]
))
loss_ratio = expected_payout / premium if premium else np.nan

st.markdown(
    f'<div class="policy-strip"><b>Selected contract</b> &nbsp;·&nbsp; '
    f'Trigger <b>{trigger_mm:,.1f} mm</b> (p{trigger_percentile}) &nbsp;·&nbsp; '
    f'Exit <b>{exit_mm:,.1f} mm</b> (p{exit_percentile}) &nbsp;·&nbsp; '
    f'Limit <b>{insured_limit:,.0f}</b> &nbsp;·&nbsp; Loading <b>{loading:.0%}</b></div>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Historical expected payout", f"{historical_pure:,.2f}", delta=f"{historical_pure - expected_payout:+,.2f} vs gamma")
k2.metric("Gamma expected payout", f"{expected_payout:,.2f}", delta=f"{probability_any:.1%} chance of payout")
k3.metric("Normal expected payout", f"{normal_expected:,.2f}", delta=f"{normal_expected - expected_payout:+,.2f} vs gamma")
k4.metric("Gross premium · gamma", f"{premium:,.2f}", delta=f"{loading:.1%} loading")
k5.metric("Model loss ratio", f"{loss_ratio:.1%}")
st.markdown(
    f'<p class="small-note">All amounts are per selected insured limit of <b>{insured_limit:,.0f}</b> '
    f'&nbsp;·&nbsp; Gamma probability of a full payout: <b>{probability_full:.1%}</b> '
    f'&nbsp;·&nbsp; Normal fit assigns <b>{stats.norm.cdf(0, loc=fits["normal"]["mean"], scale=fits["normal"]["sd"]):.2%}</b> probability to physically impossible negative rainfall.</p>',
    unsafe_allow_html=True,
)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Historical payouts")
        st.markdown('<p class="section-note">Backtested payout in each observed season.</p>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor="white")
        ax.set_facecolor("white")
        bar_colors = ["#d87550" if amount > 0 else "#dbe7df" for amount in historical_payouts]
        ax.bar(rainfall_df["year"], historical_payouts, color=bar_colors, width=0.78)
        ax.set_xlabel("Season year", color="#65766e", labelpad=8)
        ax.set_ylabel("Payout", color="#65766e", labelpad=8)
        ax.grid(axis="y", color="#e8eee9", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#dfe7e1")
        ax.tick_params(colors="#74827b", length=0)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

with right:
    with st.container(border=True):
        st.subheader("Rainfall distribution")
        st.markdown('<p class="section-note">Shaded area marks rainfall levels that trigger a payout.</p>', unsafe_allow_html=True)
        x = np.linspace(0, max(float(rainfall.max()) * 1.08, trigger_mm * 1.2), 500)
        density = stats.gamma.pdf(x, gamma["shape"], loc=0, scale=gamma["scale"])
        fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor="white")
        ax.set_facecolor("white")
        ax.hist(rainfall, bins="fd", density=True, color="#91aa9a", alpha=0.38,
                edgecolor="white", label="Historical seasons")
        ax.plot(x, density, color="#245c46", lw=2.4, label="Fitted gamma")
        payout_region = x <= trigger_mm
        ax.fill_between(x, density, where=payout_region, color="#dc805d", alpha=0.3,
                        label="Payout region")
        ax.axvline(exit_mm, color="#a84e3b", ls="--", lw=1.5, label="Exit")
        ax.axvline(trigger_mm, color="#d18b39", ls="--", lw=1.5, label="Trigger")
        ax.set_xlabel("Seasonal rainfall (mm)", color="#65766e", labelpad=8)
        ax.set_ylabel("Density", color="#65766e", labelpad=8)
        ax.grid(axis="y", color="#e8eee9", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#dfe7e1")
        ax.tick_params(colors="#74827b", length=0)
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

with st.expander("Historical season table"):
    table = rainfall_df[["year", "rainfall_mean_mm"]].copy()
    table["payout"] = historical_payouts
    st.dataframe(table.rename(columns={
        "year": "Year", "rainfall_mean_mm": "Seasonal rainfall (mm)", "payout": "Payout"
    }), width="stretch", hide_index=True)

with st.expander("Model assumptions & limitations"):
    st.markdown("""
    - Uses 44 historical seasons (1981–2024) of district-average Kharif rainfall.
    - Fits a gamma distribution with location fixed at zero; normal pricing is shown as a sensitivity check.
    - Model-based pricing assumes the fitted rainfall distribution remains unchanged. The analytical expectation does not model temporal dependence between seasons.
    - The premium loading is illustrative and does not model actual expenses, capital, taxes, or reinsurance.
    - There are no farm-level rainfall observations, so district rainfall may not match an individual farmer’s experience.
    - Trigger and exit percentiles are selected from this same historical record; the backtest is not out-of-sample.
    """)

st.markdown("""
<div class="small-note" style="padding:1rem 0 .3rem; border-top:1px solid #e3eae4; margin-top:1rem">
<b>How to read these estimates:</b> thresholds are selected from this historical record; the gamma fit uses 44 seasons; the loading is illustrative; and district rainfall does not establish an individual farmer’s losses. See the README and basis-risk notebook for methods and limitations.
</div>
""", unsafe_allow_html=True)
