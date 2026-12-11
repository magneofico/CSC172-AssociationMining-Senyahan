"""NHANES 2021–2023 Diabetes Risk Check.

Run from the project root (so the theme in .streamlit/config.toml is picked up):

    streamlit run app/streamlit_app.py

It reads only the files written by ``python scripts/run_pipeline.py``
(results/*.csv and models/*.joblib); it does not need the raw NHANES data.

Written for a general audience (think readers in their 40s to 60s, not statisticians):
large text, plain words, numbers shown as "N in 100 people", familiar units, and every
technical detail moved into a "details" panel instead of being removed.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nhanes_ml import clustering as K  # noqa: E402
from nhanes_ml import config as C  # noqa: E402
from nhanes_ml import features as F  # noqa: E402
from nhanes_ml import modeling as M  # noqa: E402

# --- Design tokens ------------------------------------------------------------
DODGER = "#1E90FF"        # UI accent (buttons, rules, icons)
LILAC = "#8b6fe0"         # data series 1 (validated against orange in light and dark mode)
ORANGE = "#f47230"        # data series 2
TEXT, TEXT_2 = "#1c2430", "#5f6b78"
# Lively interface accents (decoration only; data colors above stay fixed and validated)
TEAL, ROSE, AMBER, VIOLET, GREEN = "#14b8a6", "#e5487a", "#f5a524", "#7c5cff", "#0aac23"
STEP_COLORS = {1: DODGER, 2: TEAL, 3: ROSE, 4: AMBER}
DIVERGING = ["#5a3fb5", "#a996f0", "#efefef", "#f27b7c", "#b52a2b"]  # lilac ↔ gray ↔ red
# Status colors: always shown with an icon and a text label, never alone.
STATUS = {
    "lower": {"label": "Lower than average", "color": "#0aac23", "icon": "check"},
    "average": {"label": "About average", "color": "#8a9aa3", "icon": "minus"},
    "elevated": {"label": "Higher than average", "color": "#f18a59", "icon": "trend_up"},
    "high": {"label": "Much higher than average", "color": "#dc3c3d", "icon": "alert"},
}

# Line icons (Lucide-style paths, 24×24 grid) rendered inline so they follow the text color.
ICON_PATHS = {
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
    "ruler": '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 '
             '0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z"/><path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/>'
             '<path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/>',
    "heart_pulse": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2'
                   'A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/><path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/>',
    "home": '<path d="M3 10.5 12 3l9 7.5"/><path d="M5 9.5V21h14V9.5"/><path d="M10 21v-6h4v6"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-4"/><path d="M12 16V8"/><path d="M17 16v-7"/>',
    "clipboard_check": '<path d="M9 11l3 3L22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "grid": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/>'
            '<rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
             '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "minus": '<path d="M5 12h14"/>',
    "trend_up": '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
    "trend_down": '<path d="m22 17-8.5-8.5-5 5L2 7"/><path d="M16 17h6v-6"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
             '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><path d="M2 12h20"/>'
             '<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
}


def icon(name: str, size: int = 18, stroke: float = 2, color: str = "currentColor") -> str:
    return (f'<svg class="ico" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{ICON_PATHS[name]}</svg>')


st.set_page_config(page_title="Diabetes Risk Check · NHANES", page_icon=":material/monitor_heart:", layout="wide",
                   initial_sidebar_state="collapsed")

DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
ACCENT = DODGER
ACCENT_TEXT = "#5aaeff" if DARK else "#1873cc"  # deeper/lighter dodger for readable text
VALUE_INK = "#c3cad2" if DARK else TEXT_2      # value labels on charts

# Styling uses inherited text colors and translucent fills so it reads in both light and dark themes.
# Text is kept at full strength (no faded gray body text) so it stays easy to read.
st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.2rem; max-width: none;
    /* 20% margins each side (content ≈ 60% of the width), but never squeeze the content below ~900px */
    padding-left: clamp(1.2rem, 20%, calc((100% - 900px) / 2));
    padding-right: clamp(1.2rem, 20%, calc((100% - 900px) / 2)); }}
  .ico {{ flex: 0 0 auto; vertical-align: middle; }}
  [data-testid="stWidgetLabel"] p {{ font-weight: 600; font-size: 1rem; }}
  [data-testid="stTab"] p {{ font-size: 1.05rem; font-weight: 600; }}
  .header-rule {{ border-bottom: 1px solid rgba(128,128,128,.28); margin: 4px 0 12px 0; }}
  .mode-badge {{ display: inline-flex; align-items: center; gap: 5px; font-size: .8rem; font-weight: 650;
    padding: 3px 9px; background: rgba(30,144,255,.10); color: {ACCENT_TEXT}; white-space: nowrap; }}
  .app-header .title {{ font-size: 1.8rem; font-weight: 700; letter-spacing: -0.01em;
    display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
  .app-header .mark {{ width: 40px; height: 40px; background: linear-gradient(135deg, {DODGER}, {VIOLET}); color: #fff;
    display: inline-flex; align-items: center; justify-content: center; }}
  .app-header .sub {{ font-size: 1rem; margin-top: 4px; }}
  .disclaimer {{ display: flex; gap: 10px; align-items: flex-start; border-left: 5px solid {AMBER};
    background: color-mix(in srgb, {AMBER} 10%, transparent); padding: 10px 14px; font-size: .95rem; margin-bottom: 8px; }}
  .lead-text {{ font-size: 1.08rem; margin: -4px 0 6px 0; }}
  .steps {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 6px 0 14px 0; }}
  .steps .s {{ display: flex; align-items: center; gap: 8px; font-size: .95rem;
    background: rgba(128,128,128,.07); padding: 6px 12px; }}
  .steps .n {{ width: 24px; height: 24px; background: {ACCENT}; color: #fff; font-weight: 700;
    display: inline-flex; align-items: center; justify-content: center; font-size: .85rem; }}
  .step-title {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.15rem;
    margin: 2px 0 8px 0; }}
  .step-title .n {{ width: 30px; height: 30px; color: #fff; font-weight: 700;
    display: inline-flex; align-items: center; justify-content: center; }}
  .step-title .opt {{ font-weight: 500; font-size: .9rem; color: {ACCENT_TEXT}; }}
  .section-title {{ display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 1.12rem;
    margin: 2px 0 8px 0; }}
  .section-title .dot {{ width: 32px; height: 32px;
    display: inline-flex; align-items: center; justify-content: center; }}
  .results-header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;
    border-top: 3px solid {ACCENT}; padding-top: 14px; margin-top: 8px; scroll-margin-top: 72px; }}
  .results-header .rh-title {{ margin: 0; font-size: 1.6rem; font-weight: 700; }}
  .results-header .meta {{ font-size: .9rem; display: inline-flex; gap: 6px; align-items: center; }}
  .verdict {{ display: flex; gap: 16px; align-items: center; padding: 16px 20px; margin: 8px 0 4px 0;
    border-left: 8px solid var(--vc); background: color-mix(in srgb, var(--vc) 13%, transparent); }}
  .verdict .vi {{ width: 46px; height: 46px; background: var(--vc); display: inline-flex;
    align-items: center; justify-content: center; flex: 0 0 auto; }}
  .verdict .vt {{ font-size: .9rem; font-weight: 650; text-transform: uppercase; letter-spacing: .05em; }}
  .verdict .vv {{ font-size: 1.7rem; font-weight: 750; line-height: 1.2; }}
  .risk-card {{ border: 1px solid rgba(128,128,128,.3); border-top: 5px solid var(--cc); padding: 18px 20px;
    height: 100%; background: color-mix(in srgb, var(--cc) 4%, transparent); }}
  .risk-card .rc-label {{ display: flex; align-items: center; gap: 8px; font-size: 1.05rem; font-weight: 700; }}
  .risk-card .rc-label .ico {{ color: var(--cc); }}
  .risk-card .big {{ font-size: 2.3rem; font-weight: 750; line-height: 1.15; margin: 8px 0 2px 0; }}
  .risk-card .big small {{ font-size: 1.05rem; font-weight: 600; }}
  .risk-card .cmp {{ font-size: 1rem; margin-bottom: 12px; }}
  .grids {{ display: flex; gap: 22px; flex-wrap: wrap; }}
  .grid-wrap .gl {{ font-size: .88rem; font-weight: 650; margin-bottom: 5px; }}
  .people {{ display: grid; grid-template-columns: repeat(10, 13px); gap: 3px; }}
  .people i {{ width: 13px; height: 13px; display: block; background: rgba(128,128,128,.22); }}
  .people i.on {{ background: {LILAC}; }}
  .people.avg i.on {{ background: {TEXT_2}; }}
  .chip {{ display: inline-flex; align-items: center; gap: 7px; font-size: .95rem; font-weight: 650;
    background: rgba(128,128,128,.12); padding: 3px 11px 3px 4px; }}
  .chip .ic {{ width: 22px; height: 22px; display: inline-flex; align-items: center; justify-content: center; }}
  .next-step {{ display: flex; gap: 14px; align-items: flex-start; border-left: 5px solid {ACCENT};
    background: rgba(30,144,255,.07); padding: 16px 20px; font-size: 1.05rem; line-height: 1.55; }}
  .next-step .ico {{ color: {ACCENT}; margin-top: 3px; }}
  .next-step .lead {{ color: {ACCENT_TEXT}; font-weight: 750; font-size: 1.12rem; }}
  .factor-list {{ list-style: none; padding: 0; margin: 4px 0 0 0; }}
  .factor-list li {{ display: flex; gap: 10px; align-items: center; padding: 8px 0; font-size: 1.02rem;
    border-bottom: 1px solid rgba(128,128,128,.18); }}
  .factor-list li:last-child {{ border-bottom: 0; }}
  .factor-list .tag {{ margin-left: auto; font-size: .85rem; font-weight: 650; padding: 2px 8px;
    background: rgba(128,128,128,.12); white-space: nowrap; }}
  .factor-head {{ display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 1.05rem; }}
  .numbers {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; }}
  .numbers .nb {{ border-left: 5px solid var(--nc); background: color-mix(in srgb, var(--nc) 9%, transparent);
    padding: 10px 14px; }}
  .numbers .nl {{ font-size: .85rem; font-weight: 650; }}
  .numbers .nv {{ font-size: 1.3rem; font-weight: 700; }}
  .numbers .nn {{ font-size: .9rem; }}
  .empty {{ border: 1px dashed rgba(128,128,128,.5); padding: 28px; text-align: center; font-size: 1.02rem; }}
  .pattern {{ border: 1px solid rgba(128,128,128,.28); border-left: 5px solid {ROSE}; padding: 12px 16px; margin-bottom: 8px;
    display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
  .pattern .who {{ flex: 1 1 320px; font-size: 1.02rem; }}
  .pattern .who b {{ font-weight: 700; }}
  .pattern .rate {{ font-size: 1.45rem; font-weight: 750; white-space: nowrap; }}
  .pattern .rate small {{ font-size: .9rem; font-weight: 600; }}
  .pattern .x {{ font-size: .95rem; font-weight: 700; padding: 3px 10px; color: #fff; background: {ROSE};
    white-space: nowrap; }}
  .pheno-card {{ border: 1px solid rgba(128,128,128,.3); border-top: 5px solid var(--pc); padding: 14px 16px;
    height: 100%; background: color-mix(in srgb, var(--pc) 6%, transparent); }}
  .pheno-card .name {{ font-weight: 700; font-size: 1.05rem; display: flex; align-items: flex-start; gap: 8px; }}
  .pheno-card .name .ico {{ margin-top: 3px; }}
  .pheno-card .name .ico {{ color: var(--pc); }}
  .pheno-card .share {{ font-size: 1.7rem; font-weight: 750; }}
  .pheno-card .meta {{ font-size: .95rem; }}
  .big-stat {{ font-size: 2.2rem; font-weight: 750; line-height: 1.1; }}
  .pop-note {{ display: flex; gap: 10px; align-items: flex-start; border-left: 5px solid {ACCENT};
    background: rgba(30,144,255,.07); padding: 12px 16px; font-size: .98rem; margin: 4px 0 12px 0; }}
  .pop-note .ico {{ color: {ACCENT}; margin-top: 2px; }}
  .st-key-analyze button, .st-key-find_pheno button {{ min-height: 3.2rem; border: 0;
    background: linear-gradient(90deg, {DODGER}, {VIOLET}); box-shadow: 0 4px 14px rgba(30,144,255,.30); }}
  .st-key-analyze button:hover, .st-key-find_pheno button:hover {{ filter: brightness(1.08); }}
  .st-key-step1, .st-key-step2, .st-key-step3, .st-key-step4 {{ border-left: 5px solid var(--sc) !important; }}
  .st-key-step1 {{ --sc: {DODGER}; background: color-mix(in srgb, {DODGER} 4%, transparent); }}
  .st-key-step2 {{ --sc: {TEAL}; background: color-mix(in srgb, {TEAL} 4%, transparent); }}
  .st-key-step3 {{ --sc: {ROSE}; background: color-mix(in srgb, {ROSE} 4%, transparent); }}
  .st-key-step4 {{ --sc: {AMBER}; background: color-mix(in srgb, {AMBER} 5%, transparent); }}
  .st-key-analyze button p, .st-key-find_pheno button p {{ font-size: 1.15rem; font-weight: 700; }}
  /* Rounded corners on a few small elements only; cards, boxes, inputs and other buttons stay square. */
  .st-key-analyze button, .st-key-find_pheno button {{ border-radius: 999px; }}
  .chip, .mode-badge, .factor-list .tag, .pattern .x {{ border-radius: 999px; }}
  .step-title .n, .section-title .dot, .chip .ic {{ border-radius: 50%; }}
  /* Phones and narrow windows */
  @media (max-width: 640px) {{
    .block-container {{ padding-top: 2.6rem; }}
    .app-header .title {{ font-size: 1.45rem; gap: 10px; }}
    .app-header .mark {{ width: 34px; height: 34px; }}
    .app-header .sub {{ font-size: .98rem; }}
    .st-key-hdr_ctrl {{ justify-content: flex-start !important; flex-wrap: wrap; }}
    .disclaimer, .pop-note {{ font-size: .92rem; padding: 10px 12px; }}
    /* tabs wrap onto two rows as tappable chips instead of scrolling sideways */
    [role="tablist"] {{ flex-wrap: wrap; overflow-x: visible !important; gap: 6px; }}
    [role="tablist"]::after {{ display: none; }}  /* the sliding underline */
    [data-testid="stTab"] {{ margin: 0 !important; padding: 8px 12px; border-radius: 999px;
      background: rgba(128,128,128,.09); }}
    [data-testid="stTab"][aria-selected="true"] {{ background: color-mix(in srgb, {DODGER} 16%, transparent); }}
    [data-testid="stTab"] p {{ font-size: .98rem; }}
    /* keep feet + inches and top + bottom blood pressure side by side */
    .st-key-pair_height [data-testid="stHorizontalBlock"], .st-key-pair_bp [data-testid="stHorizontalBlock"] {{
      flex-wrap: nowrap; gap: .6rem; }}
    .st-key-pair_height [data-testid="stColumn"], .st-key-pair_bp [data-testid="stColumn"] {{
      min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }}
    .st-key-pair_bp [data-testid="stColumn"]:last-child {{ display: none; }}
    .step-title {{ font-size: 1.05rem; }}
    .verdict {{ padding: 12px 14px; gap: 12px; }}
    .verdict .vi {{ width: 38px; height: 38px; }}
    .verdict .vv {{ font-size: 1.35rem; }}
    .risk-card, .pheno-card {{ padding: 14px; margin-bottom: 10px; }}
    .risk-card .big {{ font-size: 1.9rem; }}
    .grids {{ gap: 16px; flex-wrap: nowrap; }}
    .people {{ grid-template-columns: repeat(10, 10px); gap: 2px; }}
    .people i {{ width: 10px; height: 10px; }}
    .next-step {{ padding: 12px 14px; gap: 10px; font-size: 1rem; }}
    .results-header .rh-title {{ font-size: 1.4rem; }}
    .pattern {{ padding: 10px 12px; gap: 8px; }}
    .pattern .rate {{ font-size: 1.25rem; }}
  }}
  .footer {{ font-size: .85rem; margin-top: 28px; border-top: 1px solid rgba(128,128,128,.28); padding-top: 10px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    out = {}
    for target in M.TARGETS:
        path = C.MODELS / f"screening_{target}.joblib"
        if path.exists():
            out[target] = joblib.load(path)
    pheno = C.MODELS / "phenotypes.joblib"
    return out, (joblib.load(pheno) if pheno.exists() else None)


@st.cache_data
def load_csv(name: str) -> pd.DataFrame | None:
    path = C.RESULTS / name
    return pd.read_csv(path) if path.exists() else None


screening, phenotypes = load_models()
rules = load_csv("rules_weighted.csv")
cv_summary = load_csv("screening_cv_summary.csv")
profiles = load_csv("cluster_profiles.csv")
enrichment = load_csv("cluster_enrichment.csv")
subgroup_perf = load_csv("screening_subgroups.csv")
bmi_cutoffs = load_csv("asian_bmi_cutoffs.csv")

if not screening or rules is None or phenotypes is None:
    st.error("Model or result files are missing. From the project root, run:\n\n"
             "`python scripts/run_pipeline.py`")
    st.stop()

MODEL_NAME = "Logistic regression"  # as accurate as XGBoost here, and its reasons can be explained


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def section(title: str, icon_name: str, color: str = DODGER) -> None:
    st.markdown(f'<div class="section-title"><span class="dot" style="color:{color};background:'
                f'color-mix(in srgb, {color} 14%, transparent)">{icon(icon_name, 18)}</span>{title}</div>',
                unsafe_allow_html=True)


def step(n: int, title: str, optional: bool = False) -> None:
    opt = '<span class="opt">optional</span>' if optional else ""
    st.markdown(f'<div class="step-title"><span class="n" style="background:{STEP_COLORS[n]}">{n}</span>{title}{opt}'
                f'</div>', unsafe_allow_html=True)


def status_for(ratio: float) -> str:
    if ratio < 0.75:
        return "lower"
    if ratio < 1.5:
        return "average"
    if ratio < 3:
        return "elevated"
    return "high"


def chip(key: str) -> str:
    s = STATUS[key]
    return (f'<span class="chip"><span class="ic" style="background:{s["color"]}">'
            f'{icon(s["icon"], 14, 3, "#ffffff")}</span>{s["label"]}</span>')


def in_100(p: float) -> str:
    """A probability as a natural frequency, which most people read more easily than a percentage."""
    if p >= 0.995:
        return "all"
    if p >= 0.0095:
        return f"{p * 100:.0f} in 100"
    return f"{max(p * 1000, 1):.0f} in 1,000"


def people_grid(p: float, label: str, avg: bool = False) -> str:
    on = int(round(p * 100))
    cells = "".join('<i class="on"></i>' if i < on else "<i></i>" for i in range(100))
    return (f'<div class="grid-wrap"><div class="gl">{label}</div>'
            f'<div class="people{" avg" if avg else ""}" role="img" aria-label="{label}: {in_100(p)}">'
            f'{cells}</div></div>')


def risk_card(title: str, p: float, base: float, who: str, color: str = VIOLET) -> str:
    return f"""
    <div class="risk-card" style="--cc:{color}">
      <div class="rc-label">{icon("droplet", 18)}{title}</div>
      <div class="big">{in_100(p)} <small>people like you</small></div>
      <div class="cmp">For {who}: <b>{in_100(base)}</b>.</div>
      <div class="grids">{people_grid(p, "People like you")}{people_grid(base, "Average", avg=True)}</div>
      <div style="margin-top:12px">{chip(status_for(p / base))}</div>
    </div>"""


# ---------------------------------------------------------------------------
# Sidebar (collapsed by default; background information only)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/info: About this tool")
    st.write("Estimates the chance that someone has **diabetes without knowing it**, using things you can "
             "measure at home. It learned from a large US health survey of about 5,000 adults who had never "
             "been told they have diabetes.")
    st.markdown("**:material/lock: Privacy**")
    st.write("Nothing you type is saved or sent anywhere. Closing the page erases it.")
    st.markdown("**:material/dark_mode: Text too bright or too dark?**")
    st.write("Use the **Dark mode / Light mode** button at the top right.")
    st.divider()
    st.caption("CSC172 Machine Learning · Kristoffer Neo Senyahan · MSU-IIT")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
POP_US, POP_PH = "General (US adults)", "Filipino / Asian"
POP_LABELS = {POP_US: ":material/flag: United States", POP_PH: ":material/public: Filipino / Asian"}
# The mode is mirrored in the URL (?mode=filipino) so it survives the reload that switches the theme.
if "population" not in st.session_state:
    st.session_state["population"] = POP_PH if st.query_params.get("mode") == "filipino" else POP_US

h_title, h_ctrl = st.columns([3, 2], vertical_alignment="center", gap="small")
h_ctrl = h_ctrl.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small",
                          key="hdr_ctrl")
with h_ctrl:
    population = st.segmented_control(
        "Version", [POP_US, POP_PH], required=True, key="population", format_func=POP_LABELS.get,
        label_visibility="collapsed",
        help="Filipino / Asian uses Asian body-size limits, pesos for income, and compares you with "
             "adults of Asian descent.")
PH = population == POP_PH
if PH:
    st.query_params["mode"] = "filipino"
elif "mode" in st.query_params:
    del st.query_params["mode"]
with h_ctrl:
    toggle_theme = st.button("Light mode" if DARK else "Dark mode",
                             icon=":material/light_mode:" if DARK else ":material/dark_mode:", key="theme_toggle")
with h_title:
    badge = (f'<span class="mode-badge">{icon("globe", 13)}Filipino / Asian version</span>' if PH
             else f'<span class="mode-badge">{icon("target", 13)}US version</span>')
    st.markdown(f"""
<div class="app-header">
  <div class="title"><span class="mark">{icon("activity", 22, 2.4)}</span>Diabetes Risk Check{badge}</div>
  <div class="sub">Could you have diabetes without knowing it? Find out in about a minute. No blood test needed.</div>
</div>""", unsafe_allow_html=True)

st.markdown(f"""<div class="header-rule"></div>
<div class="disclaimer">{icon("shield", 20)}<div><b>This is not a diagnosis.</b> It is an estimate based on
people like you. Only a blood test at a clinic or lab (HbA1c or fasting blood sugar) can tell you for sure.</div></div>""",
            unsafe_allow_html=True)

if DARK and "theme_defaulted" not in st.session_state:
    # Light mode is the default. Streamlit otherwise follows the device setting, so on a dark-mode
    # device with no saved choice (or "System"), save "Light" once and reload. A choice made with the button is kept.
    st.session_state["theme_defaulted"] = True
    st.iframe("""<script>
      const p = window.parent, k = `stActiveTheme-${p.location.pathname}-v2`;
      const saved = p.localStorage.getItem(k);  // Streamlit itself stores "System" on first visit
      if (!saved || saved === JSON.stringify("System")) {
        p.localStorage.setItem(k, JSON.stringify("Light")); p.location.reload();
      }
    </script>""", height=1)

if toggle_theme:
    # Streamlit keeps the chosen theme in the browser's localStorage; set it and reload the page.
    st.iframe(f"""<script>
      const p = window.parent;
      p.localStorage.setItem(`stActiveTheme-${{p.location.pathname}}-v2`, JSON.stringify("{'Light' if DARK else 'Dark'}"));
      p.location.reload();
    </script>""", height=1)

tab_screen, tab_rules, tab_pheno, tab_perf = st.tabs([
    ":material/stethoscope: Check my risk",
    ":material/hub: Who's at risk?",
    ":material/groups: Health types",
    ":material/verified: Accuracy",
])

# ---------------------------------------------------------------------------
# Unit and income conversions
# ---------------------------------------------------------------------------
CM_PER_IN, KG_PER_LB = 2.54, 0.45359237

# US income is asked as a yearly range and converted to NHANES's income-to-poverty ratio with the
# 2023 HHS poverty guideline (48 contiguous states).
POVERTY_BASE, POVERTY_PER_PERSON = 14_580, 5_140
INCOME_RANGES = {
    "Prefer not to say": None, "Under $20,000": 15_000, "$20,000 – $34,999": 27_500,
    "$35,000 – $49,999": 42_500, "$50,000 – $74,999": 62_500, "$75,000 – $99,999": 87_500,
    "$100,000 – $149,999": 125_000, "$150,000 or more": 175_000,
}
EDUCATION = {
    "Prefer not to say": np.nan, "Less than 9th grade": 1, "Some high school": 2, "High school / GED": 3,
    "Some college or associate degree": 4, "College graduate or more": 5,
}
# Filipino / Asian version: monthly income in pesos, expressed as a multiple of the Philippine
# poverty line (PSA 2023: ₱13,873 a month for a family of five). This approximates the US measure.
PH_POVERTY_MONTHLY_PER_PERSON = 13_873 / 5
PH_INCOME_RANGES = {
    "Prefer not to say": None, "Under ₱10,000": 7_000, "₱10,000 – ₱19,999": 15_000,
    "₱20,000 – ₱39,999": 30_000, "₱40,000 – ₱69,999": 55_000, "₱70,000 – ₱119,999": 95_000,
    "₱120,000 – ₱199,999": 160_000, "₱200,000 or more": 250_000,
}
PH_EDUCATION = {
    "Prefer not to say": np.nan, "Elementary or less": 1, "Some high school": 2,
    "High school graduate (incl. senior high)": 3, "Some college or vocational": 4, "College graduate or more": 5,
}


def income_ratio(label: str, household: int, ph: bool) -> float:
    mid = (PH_INCOME_RANGES if ph else INCOME_RANGES)[label]
    if mid is None:
        return np.nan  # the model fills this in with the survey median
    if ph:
        return min(mid / (PH_POVERTY_MONTHLY_PER_PERSON * household), 5.0)
    return min(mid / (POVERTY_BASE + POVERTY_PER_PERSON * (household - 1)), 5.0)  # NHANES caps it at 5


def body_size(bmi: float, waist_cm: float, male: bool, asian: bool, metric: bool) -> tuple[str, str, bool]:
    """Plain BMI class, the waist limit as text, and whether the waist is over it."""
    over, obese = (C.ASIAN_BMI_OVERWEIGHT, C.ASIAN_BMI_OBESE) if asian else (C.BMI_OVERWEIGHT, C.BMI_OBESE)
    if bmi < C.BMI_HEALTHY_LOW:
        cls = "Underweight"
    elif bmi < over:
        cls = "Healthy weight"
    elif bmi < obese:
        cls = "Overweight"
    else:
        cls = "Obese"
    if asian:
        cut = C.ASIAN_WAIST_HIGH_MALE if male else C.ASIAN_WAIST_HIGH_FEMALE
    else:
        cut = C.WAIST_HIGH_MALE if male else C.WAIST_HIGH_FEMALE
    cut_txt = f"{cut} cm" if metric else f"{cut / CM_PER_IN:.0f} in"
    return cls, cut_txt, waist_cm >= cut


# Plain names for what the model uses. Related measures are added together so the explanation
# does not contradict itself (BMI and waist size move together, so their separate weights can
# point in opposite directions even though "bigger body" always means "higher risk").
DRIVER_GROUPS = {
    "age": "age", "bmi": "body", "waist": "body", "whtr": "body", "sbp": "bp", "dbp": "bp", "pulse": "pulse",
    "income_ratio": "income", "education": "education", "male": "sex", "us_born": "born", "race": "race",
}


def driver_names(sex: str, us_born: bool, ph: bool) -> dict:
    return {
        "age": "Your age",
        "body": "Your body size (weight and waist)",
        "bp": "Your blood pressure",
        "income": "Your household income",
        "education": "Your schooling",
        "sex": f"Being {sex.lower()}",
        "born": "Being born in the US" if us_born else "Being born outside the US",
        "race": "Asian ancestry" if ph else "Your race / ethnicity",
    }


with tab_screen:
    meta = screening["undx_diabetes"]["meta"]
    st.markdown('<div class="lead-text">Answer a few questions. Most people finish in about a minute. '
                'This is for adults who have <b>never</b> been told they have diabetes.</div>',
                unsafe_allow_html=True)
    if PH:
        st.markdown(f'<div class="pop-note">{icon("globe", 18)}<div><b>Filipino / Asian version.</b> '
                    'Compares you with adults of Asian descent (Filipino Americans are counted in this group) and '
                    'uses the lower body-size limits recommended for Asians. Income is asked in pesos. '
                    'The survey was done in the US, so this has <b>not yet been tested on people living in the '
                    'Philippines</b>.</div></div>', unsafe_allow_html=True)
    else:
        st.caption(":material/public: Filipino or of Asian descent? Choose **Filipino / Asian** at the top right.")

    # --- Step 1: about you ---------------------------------------------------
    with st.container(border=True, key="step1"):
        step(1, "About you")
        a1, a2, a3 = st.columns([1, 1, 1.4], gap="medium")
        age = a1.number_input("Your age", 18, 80, 48 if PH else 45, key=f"age_{PH}",
                              help="Ages 18 to 80. If you are older than 80, enter 80.")
        sex = a2.radio("You are", ["Female", "Male"], horizontal=True, key="sex")
        if PH:
            race = C.ASIAN_GROUP
            born = a3.radio("Where were you born?", ["Philippines / outside the US", "In the US"],
                            horizontal=True, key="born_ph")
            us_born = born == "In the US"
        else:
            race_labels = {r: r.replace("Non-Hispanic ", "") for r in meta["races"]}
            race = a3.selectbox("Your race / ethnicity", meta["races"], key="race",
                                index=meta["races"].index("Non-Hispanic White"), format_func=race_labels.get)
            us_born = st.radio("Were you born in the US?", ["Yes", "No"], horizontal=True, key="born_us") == "Yes"

    # --- Step 2: body size ---------------------------------------------------
    with st.container(border=True, key="step2"):
        step(2, "Your height, weight and waist")
        if "units" not in st.session_state:
            st.session_state["units"] = "metric" if PH else "imperial"
        units = st.segmented_control("Units", ["imperial", "metric"], key="units", required=True,
                                     format_func={"imperial": "Feet & pounds",
                                                  "metric": "Centimeters & kilos"}.get)
        metric = units == "metric"
        b1, b2, b3 = st.columns(3, gap="medium")
        if metric:
            height_cm = b1.number_input("Height (cm)", 130.0, 210.0, 160.0 if PH else 170.0, step=1.0, format="%.0f",
                                        key=f"h_cm_{PH}")
            weight_kg = b2.number_input("Weight (kg)", 35.0, 250.0, 63.0 if PH else 78.0, step=0.5, format="%.1f",
                                        key=f"w_kg_{PH}")
            waist_cm = b3.number_input("Waist (cm)", 55.0, 180.0, 86.0 if PH else 96.0, step=1.0, format="%.0f",
                                       key=f"wa_cm_{PH}")
        else:
            with b1:
                f_, i_ = st.container(key="pair_height").columns(2, gap="small")
                ft = f_.number_input("Height (feet)", 4, 7, 5, key=f"h_ft_{PH}")
                inch = i_.number_input("and inches", 0, 11, 3 if PH else 7, key=f"h_in_{PH}")
            height_cm = (ft * 12 + inch) * CM_PER_IN
            weight_kg = b2.number_input("Weight (pounds)", 80, 550, 139 if PH else 172, step=1,
                                        key=f"w_lb_{PH}") * KG_PER_LB
            waist_cm = b3.number_input("Waist (inches)", 22.0, 70.0, 34.0 if PH else 38.0, step=0.5, format="%.1f",
                                       key=f"wa_in_{PH}") * CM_PER_IN
        st.caption(":material/straighten: **How to measure your waist:** wrap a tape measure around your bare "
                   "belly, just above your hip bones (about level with your belly button). Breathe out normally, "
                   "then read the tape. Your pants size is usually smaller than your real waist, so measure if "
                   "you can.")

    # --- Step 3: blood pressure ------------------------------------------------
    with st.container(border=True, key="step3"):
        step(3, "Your blood pressure")
        knows_bp = st.radio("Do you know a recent blood pressure reading?",
                            ["Yes", "No, skip this"], horizontal=True, key="knows_bp") == "Yes"
        if knows_bp:
            p1, p2, _ = st.container(key="pair_bp").columns([1, 1, 1], gap="medium")
            sbp = p1.number_input("Top number", 80, 220, 122, key="sbp",
                                  help="The larger number, for example the 120 in 120/80.")
            dbp = p2.number_input("Bottom number", 40, 140, 76, key="dbp",
                                  help="The smaller number, for example the 80 in 120/80.")
        else:
            sbp = dbp = np.nan
            st.caption("No problem. The tool will use a typical value instead. Many pharmacies have a free "
                       "blood pressure machine if you want to add it later.")

    # --- Step 4: optional background ---------------------------------------
    with st.container(border=True, key="step4"):
        step(4, "Income and schooling", optional=True)
        st.caption("These make the estimate slightly more accurate. You can leave them as *Prefer not to say*.")
        o1, o2, o3 = st.columns([1.5, 0.8, 1.6], gap="medium")
        if PH:
            income_label = o1.selectbox("Household income per month", list(PH_INCOME_RANGES), key="inc_ph")
            edu = o3.selectbox("Highest schooling", list(PH_EDUCATION), key="edu_ph")
        else:
            income_label = o1.selectbox("Household income per year, before tax", list(INCOME_RANGES), key="inc_us")
            edu = o3.selectbox("Highest schooling", list(EDUCATION), key="edu_us")
        household = o2.number_input("People at home", 1, 15, 4 if PH else 2, key=f"hh_{PH}",
                                    help="Everyone who lives with you and shares the income, including you.",
                                    disabled=income_label == "Prefer not to say")

    _, bmid, _ = st.columns([1, 1.4, 1])
    submitted = bmid.button("See my result", type="primary", icon=":material/arrow_downward:",
                            width="stretch", key="analyze")

    bmi = weight_kg / (height_cm / 100) ** 2
    # Shared with the "4 health types" tab so people do not have to type their body size twice.
    st.session_state["body_now"] = {"bmi": bmi, "waist": waist_cm, "sbp": sbp, "dbp": dbp, "metric": metric}

    if submitted:
        with st.spinner("Working out your result…"):
            person = pd.DataFrame([{
                "age": age, "bmi": bmi, "waist": waist_cm, "whtr": waist_cm / height_cm, "sbp": sbp, "dbp": dbp,
                "pulse": np.nan,  # not asked: filled in with the survey's typical value
                "income_ratio": income_ratio(income_label, household, PH),
                "education": (PH_EDUCATION if PH else EDUCATION)[edu],
                "male": int(sex == "Male"), "us_born": int(us_born), "race": race,
            }])[M.FEATURES]
            res = {"bmi": bmi, "waist_cm": waist_cm, "metric": metric, "age": age, "ph": PH,
                   "sbp": sbp, "dbp": dbp, "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                   "body": body_size(bmi, waist_cm, sex == "Male", PH, metric)}
            for target in M.TARGETS:
                b = screening[target]
                base = (b["meta"]["prevalence_by_race"][C.ASIAN_GROUP]["weighted_prevalence"] if PH
                        else b["meta"]["weighted_prevalence"])
                res[target] = (float(b["models"][MODEL_NAME].predict_proba(person)[:, 1][0]), base)

            # How each answer moves the estimate, relative to an average adult in the survey
            # (logistic-regression coefficient × the person's standardized value).
            lr = screening["undx_diabetes"]["models"][MODEL_NAME]
            pre, clf = lr.named_steps["pre"], lr.named_steps["clf"]
            contrib = pd.Series(clf.coef_[0] * pre.transform(person)[0], index=pre.get_feature_names_out())
            # Yes/no answers are not rescaled by the pipeline, so measure them against the most common
            # answer in the survey (female, born in the US), the same way race is measured against White.
            typical = pre.named_transformers_["bin"].statistics_
            for name, value in zip(M.BINARY_FEATURES, typical):
                contrib[f"bin__{name}"] -= clf.coef_[0][list(contrib.index).index(f"bin__{name}")] * value
            raw = contrib.groupby(lambda n: "race" if n.startswith("cat__") else n.split("__", 1)[1]).sum()
            grouped = raw.groupby(DRIVER_GROUPS).sum()
            skip = {"pulse"} | ({"bp"} if np.isnan(sbp) else set())
            skip |= {"income"} if np.isnan(person["income_ratio"].iloc[0]) else set()
            skip |= {"education"} if np.isnan(person["education"].iloc[0]) else set()
            grouped = grouped.drop(index=[k for k in skip if k in grouped.index])
            names = driver_names(sex, us_born, PH)
            res["drivers"] = grouped.rename(index=names)
            time.sleep(0.4)
        st.session_state["analysis"] = res

    res = st.session_state.get("analysis")
    if res is None:
        st.markdown(f'<div class="empty">{icon("activity", 30, 1.6)}<br><b>Your result will appear here.</b><br>'
                    'Fill in the steps above, then press <b>See my result</b>.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="results-header" id="results"><div class="rh-title">Your result</div>'
                    f'<span class="meta">{icon("clock", 15)}{res["time"]}'
                    f'{" · Filipino / Asian version" if res["ph"] else ""}</span></div>', unsafe_allow_html=True)
        st.caption("Changed an answer? Press **See my result** again to update.")

        p_d, b_d = res["undx_diabetes"]
        p_g, b_g = res["undx_dysglycemia"]
        level = status_for(p_d / b_d)
        s = STATUS[level]
        st.markdown(f"""<div class="verdict" style="--vc:{s['color']}">
          <span class="vi">{icon(s['icon'], 26, 3, '#ffffff')}</span>
          <div><div class="vt">Your chance of hidden diabetes</div><div class="vv">{s['label']}</div></div>
        </div>""", unsafe_allow_html=True)
        st.write("")

        who = "the average Asian adult" if res["ph"] else "the average adult"
        k1, k2 = st.columns(2, gap="medium")
        k1.markdown(risk_card("Have diabetes and don't know it", p_d, b_d, who, ROSE), unsafe_allow_html=True)
        k2.markdown(risk_card("Have borderline-high or high blood sugar and don't know it", p_g, b_g, who, AMBER),
                    unsafe_allow_html=True)
        st.caption("\"People like you\" means people in the survey with answers like yours. Each square is one "
                   "person out of 100. Borderline-high blood sugar is also called *prediabetes*.")
        st.write("")

        # What to do next (general guidance based on ADA screening recommendations)
        if level in ("elevated", "high"):
            advice = ("Your chance is higher than average. <b>Ask your doctor or a clinic for a blood sugar test "
                      "(HbA1c or fasting blood sugar).</b> It is quick, and it is the only way to know for sure.")
        else:
            opener = ("Your chance is lower than average." if level == "lower"
                      else "Your chance is about average.")
            if res["age"] >= 35:
                advice = (f"{opener} Even so, the American Diabetes Association recommends <b>a blood sugar test "
                          f"for every adult aged 35 or older</b>, repeated every 3 years if it comes back normal.")
            else:
                advice = (f"{opener} Testing is usually recommended <b>from age 35</b>, or sooner if you are "
                          f"overweight and a parent, brother or sister has diabetes.")
        if res["ph"] and res["bmi"] >= C.ASIAN_BMI_OVERWEIGHT:
            advice += (f"<br><br><b>For Filipinos and other Asians:</b> diabetes often starts at a lower weight. "
                       f"Doctors advise testing from a BMI of {C.ASIAN_BMI_OVERWEIGHT} (instead of 25). Yours is "
                       f"{res['bmi']:.1f}, so <b>a fasting blood sugar (FBS) or HbA1c test is a good idea</b>"
                       f"{'' if level in ('elevated', 'high') else ', even though your result above is not high'}.")
        st.markdown(f'<div class="next-step">{icon("clipboard_check", 24)}<div><span class="lead">What should I do?'
                    f'</span><br>{advice}</div></div>', unsafe_allow_html=True)
        st.write("")

        # Why: plain lists instead of a chart in statistical units
        d = res["drivers"].sort_values(ascending=False)

        def strength(v: float) -> str:
            v = abs(v)
            return "a lot" if v >= 0.6 else "somewhat" if v >= 0.25 else "a little"

        up = [(n, v) for n, v in d.items() if v >= 0.1]
        down = [(n, v) for n, v in list(d.items())[::-1] if v <= -0.1]

        def factor_list(items, empty):
            if not items:
                return f'<ul class="factor-list"><li>{empty}</li></ul>'
            return '<ul class="factor-list">' + "".join(
                f'<li>{n}<span class="tag">{strength(v)}</span></li>' for n, v in items[:4]) + "</ul>"

        with st.container(border=True):
            section("Why did I get this result?", "chart", VIOLET)
            st.caption("Compared with a typical adult in the survey, these answers moved your chance:")
            w1, w2 = st.columns(2, gap="large")
            w1.markdown(f'<div class="factor-head" style="color:{ORANGE}">{icon("trend_up", 20)}Raising your chance'
                        f'</div>{factor_list(up, "Nothing stands out.")}', unsafe_allow_html=True)
            w2.markdown(f'<div class="factor-head" style="color:{LILAC}">{icon("trend_down", 20)}Lowering your chance'
                        f'</div>{factor_list(down, "Nothing stands out.")}', unsafe_allow_html=True)
            body_label = "Your body size (weight and waist)"
            bmi_cls_, _, over_ = res["body"]
            if any(n == body_label for n, _ in down) and (over_ or bmi_cls_ in ("Overweight", "Obese")):
                st.caption("Why does body size *lower* your chance when your numbers below are above the limit? "
                           "Because the comparison is with a typical adult in the survey, who is larger than you. "
                           "Being above the healthy limit still matters for your health.")
            if res["ph"]:
                st.caption("Asian ancestry often shows up as a reason. In the survey, Asian adults had diabetes "
                           "more often than White adults of the same age and size.")

        # Your numbers, in plain words
        bmi_cls, cut_txt, over = res["body"]
        waist_shown = (f'{res["waist_cm"]:.0f} cm' if res["metric"] else f'{res["waist_cm"] / CM_PER_IN:.1f} in')
        if np.isnan(res["sbp"]):
            bp_v, bp_n = "Not given", "Add it if you can"
        else:
            high = res["sbp"] >= 130 or res["dbp"] >= 80
            bp_v = f'{res["sbp"]:.0f}/{res["dbp"]:.0f}'
            bp_n = "Above 130/80, which counts as high" if high else "Under 130/80, normal range"
        with st.container(border=True):
            section("Your numbers", "ruler", TEAL)
            st.markdown(f"""<div class="numbers">
              <div class="nb" style="--nc:{TEAL}"><div class="nl">Body mass index (BMI)</div><div class="nv">{res['bmi']:.1f}</div>
                <div class="nn">{bmi_cls}{' (Asian limits)' if res['ph'] else ''}</div></div>
              <div class="nb" style="--nc:{AMBER}"><div class="nl">Waist</div><div class="nv">{waist_shown}</div>
                <div class="nn">{'Above' if over else 'Under'} the healthy limit of {cut_txt}</div></div>
              <div class="nb" style="--nc:{ROSE}"><div class="nl">Blood pressure</div><div class="nv">{bp_v}</div>
                <div class="nn">{bp_n}</div></div>
            </div>""", unsafe_allow_html=True)
            st.caption("BMI is your weight compared with your height. It is worked out for you.")

        with st.expander("Details for the curious (how this works and what it leaves out)"):
            st.markdown(
                f"- **Where the numbers come from:** NHANES 2021–2023, a US government health survey that took "
                f"blood samples from every participant. The tool looked at people who had *never* been told they "
                f"had diabetes and learned which answers went with a blood test showing diabetes.\n"
                f"- **\"N in 100 people like you\"** is the model's estimated chance (logistic regression): "
                f"{p_d:.1%} for hidden diabetes and {p_g:.1%} for hidden prediabetes or diabetes. The average "
                f"used for comparison is {b_d:.1%} and {b_g:.1%}.\n"
                f"- **The labels** compare you with that average: *lower* (under 0.75×), *about average* "
                f"(0.75–1.5×), *higher* (1.5–3×), *much higher* (3× or more). You are at "
                f"**{p_d / b_d:.1f}×**.\n"
                "- **Not included:** family history, exercise, diet, sleep and medicines. These can change your "
                "real risk.\n"
                "- **Skipped answers** (blood pressure, income, schooling) are filled in with the survey's "
                "typical value. Resting pulse is not asked and is always filled in this way.\n"
                "- **Filipino / Asian version:** compares you with US adults of Asian descent (about 290 people in "
                "the survey, 19 of them with hidden diabetes, so the average is rough). The tool sorts Asian "
                "adults about as well as everyone else, but it has not been tested in the Philippines. Peso "
                "income is compared with the PSA poverty line, which only roughly matches the US measure.")

        if submitted:
            # Bring the results into view so the user sees the outcome of pressing the button.
            st.iframe(f"""<script>
              setTimeout(() => {{
                const el = window.parent.document.getElementById('results');
                if (el) el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
              }}, 350);
              /* run {res['time']} {time.time()} */
            </script>""", height=1)

# ---------------------------------------------------------------------------
# Tab 2 — Who is most at risk? (association rules, in plain words)
# ---------------------------------------------------------------------------
PLAIN_ITEM = {
    "Age 18–39": "aged 18–39", "Age 40–59": "aged 40–59", "Age 60+": "aged 60 or older",
    "Male": "men", "Female": "women",
    "Mexican American": "Mexican American", "Other Hispanic": "other Hispanic",
    "Non-Hispanic White": "White", "Non-Hispanic Black": "Black", "Non-Hispanic Asian": "Asian",
    "Other / Multiracial": "other or mixed race",
    "Healthy BMI (18.5–24.9)": "a healthy weight", "Overweight (BMI 25–29.9)": "overweight",
    "Obese (BMI ≥ 30)": "obesity (BMI 30 or more)", "Large waist (ATP III)": "a large waist",
    "High BP (≥130/80)": "high blood pressure", "High triglycerides (≥150)": "high blood fats (triglycerides)",
    "Low HDL (<40 M / <50 F)": "low \"good\" cholesterol (HDL)", "Low income (PIR < 1.3)": "low income",
}
PLAIN_OUTCOME = {
    "glyc_diabetes": "have diabetes", "undiagnosed_diabetes": "have diabetes and don't know it",
    "glyc_prediabetes": "have borderline-high blood sugar (prediabetes)", "glyc_normal": "have normal blood sugar",
}
OUTCOME_ORDER = ["glyc_diabetes", "undiagnosed_diabetes", "glyc_prediabetes", "glyc_normal"]


def plain_group(label: str) -> str:
    return " + ".join(PLAIN_ITEM.get(p.strip(), p.strip()) for p in label.split(" + "))


with tab_rules:
    st.markdown("#### Which groups of people are most likely to have diabetes?")
    st.markdown('<div class="lead-text">We searched the survey for combinations of traits (like <i>age 60 or '
                'older</i> plus <i>low "good" cholesterol</i>) where diabetes is much more common than usual. '
                'Only patterns that held up to statistical checks are shown.</div>', unsafe_allow_html=True)

    f1, f2 = st.columns([1.3, 2], gap="medium")
    outcome = f1.selectbox("Show groups more likely to…", [o for o in OUTCOME_ORDER if o in set(rules["consequent"])],
                           format_func=PLAIN_OUTCOME.get, key="rule_outcome")
    must_have = f2.multiselect("Only groups that include (optional)", list(PLAIN_ITEM),
                               format_func=PLAIN_ITEM.get, key="rule_must",
                               placeholder="For example: aged 60 or older")

    r = rules[(rules["consequent"] == outcome) & rules["significant"] & (rules["lift"] >= 1)].copy()
    for item in must_have:
        r = r[r["antecedent_label"].str.contains(item, regex=False)]
    r = r.sort_values("lift", ascending=False)
    base_rate = float((r["confidence"] / r["lift"]).median()) if len(r) else np.nan

    if len(r):
        st.markdown(f'<div class="pop-note">{icon("users", 18)}<div>Across all US adults, about '
                    f'<b>{in_100(base_rate)}</b> {PLAIN_OUTCOME[outcome]}. The groups below are well above that.'
                    f'</div></div>', unsafe_allow_html=True)
        for _, row in r.head(8).iterrows():
            st.markdown(f"""<div class="pattern">
              <div class="who">People who are <b>{plain_group(row['antecedent_label'])}</b></div>
              <div class="rate">{in_100(row['confidence'])} <small>{PLAIN_OUTCOME[outcome].split(' (')[0]}</small></div>
              <div class="x">{row['lift']:.1f}× the usual rate</div></div>""", unsafe_allow_html=True)
        if len(r) > 8:
            st.caption(f"Showing the top 8 of {len(r)} groups. The full list is in the details below.")

        with st.expander("Details for the curious (the full list and the statistics)"):
            st.markdown("These are survey-weighted **association rules**. *Share with the outcome* is the rule's "
                        "confidence; *times the usual rate* is its lift, with a 95% range. Rules are kept only if "
                        "they pass a false-discovery-rate test (q < 0.05) and do better than every simpler rule "
                        "inside them.")
            st.dataframe(
                r.assign(group=r["antecedent_label"].map(plain_group))[
                    ["group", "support", "confidence", "lift", "lift_lo", "lift_hi", "q_value", "stability"]]
                .rename(columns={"group": "People who are", "support": "Share of all adults",
                                 "confidence": "Share with the outcome", "lift": "Times the usual rate",
                                 "lift_lo": "Range low", "lift_hi": "Range high", "q_value": "q-value",
                                 "stability": "Found again on resampling"}),
                hide_index=True, width="stretch",
                column_config={"Share of all adults": st.column_config.NumberColumn(format="percent"),
                               "Share with the outcome": st.column_config.NumberColumn(format="percent"),
                               "Found again on resampling": st.column_config.NumberColumn(format="percent"),
                               "Times the usual rate": st.column_config.NumberColumn(format="%.2f×"),
                               "Range low": st.column_config.NumberColumn(format="%.2f"),
                               "Range high": st.column_config.NumberColumn(format="%.2f"),
                               "q-value": st.column_config.NumberColumn(format="%.1e")})
    else:
        st.info("No groups match. Try removing one of the traits you picked.")

# ---------------------------------------------------------------------------
# Tab 3 — 4 health types (clusters)
# ---------------------------------------------------------------------------
PHENO_PLAIN = {
    "Lean, low-risk": ("Lean and healthy", "Below average on every measure. Usually the youngest group."),
    "Hypertensive": ("High blood pressure", "Blood pressure is high, but cholesterol and blood sugar are mostly fine."),
    "Obese, dyslipidemic": ("Heavier, with cholesterol problems",
                            "Large waist, high blood fats and low \"good\" cholesterol. More than half of all "
                            "hidden diabetes is in this group."),
    "Hyperglycemic": ("High blood sugar", "Blood sugar is very high. Most people here already know they have "
                                          "diabetes."),
}

PHENO_COLOR = {"Lean, low-risk": GREEN, "Hypertensive": ROSE, "Obese, dyslipidemic": AMBER, "Hyperglycemic": VIOLET}

with tab_pheno:
    model: K.PhenotypeModel = phenotypes["model"]
    order = ["Lean, low-risk", "Hypertensive", "Obese, dyslipidemic", "Hyperglycemic"]
    prof = profiles.set_index("phenotype").loc[order]
    st.markdown("#### Most adults fall into one of 4 health types")
    st.markdown('<div class="lead-text">A computer sorted everyone in the survey by 9 health measurements '
                '(weight, waist, blood pressure, blood sugar and cholesterol) and found four groups of people '
                'who look alike. The same four groups came back when we repeated it on different samples.</div>',
                unsafe_allow_html=True)
    st.write("")

    cols = st.columns(4, gap="small")
    for col, name in zip(cols, order):
        row = prof.loc[name]
        title, blurb = PHENO_PLAIN[name]
        col.markdown(f"""<div class="pheno-card" style="--pc:{PHENO_COLOR[name]}"><div class="name">{icon("users", 17)}{title}</div>
            <div class="share">{row['population_share'] * 100:.0f} in 100</div>
            <div class="meta">US adults</div>
            <div class="meta" style="margin-top:8px">Have diabetes: <b>{in_100(row['glyc_diabetes'])}</b><br>
              Have it without knowing: <b>{in_100(row['undiagnosed_diabetes'])}</b></div>
            <div class="meta" style="margin-top:8px">{blurb}</div></div>""", unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        section("Which type am I closest to?", "search", AMBER)
        st.caption("You need results from a recent routine blood test. Your height, weight, waist and blood "
                   "pressure are taken from the **Check my risk** tab.")
        body = st.session_state.get("body_now")
        lab_units = st.segmented_control("Your lab report uses", ["mg/dL", "mmol/L"], required=True,
                                         default="mmol/L" if PH else "mg/dL", key=f"lab_units_{PH}",
                                         help="Philippine labs usually report mmol/L; US labs usually mg/dL.")
        mmol = lab_units == "mmol/L"
        with st.form("pheno_form", border=False):
            a, b, c = st.columns(3, gap="medium")
            a1c = a.number_input("HbA1c (%)", 4.0, 15.0, 5.5, step=0.1, format="%.1f", key="p_a1c",
                                 help="Your average blood sugar over the past 3 months.")
            if mmol:
                fpg = b.number_input("Fasting blood sugar, FBS (mmol/L)", 3.0, 25.0, 5.5, step=0.1, format="%.1f", key="p_fpg_m") * 18.016
                trig = c.number_input("Triglycerides (mmol/L)", 0.3, 12.0, 1.2, step=0.1, format="%.1f", key="p_trig_m") * 88.57
                hdl = a.number_input("HDL, \"good\" cholesterol (mmol/L)", 0.4, 3.2, 1.3, step=0.05, key="p_hdl_m") * 38.67
                tchol = b.number_input("Total cholesterol (mmol/L)", 2.3, 10.5, 4.9, step=0.1, format="%.1f", key="p_tc_m") * 38.67
            else:
                fpg = b.number_input("Fasting blood sugar (mg/dL)", 60, 400, 100, key="p_fpg")
                trig = c.number_input("Triglycerides (mg/dL)", 30, 1000, 110, key="p_trig")
                hdl = a.number_input("HDL, \"good\" cholesterol (mg/dL)", 15, 120, 52, key="p_hdl")
                tchol = b.number_input("Total cholesterol (mg/dL)", 90, 400, 190, key="p_tc")
            bp_known = body is not None and not np.isnan(body["sbp"])
            sbp_p = c.number_input("Blood pressure, top number", 80, 220,
                                   int(body["sbp"]) if bp_known else 122, key="p_sbp")
            dbp_p = c.number_input("Blood pressure, bottom number", 40, 140,
                                   int(body["dbp"]) if bp_known else 76, key="p_dbp")
            _, mid, _ = st.columns([1, 1.4, 1])
            find = mid.form_submit_button("Find my type", type="primary", icon=":material/search:",
                                          width="stretch", key="find_pheno")
        if find and body is not None:
            lab = {"bmi": body["bmi"], "waist": body["waist"], "sbp": sbp_p, "dbp": dbp_p, "a1c": a1c,
                   "fpg": fpg, "trig": trig, "hdl": hdl, "tchol": tchol}
            with st.spinner("Comparing you with the four types…"):
                cluster = int(model.predict(pd.DataFrame([lab]))[0])
                time.sleep(0.3)
            st.session_state["phenotype"] = model.names_[cluster]
        if "phenotype" in st.session_state:
            title, blurb = PHENO_PLAIN[st.session_state["phenotype"]]
            st.markdown(f'<div class="next-step">{icon("users", 24)}<div><span class="lead">You are closest to: '
                        f'{title}</span><br>{blurb}</div></div>', unsafe_allow_html=True)

    with st.expander("Details for the curious (how common each condition is in each type)"):
        enr = enrichment.set_index("phenotype").loc[order].drop(columns=["cluster"], errors="ignore")
        keep = ["glyc_diabetes", "undiagnosed_diabetes", "glyc_prediabetes", "glyc_normal", "bmi_obese",
                "central_obesity", "high_bp", "high_trig", "low_hdl", "age_18_39", "age_60_plus", "male"]
        long = (enr[keep].reset_index().melt(id_vars="phenotype", var_name="item", value_name="lift")
                .assign(item_label=lambda d: d["item"].map(F.label),
                        type_label=lambda d: d["phenotype"].map(lambda n: PHENO_PLAIN[n][0]),
                        log2=lambda d: np.log2(d["lift"].clip(lower=1 / 16))))
        type_order = [PHENO_PLAIN[n][0] for n in order]
        heat = alt.Chart(long).mark_rect(stroke="white", strokeWidth=2).encode(
            x=alt.X("item_label:N", sort=[F.label(i) for i in keep], title=None,
                    axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=220, labelFontSize=12)),
            y=alt.Y("type_label:N", sort=type_order, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
            color=alt.Color("log2:Q", scale=alt.Scale(domain=[-3, 3], range=DIVERGING), legend=None),
            tooltip=[alt.Tooltip("type_label:N", title="Type"), alt.Tooltip("item_label:N", title="Condition"),
                     alt.Tooltip("lift:Q", format=".1f", title="Times as common")],
        )
        labels = alt.Chart(long).mark_text(fontSize=12).encode(
            x=alt.X("item_label:N", sort=[F.label(i) for i in keep]), y=alt.Y("type_label:N", sort=type_order),
            text=alt.Text("lift:Q", format=".1f"),
            color=alt.condition("abs(datum.log2) > 1.8", alt.value("#ffffff"), alt.value(TEXT)))
        st.altair_chart((heat + labels).properties(height=270), width="stretch")
        st.caption("Each number says how many times as common something is in that type compared with all "
                   "adults. 2.0 means twice as common (red); 0.5 means half as common (purple).")
        show = prof[K.CLUSTER_FEATURES + ["age"]].rename(columns={**K.CLUSTER_LABELS, "age": "Age"})
        show.index = type_order
        st.markdown("**Average measurements in each type** (US units)")
        st.dataframe(show.round(1), width="stretch")

# ---------------------------------------------------------------------------
# Tab 4 — How accurate is this?
# ---------------------------------------------------------------------------
def auc_of(target: str, model: str) -> float:
    row = cv_summary[(cv_summary["target"] == target) & (cv_summary["model"] == model)]
    return float(str(row["roc_auc_weighted"].iloc[0]).split("±")[0])


with tab_perf:
    st.markdown("#### How often does the tool get it right?")
    auc_d = auc_of("undx_diabetes", MODEL_NAME)
    auc_ada = auc_of("undx_diabetes", "ADA-style score")
    auc_g = auc_of("undx_dysglycemia", MODEL_NAME)
    st.markdown(f'<div class="lead-text">Picture two people: one has hidden diabetes, the other does not. '
                f'The tool gives the higher risk to the right person <b>about {auc_d * 100:.0f} times out of '
                f'100</b>. Guessing would be right 50 times. It was tested only on people it had not learned from.'
                f'</div>', unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        section("Out of 100 such pairs, how many does it get right?", "target")
        comp = pd.DataFrame({
            "method": ["This tool", "Simple checklist", "Guessing"],
            "right": [auc_d * 100, auc_ada * 100, 50.0],
        })
        bars = alt.Chart(comp).mark_bar(cornerRadiusEnd=4, height=26).encode(
            color=alt.Color("method:N", legend=None, scale=alt.Scale(
                domain=list(comp["method"]), range=[LILAC, "#7d8b99" if DARK else "#a3aeb9", "#4a525c" if DARK else "#d5dbe1"])),
            x=alt.X("right:Q", title="Right out of 100", scale=alt.Scale(domain=[0, 100]),
                    axis=alt.Axis(values=[0, 25, 50, 75, 100], labelFontSize=13, titleFontSize=13)),
            y=alt.Y("method:N", sort=list(comp["method"]), title=None,
                    axis=alt.Axis(labelLimit=140, labelFontSize=13, labelPadding=8)),
            tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("right:Q", format=".0f", title="Right out of 100")])
        text = bars.mark_text(align="left", dx=6, fontSize=14, fontWeight="bold").encode(
            text=alt.Text("right:Q", format=".0f"), color=alt.value(VALUE_INK))
        st.altair_chart((bars + text).properties(height=alt.Step(44)), width="stretch")
        st.caption(f"The simple checklist gives points for age, sex, weight and blood pressure. For borderline-high "
                   f"blood sugar (prediabetes) the tool is right about {auc_g * 100:.0f} times out of 100.")

    if subgroup_perf is not None:
        with st.container(border=True):
            section("Does it work as well for every group?", "users", VIOLET)
            st.caption("Same test, done separately for each group. The dot is the best estimate; the line shows "
                       "the range it could reasonably be in. Smaller groups have longer lines because there are "
                       "fewer people to test on.")
            sg = subgroup_perf.query("target == 'undx_diabetes' and model == @MODEL_NAME").copy()
            sg["label"] = sg["group"].replace({C.ASIAN_GROUP: "Asian (incl. Filipino)"}).str.replace("Non-Hispanic ", "")
            for col in ["auc", "auc_lo", "auc_hi"]:
                sg[col] = sg[col] * 100
            g_order = ["All adults"] + sg[sg.group != "All adults"].sort_values("auc", ascending=False)["label"].tolist()
            base = alt.Chart(sg).encode(y=alt.Y("label:N", sort=g_order, title=None,
                                                axis=alt.Axis(labelLimit=280, labelFontSize=13, labelPadding=8)))
            tip = [alt.Tooltip("label:N", title="Group"), alt.Tooltip("n:Q", title="People tested"),
                   alt.Tooltip("auc:Q", format=".0f", title="Right out of 100"),
                   alt.Tooltip("auc_lo:Q", format=".0f", title="Range low"),
                   alt.Tooltip("auc_hi:Q", format=".0f", title="Range high")]
            ci = base.mark_rule(strokeWidth=3, color=LILAC).encode(
                x=alt.X("auc_lo:Q", title="Right out of 100", scale=alt.Scale(domain=[50, 100]),
                        axis=alt.Axis(values=[50, 60, 70, 80, 90, 100], labelFontSize=13, titleFontSize=13)),
                x2="auc_hi:Q", tooltip=tip)
            dot = base.mark_point(filled=True, size=120, color=LILAC, opacity=1).encode(x="auc:Q", tooltip=tip)
            st.altair_chart((ci + dot).properties(height=alt.Step(34)), width="stretch")

    if bmi_cutoffs is not None:
        with st.container(border=True):
            section("Do the usual weight limits miss Asians with diabetes?", "ruler", ORANGE)
            bc = bmi_cutoffs.query("target == 'undx_diabetes'").copy()
            bc["group"] = bc["group"].replace({C.ASIAN_GROUP: "Asian (incl. Filipino)", "Non-Hispanic White": "White"})
            names = {"BMI ≥ 25 (standard)": "Usual BMI limit",
                     "BMI ≥ 23 (Asian)": "Asian BMI limit",
                     "Waist ≥ 102/88 cm (standard)": "Usual waist limit",
                     "Waist ≥ 90/80 cm (Asian)": "Asian waist limit"}
            bc = bc[bc["rule"].isin(names)].assign(rule=lambda d: d["rule"].map(names),
                                                    caught=lambda d: d["sensitivity"] * 100)
            asian = bc[bc["group"].str.startswith("Asian")].set_index("rule")["caught"]
            st.markdown(f'<div class="lead-text">Of every 100 Asian adults with hidden diabetes, the usual weight '
                        f'limit would flag only <b>{asian[names["BMI ≥ 25 (standard)"]]:.0f}</b>. The lower Asian '
                        f'limit flags <b>{asian[names["BMI ≥ 23 (Asian)"]]:.0f}</b>, and the Asian waist limit '
                        f'<b>{asian[names["Waist ≥ 90/80 cm (Asian)"]]:.0f}</b>. For White adults, the usual limits '
                        f'already catch almost everyone.</div>', unsafe_allow_html=True)
            gbars = alt.Chart(bc).mark_bar(cornerRadiusEnd=4, height=14).encode(
                x=alt.X("caught:Q", title="Flagged, out of 100",
                        scale=alt.Scale(domain=[0, 100]),
                        axis=alt.Axis(values=[0, 25, 50, 75, 100], labelFontSize=13, titleFontSize=13)),
                y=alt.Y("rule:N", sort=list(names.values()), title=None,
                        axis=alt.Axis(labelLimit=140, labelFontSize=13, labelPadding=8)),
                yOffset=alt.YOffset("group:N", sort=["Asian (incl. Filipino)", "White"]),
                color=alt.Color("group:N", scale=alt.Scale(domain=["Asian (incl. Filipino)", "White"],
                                                           range=[ORANGE, LILAC]),
                                legend=alt.Legend(title=None, orient="top", direction="horizontal", labelFontSize=13)),
                tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("rule:N", title="Limit"),
                         alt.Tooltip("caught:Q", format=".0f", title="Flagged out of 100")])
            gtext = gbars.mark_text(align="left", dx=5, fontSize=12, fontWeight="bold", color=VALUE_INK).encode(
                text=alt.Text("caught:Q", format=".0f"), color=alt.value(VALUE_INK))
            st.altair_chart((gbars + gtext).properties(height=alt.Step(18)), width="stretch")
            st.caption("Usual limits: BMI 25, waist 40 in (102 cm) for men and 35 in (88 cm) for women. Asian limits: "
                       "BMI 23, waist about 35 in (90 cm) for men and 31 in (80 cm) for women. Based on only 19 Asian "
                       "adults with hidden diabetes, so the exact numbers are rough.")

    with st.expander("Details for the curious (the statistics)"):
        st.markdown("\"Right out of 100 pairs\" is the **ROC-AUC**, survey-weighted, from repeated 5-fold "
                    "cross-validation (25 splits). The ranges for each group are 95% intervals from the survey's "
                    "replicate weights. *PR-AUC* and *Brier* are two other accuracy measures (higher and lower is "
                    "better, respectively).")
        for target, desc in M.TARGETS.items():
            t = cv_summary[cv_summary["target"] == target].drop(columns="target").set_index("model")
            st.markdown(f"**{desc}**")
            st.dataframe(t.rename(columns={"roc_auc": "ROC-AUC", "roc_auc_weighted": "ROC-AUC (weighted)",
                                           "pr_auc": "PR-AUC", "pr_auc_weighted": "PR-AUC (weighted)",
                                           "brier": "Brier"}), width="stretch")

st.markdown('<div class="footer">Data: US Centers for Disease Control and Prevention (CDC), National Health and '
            'Nutrition Examination Survey 2021–2023. A student project for CSC172 Machine Learning, '
            'MSU-Iligan Institute of Technology. Not a medical device.</div>', unsafe_allow_html=True)
