"""NHANES 2021–2023 Metabolic Risk Explorer.

Run from the project root (so the theme in .streamlit/config.toml is picked up):

    streamlit run app/streamlit_app.py

It reads only the files written by ``python scripts/run_pipeline.py``
(results/*.csv and models/*.joblib); it does not need the raw NHANES data.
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
DIVERGING = ["#5a3fb5", "#a996f0", "#efefef", "#f27b7c", "#b52a2b"]  # lilac ↔ gray ↔ red
# Status colors: always shown with an icon and a text label, never alone.
STATUS = {
    "lower": {"label": "Lower than average", "color": "#0aac23", "icon": "check"},
    "average": {"label": "About average", "color": "#8a9aa3", "icon": "minus"},
    "elevated": {"label": "Elevated", "color": "#f18a59", "icon": "trend_up"},
    "high": {"label": "High", "color": "#dc3c3d", "icon": "alert"},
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
    "calculator": '<rect x="4" y="2" width="16" height="20"/><path d="M8 6h8"/><path d="M8 11h.01M12 11h.01M16 11h.01'
                  'M8 15h.01M12 15h.01M16 15h.01M8 19h.01M12 19h.01M16 19h.01"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/>'
             '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "minus": '<path d="M5 12h14"/>',
    "trend_up": '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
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


st.set_page_config(page_title="Metabolic Risk Explorer · NHANES", page_icon=":material/monitor_heart:", layout="wide",
                   initial_sidebar_state="expanded")

DARK = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
ACCENT = DODGER
ACCENT_TEXT = "#5aaeff" if DARK else "#1873cc"  # deeper/lighter dodger for readable text

# Styling uses inherited text colors and translucent fills so it reads in both light and dark themes.
st.markdown(f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: none;
    /* 20% margins each side (content ≈ 60% of the width), but never squeeze the content below ~900px */
    padding-left: clamp(1.5rem, 20%, calc((100% - 900px) / 2));
    padding-right: clamp(1.5rem, 20%, calc((100% - 900px) / 2)); }}
  .ico {{ flex: 0 0 auto; vertical-align: middle; }}
  [data-testid="stVerticalBlockBorderWrapper"] {{ padding: 4px 2px; }}
  .app-header {{ padding-bottom: 2px; }}
  .header-rule {{ border-bottom: 1px solid rgba(128,128,128,.28); margin: 4px 0 12px 0; }}
  .mode-badge {{ display: inline-flex; align-items: center; gap: 5px; font-size: .78rem; font-weight: 650;
    padding: 3px 9px; background: rgba(30,144,255,.10); color: {ACCENT_TEXT}; white-space: nowrap;
    letter-spacing: 0; align-self: center; }}
  .st-key-theme_toggle button {{ min-height: 38px; padding: 0 10px; }}
  .app-header .title {{ font-size: 1.7rem; font-weight: 700; letter-spacing: -0.01em; }}
  .app-header .title {{ display: flex; align-items: center; gap: 12px; }}
  .app-header .mark {{ width: 38px; height: 38px; background: {ACCENT}; color: #fff;
    display: inline-flex; align-items: center; justify-content: center; }}
  .app-header .sub {{ opacity: .72; font-size: .92rem; margin-top: 2px; }}
  .disclaimer {{ display: flex; gap: 10px; align-items: flex-start; border: 1px solid rgba(128,128,128,.25);
    background: rgba(128,128,128,.06); padding: 10px 14px; font-size: .85rem; margin-bottom: 8px; }}
  .disclaimer .ico {{ margin-top: 1px; opacity: .8; }}
  .disclaimer span {{ opacity: .8; }}
  .section-title {{ display: flex; align-items: center; gap: 8px; font-weight: 650; font-size: 1.02rem;
    margin: 2px 0 6px 0; }}
  .section-title .dot {{ width: 30px; height: 30px; background: rgba(30,144,255,.10); color: {ACCENT};
    display: inline-flex; align-items: center; justify-content: center; }}
  .hint {{ font-size: .82rem; opacity: .75; margin-top: -4px; }}
  .derived {{ display: flex; gap: 10px; align-items: center; background: rgba(128,128,128,.06);
    padding: 9px 14px; font-size: .88rem; }}
  .derived .ico {{ color: {ACCENT}; }}
  .derived .muted {{ opacity: .7; }}
  .results-header {{ display: flex; justify-content: space-between; align-items: baseline;
    border-top: 3px solid {ACCENT}; padding-top: 14px; margin-top: 8px; scroll-margin-top: 72px; }}
  .results-header .rh-title {{ margin: 0; font-size: 1.5rem; font-weight: 700; }}
  .results-header .meta {{ opacity: .7; font-size: .82rem; display: inline-flex; gap: 6px; align-items: center; }}
  .risk-card {{ border: 1px solid rgba(128,128,128,.28); padding: 18px 20px; height: 100%; }}
  .risk-card .rc-label {{ display: flex; align-items: center; gap: 8px; font-size: .8rem; font-weight: 650;
    text-transform: uppercase; letter-spacing: .05em; }}
  .risk-card .rc-label .t {{ opacity: .75; }}
  .risk-card .rc-label .ico {{ color: {LILAC}; }}
  .risk-card .rc-value {{ font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 6px 0 8px 0; }}
  .chip {{ display: inline-flex; align-items: center; gap: 7px; font-size: .86rem; font-weight: 600;
    background: rgba(128,128,128,.12); padding: 3px 11px 3px 4px; }}
  .chip .ic {{ width: 20px; height: 20px; display: inline-flex; align-items: center; justify-content: center; }}
  .bar {{ position: relative; height: 10px; background: rgba(128,128,128,.2); margin: 16px 0 6px 0; }}
  .bar .fill {{ position: absolute; left: 0; top: 0; bottom: 0; background: {LILAC}; }}
  .bar .avg {{ position: absolute; top: -5px; bottom: -5px; width: 2px; background: currentColor; }}
  .bar-legend {{ position: relative; height: 16px; font-size: .76rem; opacity: .75; }}
  .bar-legend span {{ position: absolute; top: 0; white-space: nowrap; }}
  .rc-sub {{ font-size: .84rem; opacity: .8; margin-top: 8px; }}
  .next-step {{ display: flex; gap: 14px; align-items: flex-start; border-left: 4px solid {ACCENT};
    background: rgba(128,128,128,.06); padding: 14px 18px; font-size: .95rem; }}
  .next-step .ico {{ color: {ACCENT}; margin-top: 2px; }}
  .next-step .lead {{ color: {ACCENT_TEXT}; font-weight: 700; }}
  .next-step b {{ font-weight: 700; }}
  .empty {{ border: 1px dashed rgba(128,128,128,.45); padding: 30px; text-align: center; }}
  .empty .ico {{ opacity: .55; margin-bottom: 6px; }}
  .empty span {{ opacity: .75; }}
  .pheno-card {{ border: 1px solid rgba(128,128,128,.28); padding: 14px 16px; height: 100%; }}
  .pheno-card .name {{ font-weight: 700; display: flex; align-items: center; gap: 8px; }}
  .pheno-card .name .ico {{ color: {ACCENT}; }}
  .pheno-card .share {{ font-size: 1.6rem; font-weight: 700; }}
  .pheno-card .meta {{ font-size: .82rem; opacity: .75; }}
  div[data-testid="stFormSubmitButton"] button {{ font-weight: 650; font-size: 1.02rem; padding: .6rem 0; }}
  .pop-note {{ display: flex; gap: 10px; align-items: flex-start; border-left: 4px solid {ACCENT};
    background: rgba(30,144,255,.07); padding: 10px 14px; font-size: .86rem; margin: 4px 0 10px 0; }}
  .pop-note .ico {{ color: {ACCENT}; margin-top: 1px; }}
  .footer {{ font-size: .78rem; opacity: .7; margin-top: 28px; border-top: 1px solid rgba(128,128,128,.28);
    padding-top: 10px; }}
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


# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------
def section(title: str, icon_name: str) -> None:
    st.markdown(f'<div class="section-title"><span class="dot">{icon(icon_name, 17)}</span>{title}</div>',
                unsafe_allow_html=True)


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
            f'{icon(s["icon"], 13, 3, "#ffffff")}</span>{s["label"]}</span>')


def risk_card(title: str, p: float, base: float, who: str = "the average never-diagnosed adult") -> str:
    ratio = p / base
    scale = min(1.0, max(p, base) * 2.0)
    fill = 100 * p / scale
    avg = 100 * base / scale
    return f"""
    <div class="risk-card">
      <div class="rc-label">{icon("droplet", 16)}<span class="t">{title}</span></div>
      <div class="rc-value">{p:.1%}</div>
      {chip(status_for(ratio))}
      <div class="bar" role="img" aria-label="Your estimate {p:.1%}; average {base:.1%}">
        <div class="fill" style="width:{fill:.1f}%"></div>
        <div class="avg" style="left:calc({avg:.1f}% - 1px)"></div>
      </div>
      <div class="bar-legend"><span style="left:0">0%</span>
        <span style="left:{avg:.1f}%; transform:translateX(-50%)">average {base:.1%}</span>
        <span style="right:0">{scale:.0%}</span></div>
      <div class="rc-sub">That is <b>{ratio:.1f}×</b> {who}.</div>
    </div>"""


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/info: About this tool")
    st.write("Estimates the chance of **undiagnosed diabetes** from measurements that need no blood test, "
             "and explores metabolic risk patterns in US adults.")
    st.markdown("**:material/checklist: How it works**")
    st.markdown("1. Enter your details\n2. Press **Analyze**\n3. Review your estimate and what drives it")
    st.markdown("**:material/database: Data**")
    st.caption("NHANES 2021–2023 (CDC). Model trained on 5,181 adults never diagnosed with diabetes; "
               "cross-validated AUC ≈ 0.84.")
    st.markdown("**:material/public: Filipino / Asian mode**")
    st.caption("Uses Asian body-size cutoffs, income in pesos and the Asian-adult comparison group. "
               "Based on US adults of Asian descent; not yet validated in the Philippines.")
    st.markdown("**:material/lock: Privacy**")
    st.caption("Your inputs stay in this browser session. Nothing is saved or sent anywhere.")
    st.markdown("**:material/dark_mode: Appearance**")
    st.caption("Use the sun / moon button at the top right to switch between light and dark mode.")
    st.divider()
    st.caption("CSC172 Machine Learning · Kristoffer Neo Senyahan · MSU-IIT")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
POP_US, POP_PH = "General (US adults)", "Filipino / Asian"
POP_LABELS = {POP_US: ":material/flag: US adults", POP_PH: ":material/public: Filipino / Asian"}
# The mode is mirrored in the URL (?mode=filipino) so it survives the reload that switches the theme.
if "population" not in st.session_state:
    st.session_state["population"] = POP_PH if st.query_params.get("mode") == "filipino" else POP_US

h_title, h_ctrl = st.columns([3, 2], vertical_alignment="center", gap="small")
h_ctrl = h_ctrl.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center", gap="small")
with h_ctrl:
    population = st.segmented_control(
        "Population", [POP_US, POP_PH], required=True, key="population", format_func=POP_LABELS.get,
        label_visibility="collapsed",
        help="Filipino / Asian mode uses Asian body-size cutoffs, asks income in pesos and compares "
             "you with Asian adults instead of all US adults.")
PH = population == POP_PH
if PH:
    st.query_params["mode"] = "filipino"
elif "mode" in st.query_params:
    del st.query_params["mode"]
with h_ctrl:
    toggle_theme = st.button("", icon=":material/light_mode:" if DARK else ":material/dark_mode:",
                             key="theme_toggle", help="Switch to light mode" if DARK else "Switch to dark mode")
with h_title:
    badge = (f'<span class="mode-badge">{icon("globe", 13)}Filipino / Asian</span>' if PH
             else f'<span class="mode-badge">{icon("target", 13)}US adults</span>')
    st.markdown(f"""
<div class="app-header">
  <div class="title"><span class="mark">{icon("activity", 22, 2.4)}</span>Metabolic Risk Explorer{badge}</div>
  <div class="sub">Diabetes risk screening and metabolic risk patterns · NHANES 2021–2023 (CDC)</div>
</div>""", unsafe_allow_html=True)

st.markdown(f"""<div class="header-rule"></div>
<div class="disclaimer">{icon("shield", 18)}<div><b>Not medical advice.</b> <span>These are statistical estimates and
cannot diagnose diabetes. Only a blood test (HbA1c or fasting glucose) can.</span></div></div>""",
            unsafe_allow_html=True)

if toggle_theme:
    # Streamlit keeps the chosen theme in the browser's localStorage; set it and reload the page.
    st.iframe(f"""<script>
      const p = window.parent;
      p.localStorage.setItem(`stActiveTheme-${{p.location.pathname}}-v2`, JSON.stringify("{'Light' if DARK else 'Dark'}"));
      p.location.reload();
    </script>""", height=1)

tab_screen, tab_rules, tab_pheno, tab_perf = st.tabs([
    ":material/stethoscope: Risk screener",
    ":material/hub: Risk patterns",
    ":material/groups: Metabolic phenotypes",
    ":material/analytics: Model performance",
])

# ---------------------------------------------------------------------------
# Tab 1 — Risk screener
# ---------------------------------------------------------------------------
# Income is asked as household size + a yearly income range, then converted to NHANES's
# income-to-poverty ratio with the 2023 HHS poverty guideline (48 contiguous states).
POVERTY_BASE, POVERTY_PER_PERSON = 14_580, 5_140
INCOME_RANGES = {
    "Under $20,000": 15_000, "$20,000 – $34,999": 27_500, "$35,000 – $49,999": 42_500,
    "$50,000 – $74,999": 62_500, "$75,000 – $99,999": 87_500, "$100,000 – $149,999": 125_000,
    "$150,000 or more": 175_000, "Prefer not to say": None,
}


def income_to_poverty_ratio(income_label: str, household: int) -> float:
    mid = INCOME_RANGES[income_label]
    if mid is None:
        return np.nan  # the model fills this in with the survey median
    line = POVERTY_BASE + POVERTY_PER_PERSON * (household - 1)
    return min(mid / line, 5.0)  # NHANES caps the ratio at 5


EDUCATION = {
    "Less than 9th grade": 1, "9–11th grade": 2, "High school / GED": 3,
    "Some college / associate degree": 4, "College graduate or above": 5, "Prefer not to say": np.nan,
}

# Filipino / Asian mode. Income is asked monthly in pesos and expressed as a multiple of the
# Philippine poverty line (PSA 2023: ₱13,873 a month for a family of five), which plays the same
# role as the US income-to-poverty ratio the model was trained on. This is an approximation.
PH_POVERTY_MONTHLY_PER_PERSON = 13_873 / 5
PH_INCOME_RANGES = {
    "Under ₱10,000": 7_000, "₱10,000 – ₱19,999": 15_000, "₱20,000 – ₱39,999": 30_000,
    "₱40,000 – ₱69,999": 55_000, "₱70,000 – ₱119,999": 95_000, "₱120,000 – ₱199,999": 160_000,
    "₱200,000 or more": 250_000, "Prefer not to say": None,
}
PH_EDUCATION = {
    "Elementary or less": 1, "Some high school": 2, "High school graduate (incl. senior high)": 3,
    "Some college / vocational": 4, "College graduate or above": 5, "Prefer not to say": np.nan,
}


def ph_income_ratio(income_label: str, household: int) -> float:
    mid = PH_INCOME_RANGES[income_label]
    if mid is None:
        return np.nan
    return min(mid / (PH_POVERTY_MONTHLY_PER_PERSON * household), 5.0)


def body_size(bmi: float, waist: float, male: bool, asian: bool) -> tuple[str, str]:
    """BMI class and waist flag, using Asian (WHO/IDF) or standard (CDC/ATP III) cutoffs."""
    over, obese = (C.ASIAN_BMI_OVERWEIGHT, C.ASIAN_BMI_OBESE) if asian else (C.BMI_OVERWEIGHT, C.BMI_OBESE)
    if bmi < C.BMI_HEALTHY_LOW:
        cls = "underweight"
    elif bmi < over:
        cls = "healthy weight"
    elif bmi < obese:
        cls = "overweight"
    else:
        cls = "obese"
    if asian:
        cut = C.ASIAN_WAIST_HIGH_MALE if male else C.ASIAN_WAIST_HIGH_FEMALE
    else:
        cut = C.WAIST_HIGH_MALE if male else C.WAIST_HIGH_FEMALE
    waist_txt = f"above the {cut} cm limit" if waist >= cut else f"under the {cut} cm limit"
    return cls, waist_txt

with tab_screen:
    st.markdown("#### Could I have diabetes without knowing it?")
    st.markdown('<div class="hint">For adults who have <b>never</b> been told they have diabetes. '
                'Takes about a minute. No blood test needed.</div>', unsafe_allow_html=True)
    st.write("")

    if not PH:
        st.caption(":material/public: Filipino or of Asian descent? Switch to **Filipino / Asian** at the top "
                   "for Asian body-size cutoffs and income in pesos.")
    if PH:
        st.markdown(f'<div class="pop-note">{icon("globe", 18)}<div><b>Filipino / Asian mode.</b> Uses the model\'s '
                    'Asian-adult group (US adults of Asian descent, which includes Filipino Americans; the survey '
                    'does not list Filipinos separately), Asian body-size cutoffs (BMI 23 / 25, waist 90 / 80 cm) and '
                    'income in pesos against the PSA poverty line. <b>Not yet validated in the Philippines.</b>'
                    '</div></div>', unsafe_allow_html=True)

    meta = screening["undx_diabetes"]["meta"]
    with st.form("screen_form", border=False):
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1, st.container(border=True):
            section("About you", "user")
            age = st.number_input("Age (years)", 18, 80, 45)
            sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
            if PH:
                st.selectbox("Race / ethnicity", ["Asian (incl. Filipino)"], disabled=True,
                             help="Fixed in Filipino / Asian mode.")
                race = C.ASIAN_GROUP
                born = st.radio("Where were you born?", ["Philippines / outside the US", "United States"],
                                horizontal=True)
                us_born = "Yes" if born == "United States" else "No"
            else:
                race = st.selectbox("Race / ethnicity", meta["races"],
                                    index=meta["races"].index("Non-Hispanic White"))
                us_born = st.radio("Born in the US?", ["Yes", "No"], horizontal=True)
        with c2, st.container(border=True):
            section("Body measurements", "ruler")
            height = st.number_input("Height (cm)", 130.0, 210.0, 168.0, step=0.5)
            weight = st.number_input("Weight (kg)", 35.0, 250.0, 78.0, step=0.5)
            waist = st.number_input("Waist circumference (cm)", 55.0, 180.0, 96.0, step=0.5,
                                    help="Measure at the top of the hip bone, after breathing out.")
            st.caption("BMI and waist-to-height ratio are calculated for you.")
        with c3, st.container(border=True):
            section("Vital signs", "heart_pulse")
            sbp = st.number_input("Systolic blood pressure (mmHg)", 80, 220, 122,
                                  help="The top number of a blood-pressure reading.")
            dbp = st.number_input("Diastolic blood pressure (mmHg)", 40, 140, 76,
                                  help="The bottom number of a blood-pressure reading.")
            pulse = st.number_input("Resting pulse (beats/min)", 40, 140, 72)

        with st.container(border=True):
            section("Background", "home")
            s0, s1, s2, s3 = st.columns([1, 1.6, 1.8, 1.3])
            household = s0.number_input("People in household", 1, 15, 4 if PH else 2,
                                        help="Everyone who lives with you and shares income, including you.")
            if PH:
                income_label = s1.selectbox("Monthly household income", list(PH_INCOME_RANGES), index=2,
                                            help="Total for the household per month, in Philippine pesos.")
                edu = s2.selectbox("Education", list(PH_EDUCATION), index=4)
            else:
                income_label = s1.selectbox("Yearly household income", list(INCOME_RANGES), index=4,
                                            help="Total for the household, before tax, in US dollars.")
                edu = s2.selectbox("Education", list(EDUCATION), index=4)
            model_name = s3.selectbox("Model", ["Logistic regression", "XGBoost"],
                                      help="Both have the same cross-validated accuracy. "
                                           "Logistic regression is easier to explain.")

        b1, b2, b3 = st.columns([1, 1.2, 1])
        submitted = b2.form_submit_button("Analyze my risk", type="primary", icon=":material/monitor_heart:",
                                          width="stretch")

    if submitted:
        with st.spinner("Analyzing your measurements…"):
            bmi = weight / (height / 100) ** 2
            person = pd.DataFrame([{
                "age": age, "bmi": bmi, "waist": waist, "whtr": waist / height, "sbp": sbp, "dbp": dbp,
                "pulse": pulse,
                "income_ratio": (ph_income_ratio if PH else income_to_poverty_ratio)(income_label, household),
                "education": (PH_EDUCATION if PH else EDUCATION)[edu],
                "male": int(sex == "Male"), "us_born": int(us_born == "Yes"), "race": race,
            }])[M.FEATURES]
            res = {"person": person, "model": model_name, "bmi": bmi, "whtr": waist / height,
                   "pir": float(person["income_ratio"].iloc[0]),
                   "age": age, "time": datetime.now().strftime("%d %b %Y, %H:%M"), "ph": PH,
                   "body": body_size(bmi, waist, sex == "Male", PH)}
            for target in M.TARGETS:
                b = screening[target]
                base = (b["meta"]["prevalence_by_race"][C.ASIAN_GROUP]["weighted_prevalence"] if PH
                        else b["meta"]["weighted_prevalence"])
                res[target] = (float(b["models"][model_name].predict_proba(person)[:, 1][0]), base)
            res["ada"] = int(M.ada_style_score(person)[0])

            lr = screening["undx_diabetes"]["models"]["Logistic regression"]
            pre, clf = lr.named_steps["pre"], lr.named_steps["clf"]
            contrib = pd.Series(clf.coef_[0] * pre.transform(person)[0], index=pre.get_feature_names_out())
            grouped = contrib.groupby(lambda n: "race" if n.startswith("cat__") else n.split("__", 1)[1]).sum()
            grouped.index = [M.FEATURE_LABELS.get(i, i) for i in grouped.index]
            res["drivers"] = grouped
            time.sleep(0.6)  # brief, deliberate pause so the transition to results is noticeable
        st.session_state["analysis"] = res

    res = st.session_state.get("analysis")
    if res is None:
        st.markdown(f'<div class="empty">{icon("activity", 30, 1.6)}<br><b>Your results will appear here.</b><br>'
                    '<span>Fill in the form above and press <b>Analyze my risk</b>.</span></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="results-header" id="results"><div class="rh-title">Your analysis</div>'
                    f'<span class="meta">{icon("clock", 14)}{res["time"]} · {res["model"]}'
                    f'{" · Filipino / Asian mode" if res["ph"] else ""}</span></div>', unsafe_allow_html=True)
        if submitted:
            st.toast("Analysis complete. Your results are below.", icon=":material/check_circle:")

        bmi_cls, waist_txt = res["body"]
        cut_name = "Asian cutoffs" if res["ph"] else "standard cutoffs"
        line = "PSA poverty line" if res["ph"] else "poverty line"
        income_txt = "not given" if np.isnan(res["pir"]) else f"{res['pir']:.1f}× {line}"
        st.markdown(f'<div class="derived">{icon("calculator", 18)}<div>Calculated from your inputs: '
                    f'BMI <b>{res["bmi"]:.1f}</b> ({bmi_cls}, {cut_name}) · waist <b>{waist_txt}</b> · '
                    f'waist-to-height ratio <b>{res["whtr"]:.2f}</b> · '
                    f'ADA-style points <b>{res["ada"]} / 8</b> · income <b>{income_txt}</b></div></div>',
                    unsafe_allow_html=True)
        st.write("")

        k1, k2 = st.columns(2, gap="medium")
        p_d, b_d = res["undx_diabetes"]
        p_g, b_g = res["undx_dysglycemia"]
        who = ("the average never-diagnosed Asian adult" if res["ph"]
               else "the average never-diagnosed adult")
        k1.markdown(risk_card("Undiagnosed diabetes", p_d, b_d, who), unsafe_allow_html=True)
        k2.markdown(risk_card("Undiagnosed prediabetes or diabetes", p_g, b_g, who), unsafe_allow_html=True)
        st.write("")

        # What to do next (general guidance based on ADA screening recommendations)
        level = status_for(p_d / b_d)
        if level in ("elevated", "high"):
            advice = ("Your estimated risk is above average. <b>Consider asking a healthcare professional about an "
                      "HbA1c or fasting glucose test.</b> It is quick and is the only way to know for sure.")
        else:
            opener = ("Your estimated risk is lower than average." if level == "lower"
                      else "Your estimated risk is about average.")
            if res["age"] >= 35:
                advice = (f"{opener} The ADA recommends <b>routine diabetes screening for all adults from age "
                          f"35</b>, repeated every 3 years if results are normal.")
            else:
                advice = (f"{opener} Screening is generally recommended <b>from age 35</b>, or earlier if you are "
                          f"overweight and have other risk factors, such as a parent or sibling with diabetes, "
                          f"which this tool does not ask about.")
        if res["ph"] and res["bmi"] >= C.ASIAN_BMI_OVERWEIGHT:
            advice += (f" <br><b>For Asian adults:</b> diabetes often appears at a lower weight, so the ADA advises "
                       f"testing from a BMI of {C.ASIAN_BMI_OVERWEIGHT} instead of 25, and Asian ancestry itself "
                       f"counts as a risk factor. Your BMI is {res['bmi']:.1f}, so <b>a fasting blood sugar (FBS) or "
                       f"HbA1c test is worth asking about</b>"
                       f"{'' if level in ('elevated', 'high') else ' even though the estimate above is not high'}.")
        st.markdown(f'<div class="next-step">{icon("clipboard_check", 22)}<div><span class="lead">Suggested next step</span><br>{advice}</div></div>',
                    unsafe_allow_html=True)
        st.write("")

        with st.container(border=True):
            section("What drives your estimate?", "chart")
            st.caption("Each bar shows how much a factor pushes your undiagnosed-diabetes risk up or down "
                       "compared with an average adult in the survey (logistic regression). "
                       "Race is compared with non-Hispanic White adults."
                       + (" In Filipino / Asian mode, Asian ancestry usually shows up as the largest factor "
                          "that raises risk, which matches the higher diabetes rates seen in Asian adults."
                          if res["ph"] else ""))
            d = res["drivers"]
            exp = (pd.DataFrame({"factor": d.index, "effect": d.values})
                   .assign(direction=lambda x: np.where(x["effect"] > 0, "Raises risk", "Lowers risk"))
                   .sort_values("effect", ascending=False))
            chart = alt.Chart(exp).mark_bar(cornerRadiusEnd=4, height=16).encode(
                x=alt.X("effect:Q", title="Effect on risk (log-odds; right = higher)",
                        axis=alt.Axis(tickCount=6, format="+.1f")),
                y=alt.Y("factor:N", sort="-x", title=None,
                        axis=alt.Axis(labelLimit=260, labelOverlap=False, labelFontSize=12, labelPadding=8)),
                color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                               range=[ORANGE, LILAC]),
                                legend=alt.Legend(title=None, orient="top")),
                tooltip=[alt.Tooltip("factor:N", title="Factor"),
                         alt.Tooltip("effect:Q", format="+.2f", title="Effect (log-odds)"),
                         alt.Tooltip("direction:N", title="Direction")],
            ).properties(height=alt.Step(28))
            st.altair_chart(chart, width="stretch")

        with st.expander("How to read these numbers"):
            st.markdown(
                "- **Estimated chance** is the share of people with inputs like yours who had the condition "
                "in NHANES 2021–2023 without having been told. It is not a diagnosis.\n"
                "- **Status labels** compare you with the average never-diagnosed adult: *Lower than average* "
                "(< 0.75×), *About average* (0.75–1.5×), *Elevated* (1.5–3×), *High* (≥ 3×).\n"
                "- **The bar** shows your estimate (lilac) against the average (dark tick).\n"
                "- **Not included:** family history, physical activity, diet, sleep and medications. "
                "These can change your real risk.\n"
                "- **Filipino / Asian mode** compares you with US adults of Asian descent (about 290 people "
                "in the survey, with 19 undiagnosed-diabetes cases, so the average is uncertain). The model "
                "ranks Asian adults about as well as everyone else (AUC ≈ 0.82), but it was not trained on "
                "people living in the Philippines. Peso income is converted to a multiple of the PSA poverty "
                "line, which only approximates the US measure the model learned from.")

        if submitted:
            # Bring the results into view so the user sees the outcome of pressing Analyze.
            # Runs last (after the results are drawn) and waits briefly for layout to settle.
            st.iframe(f"""<script>
              setTimeout(() => {{
                const el = window.parent.document.getElementById('results');
                if (el) el.scrollIntoView({{behavior: 'smooth', block: 'start'}});
              }}, 350);
              /* run {res['time']} {time.time()} */
            </script>""", height=1)

# ---------------------------------------------------------------------------
# Tab 2 — Rules
# ---------------------------------------------------------------------------
with tab_rules:
    st.markdown("#### Which combinations of risk factors go with diabetes?")
    st.markdown('<div class="hint">Survey-weighted association rules of the form <b>{risk factors} → '
                '{blood-sugar status}</b>. Lift above 1 means the outcome is more common in that group than '
                'among all adults. Lines show 95% confidence intervals.</div>', unsafe_allow_html=True)
    st.write("")

    outcomes = {F.label(c): c for c in F.OUTCOME_ITEMS}
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([2, 1.3, 1.5, 2])
        outcome = outcomes[f1.selectbox("Outcome", list(outcomes))]
        min_lift = f2.slider("Minimum lift", 0.0, 3.5, 1.0, 0.1)
        only_sig = f3.toggle("Verified rules only", value=True,
                             help="Statistically significant (FDR < 5%) and productive: each rule beats all "
                                  "its simpler sub-rules.")
        must_have = f4.multiselect("Must include", [F.label(i) for i in F.RISK_ITEMS])

    r = rules[rules["consequent"] == outcome].copy()
    if only_sig:
        r = r[r["significant"]]
    r = r[r["lift"] >= min_lift]
    for item in must_have:
        r = r[r["antecedent_label"].str.contains(item, regex=False)]
    r = r.sort_values("lift", ascending=False)

    st.caption(f"{len(r)} rules match")
    if len(r):
        top = r.head(25).copy()
        top["label"] = top["antecedent_label"]
        base = alt.Chart(top).encode(y=alt.Y("label:N", sort=list(top["label"]), title=None,
                                             axis=alt.Axis(labelLimit=380, labelOverlap=False, labelFontSize=12)))
        tooltip = [alt.Tooltip("label:N", title="If"),
                   alt.Tooltip("confidence:Q", format=".1%", title="Share with outcome"),
                   alt.Tooltip("support:Q", format=".1%", title="Share of adults (support)"),
                   alt.Tooltip("lift:Q", format=".2f", title="Lift"),
                   alt.Tooltip("lift_lo:Q", format=".2f", title="95% CI low"),
                   alt.Tooltip("lift_hi:Q", format=".2f", title="95% CI high"),
                   alt.Tooltip("q_value:Q", format=".3g", title="q-value"),
                   alt.Tooltip("stability:Q", format=".0%", title="Bootstrap stability")]
        ci = base.mark_rule(color=LILAC, strokeWidth=2).encode(
            x=alt.X("lift_lo:Q", title="Lift (95% CI)"), x2="lift_hi:Q", tooltip=tooltip)
        pts = base.mark_circle(size=90, color=LILAC, opacity=1, stroke="white", strokeWidth=1.5).encode(
            x="lift:Q", tooltip=tooltip)
        ref = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(color=TEXT_2, strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart((ci + pts + ref).properties(height=28 * len(top) + 40)
                        , width="stretch")

        with st.expander("Show the full table"):
            st.dataframe(
                r[["antecedent_label", "support", "confidence", "lift", "lift_lo", "lift_hi",
                   "lift_unweighted", "q_value", "stability", "productive"]]
                .rename(columns={"antecedent_label": "If (risk factors)", "lift_lo": "lift CI low",
                                 "lift_hi": "lift CI high", "lift_unweighted": "lift (unweighted)"}),
                hide_index=True, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.3f")
                               for c in ["support", "confidence", "lift", "lift CI low", "lift CI high",
                                         "lift (unweighted)", "stability"]} |
                              {"q_value": st.column_config.NumberColumn(format="%.2e")},
            )
    else:
        st.info("No rules match these filters. Try lowering the minimum lift or removing a required factor.")

# ---------------------------------------------------------------------------
# Tab 3 — Phenotypes
# ---------------------------------------------------------------------------
with tab_pheno:
    st.markdown("#### Four metabolic phenotypes of US adults")
    model: K.PhenotypeModel = phenotypes["model"]
    ari = phenotypes["ari"]
    order = ["Lean, low-risk", "Hypertensive", "Obese, dyslipidemic", "Hyperglycemic"]
    blurbs = {
        "Lean, low-risk": "Below average on every measure; youngest group.",
        "Hypertensive": "High blood pressure, but good HDL and normal glucose.",
        "Obese, dyslipidemic": "Large waist, high triglycerides, low HDL. Holds 57% of undiagnosed diabetes.",
        "Hyperglycemic": "Very high HbA1c and glucose; most already know they have diabetes.",
    }
    prof = profiles.set_index("phenotype").loc[order]
    st.markdown(f'<div class="hint">Groups found by clustering 9 measurements (weighted k-means, k = 4). '
                f'They reappear when the survey is resampled (median adjusted Rand index '
                f'{np.median(ari):.2f}).</div>', unsafe_allow_html=True)
    st.write("")

    cols = st.columns(4, gap="small")
    for col, name in zip(cols, order):
        row = prof.loc[name]
        col.markdown(f"""<div class="pheno-card"><div class="name">{icon("users", 16)}{name}</div>
            <div class="share">{row['population_share']:.0%}</div>
            <div class="meta">of US adults</div>
            <div class="meta" style="margin-top:8px">Diabetes <b>{row['glyc_diabetes']:.0%}</b> ·
              undiagnosed <b>{row['undiagnosed_diabetes']:.1%}</b></div>
            <div class="meta" style="margin-top:6px">{blurbs[name]}</div></div>""", unsafe_allow_html=True)
    st.write("")

    with st.container(border=True):
        section("How much more common is each condition inside each phenotype?", "grid")
        enr = enrichment.set_index("phenotype").loc[order].drop(columns=["cluster"], errors="ignore")
        keep = ["glyc_diabetes", "undiagnosed_diabetes", "glyc_prediabetes", "glyc_normal", "bmi_obese",
                "central_obesity", "high_bp", "high_trig", "low_hdl", "age_18_39", "age_60_plus", "male"]
        long = (enr[keep].reset_index().melt(id_vars="phenotype", var_name="item", value_name="lift")
                .assign(item_label=lambda d: d["item"].map(F.label),
                        log2=lambda d: np.log2(d["lift"].clip(lower=1 / 16))))
        heat = alt.Chart(long).mark_rect(stroke="white", strokeWidth=2).encode(
            x=alt.X("item_label:N", sort=[F.label(i) for i in keep], title=None,
                    axis=alt.Axis(labelAngle=-35, labelOverlap=False, labelLimit=220)),
            y=alt.Y("phenotype:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12)),
            color=alt.Color("log2:Q", scale=alt.Scale(domain=[-3, 3], range=DIVERGING),
                            legend=alt.Legend(title="log₂ lift")),
            tooltip=[alt.Tooltip("phenotype:N", title="Phenotype"), alt.Tooltip("item_label:N", title="Item"),
                     alt.Tooltip("lift:Q", format=".2f", title="Lift")],
        )
        labels = alt.Chart(long).mark_text(fontSize=11).encode(
            x=alt.X("item_label:N", sort=[F.label(i) for i in keep]), y=alt.Y("phenotype:N", sort=order),
            text=alt.Text("lift:Q", format=".1f"),
            color=alt.condition("abs(datum.log2) > 1.8", alt.value("#ffffff"), alt.value(TEXT)))
        st.altair_chart((heat + labels).properties(height=260)
                        , width="stretch")
        st.caption("Red = more common than among all adults, lilac = less common. 2.0 means twice as common.")

    with st.expander("Average measurements in each phenotype"):
        show = prof[K.CLUSTER_FEATURES + ["age"]].rename(columns={**K.CLUSTER_LABELS, "age": "Age"})
        st.dataframe(show.round(1), width="stretch")

    with st.container(border=True):
        section("Which phenotype am I closest to?", "search")
        st.caption("Needs recent lab results (from a routine blood test).")
        with st.form("pheno_form", border=False):
            a, b, c = st.columns(3)
            lab = {
                "bmi": a.number_input("BMI", 15.0, 70.0, 27.0, key="p_bmi"),
                "waist": a.number_input("Waist (cm)", 55.0, 180.0, 96.0, key="p_waist"),
                "sbp": a.number_input("Systolic BP (mmHg)", 80, 220, 122, key="p_sbp"),
                "dbp": b.number_input("Diastolic BP (mmHg)", 40, 140, 76, key="p_dbp"),
                "a1c": b.number_input("HbA1c (%)", 4.0, 15.0, 5.5, step=0.1, key="p_a1c"),
                "fpg": b.number_input("Fasting glucose (mg/dL)", 60, 400, 100, key="p_fpg"),
                "trig": c.number_input("Triglycerides (mg/dL)", 30, 1000, 110, key="p_trig"),
                "hdl": c.number_input("HDL (mg/dL)", 15, 120, 52, key="p_hdl"),
                "tchol": c.number_input("Total cholesterol (mg/dL)", 90, 400, 190, key="p_tc"),
            }
            _, mid, _ = st.columns([1, 1.2, 1])
            find = mid.form_submit_button("Find my phenotype", type="primary", icon=":material/search:",
                                          width="stretch")
        if find:
            with st.spinner("Comparing with the four phenotypes…"):
                cluster = int(model.predict(pd.DataFrame([lab]))[0])
                time.sleep(0.4)
            st.session_state["phenotype"] = model.names_[cluster]
        if "phenotype" in st.session_state:
            name = st.session_state["phenotype"]
            st.markdown(f'<div class="next-step">{icon("users", 22)}<div><span class="lead">Closest phenotype: {name}</span><br>{blurbs[name]}</div></div>',
                        unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tab 4 — Performance
# ---------------------------------------------------------------------------
with tab_perf:
    st.markdown("#### How accurate is the screening model?")
    st.markdown('<div class="hint">Repeated stratified 5-fold cross-validation (25 splits): every score comes '
                'from people the model never saw. <i>Weighted</i> metrics estimate performance in the US '
                'population. Values are mean ± SD across folds.</div>', unsafe_allow_html=True)
    st.write("")
    for target, desc in M.TARGETS.items():
        with st.container(border=True):
            m = screening[target]["meta"]
            section(desc, "target")
            t = cv_summary[cv_summary["target"] == target].drop(columns="target").set_index("model")
            st.dataframe(t.rename(columns={"roc_auc": "ROC-AUC", "roc_auc_weighted": "ROC-AUC (weighted)",
                                           "pr_auc": "PR-AUC", "pr_auc_weighted": "PR-AUC (weighted)",
                                           "brier": "Brier"}), width="stretch")
            st.caption(f"n = {m['n']:,} · cases = {m['positives']:,} · "
                       f"weighted prevalence = {m['weighted_prevalence']:.1%}")
    st.markdown("**ROC-AUC**: 0.5 = coin flip, 1.0 = perfect. **PR-AUC**: higher is better; a useless model "
                "scores the prevalence. **Brier**: error of the predicted probabilities; lower is better.")

    if subgroup_perf is not None:
        st.write("")
        st.markdown("#### Does it work equally well for every group?")
        st.markdown('<div class="hint">Logistic regression, out-of-fold predictions. Dots are survey-weighted '
                    'ROC-AUC; lines are 95% intervals from survey replicate weights. Small groups have wide '
                    'intervals. Filipino Americans are counted within <b>Non-Hispanic Asian</b>.</div>',
                    unsafe_allow_html=True)
        st.write("")
        for target, desc in M.TARGETS.items():
            with st.container(border=True):
                section(desc, "users")
                sg = subgroup_perf.query("target == @target and model == 'Logistic regression'").copy()
                sg["label"] = sg["group"].replace({C.ASIAN_GROUP: "Non-Hispanic Asian (incl. Filipino)"})
                order = ["All adults"] + sg[sg.group != "All adults"].sort_values("auc", ascending=False)["label"].tolist()
                base = alt.Chart(sg).encode(y=alt.Y("label:N", sort=order, title=None,
                                                    axis=alt.Axis(labelLimit=280, labelFontSize=12, labelPadding=8)))
                tip = [alt.Tooltip("label:N", title="Group"), alt.Tooltip("n:Q", title="Adults"),
                       alt.Tooltip("cases:Q", title="Cases"), alt.Tooltip("auc:Q", format=".3f", title="AUC"),
                       alt.Tooltip("auc_lo:Q", format=".3f", title="95% low"),
                       alt.Tooltip("auc_hi:Q", format=".3f", title="95% high")]
                ci = base.mark_rule(strokeWidth=2, color=LILAC).encode(
                    x=alt.X("auc_lo:Q", title="ROC-AUC (weighted)", scale=alt.Scale(domain=[0.5, 1.0])),
                    x2="auc_hi:Q", tooltip=tip)
                dot = base.mark_point(filled=True, size=90, color=LILAC, opacity=1).encode(x="auc:Q", tooltip=tip)
                st.altair_chart((ci + dot).properties(height=alt.Step(30)), width="stretch")
                tbl = sg.set_index("label")[["n", "cases", "weighted_prevalence", "mean_predicted", "auc", "auc_lo", "auc_hi"]]
                tbl = tbl.loc[order].rename(columns={
                    "n": "Adults", "cases": "Cases", "weighted_prevalence": "Actual rate", "mean_predicted": "Predicted rate",
                    "auc": "AUC", "auc_lo": "95% low", "auc_hi": "95% high"})
                with st.expander("Table"):
                    st.dataframe(tbl.style.format({"Actual rate": "{:.1%}", "Predicted rate": "{:.1%}", "AUC": "{:.3f}",
                                                   "95% low": "{:.3f}", "95% high": "{:.3f}"}), width="stretch")

    if bmi_cutoffs is not None:
        with st.container(border=True):
            section("Do the usual body-size cutoffs miss Asian adults?", "ruler")
            st.caption("Share of people with undiagnosed diabetes who would be flagged by each cutoff "
                       "(survey-weighted sensitivity). Asian cutoffs: BMI ≥ 23 (WHO/ADA), waist ≥ 90 cm men / 80 cm women (IDF).")
            bc = bmi_cutoffs.query("target == 'undx_diabetes'").copy()
            bc["group"] = bc["group"].replace({C.ASIAN_GROUP: "Asian (incl. Filipino)", "Non-Hispanic White": "White"})
            piv = bc.pivot(index="rule", columns="group", values="sensitivity")
            piv = piv.loc[["BMI ≥ 25 (standard)", "BMI ≥ 23 (Asian)", "Waist ≥ 102/88 cm (standard)", "Waist ≥ 90/80 cm (Asian)"]]
            st.dataframe(piv.style.format("{:.0%}"), width="stretch")
            st.caption("With the standard BMI cutoff, about half of Asian adults with undiagnosed diabetes would not be "
                       "flagged, against fewer than 1 in 10 White adults. Based on 19 Asian cases, so treat the exact numbers with care.")

st.markdown('<div class="footer">Data: CDC National Health and Nutrition Examination Survey 2021–2023. '
            'Educational project for CSC172 Machine Learning, MSU-Iligan Institute of Technology. '
            'Not a medical device.</div>', unsafe_allow_html=True)
