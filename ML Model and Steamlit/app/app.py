# -*- coding: utf-8 -*-
"""
MONTIG | منتج — Productivity Intelligence dashboard
Design language follows the NABD dashboard: dark glass cards, pill navigation,
animated brand bar with tips marquee, EN/AR toggle (full RTL), Gemini assistant.

Run:  streamlit run app/app.py
Data: data/productivity_dataset.csv (or data/cleaned.csv), or upload it in the app.
Model: models/best_model.joblib (from `python -m src.train`); if missing, a quick
       model is trained automatically so the app still works.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import gemini
from src.insights import build_report, predict_one, report_as_text
from src.preprocess import (EXCLUDED_FEATURES, RAW_FEATURES, TARGET, build_preprocessor, clean_frame)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="MONTIG | منتج", page_icon=":material/trending_up:",
                   layout="wide", initial_sidebar_state="collapsed")

# ═════════════════════ 1. STATE + TRANSLATION ═════════════════════
st.session_state.setdefault("lang", "en")
st.session_state.setdefault("page", "home")
AR = st.session_state["lang"] == "ar"
LANG_NAME = "العربية" if AR else "English"


def tr(en, ar):
    return ar if AR else en


# accent colours — change AC/AC2 to restyle the whole app (e.g. "#22d3ee" / "#8b5cf6" = NABD cyan/violet)
AC, AC2 = "#34d399", "#22d3ee"
RED, YEL, GRN = "#ef4444", "#f59e0b", "#22c55e"
CYAN, VIO, BLUE, PINK, TEAL = "#22d3ee", "#8b5cf6", "#3b82f6", "#ec4899", "#14b8a6"
PALETTE = [AC, CYAN, VIO, YEL, PINK, BLUE, TEAL, RED]
SEQ = [[0, "#0f2a3a"], [0.35, "#0f766e"], [0.7, "#2dd4bf"], [1, "#a7f3d0"]]
DIV = [[0, RED], [0.5, "#16323f"], [1, AC]]

# ═════════════════════ 2. CSS ═════════════════════
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Inter:wght@400;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0&display=block');
:root{--bg:#07111a;--bg2:#0b1b26;--card:#0f2230;--card2:#143040;--bd:rgba(148,163,184,.16);--tx:#e8f3f0;--mu:#93a8b3;
 --ac:__AC__;--ac2:__AC2__;--sh:0 10px 30px rgba(0,0,0,.35);}
html,body,.stApp,[class*="css"]{font-family:'Cairo','Inter',sans-serif;color-scheme:dark;}
.stApp{background:radial-gradient(1200px 600px at 85% -10%,rgba(34,211,238,.16),transparent 60%),
 radial-gradient(900px 500px at -10% 10%,rgba(52,211,153,.14),transparent 60%),var(--bg);color:var(--tx);}
header[data-testid="stHeader"],#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
.block-container{padding:1.1rem 2rem 5rem 2rem;max-width:1500px}
.stApp p,.stApp label,.stApp span,.stApp li,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stMarkdown{color:var(--tx)}
small,.stCaption,[data-testid="stCaptionContainer"]{color:var(--mu)!important}
.mi{font-family:'Material Symbols Rounded'!important;font-weight:normal;font-style:normal;font-size:1.25em;line-height:1;display:inline-block;
 vertical-align:-.22em;width:1em;height:1em;overflow:hidden;letter-spacing:normal;text-transform:none;white-space:nowrap;direction:ltr;
 -webkit-font-smoothing:antialiased;font-feature-settings:'liga';font-variation-settings:'FILL' 1,'wght' 500,'GRAD' 0,'opsz' 24}
.kpi-ic .mi{font-size:1.7rem;color:var(--c)} .card-h .mi,.sec-t .mi,.ins .mi,.chip .mi{color:var(--ac);font-size:1.3em}
.blk-h .ic .mi{color:#06231b;font-size:1.35rem} .disc .mi{color:#f59e0b;font-size:1.4em} .res h2 .mi{font-size:1.15em;color:var(--rc)}
.brand-ic{width:50px;height:50px;min-width:50px;border-radius:15px;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(135deg,var(--ac),var(--ac2));box-shadow:0 8px 22px rgba(52,211,153,.35)}
.brand-ic svg{width:30px;height:30px}
[data-testid="stChatMessage"]{background:var(--card);border:1px solid var(--bd);border-radius:18px;padding:12px 16px;overflow:hidden}
[data-testid="stChatInput"]{border-radius:16px}
[data-testid="stChatInput"] textarea,[data-testid="stChatInput"]>div{background:var(--card2)!important;color:var(--tx)!important}
.st-key-topbarbox{padding:14px 18px;min-height:78px;overflow:visible;box-sizing:border-box;border:1px solid var(--bd);border-radius:18px;
 background:linear-gradient(135deg,var(--card),var(--card2));box-shadow:var(--sh);margin-bottom:12px}
.tb-in{display:flex;align-items:center;gap:14px;min-height:50px}
.st-key-topbarbox [data-testid="stMarkdownContainer"],.st-key-topbarbox [data-testid="stElementContainer"]{margin:0!important;padding:0!important;overflow:visible!important}
[class*="st-key-exp_"]{position:relative;margin-bottom:10px}
[class*="st-key-exp_"] .xcard{margin:0;height:100%;transition:all .25s;cursor:pointer}
.xtop{display:flex;justify-content:space-between;align-items:center;margin-bottom:6px}
.xtop .mi:last-child{font-size:1.2rem;color:var(--mu);transition:all .25s}
[class*="st-key-exp_"]:hover .xcard{border-color:var(--ac);transform:translateY(-4px);box-shadow:0 12px 28px rgba(52,211,153,.2)}
[class*="st-key-exp_"]:hover .xtop .mi:last-child{color:var(--ac);transform:translate(3px,-3px)}
[class*="st-key-exp_"] [data-testid="stElementContainer"]:has(button){position:absolute;inset:0;width:100%!important;height:100%}
[class*="st-key-exp_"] [data-testid="stButton"],[class*="st-key-exp_"] button{width:100%;height:100%}
[class*="st-key-exp_"] button{opacity:0;cursor:pointer}
[class*="st-key-msg_"][class*="_rtl"],[class*="st-key-msg_"][class*="_rtl"] :is([data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],[data-testid="stAlert"]){direction:rtl!important;text-align:right!important}
[class*="st-key-msg_"][class*="_ltr"],[class*="st-key-msg_"][class*="_ltr"] :is([data-testid="stMarkdownContainer"],[data-testid="stCaptionContainer"],[data-testid="stAlert"]){direction:ltr!important;text-align:left!important}
[class*="st-key-msg_"] :is(pre,code){direction:ltr!important;text-align:left!important}
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"]{overflow-wrap:anywhere;word-break:break-word}
[class*="st-key-msg_"] :is(h1,h2,h3,h4){font-size:1.1rem!important;font-weight:800;margin:.6rem 0 .3rem}
[class*="st-key-msg_"][class*="_rtl"] :is(ul,ol){padding-left:0!important;padding-right:1.5rem!important}
.tips{position:relative;flex:1;height:46px;margin-inline-start:28px;min-width:0;overflow:hidden;direction:ltr;
 -webkit-mask-image:linear-gradient(to right,transparent,#000 5%,#000 95%,transparent);mask-image:linear-gradient(to right,transparent,#000 5%,#000 95%,transparent)}
.tips-track{display:flex;align-items:center;width:max-content;height:100%;animation:tipscroll var(--tipdur) linear infinite;animation-direction:var(--tipdir)}
.tips:hover .tips-track{animation-play-state:paused}
.tip{display:flex;align-items:center;gap:10px;padding:0 16px;margin-right:14px;height:38px;border-radius:999px;flex:0 0 auto;
 border:1px solid var(--bd);background:rgba(52,211,153,.07);color:var(--tx);font-size:.92rem;font-weight:600;white-space:nowrap}
.tip .mi{color:var(--ac);font-size:1.35rem}
@keyframes tipscroll{from{transform:translateX(0)}to{transform:translateX(-50%)}}
@media (max-width:820px){.tips{display:none}}
.brand-wrap{display:flex;flex-direction:column;align-items:flex-start;direction:ltr}
.brand{font-family:'Readex Pro','Cairo',sans-serif!important;font-weight:700;font-size:1.75rem;line-height:1.1;display:flex;align-items:center;gap:12px;
 background:linear-gradient(90deg,var(--ac),var(--ac2));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.brand .brand-lat{letter-spacing:.14em} .brand-ar{letter-spacing:0}
.brand-sub{color:var(--mu);font-size:.78rem;line-height:1.3}
.brand-wave{width:100%;min-width:150px;height:22px;margin:0 0 2px;overflow:visible}
.brand-wave path{fill:none;stroke-linecap:round;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.brand-wave .w0{stroke:var(--ac);stroke-width:1.5px;opacity:.28}
.brand-wave .w1{stroke:var(--ac);stroke-width:2.6px;stroke-dasharray:120 280;filter:drop-shadow(0 0 4px var(--ac));animation:mwalk 2.6s linear infinite}
@keyframes mwalk{from{stroke-dashoffset:120}to{stroke-dashoffset:-280}}
.beat svg{animation:beat 1.6s infinite}
@keyframes beat{0%,100%{transform:scale(1)}15%{transform:scale(1.18)}30%{transform:scale(1)}}
.st-key-langfab{position:fixed;bottom:46px;left:18px;z-index:1000;width:auto!important}
.st-key-langfab button{width:46px;height:46px;min-height:0;padding:0;border-radius:50%;box-shadow:var(--sh);
 background:linear-gradient(135deg,var(--ac),var(--ac2));color:#06231b;border:none}
.st-key-mainnav [role="radiogroup"],.st-key-subnav [role="radiogroup"]{gap:8px;flex-wrap:wrap}
.st-key-mainnav [role="radiogroup"]{justify-content:center}
.st-key-mainnav label,.st-key-subnav label{background:var(--card);border:1px solid var(--bd);padding:9px 18px;border-radius:14px;cursor:pointer;transition:all .25s;box-shadow:var(--sh)}
.st-key-subnav label{padding:6px 14px;border-radius:999px;box-shadow:none}
.st-key-mainnav label:hover,.st-key-subnav label:hover{transform:translateY(-3px);border-color:var(--ac)}
.st-key-mainnav label>div:first-child,.st-key-subnav label>div:first-child{display:none}
.st-key-mainnav label p,.st-key-subnav label p{font-weight:700;font-size:.95rem;margin:0}
.st-key-mainnav label:has(input:checked),.st-key-subnav label:has(input:checked){background:linear-gradient(135deg,var(--ac),var(--ac2));border-color:transparent;box-shadow:0 8px 24px rgba(52,211,153,.35)}
.st-key-mainnav label:has(input:checked) p,.st-key-subnav label:has(input:checked) p{color:#04211a!important}
.stButton>button{border-radius:12px;border:1px solid var(--bd);background:var(--card);color:var(--tx);font-weight:700;transition:all .2s}
.stButton>button:hover{border-color:var(--ac);transform:translateY(-2px);color:var(--ac)}
.stFormSubmitButton>button{background:linear-gradient(135deg,var(--ac),var(--ac2))!important;color:#04211a!important;border:none!important;font-size:1.1rem;padding:.7rem 1rem;box-shadow:0 10px 30px rgba(52,211,153,.35)}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:6px 0 18px}
.kpi{display:flex;gap:14px;align-items:center;padding:16px 18px;border-radius:18px;border:1px solid var(--bd);background:linear-gradient(135deg,var(--card),var(--card2));
 box-shadow:var(--sh);position:relative;overflow:hidden;transition:transform .25s}
.kpi:hover{transform:translateY(-4px)} .kpi:before{content:"";position:absolute;inset:0 auto 0 0;width:5px;background:var(--c)}
.kpi-ic{font-size:1.7rem;width:50px;height:50px;border-radius:14px;display:flex;align-items:center;justify-content:center;background:color-mix(in srgb,var(--c) 18%,transparent)}
.kpi-l{color:var(--mu);font-size:.8rem;font-weight:600} .kpi-v{font-size:1.65rem;font-weight:800;line-height:1.1;color:var(--tx)} .kpi-s{color:var(--mu);font-size:.72rem}
[class*="st-key-card_"]{background:linear-gradient(160deg,var(--card),var(--card2));border:1px solid var(--bd);border-radius:18px;padding:14px 16px 6px;box-shadow:var(--sh);margin-bottom:14px;transition:all .25s}
[class*="st-key-card_"]:hover{border-color:color-mix(in srgb,var(--ac) 55%,transparent)}
.card-h{font-weight:800;font-size:.98rem;margin-bottom:2px;display:flex;gap:8px;align-items:center}
.sec-t{font-size:1.25rem;font-weight:800;margin:6px 0 10px}
.hero{padding:28px 30px;border-radius:24px;border:1px solid var(--bd);position:relative;overflow:hidden;margin-bottom:16px;
 background:linear-gradient(120deg,rgba(52,211,153,.16),rgba(34,211,238,.16)),var(--card);box-shadow:var(--sh)}
.hero h1{margin:0;font-size:2rem;font-weight:800} .hero p{color:var(--mu);margin:.4rem 0 0;max-width:760px;font-size:1rem}
.wavebg{position:absolute;bottom:6px;left:0;width:100%;height:60px;opacity:.55} .wavebg path{stroke-dasharray:900;stroke-dashoffset:900;animation:dash 3.2s linear infinite}
@keyframes dash{to{stroke-dashoffset:0}}
.ins{padding:14px 16px;border-radius:16px;border:1px solid var(--bd);background:var(--card);margin-bottom:10px;font-size:.92rem;line-height:1.6} .ins b{color:var(--ac)}
.ins.risk{border-inline-start:5px solid #ef4444} .ins.good{border-inline-start:5px solid var(--ac)}
.ins .gain{float:inline-end;background:rgba(52,211,153,.16);color:var(--ac);font-weight:800;border-radius:999px;padding:1px 10px;font-size:.8rem}
.ins .gain.neg{background:rgba(239,68,68,.16);color:#f87171}
.res{border-radius:24px;padding:26px 28px;border:2px solid var(--rc);position:relative;overflow:hidden;margin-bottom:14px;
 background:linear-gradient(135deg,color-mix(in srgb,var(--rc) 22%,var(--card)),var(--card));box-shadow:0 0 50px color-mix(in srgb,var(--rc) 35%,transparent);animation:pop .5s ease}
@keyframes pop{from{transform:scale(.96);opacity:0}to{transform:scale(1);opacity:1}}
.res h2{margin:0;font-size:1.8rem;font-weight:800;color:var(--rc)!important} .res .big{font-size:3.4rem;font-weight:800;color:var(--rc)}
.plan{border-radius:18px;padding:14px 18px;margin:6px 0 14px;font-weight:700;background:linear-gradient(120deg,rgba(52,211,153,.22),rgba(34,211,238,.18));border:1px solid var(--ac)}
.disc{border:1px dashed #f59e0b;border-radius:16px;padding:12px 16px;background:rgba(245,158,11,.10);font-weight:600;margin:10px 0}
.discbar{position:fixed;bottom:0;left:0;right:0;z-index:999;text-align:center;padding:7px 12px;font-size:.78rem;font-weight:600;background:var(--bg2);border-top:1px solid var(--bd);color:var(--mu)}
.chip{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.78rem;font-weight:700;border:1px solid var(--bd);background:var(--card2);color:var(--mu);margin:2px}
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="base-input"],.stNumberInput input,.stTextInput input{background:var(--card2)!important;color:var(--tx)!important;border-color:var(--bd)!important;border-radius:12px!important}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"],[data-baseweb="popover"] ul{background:var(--card2)!important;color:var(--tx)!important}
[data-baseweb="popover"] li{color:var(--tx)!important}
[data-testid="stWidgetLabel"] p{color:var(--tx)!important;font-weight:600}
[data-testid="stForm"]{border:none;padding:0}
[class*="st-key-blk_"]{background:linear-gradient(160deg,var(--card),var(--card2));border:1px solid var(--bd);border-radius:20px;padding:16px 18px 10px;box-shadow:var(--sh);margin-bottom:12px}
.blk-h{font-weight:800;font-size:1.05rem;margin-bottom:8px;display:flex;align-items:center;gap:10px}
.blk-h span.ic{width:38px;height:38px;border-radius:12px;display:flex;align-items:center;justify-content:center;background:linear-gradient(135deg,var(--ac),var(--ac2))}
[data-testid="stDataFrame"]{border-radius:14px;overflow:hidden}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--bd);border-radius:14px;padding:10px 14px}
</style>
"""
RTL_CSS = """<style>.stApp{direction:rtl}[data-testid='stMarkdownContainer'],label,.stCaption{text-align:right}
.kpi:before{inset:0 0 0 auto}.st-key-langfab{left:auto;right:18px}</style>"""
st.markdown(CSS.replace("__AC__", AC).replace("__AC2__", AC2) + (RTL_CSS if AR else ""), unsafe_allow_html=True)

# ═════════════════════ 3. LABELS / DISPLAY ═════════════════════
FEAT = {
    "age": ("Age", "العمر"), "daily_social_media_time": ("Social media (h/day)", "السوشيال ميديا (س/يوم)"),
    "number_of_notifications": ("Notifications / day", "الإشعارات / يوم"), "work_hours_per_day": ("Work hours / day", "ساعات العمل / يوم"),
    "stress_level": ("Stress level", "مستوى التوتر"), "sleep_hours": ("Sleep hours", "ساعات النوم"),
    "screen_time_before_sleep": ("Screen before sleep (h)", "شاشة قبل النوم (س)"), "breaks_during_work": ("Breaks / day", "فواصل العمل / يوم"),
    "coffee_consumption_per_day": ("Coffee cups / day", "أكواب القهوة / يوم"), "days_feeling_burnout_per_month": ("Burnout days / month", "أيام الإرهاق / شهر"),
    "weekly_offline_hours": ("Offline hours / week", "ساعات أوفلاين / أسبوع"), "job_satisfaction_score": ("Job satisfaction", "الرضا الوظيفي"),
    "uses_focus_apps": ("Uses focus apps", "يستخدم تطبيقات تركيز"), "has_digital_wellbeing_enabled": ("Digital Wellbeing", "الرفاهية الرقمية"),
    TARGET: ("Productivity score", "درجة الإنتاجية"), "job_type": ("Job type", "الوظيفة"), "gender": ("Gender", "الجنس"),
    "social_platform_preference": ("Platform", "المنصة"), "n": ("Respondents", "عدد المشاركين"), "mean": ("Mean score", "متوسط الدرجة"),
}
VAL_AR = {"Male": "ذكر", "Female": "أنثى", "Other": "أخرى", "Student": "طالب", "IT": "تقنية معلومات", "Health": "صحة", "Finance": "مالية",
          "Education": "تعليم", "Unemployed": "بدون عمل", "Yes": "نعم", "No": "لا"}


def L(c):
    return tr(*FEAT.get(c, (c, c)))


def disp(v):
    return VAL_AR.get(v, v) if AR else v


LB = {c: L(c) for c in FEAT}
CATS_COLS = ["gender", "job_type", "social_platform_preference"]


# ═════════════════════ 4. DATA + MODEL ═════════════════════
def find_data():
    for n in ("cleaned.csv", "productivity_dataset.csv"):
        p = ROOT / "data" / n
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = clean_frame(raw) if "perceived_productivity_score" in raw.columns or raw[TARGET].isna().any() or raw["uses_focus_apps"].dtype == bool else raw.copy()
    return d.drop(columns=[c for c in EXCLUDED_FEATURES if c in d.columns]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def read_csv(path):
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def get_model(_d, sig):
    p = ROOT / "models" / "best_model.joblib"
    if p.exists():
        try:
            m = joblib.load(p)
            if "perceived_productivity_score" not in list(getattr(m, "feature_names_in_", [])):
                m.predict(_d[RAW_FEATURES].head(3))
                return m, "saved"
        except Exception:
            pass
    X, y = _d[RAW_FEATURES], _d[TARGET].astype(float)
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([("preprocess", build_preprocessor()),
                     ("model", HistGradientBoostingRegressor(learning_rate=.05, max_iter=300, max_leaf_nodes=15,
                                                             min_samples_leaf=50, l2_regularization=1.0, random_state=42))])
    return pipe.fit(Xtr, ytr), "quick"


@st.cache_data(show_spinner=False)
def evaluate(_model, _d, sig):
    X, y = _d[RAW_FEATURES], _d[TARGET].astype(float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    p = np.clip(_model.predict(Xte), 3, 10)
    return dict(r2=r2_score(yte, p), rmse=float(np.sqrt(mean_squared_error(yte, p))), mae=mean_absolute_error(yte, p),
                y=yte.values, p=p, n_train=len(Xtr), n_test=len(Xte))


@st.cache_data(show_spinner=False)
def perm_imp(_model, _d, sig):
    Xte = train_test_split(_d[RAW_FEATURES], _d[TARGET].astype(float), test_size=0.2, random_state=42)[1]
    y = _d.loc[Xte.index, TARGET]
    Xs = Xte.sample(min(2500, len(Xte)), random_state=1)
    r = permutation_importance(_model, Xs, y.loc[Xs.index], n_repeats=3, random_state=1, scoring="r2")
    return pd.DataFrame({"feature": RAW_FEATURES, "importance": r.importances_mean, "std": r.importances_std}).sort_values("importance", ascending=False)


# ═════════════════════ 5. UI HELPERS ═════════════════════
def mi(name, size=None, color=None):
    sty = (f"font-size:{size}px;" if size else "") + (f"color:{color};" if color else "")
    return '<span class="mi"' + (f' style="{sty}"' if sty else "") + f">{name}</span>"


def show(fig, key, h=400):
    grid = "rgba(148,163,184,.16)"
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Cairo, Inter, sans-serif", color="#e8f3f0"), height=h,
                      margin=dict(l=8, r=8, t=24, b=8), colorway=PALETTE, legend=dict(orientation="h", y=-0.22, title=None), title=None)
    fig.update_xaxes(gridcolor=grid, zeroline=False)
    fig.update_yaxes(gridcolor=grid, zeroline=False)
    try:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config={"displayModeBar": False})


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def kpis(items):
    html = '<div class="kpi-grid">'
    for ic, lab, val, sub, col in items:
        html += (f'<div class="kpi" style="--c:{col}"><div class="kpi-ic">{mi(ic)}</div><div><div class="kpi-l">{lab}</div>'
                 f'<div class="kpi-v">{val}</div><div class="kpi-s">{sub}</div></div></div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


def card_header(title, icon="insights"):
    st.markdown(f'<div class="card-h">{mi(icon)} {title}</div>', unsafe_allow_html=True)


def sec_t(icon, text):
    st.markdown(f'<div class="sec-t">{mi(icon)} {text}</div>', unsafe_allow_html=True)


def ins(icon, html, cls=""):
    return f'<div class="ins {cls}">{mi(icon)} {html}</div>'


def disclaimer_box():
    st.markdown('<div class="disc">' + mi("info") + " " + tr(
        "Estimates come from a statistical model of survey data — associations, not guaranteed cause-and-effect. Not medical or professional advice.",
        "التقديرات من نموذج إحصائي على بيانات استبيان — ارتباطات وليست أسباباً مؤكدة. ليست نصيحة طبية أو مهنية.") + "</div>", unsafe_allow_html=True)


def bm(d, col, bins=None, q=None):
    """Mean score per bin of `col`."""
    x = d[[col, TARGET]].dropna()
    if q and x[col].nunique() > q:
        x["bin"] = pd.qcut(x[col], q, duplicates="drop")
    elif bins is not None:
        x["bin"] = pd.cut(x[col], bins)
    else:
        x["bin"] = x[col]
    g = x.groupby("bin", observed=True).agg(mean=(TARGET, "mean"), n=(TARGET, "size")).reset_index()
    g["bin"] = g["bin"].astype(str)
    return g


def pv_str(d, idx, col):
    pv = d.pivot_table(values=TARGET, index=idx, columns=col, aggfunc="mean", observed=True)
    pv.index, pv.columns = pv.index.astype(str), pv.columns.astype(str)
    return pv


def heat(pv, xl="", yl="", fmt=".2f"):
    return px.imshow(pv, text_auto=fmt, color_continuous_scale=SEQ, aspect="auto", labels=dict(x=xl, y=yl, color=L(TARGET)))


def yn(s):
    return s.map({0: tr("No", "لا"), 1: tr("Yes", "نعم"), False: tr("No", "لا"), True: tr("Yes", "نعم")})


# ═════════════════════ 6. CHART REGISTRY ═════════════════════
CATS = [("pop", "groups", "Population", "السكان"), ("work", "work", "Work & Platforms", "العمل والمنصات"),
        ("digital", "smartphone", "Digital Habits", "العادات الرقمية"), ("well", "favorite", "Wellbeing", "الرفاهية"),
        ("corr", "hub", "Correlations", "الارتباطات"), ("lab", "science", "Explorer", "المستكشف")]
CHARTS = []


def chart(cat, en, ar, wide=False, h=380):
    def deco(f):
        CHARTS.append(dict(cat=cat, en=en, ar=ar, f=f, wide=wide, h=h, id=f.__name__))
        return f
    return deco


def line(g, x="bin", y="mean", xl=""):
    fig = px.line(g, x=x, y=y, markers=True, hover_data=["n"] if "n" in g else None, labels={x: xl, y: L(TARGET)}, color_discrete_sequence=[AC])
    fig.update_traces(line=dict(width=3), marker=dict(size=8))
    return fig


def barm(g, xl=""):
    fig = px.bar(g, x="bin", y="mean", color="mean", color_continuous_scale=SEQ, hover_data=["n"], labels={"bin": xl, "mean": L(TARGET)})
    fig.update_layout(coloraxis_showscale=False)
    lo = g["mean"].min()
    fig.update_yaxes(range=[max(0, lo - .6), g["mean"].max() + .2])
    return fig


@chart("pop", "Score distribution", "توزيع الدرجات")
def c_dist(d):
    fig = px.histogram(d, x=TARGET, nbins=16, color_discrete_sequence=[AC], labels=LB)
    fig.add_vline(x=d[TARGET].mean(), line_dash="dash", line_color=CYAN, annotation_text=f"{d[TARGET].mean():.2f}")
    return fig.update_layout(bargap=.06, yaxis_title=L("n"))


@chart("pop", "Job type mix", "توزيع الوظائف")
def c_jobs(d):
    jc = d["job_type"].value_counts().reset_index()
    jc.columns = ["job", "n"]
    return px.pie(jc, names="job", values="n", hole=.55).update_traces(textinfo="percent", marker=dict(line=dict(color="#0f2230", width=2)))


@chart("pop", "Age distribution", "توزيع العمر")
def c_age(d):
    return px.histogram(d, x="age", nbins=24, color_discrete_sequence=[CYAN], labels=LB).update_layout(yaxis_title=L("n"))


@chart("pop", "Gender mix", "توزيع الجنس")
def c_gender(d):
    gc = d["gender"].value_counts().reset_index()
    gc.columns = ["g", "n"]
    return px.pie(gc, names="g", values="n", hole=.55, color_discrete_sequence=[AC, VIO, YEL]).update_traces(marker=dict(line=dict(color="#0f2230", width=2)))


@chart("pop", "Gender × job type — mean score", "الجنس × الوظيفة — متوسط الدرجة", wide=True, h=260)
def c_gj(d):
    return heat(d.pivot_table(values=TARGET, index="gender", columns="job_type", aggfunc="mean"), L("job_type"), L("gender"))


@chart("work", "Score by job type", "الدرجة حسب الوظيفة")
def c_box_job(d):
    return px.box(d, x="job_type", y=TARGET, color="job_type", labels=LB).update_layout(showlegend=False, xaxis_title="")


@chart("work", "Mean score by platform", "متوسط الدرجة حسب المنصة")
def c_plat(d):
    g = d.groupby("social_platform_preference")[TARGET].mean().sort_values().reset_index()
    fig = px.bar(g, x=TARGET, y="social_platform_preference", orientation="h", color=TARGET, color_continuous_scale=SEQ, text=g[TARGET].round(2), labels=LB)
    return fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_range=[max(0, g[TARGET].min() - .5), g[TARGET].max() + .25])


@chart("work", "Job × platform — mean score", "الوظيفة × المنصة — متوسط الدرجة")
def c_jp(d):
    return heat(d.pivot_table(values=TARGET, index="job_type", columns="social_platform_preference", aggfunc="mean"), L("social_platform_preference"), L("job_type"))


@chart("work", "Sunburst — size = people, colour = mean", "Sunburst — الحجم = الأشخاص واللون = المتوسط")
def c_sun(d):
    sb = d.groupby(["job_type", "social_platform_preference"]).agg(n=(TARGET, "size"), mean=(TARGET, "mean")).reset_index()
    return px.sunburst(sb, path=["job_type", "social_platform_preference"], values="n", color="mean", color_continuous_scale=SEQ)


@chart("work", "Work hours vs score, by job type", "ساعات العمل مقابل الدرجة حسب الوظيفة", wide=True, h=360)
def c_wh(d):
    g = d.groupby(["work_hours_per_day", "job_type"])[TARGET].mean().reset_index()
    return px.line(g, x="work_hours_per_day", y=TARGET, color="job_type", markers=True, labels=LB)


@chart("work", "Job satisfaction vs score", "الرضا الوظيفي مقابل الدرجة")
def c_sat(d):
    return barm(bm(d, "job_satisfaction_score"), L("job_satisfaction_score"))


@chart("work", "Age band vs score", "الفئة العمرية مقابل الدرجة")
def c_ageband(d):
    return line(bm(d, "age", bins=[17, 25, 30, 35, 40, 45, 50, 55, 65]), xl=L("age"))


@chart("digital", "Social media hours", "ساعات السوشيال ميديا")
def c_sm(d):
    return barm(bm(d, "daily_social_media_time", bins=[-.1, 1, 2, 3, 4, 6, 10]), L("daily_social_media_time"))


@chart("digital", "Notifications per day", "الإشعارات يوميًا")
def c_notif(d):
    return line(bm(d, "number_of_notifications", bins=[0, 20, 40, 60, 80, 100, 130, 200]), xl=L("number_of_notifications"))


@chart("digital", "Screen time before sleep", "الشاشة قبل النوم")
def c_screen(d):
    v = d.assign(h=d["screen_time_before_sleep"].astype(int).astype(str)).sort_values("h")
    return px.violin(v, x="h", y=TARGET, box=True, color="h", labels={"h": L("screen_time_before_sleep"), TARGET: L(TARGET)}).update_layout(showlegend=False)


@chart("digital", "Social media × notifications", "السوشيال × الإشعارات")
def c_smn(d):
    t = d.assign(a=pd.cut(d["daily_social_media_time"], [-.1, 1, 2, 3, 5, 10]), b=pd.cut(d["number_of_notifications"], [0, 40, 80, 120, 200]))
    return heat(pv_str(t, "a", "b"), L("number_of_notifications"), L("daily_social_media_time"))


@chart("digital", "Focus apps by job type", "تطبيقات التركيز حسب الوظيفة")
def c_focus(d):
    t = d.groupby(["uses_focus_apps", "job_type"])[TARGET].mean().reset_index()
    t["uses_focus_apps"] = yn(t["uses_focus_apps"])
    return px.bar(t, x="job_type", y=TARGET, color="uses_focus_apps", barmode="group", labels={**LB, "uses_focus_apps": L("uses_focus_apps")},
                  color_discrete_sequence=[VIO, AC]).update_layout(xaxis_title="", yaxis_range=[max(0, t[TARGET].min() - .6), t[TARGET].max() + .2])


@chart("digital", "Digital Wellbeing by job type", "الرفاهية الرقمية حسب الوظيفة")
def c_dw(d):
    t = d.groupby(["has_digital_wellbeing_enabled", "job_type"])[TARGET].mean().reset_index()
    t["has_digital_wellbeing_enabled"] = yn(t["has_digital_wellbeing_enabled"])
    return px.bar(t, x="job_type", y=TARGET, color="has_digital_wellbeing_enabled", barmode="group", labels={**LB, "has_digital_wellbeing_enabled": L("has_digital_wellbeing_enabled")},
                  color_discrete_sequence=[VIO, AC]).update_layout(xaxis_title="", yaxis_range=[max(0, t[TARGET].min() - .6), t[TARGET].max() + .2])


@chart("well", "Sleep hours", "ساعات النوم")
def c_sleep(d):
    return line(bm(d, "sleep_hours", q=12), xl=L("sleep_hours"))


@chart("well", "Burnout days per month", "أيام الإرهاق في الشهر")
def c_burn(d):
    return line(bm(d, "days_feeling_burnout_per_month", q=10), xl=L("days_feeling_burnout_per_month"))


@chart("well", "Weekly offline hours", "ساعات الأوفلاين أسبوعيًا")
def c_off(d):
    return line(bm(d, "weekly_offline_hours", q=10), xl=L("weekly_offline_hours"))


@chart("well", "Stress × work hours", "التوتر × ساعات العمل")
def c_sw(d):
    return heat(d.pivot_table(values=TARGET, index="stress_level", columns="work_hours_per_day", aggfunc="mean"), L("work_hours_per_day"), L("stress_level"), ".1f")


@chart("well", "Sleep × burnout", "النوم × الإرهاق")
def c_sb(d):
    t = d.assign(b=pd.cut(d["days_feeling_burnout_per_month"], [-1, 0, 2, 5, 10, 20]))
    return heat(pv_str(t, "sleep_hours", "b"), L("days_feeling_burnout_per_month"), L("sleep_hours"), ".1f")


@chart("well", "Coffee cups", "أكواب القهوة")
def c_coffee(d):
    return barm(bm(d, "coffee_consumption_per_day"), L("coffee_consumption_per_day"))


@chart("well", "Breaks during work", "الفواصل أثناء العمل")
def c_breaks(d):
    return line(bm(d, "breaks_during_work"), xl=L("breaks_during_work"))


@chart("well", "Stress levels by performance band", "التوتر حسب فئة الأداء", wide=True, h=340)
def c_band(d):
    lo, mid, hi = tr("Low (≤5)", "منخفض (≤5)"), tr("Mid (5–7)", "متوسط (5–7)"), tr("High (>7)", "مرتفع (>7)")
    t = d.assign(band=pd.cut(d[TARGET], [0, 5, 7, 10], labels=[lo, mid, hi]))
    g = t.groupby(["stress_level", "band"], observed=True).size().reset_index(name="n")
    return px.bar(g, x="stress_level", y="n", color="band", barmode="stack", labels={**LB, "band": ""},
                  color_discrete_map={lo: RED, mid: YEL, hi: AC}).update_layout(yaxis_title=L("n"))


@chart("corr", "Correlation with productivity", "الارتباط مع الإنتاجية", h=520)
def c_corr(d):
    num = [c for c in d.select_dtypes("number").columns]
    cr = d[num].corr()[TARGET].drop(TARGET).sort_values()
    m = max(abs(cr))
    fig = px.bar(x=cr.values, y=[L(i) for i in cr.index], orientation="h", color=cr.values, color_continuous_scale=DIV, range_color=[-m, m])
    return fig.update_layout(coloraxis_showscale=False, xaxis_title="Pearson r", yaxis_title="")


@chart("corr", "Correlation heatmap", "خريطة الارتباط", h=520)
def c_corr_heat(d):
    num = [c for c in d.select_dtypes("number").columns]
    cm = d[num].corr()
    return px.imshow(cm.rename(columns=LB, index=LB), color_continuous_scale=DIV, zmin=-1, zmax=1, aspect="auto")


# ═════════════════════ 7. PAGES ═════════════════════
TIPS = [("bedtime", "Sleep close to 7.5 hours — it is one of the strongest levers.", "نام قريب من 7.5 ساعة — من أقوى العوامل."),
        ("notifications_off", "Batch your notifications instead of reacting to each one.", "اجمع الإشعارات في دفعات بدل ما ترد على كل واحد."),
        ("self_improvement", "Short breaks and slow breathing cut stress fast.", "الفواصل القصيرة والتنفس البطيء بيقللوا التوتر بسرعة."),
        ("wb_twilight", "Keep screens off for the last hour before bed.", "بلاش شاشات آخر ساعة قبل النوم."),
        ("forest", "Protect weekly offline time for sport, family and hobbies.", "احمِ وقت الأوفلاين الأسبوعي للرياضة والعيلة والهوايات."),
        ("target", "Focus apps and Digital Wellbeing make good habits stick.", "تطبيقات التركيز والرفاهية الرقمية بتثبّت العادات الكويسة.")]


def tips_html():
    one = "".join(f'<div class="tip" style="direction:{"rtl" if AR else "ltr"}">{mi(ic)}<span>{tr(en, ar)}</span></div>' for ic, en, ar in TIPS)
    return (f'<div class="tips" style="--tipdur:{len(TIPS) * 9}s;--tipdir:{"reverse" if AR else "normal"}"><div class="tips-track">{one}{one}</div></div>')


LOGO = ('<svg viewBox="0 0 32 32"><path d="M5 25 L5 9 L16 20 L27 5" fill="none" stroke="#04211a" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M20 5 H27 V12" fill="none" stroke="#04211a" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="5" cy="25" r="2.2" fill="#04211a"/></svg>')


def topbar():
    with st.container(key="topbarbox"):
        wave = ('<svg class="brand-wave" viewBox="0 0 180 24" preserveAspectRatio="none">'
                '<path class="w0" pathLength="400" d="M0 20 H30 L40 14 L50 18 L66 8 L78 13 L100 4 L112 9 L132 3 L150 7 H180"/>'
                '<path class="w1" pathLength="400" d="M0 20 H30 L40 14 L50 18 L66 8 L78 13 L100 4 L112 9 L132 3 L150 7 H180"/></svg>')
        st.markdown(f'<div class="tb-in"><span class="brand-ic beat">{LOGO}</span><div class="brand-wrap">'
                    f'<div class="brand"><span class="brand-lat">MONTIG</span><span class="brand-ar">منتج</span></div>{wave}'
                    f'<div class="brand-sub">{tr("Productivity analytics", "تحليلات الإنتاجية")}</div></div>{tips_html()}</div>', unsafe_allow_html=True)
    with st.container(key="langfab"):
        st.button("", key="langbtn", icon=":material/translate:", on_click=lambda: st.session_state.update(lang="en" if AR else "ar"),
                  help=tr("Switch to Arabic", "التحويل للإنجليزية"))


PAGES = [("home", "home", "Overview", "نظرة عامة"), ("eda", "monitoring", "Analysis", "التحليل"), ("ins", "lightbulb", "Insights", "الرؤى"),
         ("seg", "bubble_chart", "Segments", "الشرائح"), ("mdl", "model_training", "Models", "النماذج"),
         ("pred", "target", "Predict", "التوقع"), ("rec", "checklist", "Recommendations", "التوصيات"), ("chat", "smart_toy", "AI Coach", "المدرب الذكي")]


def nav():
    with st.container(key="mainnav"):
        return st.radio("nav", [p[0] for p in PAGES], horizontal=True, label_visibility="collapsed", key="page",
                        format_func=lambda k: next(f":material/{p[1]}:  {tr(p[2], p[3])}" for p in PAGES if p[0] == k))


def wave_svg():
    return ('<svg class="wavebg" viewBox="0 0 1200 60" preserveAspectRatio="none"><path d="M0 50 H200 L240 38 L280 44 L340 26 L400 34 '
            'L480 16 L560 28 L640 10 L760 22 L860 8 L980 18 L1100 6 H1200" fill="none" stroke="' + AC + '" stroke-width="2.5"/></svg>')


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p>{wave_svg()}</div>', unsafe_allow_html=True)


# ---- impact table used by Insights + Recommendations ----
HABITS = [("sleep_hours", "bedtime", lambda x: x >= 7.5, lambda x: x < 6.5, "Sleep ≥ 7.5 h vs < 6.5 h", "نوم ≥ 7.5 س مقابل < 6.5 س"),
          ("stress_level", "self_improvement", lambda x: x <= 2, lambda x: x >= 5, "Stress ≤ 2 vs ≥ 5", "توتر ≤ 2 مقابل ≥ 5"),
          ("days_feeling_burnout_per_month", "local_fire_department", lambda x: x <= 1, lambda x: x >= 6, "Burnout ≤ 1 vs ≥ 6 days", "إرهاق ≤ 1 مقابل ≥ 6 أيام"),
          ("number_of_notifications", "notifications_off", lambda x: x <= 40, lambda x: x >= 100, "Notifications ≤ 40 vs ≥ 100", "إشعارات ≤ 40 مقابل ≥ 100"),
          ("daily_social_media_time", "smartphone", lambda x: x <= 1, lambda x: x >= 4, "Social ≤ 1 h vs ≥ 4 h", "سوشيال ≤ 1 س مقابل ≥ 4 س"),
          ("screen_time_before_sleep", "wb_twilight", lambda x: x == 0, lambda x: x >= 2, "No screen vs ≥ 2 h before bed", "بدون شاشة مقابل ≥ 2 س قبل النوم"),
          ("weekly_offline_hours", "forest", lambda x: x >= 18, lambda x: x <= 12, "Offline ≥ 18 h vs ≤ 12 h", "أوفلاين ≥ 18 س مقابل ≤ 12 س"),
          ("breaks_during_work", "coffee", lambda x: x >= 4, lambda x: x <= 1, "Breaks ≥ 4 vs ≤ 1", "فواصل ≥ 4 مقابل ≤ 1"),
          ("uses_focus_apps", "target", lambda x: x == 1, lambda x: x == 0, "Focus apps: yes vs no", "تطبيقات التركيز: نعم مقابل لا"),
          ("has_digital_wellbeing_enabled", "shield", lambda x: x == 1, lambda x: x == 0, "Digital Wellbeing: on vs off", "الرفاهية الرقمية: شغالة مقابل مقفولة"),
          ("job_satisfaction_score", "work", lambda x: x >= 8, lambda x: x <= 6, "Satisfaction ≥ 8 vs ≤ 6", "رضا ≥ 8 مقابل ≤ 6")]


@st.cache_data(show_spinner=False)
def impact(_d, sig):
    rows = []
    for col, ic, good, bad, en, ar in HABITS:
        g, b = _d.loc[good(_d[col]), TARGET], _d.loc[bad(_d[col]), TARGET]
        if len(g) > 30 and len(b) > 30:
            rows.append(dict(col=col, icon=ic, en=en, ar=ar, diff=g.mean() - b.mean(), good=g.mean(), bad=b.mean(), ng=len(g), nb=len(b)))
    return pd.DataFrame(rows).sort_values("diff", ascending=False).reset_index(drop=True)


def page_home(d):
    hero(tr("Understand productivity through data", "افهم الإنتاجية من خلال البيانات"),
         tr("An interactive dashboard that explores work, digital habits and wellbeing, segments people, compares ML models, and gives you a personal score with a ranked action plan.",
            "داشبورد تفاعلي يستكشف العمل والعادات الرقمية والرفاهية، يقسّم الناس لشرائح، يقارن نماذج تعلّم الآلة، ويديك نتيجة شخصية مع خطة عمل مرتبة."))
    kpis([("groups", tr("Records", "السجلات"), f"{len(d):,}", tr("survey respondents", "مشارك في الاستبيان"), AC),
          ("target", tr("Mean score", "متوسط الدرجة"), f"{d[TARGET].mean():.2f}", tr("out of 10", "من 10"), CYAN),
          ("emoji_events", tr("High performers", "الأداء المرتفع"), f"{(d[TARGET] >= 8).mean() * 100:.0f}%", tr("score ≥ 8", "درجة ≥ 8"), YEL),
          ("psychology", tr("Mean stress", "متوسط التوتر"), f"{d['stress_level'].mean():.1f}", tr("scale 1–9", "من 1 إلى 9"), PINK),
          ("bedtime", tr("Mean sleep", "متوسط النوم"), f"{d['sleep_hours'].mean():.1f} h", tr("per night", "في الليلة"), VIO),
          ("smartphone", tr("Social media", "السوشيال ميديا"), f"{d['daily_social_media_time'].mean():.1f} h", tr("per day", "في اليوم"), GRN)])
    imp = impact(d, len(d))
    j = d.groupby("job_type")[TARGET].mean()
    c1, c2, c3 = st.columns(3)
    if len(imp):
        t = imp.iloc[0]
        c1.markdown(ins("trending_up", f'{tr("Biggest habit gap:", "أكبر فجوة في العادات:")} <b>{t["en"] if not AR else t["ar"]}</b> → <b>{t["diff"]:+.2f}</b> {tr("points", "نقطة")}.'), unsafe_allow_html=True)
    c2.markdown(ins("work", f'{tr("Top job type by score:", "أعلى وظيفة في الدرجة:")} <b>{disp(j.idxmax())}</b> ({j.max():.2f}) · {tr("lowest", "الأقل")} <b>{disp(j.idxmin())}</b> ({j.min():.2f}).'), unsafe_allow_html=True)
    hs, ls = d.loc[d["stress_level"] >= 6, TARGET].mean(), d.loc[d["stress_level"] <= 2, TARGET].mean()
    c3.markdown(ins("psychology", f'{tr("Low-stress people score", "الناس قليلة التوتر درجتهم")} <b>{ls:.2f}</b> {tr("vs", "مقابل")} <b>{hs:.2f}</b> {tr("for high stress.", "لعالية التوتر.")}'), unsafe_allow_html=True)
    a, b = st.columns(2)
    for col, fn, ttl, ic in [(a, c_dist, tr("Score distribution", "توزيع الدرجات"), "bar_chart"), (b, c_corr, tr("What moves the score", "إيه اللي بيحرك الدرجة"), "hub")]:
        with col, st.container(key=f"card_home_{fn.__name__}"):
            card_header(ttl, ic)
            show(fn(d), f"home_{fn.__name__}", 400)
    sec_t("explore", tr("Explore", "استكشف"))
    desc = {"eda": tr(f"{len(CHARTS)} interactive charts + filters", f"{len(CHARTS)} رسم تفاعلي + فلاتر"), "ins": tr("Data-driven findings", "نتائج مبنية على البيانات"),
            "seg": tr("K-Means personas · PCA map", "شخصيات K-Means · خريطة PCA"), "mdl": tr("Model comparison · importance", "مقارنة النماذج · الأهمية"),
            "pred": tr("Score + insights + plan", "الدرجة + رؤى + خطة"), "rec": tr("Habits ranked by impact", "العادات مرتبة بالتأثير"),
            "chat": tr("Chat with Gemini", "تكلم مع Gemini")}
    targets = [p for p in PAGES if p[0] != "home"]
    for r0 in range(0, len(targets), 4):
        row = st.columns(4)
        for col, (k, ic, en, ar) in zip(row, targets[r0:r0 + 4]):
            with col, st.container(key=f"exp_{k}"):
                st.markdown(f'<div class="ins xcard"><div class="xtop">{mi(ic, 34)}{mi("arrow_outward")}</div><b>{tr(en, ar)}</b><br><span style="color:var(--mu)">{desc[k]}</span></div>', unsafe_allow_html=True)
                st.button(tr(en, ar), key=f"go_{k}", on_click=lambda k=k: st.session_state.update(page=k))
    disclaimer_box()


def view(d):
    """Display copy with Arabic category names when the UI is Arabic."""
    if not AR:
        return d
    v = d.copy()
    for c in CATS_COLS:
        v[c] = v[c].map(disp)
    return v


def page_eda(d):
    sec_t("tune", tr("Filters", "الفلاتر"))
    JOBS, GEN, PL = sorted(d["job_type"].unique()), sorted(d["gender"].unique()), sorted(d["social_platform_preference"].unique())
    f1, f2, f3, f4, f5 = st.columns([1.4, 1.1, 1.4, 1.5, 1.4])
    job = f1.multiselect(L("job_type"), JOBS, default=JOBS, format_func=disp)
    gen = f2.multiselect(L("gender"), GEN, default=GEN, format_func=disp)
    pl = f3.multiselect(L("social_platform_preference"), PL, default=PL)
    age = f4.slider(L("age"), int(d["age"].min()), int(d["age"].max()), (int(d["age"].min()), int(d["age"].max())))
    stress = f5.slider(L("stress_level"), 1, 9, (1, 9))
    m = d["job_type"].isin(job) & d["gender"].isin(gen) & d["social_platform_preference"].isin(pl) & d["age"].between(*age) & d["stress_level"].between(*stress)
    f = d[m]
    if len(f) < 30:
        st.warning(tr("Too few records after filtering.", "عدد السجلات قليل جدًا بعد الفلترة."))
        return
    kpis([("groups", tr("Records", "السجلات"), f"{len(f):,}", f"{len(f) / len(d) * 100:.0f}% " + tr("of all", "من الكل"), AC),
          ("target", tr("Mean score", "متوسط الدرجة"), f"{f[TARGET].mean():.2f}", f"{f[TARGET].mean() - d[TARGET].mean():+.2f} " + tr("vs all", "عن الكل"), CYAN),
          ("emoji_events", tr("High performers", "الأداء المرتفع"), f"{(f[TARGET] >= 8).mean() * 100:.0f}%", "≥ 8", YEL),
          ("psychology", tr("Stress", "التوتر"), f"{f['stress_level'].mean():.1f}", "", PINK),
          ("bedtime", tr("Sleep", "النوم"), f"{f['sleep_hours'].mean():.1f} h", "", VIO),
          ("notifications", tr("Notifications", "الإشعارات"), f"{f['number_of_notifications'].mean():.0f}", tr("per day", "يوميًا"), GRN)])
    with st.container(key="subnav"):
        cat = st.radio("cat", [c[0] for c in CATS], horizontal=True, label_visibility="collapsed", key="eda_cat",
                       format_func=lambda k: next(f":material/{c[1]}: {tr(c[2], c[3])}" for c in CATS if c[0] == k))
    catic = next(c[1] for c in CATS if c[0] == cat)
    fv = view(f)
    if cat == "lab":
        explorer(fv)
        return
    items = [c for c in CHARTS if c["cat"] == cat]
    i = 0
    while i < len(items):
        it = items[i]
        nxt = items[i + 1] if i + 1 < len(items) else None
        if it["wide"] or nxt is None or nxt["wide"]:
            batch = [it]
            i += 1
        else:
            batch = [it, nxt]
            i += 2
        cols = st.columns(len(batch))
        for col, c in zip(cols, batch):
            with col, st.container(key=f"card_{c['id']}"):
                card_header(tr(c["en"], c["ar"]), catic)
                try:
                    show(c["f"](fv), f"eda_{c['id']}", max(x["h"] for x in batch))
                except Exception as e:
                    st.info(tr("Chart unavailable for the current filter.", "الرسم غير متاح مع الفلتر الحالي.") + f" ({type(e).__name__})")
    disclaimer_box()


def explorer(fv):
    num = [c for c in fv.select_dtypes("number").columns if c != TARGET]
    c1, c2, c3, c4 = st.columns(4)
    x = c1.selectbox(tr("X axis", "محور X"), num, index=num.index("stress_level"), format_func=L)
    y = c2.selectbox(tr("Y axis", "محور Y"), [TARGET] + num, format_func=L)
    col = c3.selectbox(tr("Colour", "اللون"), ["—"] + CATS_COLS, format_func=lambda v: "—" if v == "—" else L(v))
    kind = c4.radio(tr("Chart", "النوع"), [tr("Scatter", "نقاط"), tr("Histogram", "هيستوجرام")], horizontal=True)
    with st.container(key="card_lab_main"):
        s = fv.sample(min(3000, len(fv)), random_state=1).copy()
        if kind == tr("Scatter", "نقاط"):
            rng = np.random.default_rng(0)
            for v in {x, y}:
                if s[v].nunique() < 15:
                    s[v] = s[v] + rng.normal(0, .08, len(s))
            fig = px.scatter(s, x=x, y=y, color=None if col == "—" else col, opacity=.5, labels=LB)
        else:
            fig = px.histogram(fv, x=x, color=None if col == "—" else col, nbins=30, barmode="overlay", opacity=.75, labels=LB)
        show(fig, "lab_fig", 440)
    sec_t("table_view", tr("Data", "البيانات"))
    table(fv.head(300), hide_index=True)
    st.download_button(tr("Download filtered data (CSV)", "تحميل البيانات المفلترة (CSV)"), fv.to_csv(index=False).encode(), "filtered_productivity.csv", "text/csv")


def page_insights(d):
    sec_t("lightbulb", tr("Key insights", "أهم الرؤى"))
    imp = impact(d, len(d))
    num = d.select_dtypes("number")
    cr = num.corr()[TARGET].drop(TARGET).sort_values()
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{tr('Strongest positive links', 'أقوى علاقات إيجابية')}**")
        for k, v in cr.tail(3)[::-1].items():
            st.markdown(ins("trending_up", f"<b>{L(k)}</b> — r = {v:+.2f}", "good"), unsafe_allow_html=True)
    with c2:
        st.markdown(f"**{tr('Strongest negative links', 'أقوى علاقات سلبية')}**")
        for k, v in cr.head(3).items():
            st.markdown(ins("trending_down", f"<b>{L(k)}</b> — r = {v:+.2f}", "risk"), unsafe_allow_html=True)
    sec_t("compare_arrows", tr("Habit impact: healthier side vs riskier side", "تأثير العادات: الجانب الصحي مقابل الأخطر"))
    if len(imp):
        g = imp.assign(label=[r["ar"] if AR else r["en"] for _, r in imp.iterrows()]).iloc[::-1]
        with st.container(key="card_ins_impact"):
            fig = px.bar(g, x="diff", y="label", orientation="h", color="diff", color_continuous_scale=DIV, range_color=[-g["diff"].abs().max(), g["diff"].abs().max()], text=g["diff"].map("{:+.2f}".format))
            show(fig.update_layout(coloraxis_showscale=False, xaxis_title=tr("Mean score difference", "فرق متوسط الدرجة"), yaxis_title=""), "ins_imp", 460)
    j = d.groupby("job_type")[TARGET].agg(["mean", "count"]).sort_values("mean", ascending=False)
    p = d.groupby("social_platform_preference")[TARGET].mean().sort_values(ascending=False)
    a, b = st.columns(2)
    a.markdown(ins("work", f'{tr("Highest job average:", "أعلى متوسط وظيفة:")} <b>{disp(j.index[0])}</b> ({j["mean"].iloc[0]:.2f}) · {tr("lowest:", "الأقل:")} <b>{disp(j.index[-1])}</b> ({j["mean"].iloc[-1]:.2f}).'), unsafe_allow_html=True)
    b.markdown(ins("share", f'{tr("Platform with highest mean:", "المنصة الأعلى متوسطًا:")} <b>{p.index[0]}</b> ({p.iloc[0]:.2f}) · {tr("lowest:", "الأقل:")} <b>{p.index[-1]}</b> ({p.iloc[-1]:.2f}).'), unsafe_allow_html=True)
    sw = bm(d, "sleep_hours", q=12).sort_values("mean", ascending=False).iloc[0]
    st.markdown(ins("bedtime", f'{tr("Best-scoring sleep band:", "أفضل فئة نوم:")} <b>{sw["bin"]}</b> {tr("hours", "ساعة")} ({sw["mean"]:.2f}, n={int(sw["n"]):,}).'), unsafe_allow_html=True)
    disclaimer_box()


def page_reco(d):
    sec_t("checklist", tr("Recommendations from the data", "توصيات من البيانات"))
    st.caption(tr("Ranked by the average score gap between the healthier and the riskier side of each habit.", "مرتبة حسب فرق متوسط الدرجة بين الجانب الصحي والجانب الأخطر لكل عادة."))
    imp = impact(d, len(d))
    BODY = {
        "sleep_hours": ("Protect a consistent ~7.5 h sleep window.", "حافظ على نوم ثابت حوالي 7.5 ساعة."),
        "stress_level": ("Review workload weekly; add short recovery breaks.", "راجع حجم الشغل أسبوعيًا وأضف فواصل راحة قصيرة."),
        "days_feeling_burnout_per_month": ("Schedule one full recovery day a week and watch early burnout signs.", "خصص يوم راحة كامل أسبوعيًا وانتبه لعلامات الإرهاق المبكرة."),
        "number_of_notifications": ("Mute non-essential apps; check in batches.", "اكتم التطبيقات غير الأساسية وراجع الإشعارات على دفعات."),
        "daily_social_media_time": ("Use app timers or a fixed social-media slot.", "استخدم مؤقت للتطبيقات أو وقت ثابت للسوشيال."),
        "screen_time_before_sleep": ("Start a 30–60 min screen-free wind-down.", "ابدأ نص ساعة لساعة من غير شاشات قبل النوم."),
        "weekly_offline_hours": ("Block offline time for sport, family and hobbies.", "احجز وقت أوفلاين للرياضة والعيلة والهوايات."),
        "breaks_during_work": ("Take a 5-minute break every ~90 minutes.", "خد 5 دقايق راحة كل حوالي 90 دقيقة."),
        "uses_focus_apps": ("Offer focus tooling as an opt-in, not a mandate.", "وفّر أدوات التركيز اختيارية مش إجبارية."),
        "has_digital_wellbeing_enabled": ("Turn on screen-time limits and focus modes.", "فعّل حدود وقت الشاشة وأوضاع التركيز."),
        "job_satisfaction_score": ("Talk about role fit, recognition and workload.", "اتكلم عن مناسبة الدور والتقدير وحجم الشغل."),
    }
    for _, r in imp.iterrows():
        en, ar = BODY[r["col"]]
        st.markdown(ins(r["icon"], f'<span class="gain">{r["diff"]:+.2f}</span><b>{r["ar"] if AR else r["en"]}</b><br><span style="color:var(--mu)">{tr(en, ar)} '
                        f'({tr("healthier", "الصحي")} {r["good"]:.2f} · {tr("riskier", "الأخطر")} {r["bad"]:.2f})</span>', "good" if r["diff"] > 0 else "risk"), unsafe_allow_html=True)
    st.markdown(ins("tune", tr("Want recommendations for <b>you</b>? Use <b>Predict</b> — it re-runs the model on your own inputs.", "عايز توصيات ليك <b>إنت</b>؟ استخدم صفحة <b>التوقع</b> — بتشغّل الموديل على مدخلاتك.")), unsafe_allow_html=True)
    disclaimer_box()


SEG_FEATS = ["stress_level", "sleep_hours", "days_feeling_burnout_per_month", "number_of_notifications", "daily_social_media_time",
             "weekly_offline_hours", "work_hours_per_day", "breaks_during_work", "screen_time_before_sleep", "coffee_consumption_per_day", "job_satisfaction_score"]


@st.cache_data(show_spinner=False)
def seg_model(_d, sig, k):
    X = _d[SEG_FEATS].fillna(_d[SEG_FEATS].median())
    Z = StandardScaler().fit_transform(X)
    lab = KMeans(k, n_init=8, random_state=42).fit_predict(Z)
    pca = PCA(2, random_state=42).fit(Z)
    return lab, pca.transform(Z), Z, pca.explained_variance_ratio_


def page_seg(d):
    sec_t("bubble_chart", tr("Segments — K-Means personas", "الشرائح — شخصيات K-Means"))
    k = st.slider(tr("Number of segments", "عدد الشرائح"), 3, 6, 4)
    lab, emb, Z, evr = seg_model(d, len(d), k)
    zdf = pd.DataFrame(Z, columns=SEG_FEATS)
    zdf["c"] = lab
    prof = zdf.groupby("c")[SEG_FEATS].mean()
    names = {}
    for c, row in prof.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        names[c] = f"{c + 1} · " + " · ".join(("↑ " if row[f] > 0 else "↓ ") + L(f) for f in top)
    stats = d.assign(c=lab).groupby("c").agg(n=(TARGET, "size"), mean=(TARGET, "mean")).reset_index()
    kpis([("hub", tr("Segments", "الشرائح"), str(k), "K-Means", AC), ("groups", tr("Largest", "الأكبر"), f"{stats['n'].max() / len(d) * 100:.0f}%", names[int(stats.loc[stats['n'].idxmax(), 'c'])][:28], CYAN),
          ("emoji_events", tr("Best segment", "أفضل شريحة"), f"{stats['mean'].max():.2f}", names[int(stats.loc[stats['mean'].idxmax(), 'c'])][:28], GRN),
          ("warning", tr("Weakest segment", "أضعف شريحة"), f"{stats['mean'].min():.2f}", names[int(stats.loc[stats['mean'].idxmin(), 'c'])][:28], RED),
          ("scatter_plot", tr("PCA variance", "تباين PCA"), f"{evr.sum() * 100:.0f}%", tr("2 components", "مكونين"), VIO)])
    a, b = st.columns(2)
    with a, st.container(key="card_seg_pca"):
        card_header(tr("PCA map of people", "خريطة PCA للأشخاص"), "scatter_plot")
        s = pd.DataFrame({"x": emb[:, 0], "y": emb[:, 1], "seg": [names[i] for i in lab]}).sample(min(4000, len(lab)), random_state=1)
        show(px.scatter(s, x="x", y="y", color="seg", opacity=.55, labels={"seg": ""}), "seg_pca", 440)
    with b, st.container(key="card_seg_prof"):
        card_header(tr("Segment profile (z-scores)", "ملف الشريحة (z-scores)"), "grid_on")
        pr = prof.rename(columns=LB, index={c: names[c] for c in prof.index})
        show(px.imshow(pr, color_continuous_scale=DIV, zmin=-1.5, zmax=1.5, aspect="auto", text_auto=".1f"), "seg_prof", 440)
    with st.container(key="card_seg_tbl"):
        card_header(tr("Segment summary", "ملخص الشرائح"), "table_chart")
        t = stats.assign(seg=stats["c"].map(names), share=(stats["n"] / len(d) * 100).round(1))[["seg", "n", "share", "mean"]]
        t.columns = [tr("Segment", "الشريحة"), L("n"), tr("Share %", "النسبة %"), L("mean")]
        table(t.round(2), hide_index=True)
    disclaimer_box()


def page_models(d, model, source):
    sec_t("model_training", tr("Models", "النماذج"))
    ev = evaluate(model, d, len(d))
    meta = json.loads((ROOT / "models" / "meta.json").read_text()) if (ROOT / "models" / "meta.json").exists() else {}
    name = meta.get("best_model", "HistGradientBoosting (quick)" if source == "quick" else type(model.steps[-1][1]).__name__ if hasattr(model, "steps") else type(model).__name__)
    kpis([("workspace_premium", tr("Model", "النموذج"), name.split(" (")[0][:22], tr("selected by CV R²", "مختار بالـ CV R²") if meta else tr("auto-trained", "متدرب تلقائيًا"), AC),
          ("show_chart", "R²", f"{ev['r2']:.3f}", tr("hold-out test", "اختبار مستقل"), CYAN), ("straighten", "RMSE", f"{ev['rmse']:.2f}", tr("score points", "نقاط"), YEL),
          ("adjust", "MAE", f"{ev['mae']:.2f}", tr("score points", "نقاط"), PINK), ("dataset", tr("Train / test", "تدريب / اختبار"), f"{ev['n_train']:,}/{ev['n_test']:,}", "", VIO)])
    if source == "quick":
        st.markdown(ins("bolt", tr("No saved model found, so a quick model was trained automatically. Run <b>python -m src.train</b> for the fully tuned models and comparison table.",
                                   "مفيش موديل محفوظ فاتدرّب موديل سريع تلقائيًا. شغّل <b>python -m src.train</b> للحصول على الموديلات المضبوطة وجدول المقارنة.")), unsafe_allow_html=True)
    st.markdown(ins("block", tr("Removed input: <b>perceived_productivity_score</b> — it is a self-rating of the same thing we predict, so it inflated R² without helping anyone act on the result.",
                                "مدخل محذوف: <b>perceived_productivity_score</b> — تقييم ذاتي لنفس الحاجة اللي بنتوقعها فبيرفع R² من غير فايدة عملية.")), unsafe_allow_html=True)
    cp = ROOT / "models" / "model_comparison.csv"
    if cp.exists():
        comp = pd.read_csv(cp)
        a, b = st.columns(2)
        with a, st.container(key="card_mdl_r2"):
            card_header(tr("R² — test vs cross-validation", "R² — اختبار مقابل التحقق المتقاطع"), "leaderboard")
            m = comp.melt(id_vars="model", value_vars=["r2", "cv_r2"], var_name="s", value_name="R²").dropna()
            m["s"] = m["s"].map({"r2": tr("Test", "اختبار"), "cv_r2": "CV"})
            show(px.bar(m, x="R²", y="model", color="s", barmode="group", orientation="h", labels={"s": "", "model": ""}, color_discrete_sequence=[AC, VIO]), "mdl_r2", 420)
        with b, st.container(key="card_mdl_err"):
            card_header(tr("Error (RMSE / MAE)", "الخطأ (RMSE / MAE)"), "straighten")
            m = comp.melt(id_vars="model", value_vars=["rmse", "mae"], var_name="m", value_name="v")
            show(px.bar(m, x="model", y="v", color="m", barmode="group", labels={"m": "", "model": "", "v": ""}, color_discrete_sequence=[CYAN, YEL]).update_layout(xaxis_tickangle=-30), "mdl_err", 420)
        with st.container(key="card_mdl_tbl"):
            card_header(tr("All models", "كل النماذج"), "table_chart")
            table(comp.round(4), hide_index=True)
    a, b = st.columns(2)
    with a, st.container(key="card_mdl_pa"):
        card_header(tr("Predicted vs actual", "المتوقع مقابل الفعلي"), "scatter_plot")
        s = pd.DataFrame({"a": ev["y"], "p": ev["p"]}).sample(min(2500, len(ev["y"])), random_state=1)
        s["a"] = s["a"] + np.random.default_rng(0).normal(0, .08, len(s))
        fig = px.scatter(s, x="a", y="p", opacity=.4, labels={"a": tr("Actual", "الفعلي"), "p": tr("Predicted", "المتوقع")}, color_discrete_sequence=[AC])
        fig.add_trace(go.Scatter(x=[3, 10], y=[3, 10], mode="lines", line=dict(color=YEL, dash="dash"), name=tr("Ideal", "المثالي")))
        show(fig, "mdl_pa", 400)
    with b, st.container(key="card_mdl_res"):
        card_header(tr("Residuals", "البواقي"), "bar_chart")
        show(px.histogram(x=ev["y"] - ev["p"], nbins=40, color_discrete_sequence=[CYAN]).update_layout(showlegend=False, xaxis_title=tr("Actual − predicted", "الفعلي − المتوقع"), yaxis_title=""), "mdl_res", 400)
    with st.container(key="card_mdl_imp"):
        card_header(tr("Feature importance (permutation)", "أهمية المتغيرات (permutation)"), "hub")
        ip = ROOT / "models" / "feature_importance.csv"
        imp = pd.read_csv(ip) if ip.exists() else perm_imp(model, d, len(d))
        i = imp.assign(label=imp["feature"].map(L)).iloc[::-1]
        show(px.bar(i, x="importance", y="label", orientation="h", error_x="std", color="importance", color_continuous_scale=SEQ).update_layout(
            coloraxis_showscale=False, xaxis_title=tr("ΔR² when shuffled", "ΔR² عند الخلط"), yaxis_title=""), "mdl_imp", 480)
    disclaimer_box()


# ---- Predict ----
DEFAULTS = dict(in_age=32, in_gender="Male", in_work=8.0, in_sat=7, in_sm=2.0, in_notif=60, in_screen=1, in_focus=False, in_wb=False,
                in_stress=3, in_sleep=7.0, in_burn=2, in_off=15, in_breaks=3, in_coffee=2)
PRESETS = {"custom": (("Custom", "مخصص"), {}),
           "balanced": (("Balanced routine", "روتين متوازن"), dict(in_work=8.0, in_stress=2, in_sleep=7.5, in_burn=1, in_off=20, in_notif=40, in_sm=1.0, in_screen=0, in_focus=True, in_wb=True, in_breaks=4, in_coffee=2, in_sat=8)),
           "overload": (("Overloaded", "مرهق وتحت ضغط"), dict(in_work=11.0, in_stress=7, in_sleep=5.5, in_burn=10, in_off=6, in_notif=140, in_sm=4.5, in_screen=3, in_focus=False, in_wb=False, in_breaks=1, in_coffee=5, in_sat=5)),
           "digital": (("Always online", "أونلاين طول الوقت"), dict(in_work=7.0, in_stress=5, in_sleep=6.0, in_burn=5, in_off=10, in_notif=170, in_sm=8.0, in_screen=4, in_focus=False, in_wb=False, in_breaks=2, in_coffee=3, in_sat=6))}
WI_KEYS = {"wi_stress": "stress_level", "wi_sleep": "sleep_hours", "wi_notif": "number_of_notifications",
           "wi_sm": "daily_social_media_time", "wi_off": "weekly_offline_hours", "wi_burn": "days_feeling_burnout_per_month"}


def apply_preset():
    for k, v in PRESETS[st.session_state.preset][1].items():
        st.session_state[k] = v


def blk(title, icon):
    st.markdown(f'<div class="blk-h"><span class="ic">{mi(icon)}</span>{title}</div>', unsafe_allow_html=True)


def page_predict(d, model):
    saved = st.session_state.get("_saved_in", {})  # Streamlit drops widget state when you leave a page — restore it
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, saved.get(k, v))
    JOBS, PL = sorted(d["job_type"].unique()), sorted(d["social_platform_preference"].unique())
    st.session_state.setdefault("in_job", saved.get("in_job", JOBS[0]))
    st.session_state.setdefault("in_plat", saved.get("in_plat", PL[0]))
    hero(tr("Predict & coach", "توقّع وتدرّب"), tr("Enter your routine — get a colour-coded score, strengths and risks, and a ranked action plan estimated by the model.",
                                                  "ادخل روتينك — هتاخد درجة ملونة، نقاط قوة ومخاطر، وخطة عمل مرتبة مقدّرة بالموديل."))
    st.selectbox(tr("Quick preset", "إعداد سريع"), list(PRESETS), key="preset", on_change=apply_preset, format_func=lambda k: tr(*PRESETS[k][0]))
    with st.form("pf"):
        c1, c2 = st.columns(2)
        with c1, st.container(key="blk_profile"):
            blk(tr("Profile & work", "الملف والعمل"), "badge")
            a, b = st.columns(2)
            a.slider(L("age"), 18, 65, key="in_age")
            b.selectbox(L("gender"), ["Male", "Female", "Other"], key="in_gender", format_func=disp)
            a, b = st.columns(2)
            a.selectbox(L("job_type"), JOBS, key="in_job", format_func=disp)
            b.slider(L("work_hours_per_day"), 2.0, 12.0, step=.5, key="in_work")
            st.slider(L("job_satisfaction_score"), 4, 9, key="in_sat")
        with c2, st.container(key="blk_digital"):
            blk(tr("Digital habits", "العادات الرقمية"), "smartphone")
            a, b = st.columns(2)
            a.slider(L("daily_social_media_time"), 0.0, 10.0, step=.5, key="in_sm")
            b.selectbox(L("social_platform_preference"), PL, key="in_plat")
            a, b = st.columns(2)
            a.slider(L("number_of_notifications"), 10, 200, key="in_notif")
            b.slider(L("screen_time_before_sleep"), 0, 4, key="in_screen")
            a, b = st.columns(2)
            a.toggle(L("uses_focus_apps"), key="in_focus")
            b.toggle(L("has_digital_wellbeing_enabled"), key="in_wb")
        with st.container(key="blk_well"):
            blk(tr("Wellbeing", "الرفاهية"), "favorite")
            a, b, c, e = st.columns(4)
            a.slider(L("stress_level"), 1, 9, key="in_stress")
            b.slider(L("sleep_hours"), 4.0, 10.0, step=.5, key="in_sleep")
            c.slider(L("days_feeling_burnout_per_month"), 0, 20, key="in_burn")
            e.slider(L("weekly_offline_hours"), 2, 31, key="in_off")
            a, b = st.columns(2)
            a.slider(L("breaks_during_work"), 0, 7, key="in_breaks")
            b.slider(L("coffee_consumption_per_day"), 0, 5, key="in_coffee")
        submitted = st.form_submit_button(tr("Run prediction", "شغّل التوقع"), use_container_width=True)
    if submitted:
        s = st.session_state
        row = {"age": s.in_age, "gender": s.in_gender, "job_type": s.in_job, "daily_social_media_time": s.in_sm, "social_platform_preference": s.in_plat,
               "number_of_notifications": s.in_notif, "work_hours_per_day": s.in_work, "stress_level": s.in_stress, "sleep_hours": s.in_sleep,
               "screen_time_before_sleep": s.in_screen, "breaks_during_work": s.in_breaks, "uses_focus_apps": int(s.in_focus),
               "has_digital_wellbeing_enabled": int(s.in_wb), "coffee_consumption_per_day": s.in_coffee,
               "days_feeling_burnout_per_month": s.in_burn, "weekly_offline_hours": s.in_off, "job_satisfaction_score": s.in_sat}
        st.session_state["result"] = row
        for k, kk in WI_KEYS.items():
            st.session_state[k] = row[kk]
    st.session_state["_saved_in"] = {k: st.session_state[k] for k in list(DEFAULTS) + ["in_job", "in_plat"] if k in st.session_state}
    if "result" not in st.session_state:
        st.markdown(ins("info", tr("Fill the form and press <b>Run prediction</b>.", "املا الفورم واضغط <b>شغّل التوقع</b>.")), unsafe_allow_html=True)
        return
    render_results(st.session_state["result"], d, model)


def render_results(row, d, model):
    rep = build_report(model, row, d, TARGET, LANG_NAME)
    st.session_state["result_text"] = report_as_text(row, rep)
    col = {"high": GRN, "mid": YEL, "low": RED}[rep["band"]]
    ic = {"high": "sentiment_very_satisfied", "mid": "sentiment_neutral", "low": "sentiment_dissatisfied"}[rep["band"]]
    st.markdown(f'<div class="res" style="--rc:{col}"><h2>{mi(ic)} {rep["headline"]}</h2><div class="big">{rep["score"]:.2f}<span style="font-size:1.2rem;color:var(--mu)"> / 10</span></div>'
                f'<div dir="auto" style="color:var(--mu)">{rep["summary"]}</div>'
                f'<span class="chip">{mi("percent")} {rep["percentile"]:.0f} {tr("percentile", "المئين")}</span>'
                f'<span class="chip">{mi("work")} {tr("Job avg", "متوسط وظيفتك")} {rep["job_mean"]:.2f}</span>'
                f'<span class="chip">{mi("groups")} {tr("Overall avg", "متوسط الكل")} {rep["overall"]:.2f}</span></div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    with a, st.container(key="card_res_gauge"):
        card_header(tr("Where you stand", "مكانك"), "speed")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=rep["score"], number={"valueformat": ".2f"},
                                     gauge={"axis": {"range": [3, 10]}, "bar": {"color": col}, "bgcolor": "rgba(0,0,0,0)",
                                            "steps": [{"range": [3, 5.5], "color": "rgba(239,68,68,.25)"}, {"range": [5.5, 7.5], "color": "rgba(245,158,11,.25)"},
                                                      {"range": [7.5, 10], "color": "rgba(34,197,94,.25)"}]}))
        show(fig, "res_gauge", 330)
    with b, st.container(key="card_res_radar"):
        card_header(tr("You vs average", "إنت مقابل المتوسط"), "radar")
        lab = list(rep["radar_labels"].values())
        you, avg = list(rep["radar_you"].values()), list(rep["radar_avg"].values())
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=avg + avg[:1], theta=lab + lab[:1], fill="toself", name=tr("Average", "المتوسط"), line=dict(color=VIO), fillcolor="rgba(139,92,246,.25)"))
        fig.add_trace(go.Scatterpolar(r=you + you[:1], theta=lab + lab[:1], fill="toself", name=tr("You", "إنت"), line=dict(color=AC), fillcolor="rgba(52,211,153,.35)"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor="rgba(148,163,184,.2)"), bgcolor="rgba(0,0,0,0)", angularaxis=dict(gridcolor="rgba(148,163,184,.2)")))
        show(fig, "res_radar", 330)
    if rep["recs"]:
        st.markdown(f'<div class="plan" dir="auto">{mi("rocket_launch")} {tr("Applying all recommendations together, the model expects about", "لو طبّقت كل التوصيات مع بعض، الموديل بيتوقع حوالي")} '
                    f'<b>{rep["plan_score"]:.2f}</b> (<b>+{rep["plan_gain"]:.2f}</b>)</div>', unsafe_allow_html=True)
    tabs = [("rec", "checklist", tr("Recommendations", "التوصيات")), ("ins", "lightbulb", tr("Insights", "الرؤى")),
            ("wi", "science", tr("What-if", "لو غيرت")), ("cmp", "compare", tr("Compare", "مقارنة"))]
    with st.container(key="subnav"):
        tab = st.radio("rt", [t[0] for t in tabs], horizontal=True, label_visibility="collapsed", key="res_tab",
                       format_func=lambda k: next(f":material/{t[1]}: {t[2]}" for t in tabs if t[0] == k))
    if tab == "rec":
        if not rep["recs"]:
            st.markdown(ins("celebration", tr("You are already near the best settings the model knows about.", "إنت قريب من أفضل إعدادات الموديل بيعرفها.")), unsafe_allow_html=True)
        for i, r in enumerate(rep["recs"], 1):
            st.markdown(ins(r["icon_mi"] if "icon_mi" in r else "check_circle", f'<span class="gain">+{r["gain"]:.2f}</span><b>{i}. {r["title"]}</b><br><span style="color:var(--mu)" dir="auto">{r["body"]}</span>', "good"), unsafe_allow_html=True)
        if rep["all_recs"]:
            g = pd.DataFrame([{"c": x["title"], "g": x["gain"]} for x in rep["all_recs"]]).sort_values("g")
            with st.container(key="card_res_gain"):
                card_header(tr("Estimated score change per habit", "التغيّر المتوقع في الدرجة لكل عادة"), "bar_chart")
                m = max(abs(g["g"]).max(), .01)
                show(px.bar(g, x="g", y="c", orientation="h", color="g", color_continuous_scale=DIV, range_color=[-m, m]).update_layout(
                    coloraxis_showscale=False, xaxis_title=tr("Δ score", "Δ الدرجة"), yaxis_title=""), "res_gain", max(260, 36 * len(g) + 80))
    elif tab == "ins":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{tr('What is working', 'اللي شغال كويس')}**")
            for n, dl in rep["strengths"] or []:
                st.markdown(ins("thumb_up", f'<b>{n}</b> <span class="gain">+{dl:.0f}</span>', "good"), unsafe_allow_html=True)
            if not rep["strengths"]:
                st.markdown(ins("info", tr("Nothing stands out above average yet.", "مفيش حاجة متميزة عن المتوسط لسه.")), unsafe_allow_html=True)
        with c2:
            st.markdown(f"**{tr('What is holding you back', 'اللي شادك لورا')}**")
            for n, dl in rep["risks"] or []:
                st.markdown(ins("warning", f'<b>{n}</b> <span class="gain neg">{dl:.0f}</span>', "risk"), unsafe_allow_html=True)
            if not rep["risks"]:
                st.markdown(ins("check_circle", tr("Nothing is far below average.", "مفيش حاجة بعيدة عن المتوسط.")), unsafe_allow_html=True)
        st.caption(tr("Numbers are points on a 0–100 wellbeing index versus the dataset average.", "الأرقام نقاط على مؤشر رفاهية من 0 إلى 100 مقارنةً بمتوسط البيانات."))
    elif tab == "wi":
        st.caption(tr("Move the sliders and watch the expected score react.", "حرّك السلايدرز وشوف الدرجة المتوقعة بتتغير إزاي."))
        for k, kk in WI_KEYS.items():
            st.session_state.setdefault(k, row[kk])
        wi = dict(row)
        a, b, c = st.columns(3)
        wi["stress_level"] = a.slider(L("stress_level"), 1, 9, key="wi_stress")
        wi["sleep_hours"] = b.slider(L("sleep_hours"), 4.0, 10.0, step=.5, key="wi_sleep")
        wi["days_feeling_burnout_per_month"] = c.slider(L("days_feeling_burnout_per_month"), 0, 20, key="wi_burn")
        a, b, c = st.columns(3)
        wi["number_of_notifications"] = a.slider(L("number_of_notifications"), 10, 200, key="wi_notif")
        wi["daily_social_media_time"] = b.slider(L("daily_social_media_time"), 0.0, 10.0, step=.5, key="wi_sm")
        wi["weekly_offline_hours"] = c.slider(L("weekly_offline_hours"), 2, 31, key="wi_off")
        new = predict_one(model, wi)
        m1, m2, m3 = st.columns(3)
        m1.metric(tr("Original", "الأصلي"), f"{rep['score']:.2f}")
        m2.metric(tr("What-if", "لو غيرت"), f"{new:.2f}", f"{new - rep['score']:+.2f}")
        m3.metric(tr("Percentile", "المئين"), f"{(d[TARGET] < new).mean() * 100:.0f}%")
    else:
        with st.container(key="card_res_cmp"):
            card_header(tr("You vs everyone", "إنت مقابل الكل"), "groups")
            seg = d[d["job_type"] == row["job_type"]][TARGET]
            fig = px.histogram(d, x=TARGET, nbins=16, color_discrete_sequence=["rgba(147,168,179,.55)"], labels=LB)
            fig.add_vline(x=rep["score"], line_color=AC, line_width=3, annotation_text=tr("You", "إنت"))
            fig.add_vline(x=seg.mean(), line_color=YEL, line_dash="dash", annotation_text=tr("Your job avg", "متوسط وظيفتك"), annotation_position="bottom right")
            show(fig.update_layout(yaxis_title=L("n")), "res_cmp", 380)
    disclaimer_box()


# ---- Chat ----
SUGGESTIONS = [("psychology", "Explain my result in simple words", "اشرح نتيجتي ببساطة"), ("calendar_month", "Give me a 7-day plan to improve", "اديني خطة 7 أيام للتحسن"),
               ("hub", "What matters most in this data?", "إيه أهم حاجة في البيانات؟"), ("bedtime", "How can I fix my sleep schedule?", "أظبط نومي إزاي؟")]


def get_key():
    """Read Gemini credentials from the project's .streamlit/secrets.toml."""
    key = ""
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    if secrets_path.is_file():
        try:
            try:
                import tomllib
            except ModuleNotFoundError:
                try:
                    import tomli as tomllib
                except ModuleNotFoundError:
                    import toml
                    key = toml.load(secrets_path).get("GEMINI_API_KEY", "")
                else:
                    with secrets_path.open("rb") as f:
                        key = tomllib.load(f).get("GEMINI_API_KEY", "")
            else:
                with secrets_path.open("rb") as f:
                    key = tomllib.load(f).get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return (key or os.environ.get("GEMINI_API_KEY", "")).strip()


def dataset_summary(d):
    cr = d.select_dtypes("number").corr()[TARGET].drop(TARGET).sort_values()
    return (f"{len(d)} survey respondents; mean score {d[TARGET].mean():.2f} (sd {d[TARGET].std():.2f}).\n"
            f"Top negative correlations: {', '.join(f'{k} {v:.2f}' for k, v in cr.head(4).items())}.\n"
            f"Top positive correlations: {', '.join(f'{k} {v:.2f}' for k, v in cr.tail(4).items())}.\n"
            f"Mean by job: {d.groupby('job_type')[TARGET].mean().round(2).to_dict()}\nMean by platform: {d.groupby('social_platform_preference')[TARGET].mean().round(2).to_dict()}")


def chat_context(d, source):
    """Build optional productivity-specific context for the chat coach."""
    info = "quick auto-trained model" if source == "quick" else "tuned saved model"
    ctx = (f"Dashboard context: {dataset_summary(d)}\n"
           f"Model: {info}; perceived productivity is excluded from the model inputs; "
           f"inputs: {', '.join(RAW_FEATURES)}.")
    result = st.session_state.get("result_text")
    if result:
        ctx += f"\nThe user recently ran a demo prediction: {result}"
    return ctx


def is_rtl_text(t):
    ar = sum(1 for c in t if "؀" <= c <= "ۿ")
    la = sum(1 for c in t if c.isascii() and c.isalpha())
    return ar > 0 and ar >= la


def page_chat(d, source):
    sec_t("smart_toy", tr("AI Coach (Gemini)", "المدرب الذكي (Gemini)"))
    st.session_state.setdefault("chat", [])
    for k, v in (("gem_model", "gemini-3.5-flash-lite"),):
        st.session_state.setdefault(k, st.session_state.get("_s_" + k, v))
    if st.session_state.get("gem_model") == "gemini-2.5-flash":
        st.session_state["gem_model"] = "gemini-3.5-flash-lite"
    main_c, side_c = st.columns([2.3, 1])
    with side_c:
        with st.container(key="card_chat_set"):
            card_header(tr("Settings", "الإعدادات"), "tune")

            st.text_input(tr("Model", "الموديل"), key="gem_model")
            st.toggle(tr("Use dashboard context", "استخدم سياق الداشبورد"), value=True, key="chat_ctx",
                      help=tr("Shares the dataset summary and your last prediction with the coach.", "بيشارك ملخص البيانات وآخر توقع ليك مع المدرب."))
            st.button(tr("Clear chat", "مسح المحادثة"), key="chat_clear", icon=":material/delete:", on_click=lambda: st.session_state.update(chat=[]))
        with st.container(key="card_chat_sug"):
            card_header(tr("Quick questions", "أسئلة سريعة"), "lightbulb")
            for i, (ic_, en, ar) in enumerate(SUGGESTIONS):
                st.button(tr(en, ar), key=f"sug{i}", icon=f":material/{ic_}:", on_click=lambda q=tr(en, ar): st.session_state.update(pending_q=q))
            if st.session_state.get("result_text"):
                st.button(tr("Explain my prediction result", "اشرح لي نتيجة التوقع"), key="sug_result",
                          icon=":material/analytics:",
                          on_click=lambda: st.session_state.update(pending_q=tr(
                              "Explain my productivity prediction in simple words and suggest practical habits.",
                              "اشرح لي نتيجة توقع الإنتاجية ببساطة واقترح عادات عملية.")))
    with main_c:
        q = st.chat_input(tr("Ask the coach…", "اسأل المدرب…")) or st.session_state.pop("pending_q", None)
        if q:
            st.session_state["chat"].append({"role": "user", "content": q})
            key = get_key()
            if not key:
                st.session_state["chat"].append({"role": "assistant", "err": True, "content": tr("The assistant is not available right now.", "المساعد غير متاح حالياً.")})
            else:
                ctx = chat_context(d, source) if st.session_state.get("chat_ctx", True) else "(dashboard context disabled)"
                system = gemini.build_system_prompt(ctx, None,
                                                    "Productivity coaching only; do not present survey predictions as clinical, diagnostic, or guaranteed outcomes.")
                reply_language = "Arabic (Egyptian-friendly)" if is_rtl_text(q) else "English"
                system += (f"\n\nLANGUAGE RULE: The latest user message is in {reply_language}. "
                           f"Reply entirely in {reply_language}. Do not follow the dashboard language or older messages "
                           f"when choosing the reply language.")
                with st.spinner(tr("Thinking…", "جاري التفكير…")):
                    try:
                        ans = gemini.chat(key, st.session_state.get("gem_model") or "gemini-3.5-flash-lite", system, st.session_state["chat"][-16:])
                        st.session_state["chat"].append({"role": "assistant", "content": ans, "model": st.session_state.get("gem_model")})
                    except gemini.GeminiError as e:
                        st.session_state["chat"].append({"role": "assistant", "err": True, "content": f"{e}"})
        hist = st.session_state["chat"]
        if not hist:
            st.markdown(ins("smart_toy", f'<b>{tr("Hi! I am your productivity coach.", "أهلاً! أنا مدرب الإنتاجية بتاعك.")}</b><br><span style="color:var(--mu)">'
                            f'{tr("Run a prediction first and I can talk about your own numbers.", "شغّل توقع الأول وهكلمك عن أرقامك إنت.")}</span>'), unsafe_allow_html=True)
        groups = []
        for i, m in enumerate(hist):
            if m["role"] == "user" or not groups:
                groups.append([])
            groups[-1].append((i, m))
        for g in reversed(groups):  # newest exchange first
            for i, m in g:
                with st.chat_message(m["role"], avatar=":material/person:" if m["role"] == "user" else ":material/smart_toy:"):
                    with st.container(key=f"msg_{i}_{'rtl' if is_rtl_text(m['content']) else 'ltr'}"):
                        (st.warning if m.get("err") else st.markdown)(m["content"])
                        if m.get("model"):
                            st.caption(f"Gemini · {m['model']}")
    for k in ("gem_model",):
        if k in st.session_state:
            st.session_state["_s_" + k] = st.session_state[k]
    disclaimer_box()


def page_landing():
    hero(tr("Upload the dataset to begin", "ارفع ملف البيانات للبدء"),
         tr("Place productivity_dataset.csv in the data/ folder, or upload it below.", "حط productivity_dataset.csv في مجلد data أو ارفعه هنا."))
    up = st.file_uploader("productivity_dataset.csv", type=["csv"])
    if up is not None:
        st.session_state["uploaded"] = pd.read_csv(up)
        st.rerun()


# ═════════════════════ 8. MAIN ═════════════════════
def main():
    topbar()
    raw = st.session_state.get("uploaded")
    p = find_data()
    if raw is None and p:
        raw = read_csv(str(p))
    if raw is None:
        page_landing()
        return
    d = prepare(raw)
    page = nav()
    with st.spinner(tr("Preparing model…", "جاري تجهيز النموذج…")):
        model, source = get_model(d, len(d))
    dv = d
    if page == "home":
        page_home(dv)
    elif page == "eda":
        page_eda(dv)
    elif page == "ins":
        page_insights(dv)
    elif page == "seg":
        page_seg(dv)
    elif page == "mdl":
        page_models(dv, model, source)
    elif page == "rec":
        page_reco(dv)
    elif page == "chat":
        page_chat(dv, source)
    else:
        page_predict(dv, model)
    st.markdown(f'<div class="discbar">{tr("MONTIG · survey-based estimates, not medical or professional advice.", "منتج · تقديرات مبنية على استبيان، وليست نصيحة طبية أو مهنية.")}</div>', unsafe_allow_html=True)


main()






