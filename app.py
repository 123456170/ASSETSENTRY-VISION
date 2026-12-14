"""
ASSETSENTRY VISION — Enterprise Asset Condition Vision Platform
===============================================================
Single-file Streamlit application. No API keys. CPU-only. Works offline after install.

Run:
    pip install -r requirements.txt
    streamlit run app.py

Architecture (all in this file):
  1. Synthetic asset renderer      -> 6 industrial assets, 10 inspections each, progressive
                                      cracks / corrosion / staining + pixel ground truth,
                                      injected camera motion & lighting jitter.
                                      NOTE: every OpenCV drawing call runs on 8-bit canvases
                                      (cv2.putText requires CV_8U on all OpenCV builds).
  2. Vision pipeline               -> phase-correlation + ECC registration, photometric
                                      normalization, change segmentation, black-hat crack
                                      detection, HSV corrosion segmentation, surface change.
  3. Severity & confidence scoring -> area burden, growth rate, mask SNR, temporal IoU.
  4. Live simulation               -> st.fragment timer, fleet event feed, condition timelines.
  5. Inspection workbench          -> before/after wipe, blend, diff heatmap, evidence overlays,
                                      registration telemetry, evidence crops, own-image upload.
  6. Fleet & priorities            -> risk ranking, filters, search, sort, pins, bulk acknowledge,
                                      saved views, undo, asset registration (create/delete).
  7. Evaluation lab                -> pixel IoU/Dice/P/R/F1 vs ground truth, image-level accuracy,
                                      false-positive rate on pristine frames, alignment RMSE,
                                      lighting-robustness sweep. All numbers are measured.
  8. Report center                 -> self-contained HTML inspection report, findings CSV,
                                      reproducibility config JSON, cinematic/technical demo scripts.

Visual observations are explicitly NOT engineering diagnoses.
"""

from __future__ import annotations

import base64
import json
import math
import platform
import time
from datetime import datetime, timedelta

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as components_html

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(4)

# ----------------------------------------------------------------------------------
# Constants & palette
# ----------------------------------------------------------------------------------
W, H = 640, 448
N_FRAMES = 10
STEP_DAYS = 36
YEAR_DAYS = 360
SIM_EPOCH = datetime(2026, 1, 5)
DAYS_PER_TICK = 3
BASE_TICK_S = 1.4

COL = {
    "crack":     (255, 45, 120),
    "corrosion": (255, 159, 28),
    "surface":   (56, 189, 248),
    "ok":        (52, 211, 153),
    "warn":      (251, 191, 36),
    "danger":    (255, 77, 109),
    "lime":      (163, 230, 53),
    "ink":       (10, 15, 26),
}
SEV_ORDER = ["Nominal", "Watch", "Moderate", "High", "Critical"]
SEV_HEX = {"Nominal": "#34d399", "Watch": "#a3e635", "Moderate": "#fbbf24",
           "High": "#ff9f1c", "Critical": "#ff4d6d"}
CLASS_LABEL = {"crack": "Crack / linear indication", "corrosion": "Corrosion / rust bloom",
               "surface": "Surface change / staining"}

BASE_ASSETS = [
    dict(id="P-104", name="Cooling Water Pump P-104", kind="pump",
         site="North Plant — Utility Hall", crit=5, off=0,
         profile={"crack": {"start": 1, "segs": 55, "dual": False},
                  "corr": {"start": 5, "scale": 0.45},
                  "stain": {"start": 6, "scale": 0.45}, "fade": {"start": 4, "scale": 0.5}}),
    dict(id="T-201", name="Acid Storage Tank T-201", kind="tank",
         site="North Plant — Tank Farm", crit=4, off=6,
         profile={"corr": {"start": 1, "scale": 1.0},
                  "stain": {"start": 4, "scale": 0.9}, "fade": {"start": 3, "scale": 0.7}}),
    dict(id="B-12", name="Mezzanine Support Beam B-12", kind="beam",
         site="HQ Tower — Level 3", crit=5, off=24,
         profile={"crack": {"start": 1, "segs": 62, "dual": True},
                  "corr": {"start": 7, "scale": 0.28}}),
    dict(id="PR-7", name="Pipe Rack Segment PR-7", kind="pipes",
         site="East Yard — Rack 7", crit=3, off=12,
         profile={"corr": {"start": 3, "scale": 0.62},
                  "crack": {"start": 6, "segs": 30, "dual": False}}),
    dict(id="AHU-3", name="Rooftop Air Handler AHU-3", kind="ahu",
         site="HQ Tower — Roof", crit=2, off=18,
         profile={"stain": {"start": 2, "scale": 1.0}, "fade": {"start": 2, "scale": 1.0}}),
    dict(id="C-9", name="Conveyor Frame C-9", kind="conveyor",
         site="East Yard — Line 2", crit=3, off=30, profile={}),
]
KIND_DEFAULT_PROFILE = {
    "pump": {"crack": {"start": 2, "segs": 45, "dual": False}, "corr": {"start": 5, "scale": 0.5}},
    "tank": {"corr": {"start": 2, "scale": 0.8}, "stain": {"start": 4, "scale": 0.7}},
    "beam": {"crack": {"start": 2, "segs": 50, "dual": False}},
    "pipes": {"corr": {"start": 3, "scale": 0.6}},
    "ahu": {"stain": {"start": 2, "scale": 0.9}, "fade": {"start": 3, "scale": 0.8}},
    "conveyor": {"corr": {"start": 4, "scale": 0.4}},
}


def get_catalog() -> list[dict]:
    return BASE_ASSETS + [dict(a) for a in st.session_state.custom]


def sim_date(day: float) -> str:
    return (SIM_EPOCH + timedelta(days=int(day))).strftime("%d %b %Y")


def u8(arr: np.ndarray) -> np.ndarray:
    """Guarantee an 8-bit canvas before any OpenCV drawing call."""
    return np.clip(arr, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------
# Page config + visual language
# ----------------------------------------------------------------------------------
st.set_page_config(page_title="AssetSentry Vision", page_icon="🏭", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{
  --bg:#0a0f1a; --bg2:#0d1424; --surface:#131c30; --line:rgba(126,146,178,.20);
  --amber:#ff9f1c; --amber2:#ff6a3d; --cyan:#22d3ee; --magenta:#ff2d78;
  --lime:#a3e635; --red:#ff4d6d; --green:#34d399; --text:#dbe6f5; --muted:#8fa2bd;
}
html,body,.stApp{font-family:'Space Grotesk','Segoe UI',system-ui,sans-serif;color:var(--text);}
.stApp{
  background:
    radial-gradient(1100px 750px at 88% -12%, rgba(34,211,238,.10), transparent 60%),
    radial-gradient(950px 700px at -8% 112%, rgba(255,159,28,.09), transparent 55%),
    radial-gradient(700px 500px at 55% 118%, rgba(255,45,120,.05), transparent 60%),
    linear-gradient(180deg,#0a0f1a 0%,#0c1322 55%,#0a0f1a 100%);
}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
  background-image:linear-gradient(rgba(148,163,184,.045) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(148,163,184,.045) 1px,transparent 1px);
  background-size:44px 44px;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
*{scrollbar-width:thin;scrollbar-color:#ff9f1c #0a0f1a;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#0a0f1a;border-left:1px solid rgba(126,146,178,.12);}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#ff9f1c,#b45309);border-radius:8px;border:2px solid #0a0f1a;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#ffc35c,#ff6a3d);}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1526 0%,#0a101d 100%);
  border-right:1px solid rgba(255,159,28,.20);}
section[data-testid="stSidebar"] *{color:var(--text);}
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:linear-gradient(165deg,rgba(21,31,54,.88),rgba(13,20,36,.94));
  border:1px solid var(--line);border-radius:16px;box-shadow:0 12px 32px rgba(0,0,0,.38);}
div[data-testid="stImage"] img{border-radius:12px;border:1px solid rgba(126,146,178,.25);}
div[data-testid="stMetricValue"]{font-weight:700;color:#f3f7fd;font-family:'Space Grotesk',sans-serif;}
div[data-testid="stMetricLabel"]{text-transform:uppercase;letter-spacing:.12em;font-size:.68rem;color:var(--muted);}
div[data-testid="stMetricDelta"]{font-family:'IBM Plex Mono',monospace;}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid rgba(126,146,178,.30);
  background:linear-gradient(180deg,#182238,#111a2c);color:var(--text);font-weight:600;
  transition:all .18s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--amber);color:#ffd28a;
  transform:translateY(-1px);box-shadow:0 8px 20px rgba(255,159,28,.16);}
.stButton>button[kind="primary"]{background:linear-gradient(135deg,#ff9f1c,#ff6a3d);
  color:#221204;border:none;font-weight:700;}
.stButton>button[kind="primary"]:hover{color:#221204;filter:brightness(1.08);box-shadow:0 10px 26px rgba(255,120,40,.35);}
div[data-testid="stRadio"] div[role="radiogroup"]{gap:8px;flex-wrap:wrap;}
div[data-testid="stRadio"] div[role="radiogroup"]>label{background:rgba(19,28,48,.85);
  border:1px solid var(--line);padding:7px 15px;border-radius:999px;margin:0;cursor:pointer;
  transition:all .18s ease;}
div[data-testid="stRadio"] div[role="radiogroup"]>label:hover{border-color:var(--cyan);}
div[data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked){
  background:linear-gradient(135deg,#ff9f1c,#ff6a3d);border-color:transparent;
  box-shadow:0 6px 18px rgba(255,140,40,.30);}
div[data-testid="stRadio"] div[role="radiogroup"]>label:has(input:checked) p{color:#221204;font-weight:700;}
div[data-testid="stRadio"] div[role="radiogroup"]>label>div:first-of-type{display:none;}
div[data-baseweb="slider"] div[role="progressbar"]{background:linear-gradient(90deg,#ff9f1c,#ff6a3d)!important;}
div[data-baseweb="slider"] div[role="slider"]{background:#ff9f1c!important;border-color:#ff9f1c!important;
  box-shadow:0 0 0 5px rgba(255,159,28,.18)!important;}
label[data-baseweb="checkbox"] div[data-checked="true"]{background:rgba(255,159,28,.35)!important;}
.eyebrow{font-family:'IBM Plex Mono',monospace;font-size:.68rem;letter-spacing:.22em;
  text-transform:uppercase;color:var(--cyan);margin-bottom:2px;}
.brandname{font-size:1.55rem;font-weight:700;letter-spacing:.02em;color:#f3f7fd;line-height:1.1;}
.brandname em{font-style:normal;color:var(--amber);}
.tagline{color:var(--muted);font-size:.82rem;}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 11px;border-radius:999px;
  font-family:'IBM Plex Mono',monospace;font-size:.70rem;font-weight:600;letter-spacing:.04em;
  border:1px solid;white-space:nowrap;}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.pulse{animation:pulse 1.5s ease-in-out infinite;}
@keyframes pulse{0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(52,211,153,.55);}
  50%{opacity:.55;box-shadow:0 0 0 7px rgba(52,211,153,0);}}
.livechip{background:rgba(52,211,153,.12);color:#6ee7b7;border-color:rgba(52,211,153,.45);}
.pausechip{background:rgba(251,191,36,.12);color:#fcd34d;border-color:rgba(251,191,36,.45);}
.story-card{background:linear-gradient(120deg,rgba(255,159,28,.14),rgba(255,45,120,.07) 55%,rgba(34,211,238,.08));
  border:1px solid rgba(255,159,28,.35);border-radius:16px;padding:16px 20px;margin-bottom:10px;}
.story-title{font-weight:700;font-size:1.02rem;color:#ffd9a0;}
.story-body{color:var(--text);font-size:.90rem;line-height:1.5;margin-top:4px;}
.stage-chip{background:rgba(19,28,48,.9);border:1px solid rgba(34,211,238,.30);border-radius:12px;
  padding:9px 12px;font-family:'IBM Plex Mono',monospace;font-size:.72rem;color:#a5f3fc;height:100%;}
.stage-chip b{color:#f3f7fd;display:block;font-size:.80rem;margin-bottom:2px;}
.event-row{display:flex;gap:10px;align-items:flex-start;padding:8px 10px;border-radius:10px;
  border:1px solid rgba(126,146,178,.14);background:rgba(15,23,40,.65);margin-bottom:6px;}
.event-row.acked{opacity:.55;}
.event-day{font-family:'IBM Plex Mono',monospace;font-size:.70rem;color:var(--cyan);
  min-width:64px;padding-top:2px;}
.event-msg{font-size:.84rem;line-height:1.4;}
.event-meta{font-family:'IBM Plex Mono',monospace;font-size:.68rem;color:var(--muted);}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-family:'IBM Plex Mono',monospace;
  font-size:.70rem;color:var(--muted);margin:4px 0 8px;}
.small-note{font-size:.74rem;color:var(--muted);line-height:1.45;}
.disclaimer{border:1px solid rgba(56,189,248,.35);background:rgba(56,189,248,.07);
  border-radius:12px;padding:10px 14px;font-size:.78rem;color:#bae6fd;line-height:1.5;}
.kpi-html{font-family:'IBM Plex Mono',monospace;}
hr{border-color:rgba(126,146,178,.18);}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def sev_chip(sev: str, extra: str = "") -> str:
    c = SEV_HEX.get(sev, "#8fa2bd")
    return (f'<span class="chip" style="color:{c};border-color:{c}66;background:{c}18;">'
            f'<span class="dot" style="background:{c};"></span>{sev.upper()}{extra}</span>')


def class_chip(cls: str) -> str:
    r, g, b = COL[cls]
    c = f"#{r:02x}{g:02x}{b:02x}"
    return (f'<span class="chip" style="color:{c};border-color:{c}66;background:{c}18;">'
            f'<span class="dot" style="background:{c};"></span>{cls.upper()}</span>')


def spark_svg(values: list[float], color: str, w: int = 230, h: int = 46) -> str:
    if len(values) < 2:
        values = (values * 2) if values else [100, 100]
    lo, hi = min(values), max(values)
    rng = max(hi - lo, 1e-6)
    pts = []
    for i, v in enumerate(values):
        x = 4 + i * (w - 8) / (len(values) - 1)
        y = h - 6 - (v - lo) / rng * (h - 14)
        pts.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts)
    area = f"4,{h-4} {poly} {w-4},{h-4}"
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg">'
            f'<polygon points="{area}" fill="{color}22"/>'
            f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
            f'<circle cx="{pts[-1].split(",")[0]}" cy="{pts[-1].split(",")[1]}" r="3.4" fill="{color}"/>'
            f'</svg>')


# ----------------------------------------------------------------------------------
# Synthetic scene rendering — ALL cv2 drawing on uint8 canvases
# ----------------------------------------------------------------------------------
def _bolts(img, xs, ys):
    for x in xs:
        for y in ys:
            cv2.circle(img, (int(x), int(y)), 5, (40, 46, 56), -1)
            cv2.circle(img, (int(x) - 1, int(y) - 1), 2, (152, 160, 170), -1)


def base_scene(kind: str, tag: str, rng) -> np.ndarray:
    img = np.zeros((H, W, 3), np.float32)
    top, bot = np.array([97, 105, 118], np.float32), np.array([68, 76, 89], np.float32)
    t = np.linspace(0, 1, H)[:, None, None]
    img[:] = top * (1 - t) + bot * t
    noise = rng.normal(0, 1, (H, W)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=20, sigmaY=1.4)
    img += noise[..., None] * 6.5
    img = u8(img)  # <-- 8-bit canvas before any drawing

    for x in (W // 3, 2 * W // 3):
        cv2.line(img, (x, 0), (x, H), (52, 58, 68), 2)
    cv2.line(img, (0, H - 70), (W, H - 70), (50, 56, 66), 3)
    cv2.line(img, (0, H - 67), (W, H - 67), (128, 136, 148), 1)
    _bolts(img, range(24, W, 56), (18, H - 52))

    if kind == "pump":
        cv2.circle(img, (250, 235), 118, (58, 64, 76), -1)
        cv2.circle(img, (250, 235), 112, (90, 99, 114), -1)
        cv2.circle(img, (250, 235), 112, (56, 62, 74), 6)
        cv2.circle(img, (250, 235), 30, (122, 130, 144), -1)
        cv2.circle(img, (250, 235), 30, (48, 54, 64), 3)
        for a in range(0, 360, 45):
            x = 250 + int(88 * math.cos(math.radians(a)))
            y = 235 + int(88 * math.sin(math.radians(a)))
            cv2.circle(img, (x, y), 6, (44, 50, 60), -1)
            cv2.circle(img, (x - 1, y - 1), 2, (150, 158, 170), -1)
        cv2.rectangle(img, (355, 96), (W, 138), (96, 110, 120), -1)
        cv2.rectangle(img, (355, 96), (W, 104), (140, 152, 162), -1)
        cv2.rectangle(img, (355, 132), (W, 138), (52, 58, 68), -1)
        for fx in (392, 500, 596):
            cv2.rectangle(img, (fx, 88), (fx + 12, 146), (70, 78, 90), -1)
        cv2.rectangle(img, (120, H - 70), (400, H - 26), (56, 62, 73), -1)
        cv2.circle(img, (520, 210), 36, (228, 226, 214), -1)
        cv2.circle(img, (520, 210), 36, (46, 52, 62), 4)
        for a in range(-210, 31, 30):
            x1 = 520 + int(28 * math.cos(math.radians(a))); y1 = 210 + int(28 * math.sin(math.radians(a)))
            x2 = 520 + int(33 * math.cos(math.radians(a))); y2 = 210 + int(33 * math.sin(math.radians(a)))
            cv2.line(img, (x1, y1), (x2, y2), (60, 66, 76), 2)
        cv2.line(img, (520, 210), (520 + 20, 210 - 18), (196, 70, 70), 3)
    elif kind == "tank":
        cv2.rectangle(img, (180, 20), (460, H), (92, 101, 115), -1)
        hl = np.exp(-((np.arange(W) - 265) / 55.0) ** 2)[None, :, None]
        img = u8(img.astype(np.float32) + hl * 26)
        cv2.rectangle(img, (180, 20), (188, H), (58, 64, 76), -1)
        cv2.rectangle(img, (452, 20), (460, H), (54, 60, 70), -1)
        for y in (110, 200, 290, 380):
            cv2.line(img, (180, y), (460, y), (52, 58, 68), 3)
            cv2.line(img, (180, y + 3), (460, y + 3), (130, 138, 150), 1)
        cv2.ellipse(img, (320, 22), (140, 14), 0, 180, 360, (120, 128, 140), -1)
        for x in (498, 526):
            cv2.line(img, (x, 40), (x, H - 30), (60, 66, 78), 4)
        for y in range(56, H - 30, 26):
            cv2.line(img, (498, y), (526, y), (72, 80, 92), 3)
    elif kind == "beam":
        cv2.rectangle(img, (0, 60), (W, 112), (86, 94, 108), -1)
        cv2.rectangle(img, (0, H - 112), (W, H - 60), (84, 92, 106), -1)
        cv2.rectangle(img, (0, 112), (W, H - 112), (74, 82, 96), -1)
        cv2.line(img, (0, 112), (W, 112), (48, 54, 64), 3)
        cv2.line(img, (0, H - 112), (W, H - 112), (48, 54, 64), 3)
        for x in range(80, W, 150):
            cv2.rectangle(img, (x, 112), (x + 14, H - 112), (64, 72, 84), -1)
            _bolts(img, (x + 7,), (140, 220, 300))
        _bolts(img, range(40, W, 60), (86, H - 86))
    elif kind == "ahu":
        cv2.rectangle(img, (60, 66), (W - 60, H - 84), (60, 67, 79), 8)
        for y in range(84, H - 96, 26):
            cv2.rectangle(img, (72, y), (W - 72, y + 16), (78, 86, 99), -1)
            cv2.line(img, (72, y), (W - 72, y), (134, 142, 154), 2)
            cv2.line(img, (72, y + 16), (W - 72, y + 16), (46, 52, 62), 2)
        cv2.rectangle(img, (W - 150, H - 78), (W - 66, H - 30), (52, 58, 68), -1)
    elif kind == "pipes":
        for cy in (110, 210, 310):
            cv2.rectangle(img, (0, cy - 26), (W, cy + 26), (94, 106, 116), -1)
            cv2.rectangle(img, (0, cy - 26), (W, cy - 16), (142, 154, 164), -1)
            cv2.rectangle(img, (0, cy + 18), (W, cy + 26), (50, 56, 66), -1)
            for fx in (140, 380, 560):
                cv2.rectangle(img, (fx, cy - 32), (fx + 14, cy + 32), (66, 74, 86), -1)
        for x in (60, 300, 540):
            cv2.rectangle(img, (x, 60), (x + 16, H - 60), (58, 65, 77), -1)
    elif kind == "conveyor":
        cv2.rectangle(img, (0, H - 150), (W, H - 108), (62, 70, 82), -1)
        cv2.line(img, (0, H - 150), (W, H - 150), (130, 138, 150), 2)
        for x in range(30, W, 48):
            cv2.circle(img, (x, H - 129), 15, (96, 105, 118), -1)
            cv2.circle(img, (x, H - 129), 15, (48, 54, 64), 2)
            cv2.circle(img, (x, H - 129), 4, (140, 148, 160), -1)
        for x in (110, 330, 550):
            cv2.line(img, (x, H - 108), (x - 30, H - 26), (56, 62, 74), 8)
            cv2.line(img, (x, H - 108), (x + 30, H - 26), (56, 62, 74), 8)

    for i in range(7):
        x0 = 22 + i * 26
        pts = np.array([[x0, H - 16], [x0 + 14, H - 40], [x0 + 26, H - 40], [x0 + 12, H - 16]], np.int32)
        cv2.fillConvexPoly(img, pts, (250, 216, 74) if i % 2 == 0 else (42, 46, 54))
    cv2.rectangle(img, (20, H - 42), (206, H - 14), (40, 44, 52), 2)

    cv2.rectangle(img, (W - 196, 26), (W - 22, 64), (222, 226, 232), -1)
    cv2.rectangle(img, (W - 196, 26), (W - 22, 64), (40, 44, 52), 2)
    cv2.putText(img, tag, (W - 186, 52), cv2.FONT_HERSHEY_DUPLEX, 0.72, (30, 34, 42), 1, cv2.LINE_AA)
    cv2.circle(img, (W - 40, 88), 7, (70, 190, 110), -1)
    cv2.circle(img, (W - 40, 88), 7, (36, 42, 50), 2)
    cv2.putText(img, "ASSETSENTRY SYNTHETIC RECORD", (W - 268, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 158, 168), 1, cv2.LINE_AA)

    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1.0 - 0.16 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    return u8(img.astype(np.float32) * vig[..., None])


KIND_ANCHORS = {
    "pump":     dict(crack=(340, H - 74), crack_ang=8,   corr=(255, H - 42), corr_ax=(120, 55), stain_y=H - 70, stain_x=(210, 430), fade=(60, 90, 130, 80)),
    "tank":     dict(crack=(240, 292),    crack_ang=4,   corr=(330, 335),    corr_ax=(135, 90), stain_y=290,    stain_x=(200, 440), fade=(200, 40, 120, 60)),
    "beam":     dict(crack=(290, 225),    crack_ang=24,  corr=(440, 88),     corr_ax=(110, 42), stain_y=112,    stain_x=(120, 520), fade=(40, 130, 120, 90)),
    "ahu":      dict(crack=(210, 160),    crack_ang=2,   corr=(470, 300),    corr_ax=(90, 70),  stain_y=140,    stain_x=(120, 500), fade=(90, 90, 150, 90)),
    "pipes":    dict(crack=(330, 238),    crack_ang=6,   corr=(360, 240),    corr_ax=(130, 48), stain_y=236,    stain_x=(160, 560), fade=(60, 60, 120, 40)),
    "conveyor": dict(crack=(300, H - 152),crack_ang=3,   corr=(210, H - 128),corr_ax=(110, 40), stain_y=H - 150,stain_x=(100, 540), fade=(60, 80, 120, 70)),
}


def make_crack_path(rng, anchor, ang0, segs):
    pts = [np.array(anchor, np.float32)]
    ang = math.radians(ang0)
    for _ in range(segs):
        ang += rng.normal(0, 0.42)
        ang = float(np.clip(ang, math.radians(ang0) - 0.9, math.radians(ang0) + 0.9))
        step = rng.uniform(3.6, 6.4)
        p = pts[-1] + np.array([math.cos(ang) * step, math.sin(ang) * step], np.float32)
        p[0] = np.clip(p[0], 8, W - 8); p[1] = np.clip(p[1], 8, H - 8)
        pts.append(p)
    return np.array(pts, np.float32)


def asset_fields(asset: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed * 1000 + asset["off"] * 97 + 11)
    a = KIND_ANCHORS[asset["kind"]]
    prof = asset["profile"]
    f = {}
    if "crack" in prof:
        f["crack_path"] = make_crack_path(rng, a["crack"], a["crack_ang"], prof["crack"]["segs"])
        bstart = int(len(f["crack_path"]) * 0.45)
        bp = f["crack_path"][bstart]
        f["crack_branch"] = make_crack_path(rng, (int(bp[0]), int(bp[1])), a["crack_ang"] + 55, 16)
        if prof["crack"].get("dual"):
            a2 = (a["crack"][0] + 130, a["crack"][1] - 40)
            f["crack_path2"] = make_crack_path(rng, a2, a["crack_ang"] - 14, 48)
    if "corr" in prof:
        n = rng.normal(0, 1, (H, W)).astype(np.float32)
        n = cv2.GaussianBlur(n, (0, 0), 6)
        n = (n - n.min()) / max(n.max() - n.min(), 1e-6)
        f["corr_noise"] = n
        f["corr_center"] = a["corr"]
        f["corr_axes"] = a["corr_ax"]
    if "stain" in prof:
        f["stain_x"] = rng.integers(a["stain_x"][0], a["stain_x"][1], 9).tolist()
        f["stain_w"] = rng.integers(6, 14, 9).tolist()
        f["stain_y"] = a["stain_y"]
    if "fade" in prof:
        f["fade_rect"] = a["fade"]
    return f


def _draw_crack(img_u8, gt, path, frac, thick):
    n = max(2, int(len(path) * frac))
    pts = path[:n].astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img_u8, [pts], False, (62, 57, 52), thick + 2, cv2.LINE_AA)
    cv2.polylines(img_u8, [pts], False, (26, 24, 22), thick, cv2.LINE_AA)
    cv2.polylines(gt, [pts], False, 1, thick + 2)


def render_frame(asset: dict, base: np.ndarray, fields: dict, idx: int, seed: int) -> dict:
    rng = np.random.default_rng(seed * 7919 + asset["off"] * 131 + idx * 17 + 5)
    img = base.astype(np.float32).copy()
    gt = {k: np.zeros((H, W), np.uint8) for k in ("crack", "corrosion", "surface")}
    prof = asset["profile"]

    def frac(start, power=0.85):
        return float(np.clip((idx - start) / max(N_FRAMES - 1 - start, 1), 0, 1) ** power)

    if "corr" in prof and idx >= prof["corr"]["start"]:
        f = frac(prof["corr"]["start"], 0.9) * prof["corr"]["scale"]
        cx, cy = fields["corr_center"]
        ax, ay = fields["corr_axes"]
        rx, ry = max(ax * f, 1), max(ay * f, 1)
        yy, xx = np.mgrid[0:H, 0:W]
        ell = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        n = fields["corr_noise"]
        m = (ell & (n > (1.0 - 0.62 * min(f * 1.6, 1)))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if m.sum() > 0:
            alpha = (0.60 + 0.34 * n) * m
            rust = np.stack([168 - 52 * n, 86 - 30 * n, 40 - 12 * n], axis=-1)
            img = img * (1 - alpha[..., None]) + rust * alpha[..., None]
            pits = (m > 0) & (n > 0.86)
            img[pits] *= 0.55
            gt["corrosion"] = m
    if "stain" in prof and idx >= prof["stain"]["start"]:
        f = frac(prof["stain"]["start"]) * prof["stain"]["scale"]
        sm = np.zeros((H, W), np.uint8)
        n_streaks = max(1, int(len(fields["stain_x"]) * f))
        for i in range(n_streaks):
            x, wdt = fields["stain_x"][i], fields["stain_w"][i]
            ln = int((60 + 90 * f) * (0.6 + 0.4 * ((i * 37) % 10) / 10))
            y0 = fields["stain_y"]
            cv2.rectangle(sm, (x, y0), (min(x + wdt, W - 1), min(y0 + ln, H - 1)), 255, -1)
        smf = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 3.0) / 255.0 * 0.30 * min(f * 1.4, 1)
        img *= (1 - smf)[..., None]
        gt["surface"][smf > 0.05] = 1
    if "fade" in prof and idx >= prof["fade"]["start"]:
        f = frac(prof["fade"]["start"]) * prof["fade"]["scale"]
        x, y, w_, h_ = fields["fade_rect"]
        patch = np.zeros((H, W), np.uint8)
        cv2.rectangle(patch, (x, y), (x + w_, y + h_), 255, -1)
        pf = cv2.GaussianBlur(patch.astype(np.float32), (0, 0), 9) / 255.0 * 17 * f
        img += pf[..., None]
        gt["surface"][pf > 4] = 1

    img = u8(img)  # <-- cracks are drawn on an 8-bit canvas
    if "crack" in prof and idx >= prof["crack"]["start"]:
        f = frac(prof["crack"]["start"])
        thick = 2 if f < 0.6 else 3
        _draw_crack(img, gt["crack"], fields["crack_path"], f, thick)
        if f > 0.4:
            _draw_crack(img, gt["crack"], fields["crack_branch"], min((f - 0.4) / 0.6, 1), 2)
        if "crack_path2" in fields and f > 0.25:
            _draw_crack(img, gt["crack"], fields["crack_path2"], min((f - 0.25) / 0.75, 1), thick)

    if idx == 0:
        M = np.float32([[1, 0, 0], [0, 1, 0]])
        jit = dict(tx=0.0, ty=0.0, deg=0.0, bright=1.0, gamma=1.0)
        return dict(day=asset["off"], img=img, gt=gt, M=M, jit=jit)

    tx, ty = float(rng.uniform(-9, 9)), float(rng.uniform(-8, 8))
    deg = float(rng.uniform(-2.2, 2.2))
    bright, gamma = float(rng.uniform(0.86, 1.14)), float(rng.uniform(0.9, 1.1))
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    M[0, 2] += tx; M[1, 2] += ty
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for k in gt:
        gt[k] = cv2.warpAffine(gt[k], M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255 * bright, 0, 255).astype(np.uint8)
    img = cv2.LUT(img, lut)
    img = u8(img.astype(np.float32) + rng.normal(0, 2.1, img.shape))
    return dict(day=asset["off"] + idx * STEP_DAYS, img=img, gt=gt, M=M.astype(np.float32),
                jit=dict(tx=tx, ty=ty, deg=deg, bright=bright, gamma=gamma))


# ----------------------------------------------------------------------------------
# Vision pipeline
# ----------------------------------------------------------------------------------
def align_and_match(ref: np.ndarray, cur: np.ndarray, reg_on: bool, norm_on: bool) -> dict:
    t0 = time.perf_counter()
    if not reg_on:
        norm = cur.copy()
        valid = np.ones((H, W), np.uint8)
        reg = dict(dx=0.0, dy=0.0, deg=0.0, cc=1.0, method="disabled", rmse=None)
    else:
        g0 = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
        r0 = cv2.resize(g0, None, fx=0.5, fy=0.5).astype(np.float32) / 255.0
        r1 = cv2.resize(g1, None, fx=0.5, fy=0.5).astype(np.float32) / 255.0
        win = cv2.createHanningWindow((r0.shape[1], r0.shape[0]), cv2.CV_32F)
        try:
            (px, py), _resp = cv2.phaseCorrelate(r0 * win, r1 * win)
        except cv2.error:
            px, py = 0.0, 0.0
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 3e-4)
        best = None
        for sx, sy in ((px, py), (-px, -py), (0.0, 0.0)):
            W0 = np.float32([[1, 0, sx], [0, 1, sy]])
            try:
                cc, Wm = cv2.findTransformECC(r0, r1, W0.copy(), cv2.MOTION_EUCLIDEAN, crit, None, 5)
                if best is None or cc > best[0]:
                    best = (float(cc), Wm)
            except cv2.error:
                continue
        if best is None:
            cands = []
            for sx, sy in ((px, py), (-px, -py), (0.0, 0.0)):
                Wt = np.float32([[1, 0, sx], [0, 1, sy]])
                w1 = cv2.warpAffine(r1, Wt, (r1.shape[1], r1.shape[0]),
                                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_REPLICATE)
                cands.append((float(np.mean((r0 - w1) ** 2)), Wt))
            cands.sort(key=lambda z: z[0])
            best = (0.0, cands[0][1])
            method = "phase-fallback"
        else:
            method = "phase+ECC"
        cc, Wm = best
        Wf = Wm.copy().astype(np.float32)
        Wf[0, 2] /= 0.5; Wf[1, 2] /= 0.5
        norm = cv2.warpAffine(cur, Wf, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpAffine(np.ones((H, W), np.uint8), Wf, (W, H),
                               flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.erode(valid, np.ones((11, 11), np.uint8))
        deg_est = -math.degrees(math.atan2(float(Wf[1, 0]), float(Wf[0, 0])))
        reg = dict(dx=float(Wf[0, 2]), dy=float(Wf[1, 2]), deg=float(deg_est),
                   cc=float(cc), method=method, rmse=None)

    if norm_on and valid.sum() > 100:
        out = norm.astype(np.float32)
        vm = valid > 0
        for c in range(3):
            a, b = ref[..., c][vm], norm[..., c][vm]
            lo_a, hi_a = np.percentile(a, [3, 97])
            lo_b, hi_b = np.percentile(b, [3, 97])
            gain = (hi_a - lo_a) / max(hi_b - lo_b, 1e-3)
            gain = float(np.clip(gain, 0.5, 2.0))
            out[..., c] = (out[..., c] - lo_b) * gain + lo_a
        norm = u8(out)

    reg["ms"] = (time.perf_counter() - t0) * 1000
    return dict(norm=norm, valid=valid, reg=reg)


def corner_rmse(Wf: np.ndarray, Mtrue: np.ndarray) -> float:
    corners = np.array([[0, 0, 1], [W, 0, 1], [0, H, 1], [W, H, 1]], np.float32)
    d = (Wf @ corners.T).T - (Mtrue @ corners.T).T
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))


def _filter_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 1
    return out


def _thin_filter(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 8:
            continue
        per = cv2.arcLength(c, True)
        elong = per * per / (4 * math.pi * max(area, 1))
        if elong >= 5.0 or area >= 140:
            cv2.drawContours(out, [c], -1, 1, -1)
    return out


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    u = float(np.logical_or(a > 0, b > 0).sum())
    return float(np.logical_and(a > 0, b > 0).sum()) / u if u > 0 else 0.0


def severity_from_burden(b: float, crack_pct: float, crack_growth) -> str:
    if crack_pct >= 0.5 and crack_growth is not None and crack_growth >= 1.4:
        return "Critical"
    if b < 3: return "Nominal"
    if b < 12: return "Watch"
    if b < 26: return "Moderate"
    if b < 50: return "High"
    return "Critical"


def detect_changes(ref: np.ndarray, norm: np.ndarray, valid: np.ndarray, thr: float,
                   prev: dict | None) -> dict:
    t0 = time.perf_counter()
    diff = np.abs(norm.astype(np.float32) - ref.astype(np.float32)).mean(axis=2)
    diff = cv2.GaussianBlur(diff, (0, 0), 1.2)
    vm = valid > 0
    change = ((diff > thr) & vm).astype(np.uint8)
    change = cv2.morphologyEx(change, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    change = _filter_components(change, 45)
    ch_d = cv2.dilate(change, np.ones((5, 5), np.uint8), iterations=2)

    gray = cv2.cvtColor(norm, cv2.COLOR_RGB2GRAY)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    crack = ((bh > 16) & vm).astype(np.uint8) & ch_d
    crack = _thin_filter(crack)

    hsv = cv2.cvtColor(norm, cv2.COLOR_RGB2HSV)
    rust = ((hsv[..., 0] >= 4) & (hsv[..., 0] <= 22) & (hsv[..., 1] >= 65) &
            (hsv[..., 2] >= 35) & (hsv[..., 2] <= 235) & vm).astype(np.uint8)
    corrosion = cv2.morphologyEx(rust & ch_d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    corrosion = _filter_components(corrosion, 60)

    explained = cv2.dilate(np.maximum(crack, corrosion), np.ones((7, 7), np.uint8), iterations=2)
    surface = change & (1 - explained)
    surface = cv2.morphologyEx(surface, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    surface = _filter_components(surface, 80)

    masks = dict(crack=crack, corrosion=corrosion, surface=surface)
    valid_area = max(int(vm.sum()), 1)
    stats = {}
    for cls, m in masks.items():
        area = int(m.sum())
        pct = 100.0 * area / valid_area
        pm = prev["masks"][cls] if prev else None
        prev_area = int(pm.sum()) if pm is not None else 0
        growth = (area / prev_area) if prev_area >= 20 else (None if area < 20 else float("inf"))
        iou_prev = _mask_iou(m, pm) if pm is not None else 0.0
        if area > 0:
            snr = float(diff[m > 0].mean()) / max(thr, 1e-3)
            conf = 0.50 + 0.35 * math.tanh(max(snr - 1.0, 0.0) / 1.5) + 0.13 * min(iou_prev, 1.0)
            if area < 80:
                conf *= 0.85
            conf = float(np.clip(conf, 0.50, 0.97))
        else:
            snr, conf = 0.0, 0.0
        n, lab, cstats, _ = cv2.connectedComponentsWithStats(m, 8)
        boxes = []
        order = np.argsort(-cstats[1:, cv2.CC_STAT_AREA]) + 1 if n > 1 else []
        for i in list(order)[:4]:
            if cstats[i, cv2.CC_STAT_AREA] >= 25:
                boxes.append([int(cstats[i, cv2.CC_STAT_LEFT]), int(cstats[i, cv2.CC_STAT_TOP]),
                              int(cstats[i, cv2.CC_STAT_WIDTH]), int(cstats[i, cv2.CC_STAT_HEIGHT]),
                              int(cstats[i, cv2.CC_STAT_AREA])])
        stats[cls] = dict(area=area, pct=float(pct), conf=conf, snr=float(snr),
                          growth=growth, iou_prev=float(iou_prev), boxes=boxes)

    burden = 120 * stats["crack"]["pct"] + 5 * stats["corrosion"]["pct"] + 2 * stats["surface"]["pct"]
    sev = severity_from_burden(burden, stats["crack"]["pct"], stats["crack"]["growth"])
    return dict(masks=masks, stats=stats, diff=diff.astype(np.float32),
                burden=float(burden), condition=float(max(5.0, 100.0 - burden)),
                severity=sev, ms=(time.perf_counter() - t0) * 1000)


# ----------------------------------------------------------------------------------
# Cached fleet bundle
# ----------------------------------------------------------------------------------
def _custom_key() -> tuple:
    return tuple(sorted((a["id"], a["name"], a["kind"], a["site"], int(a["crit"]), int(a["off"]))
                        for a in st.session_state.custom))


def _reconstruct_warp(reg: dict) -> np.ndarray:
    th = math.radians(-reg["deg"])
    c, s = math.cos(th), math.sin(th)
    return np.float32([[c, -s, reg["dx"]], [s, c, reg["dy"]]])


@st.cache_resource(max_entries=3, show_spinner=False)
def get_bundle(seed: int, reg_on: bool, norm_on: bool, ckey: tuple):
    customs = [dict(id=i, name=n, kind=k, site=s, crit=c, off=o,
                    profile=KIND_DEFAULT_PROFILE[k]) for (i, n, k, s, c, o) in ckey]
    catalog = BASE_ASSETS + customs
    bundle = dict(seed=seed, reg=reg_on, norm=norm_on, assets=catalog,
                  frames={}, aligned={}, key=(seed, reg_on, norm_on, ckey))
    for a in catalog:
        rng = np.random.default_rng(seed * 1000 + a["off"] * 97 + 11)
        base = base_scene(a["kind"], a["id"], rng)
        fields = asset_fields(a, seed)
        frames, aligned = [], []
        for idx in range(N_FRAMES):
            fr = render_frame(a, base, fields, idx, seed)
            frames.append(fr)
            if idx == 0:
                aligned.append(dict(norm=fr["img"].copy(),
                                    valid=np.ones((H, W), np.uint8),
                                    reg=dict(dx=0.0, dy=0.0, deg=0.0, cc=1.0,
                                             method="reference", rmse=0.0, ms=0.0)))
            else:
                al = align_and_match(frames[0]["img"], fr["img"], reg_on, norm_on)
                if reg_on:
                    al["reg"]["rmse"] = corner_rmse(_reconstruct_warp(al["reg"]), fr["M"])
                aligned.append(al)
        bundle["frames"][a["id"]] = frames
        bundle["aligned"][a["id"]] = aligned
    return bundle


def get_detections(bundle: dict, thr: float) -> dict:
    key = (bundle["key"], float(thr))
    memo = st.session_state.memo
    if key in memo:
        return memo[key]
    out = {}
    for a in bundle["assets"]:
        aid = a["id"]
        frames, aligned = bundle["frames"][aid], bundle["aligned"][aid]
        dets, prev = [], None
        for idx in range(N_FRAMES):
            if idx == 0:
                d = detect_changes(frames[0]["img"], aligned[0]["norm"], aligned[0]["valid"], thr, None)
            else:
                d = detect_changes(frames[0]["img"], aligned[idx]["norm"], aligned[idx]["valid"], thr, prev)
            d["reg"] = aligned[idx]["reg"]
            d["ms"] += aligned[idx]["reg"].get("ms", 0.0)
            dets.append(d)
            prev = d
        out[aid] = dets
    if len(memo) > 40:
        memo.clear()
    memo[key] = out
    return out


def analyze_pair(bundle: dict, aid: str, a_idx: int, b_idx: int, thr: float, dets: dict) -> dict:
    key = ("pair", bundle["key"], aid, a_idx, b_idx, float(thr))
    memo = st.session_state.memo
    if key in memo:
        return memo[key]
    frames = bundle["frames"][aid]
    al = align_and_match(frames[a_idx]["img"], frames[b_idx]["img"], bundle["reg"], bundle["norm"])
    if bundle["reg"]:
        al["reg"]["rmse"] = corner_rmse(_reconstruct_warp(al["reg"]), frames[b_idx]["M"])
    prev = dets[aid][b_idx - 1] if b_idx > 0 else None
    d = detect_changes(frames[a_idx]["img"], al["norm"], al["valid"], thr, prev)
    d["reg"] = al["reg"]; d["norm"] = al["norm"]; d["valid"] = al["valid"]
    d["ms"] += al["reg"].get("ms", 0.0)
    memo[key] = d
    return d


# ----------------------------------------------------------------------------------
# Evaluation suite
# ----------------------------------------------------------------------------------
def _tol_dilate(m: np.ndarray, tol: int) -> np.ndarray:
    if tol <= 0:
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    return cv2.dilate(m, k)


def compute_lighting(bundle: dict, thr: float) -> dict:
    key = ("light", bundle["key"], float(thr))
    memo = st.session_state.memo
    if key in memo:
        return memo[key]
    gammas = [0.6, 0.8, 1.0, 1.2, 1.5]
    subset = [a["id"] for a in bundle["assets"] if a["id"] in ("P-104", "T-201", "PR-7")]
    curves = {c: [] for c in ("crack", "corrosion")}
    for g in gammas:
        lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
        acc = {c: [] for c in curves}
        for aid in subset:
            frames = bundle["frames"][aid]
            for idx in (3, 6, 9):
                img_g = cv2.LUT(frames[idx]["img"], lut)
                al = align_and_match(frames[0]["img"], img_g, bundle["reg"], bundle["norm"])
                d = detect_changes(frames[0]["img"], al["norm"], al["valid"], thr, None)
                for c in curves:
                    gt = frames[idx]["gt"][c]
                    if gt.sum() >= 30:
                        gd = _tol_dilate(gt, 2); pd = _tol_dilate(d["masks"][c], 2)
                        tp = float(np.logical_and(d["masks"][c] > 0, gd > 0).sum())
                        fp = float(np.logical_and(d["masks"][c] > 0, gd == 0).sum())
                        fn = float(np.logical_and(gt > 0, pd == 0).sum())
                        acc[c].append(tp / max(tp + fp + fn, 1))
        for c in curves:
            curves[c].append(float(np.mean(acc[c])) if acc[c] else None)
    out = dict(gammas=gammas, curves=curves)
    memo[key] = out
    return out


def compute_eval(bundle: dict, dets: dict, thr: float, tol: int) -> dict:
    key = ("eval", bundle["key"], float(thr), int(tol))
    memo = st.session_state.memo_eval
    if key in memo:
        return memo[key]
    micro = {c: dict(tp=0, fp=0, fn=0) for c in ("crack", "corrosion", "surface")}
    per_class_img = {c: dict(tp=0, fp=0, tn=0, fn=0) for c in micro}
    overall = dict(tp=0, fp=0, tn=0, fn=0)
    rmses, ccs, mss = [], [], []
    per_asset_rows = []
    for a in bundle["assets"]:
        aid = a["id"]
        frames = bundle["frames"][aid]
        asset_tp = asset_frames = asset_fp_clean = 0
        for idx in range(N_FRAMES):
            d = dets[aid][idx]
            gt_any = np.zeros((H, W), bool)
            pr_any = np.zeros((H, W), bool)
            for c in micro:
                gt, pr = frames[idx]["gt"][c], d["masks"][c]
                gd, pd = _tol_dilate(gt, tol), _tol_dilate(pr, tol)
                tp = int(np.logical_and(pr > 0, gd > 0).sum())
                fp = int(np.logical_and(pr > 0, gd == 0).sum())
                fn = int(np.logical_and(gt > 0, pd == 0).sum())
                micro[c]["tp"] += tp; micro[c]["fp"] += fp; micro[c]["fn"] += fn
                g_present, p_present = gt.sum() >= 30, pr.sum() >= 30
                if g_present and p_present:
                    per_class_img[c]["tp"] += 1; asset_tp += 1
                elif g_present and not p_present:
                    per_class_img[c]["fn"] += 1
                elif not g_present and p_present:
                    per_class_img[c]["fp"] += 1
                    if idx < 2:
                        asset_fp_clean += 1
                else:
                    per_class_img[c]["tn"] += 1
                gt_any |= gt > 0; pr_any |= pr > 0
            g_any = gt_any.sum() >= 30
            p_any = pr_any.sum() >= 30
            if g_any and p_any: overall["tp"] += 1
            elif g_any: overall["fn"] += 1
            elif p_any: overall["fp"] += 1
            else: overall["tn"] += 1
            asset_frames += 1
            if idx >= 1 and d["reg"].get("rmse") is not None:
                rmses.append(d["reg"]["rmse"]); ccs.append(d["reg"]["cc"])
            mss.append(d["ms"])
        per_asset_rows.append(dict(Asset=aid, Frames=asset_frames, Detections=asset_tp,
                                   **{"FP on pristine": asset_fp_clean}))
    cls_metrics = {}
    for c, m in micro.items():
        tp, fp, fn = m["tp"], m["fp"], m["fn"]
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        iou = tp / max(tp + fp + fn, 1)
        dice = 2 * tp / max(2 * tp + fp + fn, 1)
        ic = per_class_img[c]
        acc = (ic["tp"] + ic["tn"]) / max(sum(ic.values()), 1)
        cls_metrics[c] = dict(precision=prec, recall=rec, f1=f1, iou=iou, dice=dice, img_acc=acc)
    tot = max(sum(overall.values()), 1)
    img_acc = (overall["tp"] + overall["tn"]) / tot
    sens = overall["tp"] / max(overall["tp"] + overall["fn"], 1)
    spec = overall["tn"] / max(overall["tn"] + overall["fp"], 1)
    fpr = overall["fp"] / max(overall["fp"] + overall["tn"], 1)
    lighting = compute_lighting(bundle, thr)
    out = dict(cls=cls_metrics, overall=overall, img_acc=img_acc, sens=sens, spec=spec,
               fpr=fpr, align_mean=float(np.mean(rmses)) if rmses else None,
               align_p95=float(np.percentile(rmses, 95)) if rmses else None,
               align_success=float(np.mean([r < 2.0 for r in rmses])) if rmses else None,
               align_cc=float(np.mean(ccs)) if ccs else None,
               runtime_ms=float(np.mean(mss)), lighting=lighting,
               per_asset=per_asset_rows, tol=tol)
    memo[key] = out
    return out


# ----------------------------------------------------------------------------------
# Evidence visualization
# ----------------------------------------------------------------------------------
def make_overlay(img: np.ndarray, det: dict, layers: dict, opacity: float) -> np.ndarray:
    out = img.astype(np.float32).copy()
    for cls, on in layers.items():
        if not on:
            continue
        m = det["masks"][cls] > 0
        if m.any():
            col = np.array(COL[cls], np.float32)
            out[m] = out[m] * (1 - opacity) + col * opacity
    out = u8(out)
    for cls, on in layers.items():
        if not on:
            continue
        cnts, _ = cv2.findContours(det["masks"][cls], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, COL[cls], 1, cv2.LINE_AA)
        st_ = det["stats"][cls]
        for (x, y, w_, h_, ar) in st_["boxes"][:3]:
            cv2.rectangle(out, (x - 3, y - 3), (x + w_ + 3, y + h_ + 3), COL[cls], 2)
            label = f"{cls.upper()} {st_['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            ty = max(y - 8, th + 6)
            cv2.rectangle(out, (x - 3, ty - th - 5), (x - 3 + tw + 8, ty + 2), COL[cls], -1)
            cv2.putText(out, label, (x + 1, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.44,
                        (12, 14, 22), 1, cv2.LINE_AA)
    return out


def make_heatmap(diff: np.ndarray, valid: np.ndarray, thr: float) -> np.ndarray:
    x = np.clip(diff / max(thr * 3.0, 1e-3), 0, 1)
    stops = [(0.0, (10, 14, 26)), (0.25, (22, 62, 122)), (0.5, (0, 190, 220)),
             (0.75, (255, 170, 40)), (1.0, (255, 45, 85))]
    xs = np.array([s[0] for s in stops])
    out = np.zeros((H, W, 3), np.float32)
    for c in range(3):
        ys = np.array([s[1][c] for s in stops])
        out[..., c] = np.interp(x, xs, ys)
    out[valid == 0] = (8, 10, 18)
    return u8(out)


def make_wipe(before: np.ndarray, after: np.ndarray, pos_pct: float) -> np.ndarray:
    x = int(np.clip(pos_pct / 100.0, 0.02, 0.98) * W)
    out = before.copy()
    out[:, :x] = after[:, :x]
    cv2.line(out, (x, 0), (x, H), (245, 248, 252), 2)
    cv2.circle(out, (x, H // 2), 13, (245, 248, 252), -1)
    cv2.putText(out, "<>", (x - 9, H // 2 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (12, 14, 22), 1, cv2.LINE_AA)
    for txt, xx in (("AFTER", 12), ("BEFORE", W - 108)):
        cv2.rectangle(out, (xx - 6, 10), (xx + 88, 34), (12, 16, 28), -1)
        cv2.putText(out, txt, (xx, 28), cv2.FONT_HERSHEY_DUPLEX, 0.55,
                    (255, 159, 28) if txt == "AFTER" else (125, 211, 252), 1, cv2.LINE_AA)
    return out


def make_blend(before: np.ndarray, after: np.ndarray, alpha: float) -> np.ndarray:
    a = alpha / 100.0
    return u8(before.astype(np.float32) * (1 - a) + after.astype(np.float32) * a)


def evidence_crops(det: dict, norm: np.ndarray) -> list[tuple[str, np.ndarray]]:
    items = []
    for cls in ("crack", "corrosion", "surface"):
        for (x, y, w_, h_, ar) in det["stats"][cls]["boxes"][:2]:
            items.append((cls, x, y, w_, h_, ar))
    items.sort(key=lambda z: -z[5])
    crops = []
    for cls, x, y, w_, h_, ar in items[:4]:
        pad = 26
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w_ + pad, W), min(y + h_ + pad, H)
        crop = norm[y0:y1, x0:x1].copy()
        crop = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, ((x - x0) * 2 - 2, (y - y0) * 2 - 2),
                      ((x + w_ - x0) * 2 + 2, (y + h_ - y0) * 2 + 2), COL[cls], 2)
        label = f"{cls.upper()}  conf {det['stats'][cls]['conf']:.2f}  {ar}px"
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 24), (12, 16, 28), -1)
        cv2.putText(crop, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL[cls], 1, cv2.LINE_AA)
        crops.append((cls, crop))
    return crops


# ----------------------------------------------------------------------------------
# Plotly figures
# ----------------------------------------------------------------------------------
def _fig_layout(fig, height):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c7d2e0", family="Space Grotesk, Segoe UI"),
                      margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#131c30", font_color="#dbe6f5"))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.2)")
    return fig


def timeline_fig(days, cond, sevs, cur_day, captured_upto):
    fig = go.Figure()
    for y0, y1, c in ((0, 50, "rgba(255,77,109,.09)"), (50, 74, "rgba(255,159,28,.08)"),
                      (74, 88, "rgba(163,230,53,.06)"), (88, 100, "rgba(52,211,153,.07)")):
        fig.add_hrect(y0=y0, y1=y1, fillcolor=c, line_width=0)
    xs, ys, cols, txt = [], [], [], []
    for i, d in enumerate(days):
        if i <= captured_upto:
            xs.append(d); ys.append(cond[i]); cols.append(SEV_HEX[sevs[i]])
            txt.append(f"Day {d} · {sevs[i]} · {cond[i]:.1f}")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="Condition index",
                             line=dict(color="#fbbf24", width=3),
                             marker=dict(size=9, color=cols, line=dict(color="#0a0f1a", width=1.5)),
                             text=txt, hoverinfo="text",
                             fill="tozeroy", fillcolor="rgba(251,191,36,.08)"))
    fig.add_vline(x=cur_day, line_dash="dot", line_color="#22d3ee",
                  annotation_text=f"SIM DAY {int(cur_day)}", annotation_font_color="#22d3ee",
                  annotation_position="top")
    fig.update_xaxes(range=[0, YEAR_DAYS], title="Simulation day")
    fig.update_yaxes(range=[0, 102], title="Condition index")
    return _fig_layout(fig, 265)


def growth_fig(days, series, captured_upto):
    fig = go.Figure()
    for cls, name in (("crack", "Crack %"), ("corrosion", "Corrosion %"), ("surface", "Surface %")):
        r, g, b = COL[cls]
        xs = [days[i] for i in range(captured_upto + 1)]
        ys = [series[cls][i] for i in range(captured_upto + 1)]
        fig.add_trace(go.Scatter(x=xs, y=ys, stackgroup="one", name=name,
                                 line=dict(color=f"rgb({r},{g},{b})", width=2),
                                 fillcolor=f"rgba({r},{g},{b},.35)"))
    fig.update_xaxes(range=[0, YEAR_DAYS], title="Simulation day")
    fig.update_yaxes(title="% of inspected surface")
    return _fig_layout(fig, 235)


def gauge_fig(value, delta):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=value,
        delta=dict(reference=value - delta if delta is not None else value,
                   increasing=dict(color="#34d399"), decreasing=dict(color="#ff4d6d")),
        number=dict(font=dict(size=42, color="#f3f7fd")),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#8fa2bd",
                             tickfont=dict(color="#8fa2bd")),
                   bar=dict(color="#ff9f1c", thickness=0.28),
                   bgcolor="rgba(0,0,0,0)", borderwidth=0,
                   steps=[dict(range=[0, 50], color="rgba(255,77,109,.20)"),
                          dict(range=[50, 74], color="rgba(255,159,28,.18)"),
                          dict(range=[74, 88], color="rgba(163,230,53,.14)"),
                          dict(range=[88, 100], color="rgba(52,211,153,.16)")],
                   threshold=dict(line=dict(color="#22d3ee", width=3), value=value))))
    fig.update_layout(height=215, paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c7d2e0", family="Space Grotesk"),
                      margin=dict(l=24, r=24, t=26, b=6))
    return fig


def eval_bars_fig(cls_metrics):
    fig = go.Figure()
    names = ["Precision", "Recall", "F1", "Pixel IoU"]
    keys = ["precision", "recall", "f1", "iou"]
    colors = ["#22d3ee", "#a3e635", "#fbbf24", "#ff2d78"]
    for nm, k, c in zip(names, keys, colors):
        fig.add_trace(go.Bar(x=[CLASS_LABEL[c_].split(" /")[0] for c_ in cls_metrics],
                             y=[cls_metrics[c_][k] for c_ in cls_metrics],
                             name=nm, marker_color=c,
                             text=[f"{cls_metrics[c_][k]:.2f}" for c_ in cls_metrics],
                             textposition="outside", textfont=dict(color="#c7d2e0", size=11)))
    fig.update_yaxes(range=[0, 1.08], title="Score")
    fig.update_layout(barmode="group", bargap=0.28)
    return _fig_layout(fig, 320)


def lighting_fig(lighting):
    fig = go.Figure()
    for cls, c in (("crack", "#ff2d78"), ("corrosion", "#ff9f1c")):
        ys = lighting["curves"][cls]
        xs = [g for g, y in zip(lighting["gammas"], ys) if y is not None]
        yy = [y for y in ys if y is not None]
        fig.add_trace(go.Scatter(x=xs, y=yy, mode="lines+markers", name=cls.capitalize(),
                                 line=dict(color=c, width=3), marker=dict(size=9)))
    fig.update_xaxes(title="Applied gamma (lighting stress)", dtick=0.2)
    fig.update_yaxes(range=[0, 1.05], title="Tolerant pixel IoU vs ground truth")
    return _fig_layout(fig, 280)


# ----------------------------------------------------------------------------------
# Recommendations, events, priority
# ----------------------------------------------------------------------------------
def recommendations(det: dict, asset: dict) -> list[str]:
    recs = []
    s = det["stats"]
    def gtxt(cls):
        g = s[cls]["growth"]
        if g is None: return ""
        if g == float("inf"): return " (new since last inspection)"
        return f" (×{g:.1f} vs last inspection)"
    if s["crack"]["area"] >= 30:
        if det["burden"] >= 50 or s["crack"]["pct"] >= 0.3:
            recs.append(f"🔴 Visual observation: linear dark indication covering {s['crack']['pct']:.2f}% of surface{gtxt('crack')}. "
                        f"Pull forward qualified structural inspection within 7 days; consider NDT (dye penetrant / UT) to characterize. "
                        f"Criticality {asset['crit']}/5 — escalate to engineering review.")
        else:
            recs.append(f"🟠 Visual observation: crack-like indication ({s['crack']['pct']:.2f}%){gtxt('crack')}. "
                        "Add to next scheduled inspection; shorten capture cadence to 14 days and monitor trend.")
    if s["corrosion"]["area"] >= 60:
        if s["corrosion"]["pct"] >= 4:
            recs.append(f"🟠 Visual observation: rust-hued bloom over {s['corrosion']['pct']:.1f}% of surface{gtxt('corrosion')}. "
                        "Schedule coating / surface-treatment assessment within 14 days; verify extent of coating breakdown; "
                        "check for insulation-related moisture if applicable.")
        else:
            recs.append(f"🟡 Visual observation: early corrosion coloration ({s['corrosion']['pct']:.1f}%). "
                        "Include in next maintenance window; verify drainage and splash exposure.")
    if s["surface"]["area"] >= 80:
        recs.append(f"🔵 Visual observation: surface staining / finish change ({s['surface']['pct']:.1f}%){gtxt('surface')}. "
                    "Housekeeping and coating review at next window; trace possible leak or runoff source above streaks.")
    if not recs:
        recs.append("🟢 Visual observation: no significant visible change vs baseline. Continue routine capture cadence "
                    f"({STEP_DAYS} days).")
    recs.append("ℹ️ These are computer-vision observations on images — not an engineering diagnosis. "
                "Structural or mechanical significance must be confirmed by a qualified inspector.")
    return recs


def latest_idx(bundle, aid, day) -> tuple[int, bool]:
    days = [f["day"] for f in bundle["frames"][aid]]
    idxs = [i for i, d in enumerate(days) if d <= day]
    if not idxs:
        return 0, False
    return max(idxs), True


def build_events(bundle, dets, day, cycle, acks):
    events = []
    for a in bundle["assets"]:
        aid = a["id"]
        for idx, fr in enumerate(bundle["frames"][aid]):
            if fr["day"] > day:
                continue
            d = dets[aid][idx]
            if idx == 0:
                events.append(dict(day=fr["day"], aid=aid, name=a["name"], sev="Nominal",
                                   msg="Baseline registered — reference geometry locked.",
                                   conf=1.0, idx=0,
                                   acked=(cycle, aid, 0) in acks))
                continue
            present = [c for c in ("crack", "corrosion", "surface") if d["stats"][c]["area"] >= 30]
            if not present:
                continue
            dom = max(present, key=lambda c: d["stats"][c]["area"] * (120 if c == "crack" else 5 if c == "corrosion" else 2))
            g = d["stats"][dom]["growth"]
            gtxt = "new indication" if g == float("inf") or g is None else f"×{g:.1f} growth"
            prev_sev = dets[aid][idx - 1]["severity"]
            esc = SEV_ORDER.index(d["severity"]) > SEV_ORDER.index(prev_sev)
            msg = (f"{'ESCALATION → ' if esc else ''}{CLASS_LABEL[dom]} — "
                   f"{d['stats'][dom]['pct']:.2f}% of surface, {gtxt}.")
            events.append(dict(day=fr["day"], aid=aid, name=a["name"], sev=d["severity"],
                               msg=msg, conf=d["stats"][dom]["conf"], idx=idx,
                               acked=(cycle, aid, idx) in acks))
    events.sort(key=lambda e: (-e["day"], -SEV_ORDER.index(e["sev"])))
    return events


def fleet_state(bundle, dets, day):
    rows = []
    for a in bundle["assets"]:
        aid = a["id"]
        idx, captured = latest_idx(bundle, aid, day)
        d = dets[aid][idx]
        last_day = bundle["frames"][aid][idx]["day"]
        overdue = max(0.0, day - last_day - STEP_DAYS)
        gmax = 1.0
        for c in ("crack", "corrosion", "surface"):
            g = d["stats"][c]["growth"]
            if g is not None and g != float("inf"):
                gmax = max(gmax, g)
            elif g == float("inf"):
                gmax = max(gmax, 1.6)
        risk = d["burden"] * (0.6 + 0.4 * a["crit"] / 5) * (1 + 0.35 * min(gmax - 1, 2)) + 0.15 * overdue
        rows.append(dict(asset=a, idx=idx, captured=captured, det=d, last_day=last_day,
                         overdue=overdue, risk=float(risk)))
    return rows


def next_capture_day(bundle, day):
    nxt = []
    for a in bundle["assets"]:
        for fr in bundle["frames"][a["id"]]:
            if fr["day"] > day:
                nxt.append(fr["day"])
                break
    return min(nxt) if nxt else None


# ----------------------------------------------------------------------------------
# Report / exports
# ----------------------------------------------------------------------------------
def img_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def build_report(bundle, dets, aid, day, cycle, thr, include_eval, tol) -> str:
    a = next(x for x in bundle["assets"] if x["id"] == aid)
    idx, captured = latest_idx(bundle, aid, day)
    d = dets[aid][idx]
    frames = bundle["frames"][aid]
    al = bundle["aligned"][aid][idx]
    layers = dict(crack=True, corrosion=True, surface=True)
    overlay = make_overlay(al["norm"], d, layers, 0.45)
    heat = make_heatmap(d["diff"], al["valid"], thr)
    rows = ""
    for i, fr in enumerate(frames):
        dd = dets[aid][i]
        cap = "captured" if fr["day"] <= day else "scheduled"
        rows += (f"<tr><td>{fr['day']}</td><td>{sim_date(fr['day'])}</td><td>{cap}</td>"
                 f"<td>{dd['condition']:.1f}</td>"
                 f"<td style='color:{SEV_HEX[dd['severity']]};font-weight:700'>{dd['severity']}</td>"
                 f"<td>{dd['stats']['crack']['pct']:.2f}</td>"
                 f"<td>{dd['stats']['corrosion']['pct']:.2f}</td>"
                 f"<td>{dd['stats']['surface']['pct']:.2f}</td></tr>")
    frows = ""
    for c in ("crack", "corrosion", "surface"):
        s = d["stats"][c]
        if s["area"] < 30:
            continue
        g = s["growth"]
        gt_ = "new" if g == float("inf") or g is None else f"×{g:.2f}"
        frows += (f"<tr><td>{CLASS_LABEL[c]}</td><td>{s['area']}</td><td>{s['pct']:.2f}%</td>"
                  f"<td>{s['conf']:.2f}</td><td>{gt_}</td></tr>")
    if not frows:
        frows = "<tr><td colspan='5'>No significant visible change detected at this inspection.</td></tr>"
    recs = "".join(f"<li>{r}</li>" for r in recommendations(d, a))
    ev_html = ""
    if include_eval:
        ev = compute_eval(bundle, dets, thr, tol)
        ev_html = f"""
        <h2>Controlled evaluation snapshot (synthetic ground truth)</h2>
        <table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Pixel IoU</th><th>Dice</th></tr>
        {''.join(f"<tr><td>{CLASS_LABEL[c]}</td><td>{m['precision']:.3f}</td><td>{m['recall']:.3f}</td><td>{m['f1']:.3f}</td><td>{m['iou']:.3f}</td><td>{m['dice']:.3f}</td></tr>" for c, m in ev['cls'].items())}
        </table>
        <p class='meta'>Image-level accuracy {ev['img_acc']:.3f} · sensitivity {ev['sens']:.3f} · specificity {ev['spec']:.3f} ·
        false-positive rate {ev['fpr']:.3f} · alignment RMSE {ev['align_mean']:.2f}px (mean, vs injected motion) ·
        pipeline runtime {ev['runtime_ms']:.0f} ms/frame · localization tolerance ±{tol}px.</p>"""
    cfg = dict(seed=bundle["seed"], threshold=thr, registration=bundle["reg"],
               photometric_norm=bundle["norm"], cycle=cycle, sim_day=int(day))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Inspection Report — {a['id']}</title>
<style>
body{{font-family:'Segoe UI',Arial,sans-serif;background:#0b1120;color:#dbe6f5;margin:0;padding:34px;}}
.wrap{{max-width:980px;margin:auto;}}
h1{{color:#ff9f1c;font-size:1.5rem;margin-bottom:2px;}} h2{{color:#22d3ee;font-size:1.05rem;margin-top:26px;}}
.meta{{color:#8fa2bd;font-size:.82rem;line-height:1.6;}}
table{{border-collapse:collapse;width:100%;font-size:.82rem;margin-top:8px;}}
th,td{{border:1px solid #2a3a58;padding:6px 9px;text-align:left;}} th{{background:#131c30;color:#a5f3fc;}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:10px;}}
.grid figure{{margin:0;}} .grid img{{width:100%;border-radius:10px;border:1px solid #2a3a58;}}
figcaption{{font-size:.74rem;color:#8fa2bd;margin-top:4px;}}
.badge{{display:inline-block;padding:4px 14px;border-radius:999px;font-weight:700;
  color:{SEV_HEX[d['severity']]};border:1px solid {SEV_HEX[d['severity']]}66;background:{SEV_HEX[d['severity']]}18;}}
.bar{{height:14px;border-radius:8px;background:#131c30;overflow:hidden;margin:8px 0;}}
.bar>div{{height:100%;width:{d['condition']:.0f}%;background:linear-gradient(90deg,#ff9f1c,#fbbf24);}}
.note{{border:1px solid #38bdf855;background:#38bdf812;padding:12px 16px;border-radius:10px;font-size:.8rem;color:#bae6fd;}}
ul li{{margin:7px 0;font-size:.86rem;line-height:1.5;}}
code{{font-family:Consolas,monospace;font-size:.74rem;color:#a5f3fc;}}
</style></head><body><div class="wrap">
<h1>ASSETSENTRY VISION — Inspection Report</h1>
<p class="meta">Generated {datetime.now().strftime('%d %b %Y %H:%M')} · Simulation cycle {cycle}, day {int(day)} ({sim_date(day)})<br>
Asset <b>{a['name']}</b> · {a['site']} · Criticality {a['crit']}/5 · Inspection #{idx} (day {frames[idx]['day']})</p>
<span class="badge">{d['severity'].upper()}</span>
<p class="meta">Condition index</p><div class="bar"><div></div></div>
<p><b>{d['condition']:.1f} / 100</b> · visual defect burden {d['burden']:.1f}</p>
<h2>Evidence imagery</h2>
<div class="grid">
<figure><img src="data:image/png;base64,{img_b64(frames[0]['img'])}"><figcaption>Baseline — day {frames[0]['day']} (reference geometry)</figcaption></figure>
<figure><img src="data:image/png;base64,{img_b64(al['norm'])}"><figcaption>Current — day {frames[idx]['day']} (registered + photometrically normalized)</figcaption></figure>
<figure><img src="data:image/png;base64,{img_b64(overlay)}"><figcaption>Detection evidence overlay — magenta: crack · amber: corrosion · cyan: surface change</figcaption></figure>
<figure><img src="data:image/png;base64,{img_b64(heat)}"><figcaption>Change intensity heatmap (Δ vs baseline)</figcaption></figure>
</div>
<h2>Findings at this inspection</h2>
<table><tr><th>Visual finding</th><th>Area (px)</th><th>% surface</th><th>Confidence</th><th>Growth</th></tr>{frows}</table>
<p class="meta">Registration: Δx {d['reg']['dx']:.1f}px, Δy {d['reg']['dy']:.1f}px, θ {d['reg']['deg']:.2f}° ·
method {d['reg']['method']} · ECC correlation {d['reg']['cc']:.3f}</p>
<h2>Condition history</h2>
<table><tr><th>Day</th><th>Date</th><th>Status</th><th>Condition</th><th>Severity</th><th>Crack %</th><th>Corrosion %</th><th>Surface %</th></tr>{rows}</table>
<h2>Maintenance review recommendations</h2><ul>{recs}</ul>
{ev_html}
<h2>Reproducibility</h2><p><code>{json.dumps(cfg)}</code></p>
<div class="note"><b>Governance note.</b> This report presents automated <i>visual observations</i> from image comparison.
It is <b>not an engineering diagnosis</b>. Findings must be reviewed by qualified personnel; structural, mechanical or
safety decisions require physical inspection and applicable standards. Imagery in this demo is synthetically generated
for controlled evaluation; all processing runs locally.</div>
</div></body></html>"""


def findings_csv(bundle, dets, day, cycle, acks) -> bytes:
    rows = []
    for a in bundle["assets"]:
        aid = a["id"]
        for idx, fr in enumerate(bundle["frames"][aid]):
            d = dets[aid][idx]
            for c in ("crack", "corrosion", "surface"):
                s = d["stats"][c]
                if s["area"] < 30:
                    continue
                g = s["growth"]
                rows.append(dict(asset_id=aid, asset=a["name"], site=a["site"], day=fr["day"],
                                 date=sim_date(fr["day"]), captured=fr["day"] <= day,
                                 finding=c, area_px=s["area"], pct_surface=round(s["pct"], 3),
                                 confidence=round(s["conf"], 3),
                                 growth=("new" if g == float("inf") or g is None else round(g, 3)),
                                 severity=d["severity"], condition=round(d["condition"], 1),
                                 acknowledged=(cycle, aid, idx) in acks))
    return pd.DataFrame(rows).to_csv(index=False).encode()


def config_json(bundle, thr, day, cycle) -> bytes:
    cfg = dict(platform="AssetSentry Vision (single-file Streamlit)",
               generated=datetime.now().isoformat(timespec="seconds"),
               python=platform.python_version(), os=platform.system(),
               seed=bundle["seed"], change_threshold=THR,
               registration_enabled=bundle["reg"], photometric_norm_enabled=bundle["norm"],
               image_size=[W, H], inspections_per_asset=N_FRAMES, step_days=STEP_DAYS,
               sim_day=int(day), cycle=cycle,
               assets=[dict(id=a["id"], kind=a["kind"], criticality=a["crit"], offset=a["off"])
                       for a in bundle["assets"]],
               note="Deterministic: same seed + parameters reproduce identical imagery, detections and metrics.")
    return json.dumps(cfg, indent=2).encode()


# ----------------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------------
DEFAULTS = dict(seed=1407, playing=True, speed=1.0, sens=12, opac=0.45,
                lay_crack=True, lay_corr=True, lay_surf=True, reg_on=True, norm_on=True,
                demo_mode="Cinematic", live_view="Evidence overlay", focus="P-104",
                nav="🔴 Live Simulation", sim_day=80.0, cycle=1, last_tick=0.0,
                acks=set(), pins=set(), custom=[], saved_views={}, undo=None,
                wb_a=0, wb_b=None, wb_view="Wipe comparator", wipe=50, blend=50,
                fleet_search="", fleet_sev=[], fleet_site="All sites",
                fleet_sort="Risk (high → low)", tol=2, memo={}, memo_eval={},
                prev_focus="P-104", custom_counter=0, report_incl_eval=True,
                sel_gen=0, pending_view=None)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v.copy() if isinstance(v, (set, dict, list)) else v

# ----------------------------------------------------------------------------------
# Sidebar — permanent control deck
# ----------------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="eyebrow">Control Deck</div>'
                '<div class="brandname">ASSET<em>SENTRY</em> VISION</div>'
                '<div class="tagline">See deterioration before failure.</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div class="eyebrow">Simulation</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        if st.button("⏸ Pause" if st.session_state.playing else "▶ Resume",
                     use_container_width=True, type="primary", key="btn_play"):
            st.session_state.playing = not st.session_state.playing
            st.rerun()
    with c2:
        if st.button("⏭ Step +3d", use_container_width=True, key="btn_step"):
            st.session_state.sim_day = (st.session_state.sim_day + DAYS_PER_TICK) % YEAR_DAYS
            st.toast(f"Advanced to day {int(st.session_state.sim_day)}", icon="⏭")
    st.selectbox("Speed", [0.5, 1.0, 2.0, 4.0], key="speed",
                 format_func=lambda s: f"{s:g}×  ({BASE_TICK_S / s:.1f}s / tick)")
    if st.button("↺ Reset simulation", use_container_width=True, key="btn_reset"):
        st.session_state.undo = dict(type="reset",
                                     payload=(st.session_state.sim_day, st.session_state.cycle,
                                              set(st.session_state.acks)))
        st.session_state.sim_day = 80.0
        st.session_state.cycle = 1
        st.session_state.acks = set()
        st.toast("Simulation reset to day 80. Undo available.", icon="↺")
    if st.session_state.undo and st.session_state.undo["type"] == "reset":
        if st.button("↩ Undo reset", use_container_width=True, key="btn_undo_reset"):
            d, c, ak = st.session_state.undo["payload"]
            st.session_state.sim_day, st.session_state.cycle, st.session_state.acks = d, c, ak
            st.session_state.undo = None
            st.toast("Reset undone.", icon="↩")

    st.divider()
    st.markdown('<div class="eyebrow">Focus</div>', unsafe_allow_html=True)
    cat = get_catalog()
    ids = [a["id"] for a in cat]
    if st.session_state.focus not in ids:
        st.session_state.focus = ids[0]
    st.selectbox("Asset focus", ids, key="focus",
                 format_func=lambda i: next(a["name"] for a in cat if a["id"] == i))
    st.radio("Demo mode", ["Cinematic", "Technical"], key="demo_mode", horizontal=True)

    st.divider()
    st.markdown('<div class="eyebrow">Vision pipeline</div>', unsafe_allow_html=True)
    st.slider("Change sensitivity (Δ intensity threshold)", 6, 24, key="sens",
              help="Lower = more sensitive. Applied live to every detection.")
    st.toggle("Image registration (phase + ECC)", key="reg_on")
    st.toggle("Photometric normalization", key="norm_on")
    st.caption("Toggles recalibrate the fleet bundle (~2 s). Sensitivity is instant.")

    st.divider()
    st.markdown('<div class="eyebrow">Evidence display</div>', unsafe_allow_html=True)
    st.slider("Overlay opacity", 0.15, 0.85, key="opac")
    st.toggle("Crack layer", key="lay_crack")
    st.toggle("Corrosion layer", key="lay_corr")
    st.toggle("Surface-change layer", key="lay_surf")
    st.selectbox("Live evidence view", ["Evidence overlay", "Wipe comparator", "Diff heatmap"],
                 key="live_view")

    st.divider()
    st.markdown('<div class="eyebrow">Reproducibility</div>', unsafe_allow_html=True)
    st.number_input("Random seed", 0, 999999, key="seed", step=1)
    if st.button("🎲 Randomize seed", use_container_width=True, key="btn_seed"):
        st.session_state.seed = int(np.random.default_rng().integers(0, 999999))
        st.session_state.sim_day = 80.0
        st.session_state.cycle = 1
        st.session_state.acks = set()
        st.rerun()
    st.caption("Same seed + settings ⇒ identical imagery, detections and metrics.")
    st.divider()
    st.markdown('<div class="small-note">🔒 All imagery is synthetic and generated locally. '
                'No API keys, no network calls, no data leaves this machine.<br><br>'
                '⚠️ Visual observations only — not engineering diagnoses.</div>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------------
# Build fleet bundle + detections
# ----------------------------------------------------------------------------------
with st.spinner("⚙️ Rendering synthetic fleet & calibrating vision pipeline…"):
    bundle = get_bundle(int(st.session_state.seed), bool(st.session_state.reg_on),
                        bool(st.session_state.norm_on), _custom_key())
    dets = get_detections(bundle, float(st.session_state.sens))

if st.session_state.prev_focus != st.session_state.focus:
    st.session_state.prev_focus = st.session_state.focus
    st.session_state.wb_a = 0
    st.session_state.wb_b = None
    st.session_state.pop("wb_a_sel", None)
    st.session_state.pop("wb_b_sel", None)

LAYERS = dict(crack=st.session_state.lay_crack, corrosion=st.session_state.lay_corr,
              surface=st.session_state.lay_surf)
THR = float(st.session_state.sens)


def legend_html():
    return ('<div class="legend">'
            f'<span>{class_chip("crack")}</span><span>{class_chip("corrosion")}</span>'
            f'<span>{class_chip("surface")}</span>'
            '<span style="padding-top:4px;">magenta = crack · amber = corrosion · cyan = surface</span></div>')


# ----------------------------------------------------------------------------------
# Section renderers
# ----------------------------------------------------------------------------------
def render_live():
    ss = st.session_state
    aid = ss.focus
    a = next(x for x in bundle["assets"] if x["id"] == aid)
    idx, captured = latest_idx(bundle, aid, ss.sim_day)
    d = dets[aid][idx]
    fr = bundle["frames"][aid][idx]
    al = bundle["aligned"][aid][idx]
    prev_d = dets[aid][idx - 1] if idx > 0 else None

    if ss.demo_mode == "Cinematic":
        sev = d["severity"]
        story = {
            "Nominal": f"Routine watch. {a['name']} looks consistent with its baseline — the system keeps verifying every {STEP_DAYS} days so nothing drifts unnoticed.",
            "Watch": f"A first subtle indication has appeared on {a['name']}. Dana Reyes, Facilities Manager at {a['site'].split(' — ')[0]}, gets an early flag — weeks before the next scheduled walk-down.",
            "Moderate": f"The indication on {a['name']} is now clearly measurable and growing between inspections. Dana opens the evidence overlay: the change is localized, dated, and quantified — not a gut feeling.",
            "High": f"Developing defect confirmed on {a['name']}. The trend line bends downward and the platform recommends pulling the inspection forward. Dana exports the evidence pack for the maintenance contractor.",
            "Critical": f"Escalation on {a['name']}: visible deterioration has reached the critical band. Dana convenes engineering review with a full image history — the developing defect was caught between scheduled inspections, exactly as designed.",
        }[sev]
        st.markdown(f'<div class="story-card"><div class="story-title">🎬 Cinematic feed — {a["name"]} '
                    f'· Day {int(ss.sim_day)} · {sim_date(ss.sim_day)}</div>'
                    f'<div class="story-body">{story}</div></div>', unsafe_allow_html=True)
    else:
        r = d["reg"]
        stages = [
            ("1 · REGISTER", f"{r['method']}<br>Δx {r['dx']:+.1f}px · Δy {r['dy']:+.1f}px · θ {r['deg']:+.2f}°"),
            ("2 · NORMALIZE", f"{'percentile match ON' if bundle['norm'] else 'OFF'}<br>ECC corr {r['cc']:.3f}"),
            ("3 · Δ SEGMENT", f"threshold {THR:.0f} Δ-intensity<br>valid px {int(al['valid'].sum()):,}"),
            ("4 · CLASSIFY", f"crack {d['stats']['crack']['area']}px · corr {d['stats']['corrosion']['area']}px<br>surface {d['stats']['surface']['area']}px"),
            ("5 · SCORE", f"{d['severity']} · burden {d['burden']:.1f}<br>{d['ms']:.0f} ms/frame"),
        ]
        cols = st.columns(5)
        for col, (t, b) in zip(cols, stages):
            with col:
                st.markdown(f'<div class="stage-chip"><b>{t}</b>{b}</div>', unsafe_allow_html=True)
        if not bundle["reg"]:
            st.warning("Registration is OFF — camera motion between inspections will appear as false change. Toggle it on in the control deck.")

    left, right = st.columns([1.55, 1.0], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown(f'<div class="eyebrow">Live inspection · #{idx} · day {fr["day"]}</div>'
                        f'<div style="display:flex;gap:10px;align-items:center;margin-bottom:6px;">'
                        f'<span style="font-weight:700;font-size:1.05rem;">{a["name"]}</span>{sev_chip(d["severity"])}</div>',
                        unsafe_allow_html=True)
            if not captured:
                st.info(f"Awaiting baseline capture — scheduled for day {fr['day']}. Showing reference scene.")
            if ss.live_view == "Evidence overlay":
                st.image(make_overlay(al["norm"], d, LAYERS, ss.opac),
                         caption=f"Registered current frame + detection evidence (inspection #{idx})",
                         use_container_width=True)
            elif ss.live_view == "Wipe comparator":
                pos = st.slider("◀ Wipe ▶  (drag to reveal change)", 2, 98, key="live_wipe")
                st.image(make_wipe(bundle["frames"][aid][0]["img"], al["norm"], pos),
                         caption="Left: current inspection · Right: baseline", use_container_width=True)
            else:
                st.image(make_heatmap(d["diff"], al["valid"], THR),
                         caption=f"Change intensity vs baseline (threshold {THR:.0f})",
                         use_container_width=True)
            st.markdown(legend_html(), unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                st.image(bundle["frames"][aid][0]["img"], caption=f"Baseline · day {bundle['frames'][aid][0]['day']}",
                         use_container_width=True)
            with b2:
                st.image(fr["img"], caption=f"Raw capture · day {fr['day']} (camera motion + lighting jitter)",
                         use_container_width=True)

    with right:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Condition index</div>', unsafe_allow_html=True)
            delta = (d["condition"] - prev_d["condition"]) if prev_d else None
            if HAS_PLOTLY:
                st.plotly_chart(gauge_fig(d["condition"], delta), use_container_width=True,
                                config={"displayModeBar": False}, key="live_gauge")
            else:
                st.metric("Condition index", f"{d['condition']:.1f}",
                          delta=f"{delta:+.1f}" if delta is not None else None)
            m1, m2, m3 = st.columns(3)
            for col, cls in zip((m1, m2, m3), ("crack", "corrosion", "surface")):
                s = d["stats"][cls]
                g = s["growth"]
                gtxt = "—" if g is None else ("new" if g == float("inf") else f"×{g:.1f}")
                col.metric(cls.capitalize(), f"{s['pct']:.2f}%", delta=f"conf {s['conf']:.2f}" if s["area"] else None,
                           delta_color="off", help=f"Growth vs previous inspection: {gtxt}")
            nxt = next_capture_day(bundle, ss.sim_day)
            st.caption(f"Next fleet capture: day {nxt} ({sim_date(nxt)})" if nxt is not None
                       else "All inspections captured this cycle — restarts at day 360.")

    days = [f["day"] for f in bundle["frames"][aid]]
    cond = [x["condition"] for x in dets[aid]]
    sevs = [x["severity"] for x in dets[aid]]
    series = {c: [x["stats"][c]["pct"] for x in dets[aid]] for c in ("crack", "corrosion", "surface")}
    tcol, gcol = st.columns([1.4, 1.0], gap="medium")
    with tcol:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Asset condition timeline</div>', unsafe_allow_html=True)
            if HAS_PLOTLY:
                st.plotly_chart(timeline_fig(days, cond, sevs, ss.sim_day, idx),
                                use_container_width=True, config={"displayModeBar": False}, key="live_timeline")
            else:
                st.line_chart(pd.DataFrame({"condition": cond[:idx + 1]}, index=days[:idx + 1]))
    with gcol:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Defect burden growth</div>', unsafe_allow_html=True)
            if HAS_PLOTLY:
                st.plotly_chart(growth_fig(days, series, idx), use_container_width=True,
                                config={"displayModeBar": False}, key="live_growth")
            else:
                st.area_chart(pd.DataFrame({c: series[c][:idx + 1] for c in series}, index=days[:idx + 1]))

    with st.container(border=True):
        st.markdown('<div class="eyebrow">Fleet event feed — findings as they emerge</div>', unsafe_allow_html=True)
        events = build_events(bundle, dets, ss.sim_day, ss.cycle, ss.acks)
        if not events:
            st.info("No events yet — baselines are being captured.")
        for e in events[:12]:
            c = SEV_HEX[e["sev"]]
            ack = ' <span class="event-meta">✓ acknowledged</span>' if e["acked"] else ""
            st.markdown(
                f'<div class="event-row{" acked" if e["acked"] else ""}">'
                f'<span class="event-day">DAY {e["day"]:03d}</span>'
                f'<span class="dot" style="background:{c};margin-top:6px;"></span>'
                f'<div><div class="event-msg"><b>{e["name"]}</b> — {e["msg"]}{ack}</div>'
                f'<div class="event-meta">{sim_date(e["day"])} · severity {e["sev"]} · confidence {e["conf"]:.2f}</div></div></div>',
                unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="eyebrow">Maintenance review recommendations</div>', unsafe_allow_html=True)
        for r in recommendations(d, a):
            st.markdown(f"- {r}")


def render_workbench():
    ss = st.session_state
    aid = ss.focus
    a = next(x for x in bundle["assets"] if x["id"] == aid)
    frames = bundle["frames"][aid]
    st.markdown(f'<div class="eyebrow">Inspection workbench</div>'
                f'<div class="brandname" style="font-size:1.15rem;">{a["name"]} '
                f'<span class="tagline">· {a["site"]} · criticality {a["crit"]}/5</span></div>',
                unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="eyebrow">Asset image history — click A / B to compare any two inspections</div>',
                    unsafe_allow_html=True)
        for row in range(2):
            cols = st.columns(5)
            for j, col in enumerate(cols):
                i = row * 5 + j
                fr = frames[i]
                dd = dets[aid][i]
                thumb = cv2.resize(bundle["aligned"][aid][i]["norm"], (150, 105))
                with col:
                    st.image(thumb, use_container_width=True)
                    st.markdown(f'<div class="event-meta">DAY {fr["day"]:03d} · {sev_chip(dd["severity"])}</div>',
                                unsafe_allow_html=True)
                    ca, cb = st.columns(2)
                    if ca.button("A", key=f"hist_a_{i}", use_container_width=True):
                        ss.wb_a = i
                        ss.wb_a_sel = i
                        st.rerun()
                    if cb.button("B", key=f"hist_b_{i}", use_container_width=True):
                        ss.wb_b = i
                        ss.wb_b_sel = i
                        st.rerun()

    latest, _ = latest_idx(bundle, aid, ss.sim_day)
    b_default = ss.wb_b if ss.wb_b is not None else latest
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        a_idx = st.selectbox("Baseline (A)", list(range(N_FRAMES)), index=int(ss.wb_a),
                             format_func=lambda i: f"Day {frames[i]['day']:03d} — insp #{i}", key="wb_a_sel")
        ss.wb_a = a_idx
    with c2:
        b_idx = st.selectbox("Current (B)", list(range(N_FRAMES)), index=int(b_default),
                             format_func=lambda i: f"Day {frames[i]['day']:03d} — insp #{i}", key="wb_b_sel")
        ss.wb_b = b_idx
    with c3:
        view = st.radio("Comparison mode", ["Wipe comparator", "Side-by-side", "Alpha blend",
                                            "Diff heatmap", "Evidence overlay"], key="wb_view")
    if a_idx == b_idx:
        st.info("Select two different inspections to run the comparison pipeline.")
        return
    if b_idx < a_idx:
        a_idx, b_idx = b_idx, a_idx
        st.caption("Frames auto-ordered: older inspection is A.")

    pair = analyze_pair(bundle, aid, a_idx, b_idx, THR, dets)
    before, after = frames[a_idx]["img"], pair["norm"]

    left, right = st.columns([1.6, 1.0], gap="medium")
    with left:
        with st.container(border=True):
            st.markdown(legend_html(), unsafe_allow_html=True)
            if view == "Wipe comparator":
                pos = st.slider("◀ Wipe ▶  (drag to reveal change)", 2, 98, key="wipe")
                st.image(make_wipe(before, after, pos), use_container_width=True,
                         caption=f"A: day {frames[a_idx]['day']}  →  B: day {frames[b_idx]['day']} (registered)")
            elif view == "Side-by-side":
                cc1, cc2 = st.columns(2)
                cc1.image(before, caption=f"A · day {frames[a_idx]['day']}", use_container_width=True)
                cc2.image(after, caption=f"B · day {frames[b_idx]['day']} (registered)", use_container_width=True)
            elif view == "Alpha blend":
                al = st.slider("Blend A → B", 0, 100, key="blend")
                st.image(make_blend(before, after, al), use_container_width=True,
                         caption=f"{al}% current inspection blended over baseline")
            elif view == "Diff heatmap":
                st.image(make_heatmap(pair["diff"], pair["valid"], THR), use_container_width=True,
                         caption=f"Change intensity Δ (navy → cyan → amber → red), threshold {THR:.0f}")
            else:
                st.image(make_overlay(after, pair, LAYERS, ss.opac), use_container_width=True,
                         caption="Detection evidence overlay on registered current frame")
    with right:
        with st.container(border=True):
            r = pair["reg"]
            jit = frames[b_idx]["jit"]
            st.markdown('<div class="eyebrow">Registration telemetry</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="kpi-html" style="font-size:.80rem;line-height:1.9;">'
                f'method <b>{r["method"]}</b><br>'
                f'estimated Δx <b>{r["dx"]:+.2f}px</b> · Δy <b>{r["dy"]:+.2f}px</b> · θ <b>{r["deg"]:+.2f}°</b><br>'
                f'injected camera motion <span style="color:#8fa2bd">(ground truth)</span>: '
                f'Δx {jit["tx"]:+.1f}px · Δy {jit["ty"]:+.1f}px · θ {jit["deg"]:+.1f}°<br>'
                f'ECC correlation <b>{r["cc"]:.4f}</b> · corner RMSE <b>{r["rmse"]:.2f}px</b><br>'
                f'lighting jitter: brightness ×{jit["bright"]:.2f} · γ {jit["gamma"]:.2f} '
                f'{"→ normalized" if bundle["norm"] else "(normalization OFF)"}<br>'
                f'pipeline runtime <b>{pair["ms"]:.0f} ms</b></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f'<div class="eyebrow">Findings · A→B</div>'
                        f'<div style="margin-bottom:6px;">{sev_chip(pair["severity"])} '
                        f'<span class="event-meta">condition {pair["condition"]:.1f} · burden {pair["burden"]:.1f}</span></div>',
                        unsafe_allow_html=True)
            rows = []
            for c in ("crack", "corrosion", "surface"):
                s = pair["stats"][c]
                if s["area"] < 30:
                    continue
                g = s["growth"]
                rows.append(dict(Finding=CLASS_LABEL[c], **{"Area px": s["area"], "% surface": round(s["pct"], 2),
                                 "Confidence": round(s["conf"], 2),
                                 "Growth": "new" if g == float("inf") or g is None else f"×{g:.2f}"}))
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            else:
                st.success("No significant visible change between these inspections.")

    crops = evidence_crops(pair, after)
    if crops:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Evidence crops — zoomed detections</div>', unsafe_allow_html=True)
            cols = st.columns(len(crops))
            for col, (cls, crop) in zip(cols, crops):
                col.image(crop, use_container_width=True)
    with st.container(border=True):
        st.markdown('<div class="eyebrow">Maintenance review recommendations</div>', unsafe_allow_html=True)
        for r in recommendations(pair, a):
            st.markdown(f"- {r}")
    with st.expander("🔬 Visual observation vs engineering diagnosis"):
        st.markdown(
            "The pipeline reports **what is visible in the imagery**: new dark linear features, rust-hued regions, "
            "and photometric surface change — with pixel areas, growth ratios and heuristic confidence calibrated "
            "on the controlled synthetic suite. It does **not** infer crack depth, structural capacity, wall "
            "thickness loss, or remaining life. Those require physical inspection, NDT and qualified engineering "
            "judgement. Treat every flag as a *review trigger*, never a verdict.")
    with st.expander("🖼 Bring your own images (processed locally, never uploaded anywhere)"):
        u1, u2 = st.columns(2)
        f1 = u1.file_uploader("Before image", type=["png", "jpg", "jpeg", "bmp", "webp"], key="up_a")
        f2 = u2.file_uploader("After image", type=["png", "jpg", "jpeg", "bmp", "webp"], key="up_b")
        if f1 and f2:
            def _load(fb):
                arr = cv2.imdecode(np.frombuffer(fb.getvalue(), np.uint8), cv2.IMREAD_COLOR)
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                return cv2.resize(arr, (W, H))
            ia, ib = _load(f1), _load(f2)
            try:
                al = align_and_match(ia, ib, bundle["reg"], bundle["norm"])
                dd = detect_changes(ia, al["norm"], al["valid"], THR, None)
                st.markdown(legend_html(), unsafe_allow_html=True)
                v1, v2, v3 = st.columns(3)
                v1.image(ia, caption="Before", use_container_width=True)
                v2.image(make_overlay(al["norm"], dd, LAYERS, ss.opac), caption="After + evidence",
                         use_container_width=True)
                v3.image(make_heatmap(dd["diff"], al["valid"], THR), caption="Δ heatmap",
                         use_container_width=True)
                st.info(f"Registered Δx {al['reg']['dx']:+.1f}px · Δy {al['reg']['dy']:+.1f}px · θ {al['reg']['deg']:+.2f}° · "
                        f"severity {dd['severity']} · condition {dd['condition']:.1f}. "
                        "No ground truth exists for uploaded pairs, so accuracy metrics are not reported.")
            except Exception as ex:
                st.warning(f"Could not fully process this pair ({ex}). Showing raw comparison.")
                v1, v2 = st.columns(2)
                v1.image(ia, caption="Before", use_container_width=True)
                v2.image(ib, caption="After", use_container_width=True)
        else:
            st.caption("Upload a before/after pair of the same asset to run the identical registration → "
                       "normalization → detection pipeline on your own imagery.")


def render_fleet():
    ss = st.session_state
    if ss.pending_view:
        v = ss.pending_view
        ss.fleet_search, ss.fleet_sev, ss.fleet_site, ss.fleet_sort = \
            v["search"], list(v["sev"]), v["site"], v["sort"]
        ss.pending_view = None
        st.toast("Saved view applied.", icon="📂")

    rows = fleet_state(bundle, dets, ss.sim_day)
    st.markdown('<div class="eyebrow">Fleet condition & inspection priorities</div>', unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.0, 1.0])
    with f1:
        st.text_input("Search assets / sites", key="fleet_search", placeholder="e.g. pump, tank, North…")
    with f2:
        st.multiselect("Severity filter", SEV_ORDER, key="fleet_sev")
    with f3:
        sites = ["All sites"] + sorted({a["site"].split(" — ")[0] for a in bundle["assets"]})
        st.selectbox("Site", sites, key="fleet_site")
    with f4:
        st.selectbox("Sort by", ["Risk (high → low)", "Condition (low → high)", "Name (A → Z)"],
                     key="fleet_sort")

    sv1, sv2, sv3 = st.columns([1.2, 1.2, 0.8])
    with sv1:
        st.text_input("Save current view as", key="view_name", placeholder="e.g. North Plant critical")
    with sv2:
        names = list(ss.saved_views.keys())
        pick = st.selectbox("Saved views", ["—"] + names, key="saved_pick")
    with sv3:
        b1, b2 = st.columns(2)
        if b1.button("💾 Save", use_container_width=True, key="btn_save_view"):
            if ss.view_name.strip():
                ss.saved_views[ss.view_name.strip()] = dict(
                    search=ss.fleet_search, sev=list(ss.fleet_sev), site=ss.fleet_site, sort=ss.fleet_sort)
                st.toast(f"View “{ss.view_name.strip()}” saved.", icon="💾")
            else:
                st.toast("Name the view first.", icon="✏️")
        if b2.button("Apply", use_container_width=True, key="btn_apply_view"):
            if pick != "—" and pick in ss.saved_views:
                ss.pending_view = ss.saved_views[pick]
                st.rerun(scope="app")

    q = ss.fleet_search.lower().strip()
    def keep(r):
        a = r["asset"]
        if q and q not in (a["name"] + a["site"] + a["id"]).lower():
            return False
        if ss.fleet_sev and r["det"]["severity"] not in ss.fleet_sev:
            return False
        if ss.fleet_site != "All sites" and not a["site"].startswith(ss.fleet_site):
            return False
        return True
    rows = [r for r in rows if keep(r)]
    if ss.fleet_sort == "Risk (high → low)":
        rows.sort(key=lambda r: -r["risk"])
    elif ss.fleet_sort == "Condition (low → high)":
        rows.sort(key=lambda r: r["det"]["condition"])
    else:
        rows.sort(key=lambda r: r["asset"]["name"])
    rows.sort(key=lambda r: 0 if r["asset"]["id"] in ss.pins else 1)

    st.markdown("#### 🗂 Inspection priority queue")
    if not rows:
        st.info("No assets match the current filters.")
    sel_key = "bulk_sel"
    if sel_key not in ss:
        ss[sel_key] = set()
    gen = ss.sel_gen
    hdr = st.columns([0.4, 0.5, 2.0, 1.0, 0.9, 0.9, 2.4, 1.6])
    for col, t in zip(hdr, ["", "Rank", "Asset", "Severity", "Condition", "Risk", "Recommended action", "Review"]):
        col.markdown(f'<div class="event-meta">{t.upper()}</div>', unsafe_allow_html=True)
    for rank, r in enumerate(rows, 1):
        a, d = r["asset"], r["det"]
        aid = a["id"]
        acked = (ss.cycle, aid, r["idx"]) in ss.acks
        action = ("Pull forward ≤7d + engineering review" if d["severity"] == "Critical"
                  else "Assess ≤14d, shorten cadence" if d["severity"] == "High"
                  else "Next window + 14d captures" if d["severity"] == "Moderate"
                  else "Monitor trend" if d["severity"] == "Watch" else "Routine cadence")
        cols = st.columns([0.4, 0.5, 2.0, 1.0, 0.9, 0.9, 2.4, 1.6])
        with cols[0]:
            if st.checkbox("select", key=f"sel_{aid}_{gen}", label_visibility="collapsed",
                           value=aid in ss[sel_key]):
                ss[sel_key].add(aid)
            else:
                ss[sel_key].discard(aid)
        pin = "📌 " if aid in ss.pins else ""
        cols[1].markdown(f"**{pin}{rank}**")
        cols[2].markdown(f"**{a['name']}**  \n<span class='event-meta'>{a['site']} · crit {a['crit']}/5 · "
                         f"last capture day {int(r['last_day'])}</span>", unsafe_allow_html=True)
        cols[3].markdown(sev_chip(d["severity"]), unsafe_allow_html=True)
        cols[4].markdown(f"**{d['condition']:.1f}**")
        cols[5].markdown(f"**{r['risk']:.1f}**")
        cols[6].markdown(f"<span class='event-meta'>{action}</span>", unsafe_allow_html=True)
        with cols[7]:
            ba, bp = st.columns(2)
            if acked:
                if ba.button("↩", key=f"unack_{aid}", help="Undo acknowledgement", use_container_width=True):
                    ss.acks.discard((ss.cycle, aid, r["idx"]))
                    st.toast(f"Acknowledgement removed for {aid}.", icon="↩")
            else:
                if ba.button("✓", key=f"ack_{aid}", help="Acknowledge latest finding", use_container_width=True):
                    ss.acks.add((ss.cycle, aid, r["idx"]))
                    ss.undo = dict(type="ack", payload=(ss.cycle, aid, r["idx"]))
                    st.toast(f"{aid} finding acknowledged — review logged.", icon="✅")
            if bp.button("📌", key=f"pin_{aid}", help="Pin to top", use_container_width=True):
                ss.pins.symmetric_difference_update({aid})

    bcol1, bcol2, _ = st.columns([1.2, 1.2, 2.4])
    if bcol1.button(f"✓ Acknowledge selected ({len(ss[sel_key])})", use_container_width=True, key="btn_bulk"):
        n = 0
        for r in rows:
            if r["asset"]["id"] in ss[sel_key]:
                ss.acks.add((ss.cycle, r["asset"]["id"], r["idx"]))
                n += 1
        ss[sel_key] = set()
        ss.sel_gen += 1
        st.toast(f"{n} finding(s) acknowledged.", icon="✅")
    if ss.undo and ss.undo["type"] == "ack":
        if bcol2.button("↩ Undo last ack", use_container_width=True, key="btn_undo_ack"):
            ss.acks.discard(ss.undo["payload"])
            ss.undo = None
            st.toast("Acknowledgement undone.", icon="↩")

    st.markdown("#### 🏭 Asset condition cards")
    grid = st.columns(3)
    for i, r in enumerate(rows):
        a, d = r["asset"], r["det"]
        aid = a["id"]
        with grid[i % 3]:
            with st.container(border=True):
                st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                            f'<b>{a["name"]}</b>{sev_chip(d["severity"])}</div>'
                            f'<div class="event-meta">{a["site"]} · criticality {a["crit"]}/5</div>',
                            unsafe_allow_html=True)
                thumb = cv2.resize(make_overlay(bundle["aligned"][aid][r["idx"]]["norm"], d, LAYERS, 0.4),
                                   (320, 224))
                st.image(thumb, use_container_width=True)
                hist = [x["condition"] for x in dets[aid][:r["idx"] + 1]]
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:12px;">{spark_svg(hist, SEV_HEX[d["severity"]])}'
                    f'<div><div style="font-size:1.4rem;font-weight:700;">{d["condition"]:.1f}</div>'
                    f'<div class="event-meta">condition · risk {r["risk"]:.1f}</div></div></div>',
                    unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                if c1.button("🔍 Inspect", key=f"insp_{aid}", use_container_width=True):
                    ss.focus = aid
                    ss.nav = "🔍 Inspection Workbench"
                    st.rerun(scope="app")
                if aid.startswith("U-"):
                    if c2.button("🗑 Delete", key=f"del_{aid}", use_container_width=True):
                        ss.undo = dict(type="delete_asset", payload=[x for x in ss.custom if x["id"] == aid])
                        ss.custom = [x for x in ss.custom if x["id"] != aid]
                        st.toast(f"{aid} deleted — undo available below.", icon="🗑")
                        st.rerun(scope="app")
                    with st.expander("✏️ Edit criticality"):
                        nc = st.slider("Criticality", 1, 5, int(a["crit"]), key=f"crit_{aid}")
                        if st.button("Apply", key=f"crit_apply_{aid}", use_container_width=True):
                            for x in ss.custom:
                                if x["id"] == aid:
                                    x["crit"] = nc
                            st.toast(f"{aid} criticality updated.", icon="✏️")
                            st.rerun(scope="app")
    if ss.undo and ss.undo["type"] == "delete_asset":
        if st.button("↩ Undo asset deletion", key="btn_undo_del"):
            ss.custom.extend(ss.undo["payload"])
            ss.undo = None
            st.toast("Asset restored.", icon="↩")
            st.rerun(scope="app")

    with st.expander("➕ Register a new asset (procedurally generated history)"):
        with st.form("reg_asset", clear_on_submit=True):
            n1, n2 = st.columns(2)
            name = n1.text_input("Asset name", placeholder="e.g. Chiller Unit CH-2")
            kind = n2.selectbox("Asset type", ["pump", "tank", "beam", "pipes", "ahu", "conveyor"])
            n3, n4, n5 = st.columns(3)
            site = n3.text_input("Site", value="North Plant — Utility Hall")
            crit = n4.slider("Criticality", 1, 5, 3)
            off = n5.slider("Baseline day offset", 0, 30, 9)
            if st.form_submit_button("Register asset", use_container_width=True):
                if not name.strip():
                    st.toast("Give the asset a name.", icon="✏️")
                else:
                    ss.custom_counter += 1
                    aid = f"U-{ss.custom_counter:02d}"
                    ss.custom.append(dict(id=aid, name=name.strip(), kind=kind, site=site.strip(),
                                          crit=int(crit), off=int(off),
                                          profile=KIND_DEFAULT_PROFILE[kind]))
                    st.toast(f"{aid} registered — generating 10-inspection history.", icon="🏭")
                    st.rerun(scope="app")


def render_eval():
    ss = st.session_state
    st.markdown('<div class="eyebrow">Evaluation lab — measured on controlled synthetic ground truth</div>',
                unsafe_allow_html=True)
    t1, t2 = st.columns([1.4, 1.0])
    with t1:
        st.slider("Localization tolerance (±px)", 0, 4, key="tol",
                  help="Predicted pixels within this distance of a ground-truth defect count as hits.")
    with t2:
        if st.button("🔁 Recompute suite", use_container_width=True, key="btn_eval"):
            ss.memo_eval.clear()
            st.toast("Evaluation suite recomputed.", icon="🧪")
    with st.spinner("Scoring 60 inspections against pixel ground truth + lighting sweep…"):
        ev = compute_eval(bundle, dets, THR, int(ss.tol))

    m = st.columns(6)
    m[0].metric("Image-level accuracy", f"{ev['img_acc']:.3f}")
    m[1].metric("Sensitivity", f"{ev['sens']:.3f}")
    m[2].metric("Specificity", f"{ev['spec']:.3f}")
    m[3].metric("False-positive rate", f"{ev['fpr']:.3f}")
    m[4].metric("Alignment RMSE", f"{ev['align_mean']:.2f}px" if ev["align_mean"] is not None else "n/a",
                help=f"p95 {ev['align_p95']:.2f}px · success(<2px) {ev['align_success']:.0%}" if ev["align_mean"] is not None else "Registration disabled")
    m[5].metric("Runtime / frame", f"{ev['runtime_ms']:.0f} ms")

    c1, c2 = st.columns([1.3, 1.0], gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Pixel-level detection quality per defect class</div>',
                        unsafe_allow_html=True)
            if HAS_PLOTLY:
                st.plotly_chart(eval_bars_fig(ev["cls"]), use_container_width=True,
                                config={"displayModeBar": False}, key="eval_bars")
            else:
                df = pd.DataFrame({k: {c: v[k] for c, v in ev["cls"].items()}
                                   for k in ("precision", "recall", "f1", "iou")})
                st.bar_chart(df)
    with c2:
        with st.container(border=True):
            st.markdown('<div class="eyebrow">Lighting robustness sweep</div>', unsafe_allow_html=True)
            if HAS_PLOTLY:
                st.plotly_chart(lighting_fig(ev["lighting"]), use_container_width=True,
                                config={"displayModeBar": False}, key="eval_light")
            else:
                st.line_chart(pd.DataFrame(ev["lighting"]["curves"], index=ev["lighting"]["gammas"]))
            base = ev["lighting"]["curves"]["corrosion"][2]
            worst = min(v for v in ev["lighting"]["curves"]["corrosion"] if v is not None)
            if base is not None:
                st.caption(f"Corrosion IoU drop under worst lighting stress: {max(base - worst, 0):.3f} "
                           f"(γ 0.6–1.5 with photometric normalization {'ON' if bundle['norm'] else 'OFF'}).")

    with st.container(border=True):
        st.markdown('<div class="eyebrow">Per-class scorecard & image-level confusion</div>', unsafe_allow_html=True)
        rows = []
        for c, v in ev["cls"].items():
            rows.append(dict(Class=CLASS_LABEL[c], Precision=round(v["precision"], 3),
                             Recall=round(v["recall"], 3), F1=round(v["f1"], 3),
                             **{"Pixel IoU": round(v["iou"], 3), "Dice": round(v["dice"], 3),
                                "Image acc.": round(v["img_acc"], 3)}))
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        o = ev["overall"]
        cc1, cc2 = st.columns([1, 1.4])
        cc1.dataframe(pd.DataFrame(
            [[o["tp"], o["fn"]], [o["fp"], o["tn"]]],
            index=["GT: defect present", "GT: no defect"],
            columns=["Flagged", "Not flagged"]), use_container_width=True)
        cc2.dataframe(pd.DataFrame(ev["per_asset"]), hide_index=True, use_container_width=True)
    with st.expander("📐 Methodology & honest limitations"):
        st.markdown(
            f"- **Ground truth**: every synthetic frame carries exact pixel masks for crack, corrosion and surface "
            f"change, warped with the same injected camera motion as the image.\n"
            f"- **Tolerance**: predictions within ±{ss.tol}px of ground truth count as true positives "
            f"(sub-pixel registration residual is ~0.3–0.8px).\n"
            f"- **Alignment error**: RMS corner displacement between the estimated warp and the *known injected* "
            f"euclidean motion (translation ±9px, rotation ±2.2°).\n"
            f"- **Lighting robustness**: extra gamma stress γ∈{{0.6, 0.8, 1.0, 1.2, 1.5}} applied before the "
            f"pipeline; tolerant IoU re-measured against unchanged ground truth.\n"
            f"- **False positives**: measured on pristine inspections (including asset C-9, which never "
            f"deteriorates). Toggle registration/normalization OFF in the control deck and re-run to see them rise.\n"
            f"- **Scope**: results characterize this controlled synthetic suite. Real deployments require "
            f"site-specific validation (e.g., public crack datasets such as Concrete Crack Images / SDNET2018 "
            f"for transfer checks) before operational trust. Confidence values are heuristic, not calibrated "
            f"probabilities.")


def render_reports():
    ss = st.session_state
    st.markdown('<div class="eyebrow">Report center & demo production</div>', unsafe_allow_html=True)
    ids = [a["id"] for a in bundle["assets"]]
    default = ids.index(ss.focus) if ss.focus in ids else 0
    c1, c2 = st.columns([1.4, 1.0])
    with c1:
        raid = st.selectbox("Report asset", ids, index=default,
                            format_func=lambda i: next(a["name"] for a in bundle["assets"] if a["id"] == i),
                            key="report_asset")
    with c2:
        st.toggle("Include evaluation snapshot", key="report_incl_eval")
    html = build_report(bundle, dets, raid, ss.sim_day, ss.cycle, THR,
                        bool(ss.report_incl_eval), int(ss.tol))
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇ Inspection report (HTML)", html.encode(),
                       file_name=f"inspection_report_{raid}_day{int(ss.sim_day)}.html",
                       mime="text/html", use_container_width=True, key="dl_html")
    d2.download_button("⬇ Fleet findings (CSV)", findings_csv(bundle, dets, ss.sim_day, ss.cycle, ss.acks),
                       file_name="assetsentry_findings.csv", mime="text/csv",
                       use_container_width=True, key="dl_csv")
    d3.download_button("⬇ Reproducibility config (JSON)", config_json(bundle, THR, ss.sim_day, ss.cycle),
                       file_name="assetsentry_config.json", mime="application/json",
                       use_container_width=True, key="dl_json")
    st.markdown('<div class="disclaimer">📋 The HTML report is fully self-contained (embedded evidence images, '
                'findings, history, recommendations, evaluation snapshot, governance note) — attach it directly '
                'to a maintenance work order.</div>', unsafe_allow_html=True)
    st.markdown("#### Report preview")
    components_html(html, height=560, scrolling=True)
    with st.expander("🎬 Video demo scripts (record straight from this app)"):
        st.markdown(
            "**Cinematic — “A facility manager discovers a developing defect” (≈60s)**\n"
            "1. Open app → live fleet already running; Day counter ticking. (3s)\n"
            "2. Focus **P-104**, Cinematic mode: story card narrates the first hairline indication. (8s)\n"
            "3. Speed 4×: watch the condition gauge fall and the event feed escalate Watch → High. (12s)\n"
            "4. Toast fires on escalation; open the priority queue — P-104/B-12 at top. (8s)\n"
            "5. Workbench: drag the wipe slider across the growing crack. (12s)\n"
            "6. Download the HTML report; close on the governance note. (10s)\n\n"
            "**Technical — “Compare inspection images & inspect detected changes” (≈75s)**\n"
            "1. Technical mode: 5-stage pipeline strip with live registration telemetry. (10s)\n"
            "2. Workbench A/B: side-by-side → diff heatmap → evidence overlay with confidences. (18s)\n"
            "3. Toggle registration OFF: false change floods the heatmap; toggle ON: RMSE < 1px. (14s)\n"
            "4. Evaluation lab: IoU/P/R/F1 bars, FPR on pristine asset C-9, lighting sweep γ0.6–1.5. (18s)\n"
            "5. Evidence crops + growth ratios; export CSV + config JSON for reproducibility. (15s)")


SECTIONS = {
    "🔴 Live Simulation": render_live,
    "🔍 Inspection Workbench": render_workbench,
    "🏭 Fleet & Priorities": render_fleet,
    "🧪 Evaluation Lab": render_eval,
    "📄 Reports & Demo": render_reports,
}


def render_app():
    ss = st.session_state
    interval = BASE_TICK_S / float(ss.speed)
    now = time.monotonic()
    if ss.playing and ss.last_tick > 0 and (now - ss.last_tick) >= interval * 0.75:
        old_day = ss.sim_day
        new_day = old_day + DAYS_PER_TICK
        if new_day >= YEAR_DAYS:
            ss.cycle += 1
            ss.acks = set()
            ss.sim_day = new_day % YEAR_DAYS
            st.toast(f"Cycle {ss.cycle - 1} complete — record restarts.", icon="🔁")
        else:
            ss.sim_day = new_day
            fired = 0
            for a in bundle["assets"]:
                aid = a["id"]
                for idx, fr in enumerate(bundle["frames"][aid]):
                    if old_day < fr["day"] <= ss.sim_day and idx > 0:
                        d = dets[aid][idx]
                        if SEV_ORDER.index(d["severity"]) >= 3 and fired < 2:
                            st.toast(f"{a['name']} → {d['severity']} (day {fr['day']})", icon="🚨")
                            fired += 1
        ss.last_tick = now
    elif ss.last_tick == 0:
        ss.last_tick = now

    rows = fleet_state(bundle, dets, ss.sim_day)
    open_findings = sum(1 for r in rows
                        if any(r["det"]["stats"][c]["area"] >= 30 for c in ("crack", "corrosion", "surface"))
                        and (ss.cycle, r["asset"]["id"], r["idx"]) not in ss.acks)
    fleet_cond = float(np.mean([r["det"]["condition"] for r in rows]))
    n_crit = sum(1 for r in rows if r["det"]["severity"] == "Critical")
    nxt = next_capture_day(bundle, ss.sim_day)

    h1, h2 = st.columns([2.2, 1.0])
    with h1:
        st.markdown(
            '<div style="display:flex;align-items:center;gap:14px;">'
            '<svg width="46" height="46" viewBox="0 0 46 46"><polygon points="23,3 41,13 41,33 23,43 5,33 5,13" '
            'fill="none" stroke="#ff9f1c" stroke-width="2.5"/><line x1="10" y1="23" x2="36" y2="23" '
            'stroke="#22d3ee" stroke-width="2.5"/><circle cx="23" cy="23" r="4.5" fill="#ff2d78"/></svg>'
            '<div><div class="brandname">ASSET<em>SENTRY</em> VISION</div>'
            '<div class="tagline">Enterprise Asset Condition Intelligence — compare inspections, flag visible '
            'deterioration, prioritize maintenance review.</div></div></div>', unsafe_allow_html=True)
    with h2:
        live = ('<span class="chip livechip"><span class="dot pulse" style="background:#34d399;"></span>LIVE</span>'
                if ss.playing else
                '<span class="chip pausechip"><span class="dot" style="background:#fbbf24;"></span>PAUSED</span>')
        st.markdown(
            f'<div style="text-align:right;">{live} '
            f'<span class="chip" style="color:#a5f3fc;border-color:#22d3ee55;background:#22d3ee14;">'
            f'DAY {int(ss.sim_day):03d} · CYCLE {ss.cycle}</span><br>'
            f'<span class="event-meta">{sim_date(ss.sim_day)} · seed {ss.seed} · '
            f'{ss.speed:g}× speed</span></div>', unsafe_allow_html=True)

    k = st.columns(5)
    k[0].metric("Assets monitored", len(bundle["assets"]))
    k[1].metric("Open findings", open_findings)
    k[2].metric("Fleet condition", f"{fleet_cond:.1f}")
    k[3].metric("Critical assets", n_crit)
    k[4].metric("Next capture", f"day {nxt}" if nxt is not None else "cycle end",
                delta=f"in {int(nxt - ss.sim_day)}d" if nxt is not None else None, delta_color="off")

    st.radio("Section", list(SECTIONS.keys()), key="nav", horizontal=True,
             label_visibility="collapsed")
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    SECTIONS[ss.nav]()
    st.markdown(
        '<div class="disclaimer" style="margin-top:18px;">🛡 <b>Governance:</b> outputs are visual observations '
        'from image comparison — never engineering diagnoses. Every flag is a maintenance-review trigger for '
        'qualified personnel. Synthetic data, local processing, deterministic seeds, measured metrics.</div>',
        unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# Launch: live fragment with dynamic timer, graceful fallback
# ----------------------------------------------------------------------------------
if hasattr(st, "fragment"):
    _interval = (BASE_TICK_S / float(st.session_state.speed)) if st.session_state.playing else None
    try:
        _frag = st.fragment(run_every=_interval)(render_app)
        _frag()
    except Exception:
        render_app()
else:
    render_app()
    st.info("Auto-play requires a recent Streamlit. Use **⏭ Step +3d** in the control deck to advance the simulation.")