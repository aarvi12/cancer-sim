#!/usr/bin/env python3
"""
Cancer Cell Simulation — Streamlit web app
pip install streamlit numpy pandas
streamlit run cancer_simulation_web.py
"""

import time
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cancer Cell Simulation",
    layout="wide",
    page_icon="🔬",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background:#0d0d1a; color:#cccccc; }
[data-testid="stSidebar"]          { background:#111122; }
[data-testid="stMetric"]           { background:#111122; border-radius:6px; padding:8px; }
h1,h2,h3,p,label,div              { color:#cccccc !important; }
</style>
""", unsafe_allow_html=True)

# ── constants ─────────────────────────────────────────────────────────────────
EMPTY = 0; HEALTHY = 1; CANCER = 2; TREATING = 3; DEAD_CANCER = 4; DAMAGED = 5
GRID  = 80
SCALE = 6   # pixels per cell → 480×480 display

COLORS_RGB = np.array([
    [ 20,  20,  36],   # EMPTY
    [ 38, 200,  72],   # HEALTHY
    [224,  30,  30],   # CANCER
    [255, 158,  12],   # TREATING
    [ 82,  36,  36],   # DEAD_CANCER
    [140, 225, 148],   # DAMAGED
], dtype=np.uint8)

CANCER_TYPES = {
    "Breast":  dict(growth=0.07, chemo=0.75, radio=0.65, immuno=0.80),
    "Lung":    dict(growth=0.11, chemo=0.58, radio=0.72, immuno=0.62),
    "Colon":   dict(growth=0.09, chemo=0.68, radio=0.55, immuno=0.60),
    "Blood":   dict(growth=0.14, chemo=0.88, radio=0.38, immuno=0.72),
    "Brain":   dict(growth=0.06, chemo=0.42, radio=0.62, immuno=0.48),
}
TREATMENTS = {
    "Chemotherapy":  dict(kill=0.85, side=0.14, systemic=True),
    "Radiation":     dict(kill=0.92, side=0.22, systemic=False),
    "Immunotherapy": dict(kill=0.68, side=0.04, systemic=True),
    "Combination":   dict(kill=0.96, side=0.18, systemic=True),
}
SENSITIVITY = {
    "Chemotherapy": "chemo", "Radiation": "radio",
    "Immunotherapy": "immuno", "Combination": "chemo",
}


# ── helpers ───────────────────────────────────────────────────────────────────
def _organ_mask():
    cy, cx = GRID // 2, GRID // 2
    Y, X = np.ogrid[:GRID, :GRID]
    return (((X-cx)/(GRID//2-9))**2 + ((Y-cy)/(GRID//2-4))**2) <= 1.0


def _dilate(mask):
    r = np.zeros_like(mask)
    r[1:,  :] |= mask[:-1,  :]; r[:-1, :] |= mask[1:,   :]
    r[:,  1:] |= mask[:,  :-1]; r[:, :-1]  |= mask[:,   1:]
    r[1:,  1:]|= mask[:-1,:-1]; r[1:, :-1] |= mask[:-1,  1:]
    r[:-1, 1:]|= mask[1:, :-1]; r[:-1,:-1] |= mask[1:,   1:]
    return r


def _grid_to_image(grid):
    rgb = COLORS_RGB[grid]
    return np.repeat(np.repeat(rgb, SCALE, axis=0), SCALE, axis=1)


def _place_tumour(grid, mask, radius):
    Y, X = np.ogrid[:GRID, :GRID]
    cx = cy = GRID // 2
    grid[((X-cx)**2 + (Y-cy)**2 <= radius**2) & mask] = CANCER


def _fresh_grid(mask, radius):
    g = np.zeros((GRID, GRID), np.int8)
    g[mask] = HEALTHY
    _place_tumour(g, mask, radius)
    return g


# ── session state init ────────────────────────────────────────────────────────
def _init():
    if "mask" not in st.session_state:
        st.session_state.mask    = _organ_mask()
        st.session_state.radius  = 4
        st.session_state.grid    = _fresh_grid(st.session_state.mask, 4)
        st.session_state.age     = np.zeros((GRID, GRID), np.int8)
        st.session_state.day     = 0
        st.session_state.running = False
        st.session_state.history = {"cancer": [], "healthy": []}

_init()


# ── simulation step ───────────────────────────────────────────────────────────
def _step(cancer_type, treatment_type, intensity, aggr, start_day):
    g   = st.session_state.grid
    age = st.session_state.age
    day = st.session_state.day + 1
    st.session_state.day = day

    ct       = CANCER_TYPES[cancer_type]
    tx       = TREATMENTS[treatment_type]
    sens     = ct[SENSITIVITY[treatment_type]]
    treat_on = day >= start_day
    rng      = np.random.default_rng()

    g2 = g.copy()
    dead = g == DEAD_CANCER
    age[dead] += 1; age[~dead] = 0
    g2[age > 12] = EMPTY
    g2[(g == DAMAGED) & (rng.random((GRID, GRID)) < 0.25)] = HEALTHY
    if not treat_on:
        g2[g == TREATING] = CANCER

    base_p = ct["growth"] * (0.5 + aggr * 0.5)
    border = _dilate(g == CANCER) & (g == HEALTHY) & st.session_state.mask
    g2[border & (rng.random((GRID, GRID)) < base_p)] = CANCER

    if treat_on:
        kill_p = tx["kill"] * sens * intensity
        side_p = tx["side"] * intensity
        r2     = rng.random((GRID, GRID))
        if tx["systemic"]:
            g2[(g == TREATING) & (r2 < kill_p * 0.55)] = DEAD_CANCER
            g2[(g == CANCER)   & (r2 < kill_p * 0.22)] = DEAD_CANCER
            g2[(g2 == CANCER)  & (r2 < 0.40)]          = TREATING
            g2[(g == HEALTHY)  & (r2 < side_p * 0.06)] = DAMAGED
        else:
            cy, cx = GRID // 2, GRID // 2
            Y, X = np.ogrid[:GRID, :GRID]
            zone = ((X-cx)**2 + (Y-cy)**2) <= 17**2
            g2[zone & (g == TREATING) & (r2 < kill_p * 0.65)] = DEAD_CANCER
            g2[zone & (g == CANCER)   & (r2 < kill_p * 0.30)] = DEAD_CANCER
            g2[zone & (g2 == CANCER)  & (r2 < 0.50)]          = TREATING
            g2[zone & (g == HEALTHY)  & (r2 < side_p * 0.12)] = DAMAGED

    st.session_state.grid = g2

    cn = int(np.sum((g2 == CANCER) | (g2 == TREATING)))
    hn = int(np.sum((g2 == HEALTHY) | (g2 == DAMAGED)))
    st.session_state.history["cancer"].append(cn)
    st.session_state.history["healthy"].append(hn)


# ── sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔬 Cancer Simulation")
    st.caption("Interactive cellular automaton model")
    st.divider()

    cancer_type = st.radio("Cancer Type", list(CANCER_TYPES.keys()), index=0)
    radius      = st.slider("Tumour Radius (cells)", 1, 18, 4)
    aggr        = st.slider("Aggressiveness", 0.0, 1.0, 0.5, 0.01)

    st.divider()
    treatment   = st.radio("Treatment", list(TREATMENTS.keys()), index=0)
    intensity   = st.slider("Treatment Intensity", 0.0, 1.0, 0.7, 0.01)
    start_day   = st.slider("Treatment Start (day)", 1, 120, 30)

    st.divider()
    c1, c2 = st.columns(2)
    run_label = "⏸ Pause" if st.session_state.running else "▶ Start"
    start_btn = c1.button(run_label, use_container_width=True, type="primary")
    reset_btn = c2.button("↺ Reset", use_container_width=True)

    st.divider()
    st.markdown("""
**Legend**
<div style="font-size:13px;line-height:2">
<span style="background:#26c848;padding:2px 8px;border-radius:3px">&nbsp;</span> Healthy<br>
<span style="background:#e01e1e;padding:2px 8px;border-radius:3px">&nbsp;</span> Cancer<br>
<span style="background:#ff9e0c;padding:2px 8px;border-radius:3px">&nbsp;</span> Under treatment<br>
<span style="background:#522424;padding:2px 8px;border-radius:3px">&nbsp;</span> Necrotic<br>
<span style="background:#8ce194;padding:2px 8px;border-radius:3px">&nbsp;</span> Collateral damage
</div>
""", unsafe_allow_html=True)

# ── button handlers ───────────────────────────────────────────────────────────
if start_btn:
    st.session_state.running = not st.session_state.running
    st.rerun()

if reset_btn:
    st.session_state.grid    = _fresh_grid(st.session_state.mask, radius)
    st.session_state.age     = np.zeros((GRID, GRID), np.int8)
    st.session_state.day     = 0
    st.session_state.running = False
    st.session_state.history = {"cancer": [], "healthy": []}
    st.session_state.radius  = radius
    st.rerun()

# ── read current state for display ───────────────────────────────────────────
g   = st.session_state.grid
day = st.session_state.day
cn  = int(np.sum((g == CANCER) | (g == TREATING)))
hn  = int(np.sum((g == HEALTHY) | (g == DAMAGED)))
dn  = int(np.sum(g == DEAD_CANCER))
phase = "Tumour Growth" if day < start_day else f"{treatment} Active"

# ── main layout ───────────────────────────────────────────────────────────────
col_grid, col_stats = st.columns([5, 3])

with col_grid:
    st.markdown(f"### Day {day} &nbsp;—&nbsp; {phase}",
                unsafe_allow_html=True)
    st.image(_grid_to_image(g), width=480)

with col_stats:
    st.markdown("### Statistics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Cancer",   f"{cn:,}")
    m2.metric("Healthy",  f"{hn:,}")
    m3.metric("Necrotic", f"{dn:,}")

    hist = st.session_state.history
    if len(hist["cancer"]) > 1:
        df = pd.DataFrame({
            "Cancer (red)":  hist["cancer"],
            "Healthy (green)": hist["healthy"],
        })
        st.line_chart(df, height=220, color=["#ff4444", "#44ee66"])

    total_ever = max(hist["cancer"]) if hist["cancer"] else 1
    elim_pct   = max(0.0, (total_ever - cn) / total_ever * 100) if total_ever else 0
    if day > 0:
        st.progress(int(elim_pct), text=f"Tumour reduction: {elim_pct:.1f}%")

    if cn == 0 and day > 0:
        st.success("✅ Cancer fully eliminated!")
    elif day >= start_day and cn > 0:
        sens = CANCER_TYPES[cancer_type][SENSITIVITY[treatment]]
        eff = TREATMENTS[treatment]["kill"] * sens * intensity
        st.info(f"💊 {treatment} effectiveness: {eff*100:.0f}%")

# ── animation loop ────────────────────────────────────────────────────────────
if st.session_state.running:
    _step(cancer_type, treatment, intensity, aggr, start_day)
    time.sleep(0.12)
    st.rerun()
