"""
CausalTwin dashboard.   Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from causaltwin import scenario as S
from causaltwin import viz
from causaltwin.baseline import CorrelationalBaseline
from causaltwin.discovery import CausalGraph, DiscoveryConfig, attach_confidence, diff_graphs, discover
from causaltwin.explain import explain_recommendation, root_causes
from causaltwin.recommender import recommend
from causaltwin.simulator import ACTIONABLE, UNITS, FactorySimulator
from causaltwin.twin import TIME_VARS, CausalTwin, add_time_features

ROOT = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="CausalTwin · AI that discovers WHY a system fails", page_icon="🧭", layout="wide")

st.markdown("""
<style>
/* ---------- page: soft blue gradient ---------- */
.stApp {background: linear-gradient(160deg, #F7F9FF 0%, #EAF1FF 45%, #DCE7FF 100%) fixed;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1480px;}
h1, h2, h3 {letter-spacing: -0.02em;}

/* ---------- hero banner ---------- */
.ct-hero {background: linear-gradient(120deg, #1D4ED8 0%, #3B82F6 55%, #60A5FA 100%); color: #FFFFFF;
          border-radius: 24px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;
          box-shadow: 0 18px 40px -18px rgba(29, 78, 216, 0.55);}
.ct-hero .ct-brand {display: inline-block; background: rgba(255,255,255,0.18); border-radius: 999px;
                    padding: 0.25rem 0.9rem; font-size: 0.85rem; font-weight: 600; margin-bottom: 0.6rem;}
.ct-hero h1 {color: #FFFFFF; font-size: 2.3rem; font-weight: 800; margin: 0; padding: 0;}
.ct-hero p {color: rgba(255,255,255,0.9); font-size: 1.02rem; margin: 0.35rem 0 0 0; max-width: 900px;}

/* ---------- white rounded cards ---------- */
div[data-testid="stMetric"], div[data-testid="stPlotlyChart"], div[data-testid="stGraphVizChart"],
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
    background: #FFFFFF; border-radius: 20px; border: 1px solid #E3EAF8;
    box-shadow: 0 10px 30px -18px rgba(15, 40, 100, 0.35);}
div[data-testid="stMetric"] {padding: 1rem 1.2rem;}
div[data-testid="stPlotlyChart"], div[data-testid="stGraphVizChart"] {padding: 0.6rem 0.8rem;}
div[data-testid="stMetricLabel"] p {color: #5B6B8C; font-weight: 500;}
div[data-testid="stMetricValue"] {font-size: 1.75rem; font-weight: 700; color: #0B1B3F;}
div[data-testid="stDataFrame"] {border-radius: 16px; overflow: hidden; background: #FFFFFF;}
div[data-testid="stAlert"] {border-radius: 16px;}
div[data-testid="stExpander"] details {background: #FFFFFF; border-radius: 16px;}

/* ---------- pill-shaped tab bar ---------- */
div[data-testid="stTabs"] div[role="tablist"] {background: #FFFFFF; border-radius: 999px; padding: 6px; gap: 4px;
    box-shadow: 0 10px 30px -18px rgba(15, 40, 100, 0.35); border: 1px solid #E3EAF8; margin-bottom: 0.6rem;}
div[data-testid="stTabs"] div[role="tablist"]::after {display: none;}
div[data-testid="stTab"] {border-radius: 999px; padding: 0 1rem; transition: background 0.15s ease;}
div[data-testid="stTab"]:hover {background: #EEF3FF;}
div[data-testid="stTab"] p {font-weight: 600; color: #4B5B7C; white-space: nowrap;}
div[data-testid="stTab"][aria-selected="true"] {background: #0B1B3F;}
div[data-testid="stTab"][aria-selected="true"] p {color: #FFFFFF;}
div[data-testid="stTab"] .react-aria-SelectionIndicator {display: none;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {border-right: none; box-shadow: 8px 0 30px -20px rgba(15, 40, 100, 0.35);}

/* ---------- buttons ---------- */
button[kind="primary"] {background: linear-gradient(120deg, #1D4ED8, #3B82F6); border: none;
                        box-shadow: 0 8px 20px -10px rgba(29, 78, 216, 0.7);}
</style>
""", unsafe_allow_html=True)


# =============================================================== data + models
@st.cache_data(show_spinner="Loading plant data …")
def load_demo():
    dpath = os.path.join(ROOT, "data", "factory.csv")
    if not os.path.exists(dpath):
        st.error("Data not found. Run `python scripts/precompute.py` once, then restart the app.")
        st.stop()
    df = pd.read_csv(dpath)
    hidden = pd.read_csv(os.path.join(ROOT, "data", "factory_hidden.csv"))
    with open(os.path.join(ROOT, "artifacts", "rolling.json")) as f:
        rolling = json.load(f)
    ev = None
    epath = os.path.join(ROOT, "artifacts", "evaluation.json")
    if os.path.exists(epath):
        with open(epath) as f:
            ev = json.load(f)
    return df, hidden, rolling, ev


@st.cache_resource(show_spinner="Learning the causal twin for this window …")
def window_models(end: int):
    df, _, rolling, _ = load_demo()
    w = next(x for x in rolling["windows"] if x["end"] == end)
    win = df.iloc[w["start"]:w["end"]]
    conf = S.edge_confidence(w["boot"])
    g = attach_confidence(CausalGraph.from_dict(w["graph"]), conf)
    twin = S.fit_twin(g, win)
    bts = S.boot_twins(win, w["boot"])
    return {"window": w, "graph": g, "conf": conf, "twin": twin, "boot": bts, "win": win}


@st.cache_resource(show_spinner="Training the conventional ML baseline …")
def baseline_model(end: int):
    return S.fit_baseline(window_models(end)["win"])


def sim() -> FactorySimulator:
    return FactorySimulator(regime_change_at=10000)


@st.cache_data(show_spinner="Searching for the smallest intervention …")
def cached_recommendation(end: int, target: float):
    m = window_models(end)
    df = load_demo()[0]
    hist = df.iloc[end - 6:end]
    rec = recommend(m["twin"], hist, ACTIONABLE, target, horizon=S.HORIZON, boot_twins=m["boot"])
    text = explain_recommendation(rec, m["twin"], hist, UNITS, S.HORIZON)
    rc = root_causes(m["twin"], hist, m["win"], S.HORIZON)
    return rec, text, rc


@st.cache_data(show_spinner="Asking the plant (ground truth) …")
def true_effect(end: int, items: tuple, n: int = 2000):
    hidden = load_demo()[1]
    t = end - 1
    row = hidden.iloc[t].to_dict()
    s = sim()
    base = s.risk(row, t, S.HORIZON, n)
    iv = {v: {"kind": "scale", "value": x} for v, x in items if abs(x) > 1e-9}
    new = s.risk(row, t, S.HORIZON, n, iv) if iv else base
    return {"risk_before": base["risk"], "risk_after": new["risk"], "curve_before": base["hazard_curve"],
            "curve_after": new["hazard_curve"], "reduction": 1 - new["risk"] / base["risk"]}


def pct(x: float) -> str:
    """+12% / -30% / 0% (never '-0%')."""
    v = round(x * 100)
    return "0%" if v == 0 else f"{v:+d}%"


STANDARD_CHANGES = [("load", -0.07), ("pump_speed", +0.10), ("vibration", -0.20), ("humidity", -0.20)]


@st.cache_data(show_spinner="Comparing correlation with causation …")
def corr_vs_cause(end: int):
    m = window_models(end)
    bl = baseline_model(end)
    df = load_demo()[0]
    hist = df.iloc[end - 6:end]
    recent = df.iloc[end - S.HORIZON:end]
    corr = bl.correlations(m["win"])
    imp = bl.importance
    rank = {v: i + 1 for i, v in enumerate(sorted(imp, key=lambda k: -imp[k]))}
    rows = []
    for v, x in STANDARD_CHANGES:
        iv = {v: {"kind": "scale", "value": x}}
        rows.append({"label": f"{v} {x:+.0%}", "variable": v,
                     "naive": bl.what_if(recent, iv)["relative_reduction"],
                     "twin": m["twin"].effect(hist, iv, S.HORIZON)["relative_reduction"],
                     "true": true_effect(end, ((v, x),))["reduction"]})
    return corr, imp, rank, rows, bl.auc


# =============================================================== header + sidebar
df, hidden, rolling, evaluation = load_demo()
ends = [w["end"] for w in rolling["windows"]]

st.markdown('<div class="ct-hero"><span class="ct-brand">🧭 Causal digital twin · SNH\'26 AI track</span>'
            '<h1>CausalTwin</h1>'
            '<p>Finds <b>why</b> a machine is failing, simulates <b>what-if</b> interventions, and recommends the '
            '<b>smallest change</b> that prevents the failure, instead of only predicting it.</p></div>',
            unsafe_allow_html=True)

# ---- auto-play: time advances by itself, one re-learning step (500 h) per tick
if "t_end" not in st.session_state:
    st.session_state.t_end = 9500
if st.session_state.pop("_advance", False):
    i = ends.index(st.session_state.t_end)
    if i + 1 < len(ends):
        st.session_state.t_end = ends[i + 1]
    if i + 2 >= len(ends):
        st.session_state.playing = False


def _toggle_play():
    st.session_state.playing = not st.session_state.get("playing", False)
    if st.session_state.playing and st.session_state.t_end == ends[-1]:
        st.session_state.t_end = 8500


with st.sidebar:
    st.header("Controls")
    playing = st.session_state.get("playing", False)
    st.button("⏸️ Pause" if playing else "▶️ Auto-play (watch the plant evolve)", on_click=_toggle_play,
              type="primary" if not playing else "secondary", width="stretch",
              help="Advances time by 500 h every few seconds. The graph is re-learned, the risk re-forecast and "
                   "the advice updated at every step. Tip: start before hour 10,000 to see the fan failure.")
    end = st.select_slider("⏱️ Current time (hour of operation)", options=ends, key="t_end",
                           help="The twin re-learns the causal graph from the last 3,000 hours every 500 hours.")
    m = window_models(end)
    w = m["window"]
    st.caption(f"Learning window: hours {w['start']:,}–{w['end']:,} (≈{(w['end'] - w['start']) / 24:.0f} days)")
    target = st.slider("🎯 Required risk reduction", 10, 60, 30, 5, format="%d%%") / 100
    st.divider()
    st.markdown("**Ground truth** *(hidden from the AI)*")
    reg = sim().regime(end - 1)
    if reg == "A":
        st.success("Plant condition: normal operation")
    else:
        st.error("Plant condition: cooling fan FAILED at hour 10,000")
    st.caption("Only the demo knows this. The AI must detect changes from sensor data alone.")
    st.divider()
    st.caption("Data: simulated industrial motor + cooling loop, 1 row per hour, 10 sensors. "
               "Causal discovery: PCMCI (tigramite). Built for SNH'26 · AI track · SNH-AI-01.")

prev_end = end - S.STEP if (end - S.STEP) in ends else None
changes = diff_graphs(window_models(prev_end)["graph"], m["graph"]) if prev_end else {"added": [], "removed": []}
changes = {k: [e for e in v if e[0] not in TIME_VARS] for k, v in changes.items()}
if changes["added"] or changes["removed"]:
    msg = "🔔 **Causal structure changed since the last update.** "
    if changes["added"]:
        msg += "New link(s): " + ", ".join(f"**{a} → {b}**" for a, b in changes["added"]) + ". "
    if changes["removed"]:
        msg += "Disappeared: " + ", ".join(f"{a} → {b}" for a, b in changes["removed"]) + ". "
    msg += "The twin has been re-learned and recommendations updated."
    st.warning(msg)

if playing:
    st.info(f"▶️ **Auto-play:** hour {end:,}. The twin re-learns its causal graph every 500 h. "
            "Press *Pause* in the sidebar to explore this moment.")

tabs = st.tabs(["ℹ️ How it works", "🏭 Live monitor", "🕸️ Causal graph", "🎛️ What-if simulator",
                "💡 Recommendation", "💬 Ask the twin", "⚖️ Correlation vs causation", "📊 Evaluation",
                "📁 Your data"])

# =============================================================== 0 how it works
with tabs[0]:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("The problem")
        st.markdown(
            "A normal ML model says *“failure probability is 82 %”*. It cannot say **what to change**, "
            "because it learns correlations. In this plant:\n"
            "- **vibration** is the #1 warning sign, but it is only a *symptom* of a hot motor; damping it does nothing\n"
            "- **pump speed** is *higher* when failures happen (a controller speeds it up when things get hot), "
            "so a correlational model says “slow the pump down”, which makes failures *worse*\n"
            "- **humidity** moves with the weather, which also heats the coolant, so it looks related but isn't\n\n"
            "CausalTwin learns the **cause-and-effect graph** from the sensor history and turns it into a "
            "simulate-able twin, so it can answer *“what happens if we change X by 7 %?”* correctly.")
    with c2:
        st.subheader("Why you can trust it")
        if evaluation:
            es = evaluation["effects_summary"]
            gs = evaluation["graph_seeds_summary"]
            rs = evaluation["recommendation_summary"]
            a, b = st.columns(2)
            a.metric("What-if error, CausalTwin", f"{es['twin']['mae_pct_points']:.1f} pts",
                     help="Mean absolute error of predicted risk reduction vs the real plant, out-of-sample")
            b.metric("What-if error, naive ML", f"{es['naive']['mae_pct_points']:.1f} pts")
            a.metric("Correct direction (helps / hurts)", f"{es['twin']['sign_accuracy'] * 100:.0f}%",
                     delta=f"naive ML: {es['naive']['sign_accuracy'] * 100:.0f}%", delta_color="off", delta_arrow="off")
            b.metric("Causal graph F1 (5 random plants)", f"{gs['f1']:.2f}",
                     help=f"precision {gs['precision']:.2f}, recall {gs['recall']:.2f}")
            a.metric("Recommended actions: predicted", f"−{rs['mean_predicted'] * 100:.1f}% risk")
            b.metric("… real effect in the plant", f"−{rs['mean_true'] * 100:.1f}% risk")
            st.caption(f"Ground truth comes from re-running the simulated plant with the intervention applied. "
                       f"{len(evaluation['effects'])} what-if tests, {rs['n']} recommendations, all out-of-sample.")
        st.info("**Demo path (3 min):** Live monitor → Recommendation → What-if (press *Verify*) → "
                "Correlation vs causation → move the time slider past hour 10,000 and watch the graph change.")

    st.subheader("Pipeline")
    st.graphviz_chart("""digraph P { rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.35;
node [shape=box, style="rounded,filled", fillcolor="#EFF4FF", color="#2563EB", fontname="Helvetica", fontsize=16, margin="0.25,0.12"];
edge [color="#2563EB", penwidth=1.6];
A [label="Sensor + event\\ntime series"]; B [label="1  Causal discovery\\nPCMCI + FDR\\nrolling windows"];
C [label="2  Causal twin\\nlearned structural\\nequations"]; D [label="3  What-if simulator\\nMonte Carlo do(X)"];
E [label="4  Recommender\\nsmallest intervention"]; F [label="5  Confidence +\\nexplanation"];
A->B->C->D->E->F; }""", width="stretch")

# =============================================================== 1 live monitor
with tabs[1]:
    rec, rec_text, rcs = cached_recommendation(end, target)
    base_roll = m["twin"].rollout(df.iloc[end - 6:end], S.HORIZON, 400)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Failure risk (next 24 h)", f"{rec.risk_before * 100:.1f}% / h",
              help="Average hourly probability of a trip over the next 24 h, from the causal twin")
    k2.metric("Expected trips next 24 h", f"{rec.risk_before * S.HORIZON:.1f}")
    top = rcs[0] if rcs else None
    k3.metric("Main driver right now", top["variable"].replace("_", " ") if top else "–",
              help="Variable whose return to its normal level would remove the most risk")
    if rec.best:
        k4.metric("Recommended action", rec.best.label().replace("Increase ", "↑ ").replace("Reduce ", "↓ "),
                  delta=f"-{rec.best.reduction * 100:.0f}% risk", delta_color="inverse")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        cols = st.multiselect("Sensors", [v for v in S.VARS if v != "failure"],
                              default=["ambient_temp", "load", "pump_speed", "motor_temp", "vibration"])
        if cols:
            st.plotly_chart(viz.sensor_history(df, cols, "failure", end), width="stretch")
            st.caption("Last 7 days. Red dots = failure (trip) events.")
    with c2:
        new = None
        if rec.best:
            new = m["twin"].rollout(df.iloc[end - 6:end], S.HORIZON, 400,
                                    {v: {"kind": "scale", "value": x} for v, x in rec.best.variables.items()})
        st.plotly_chart(viz.risk_forecast(base_roll, new, "Recommended action"), width="stretch")
        st.markdown("**Why is the risk at this level? (interventional root-cause analysis)**")
        if rcs:
            rc_df = pd.DataFrame(rcs)
            rc_df["risk removed if normal"] = (rc_df["contribution"] * 100).round(0).astype(int).astype(str) + "%"
            rc_df["now"] = rc_df["current"].round(2)
            rc_df["typical"] = rc_df["typical"].round(2)
            st.dataframe(rc_df[["variable", "now", "typical", "risk removed if normal"]], hide_index=True,
                         width="stretch")
            st.caption("For each upstream cause: simulate holding it at its typical level for 24 h. "
                       "This is an *intervention*, not a correlation.")

# =============================================================== 2 causal graph
with tabs[2]:
    c1, c2 = st.columns([1.6, 1])
    with c2:
        show_truth = st.toggle("Compare with ground truth", value=False,
                               help="Green = correct, orange = wrong extra link, red dashed = missed")
        show_clock = st.toggle("Show clock inputs", value=False)
        st.markdown("Edge label = **delay** · **bootstrap confidence** (how often the link re-appears when the "
                    "data is resampled 10×). Thicker = stronger effect.")
        truth = S.true_edge_set(sim(), end - 1) if show_truth else None
        met = S.graph_metrics(m["graph"].edge_set(), S.true_edge_set(sim(), end - 1))
        if show_truth:
            a, b = st.columns(2)
            a.metric("Precision", f"{met['precision']:.2f}")
            b.metric("Recall", f"{met['recall']:.2f}")
            if w["regime"] == "A/B":
                st.caption("This window mixes data from before and after the fan failure, so it is "
                           "partly outdated by design. The next windows fix this.")
        st.markdown("**Parents of failure:** " + ", ".join(
            f"`{p}` (t−{lag}h)" for p, lag in m["graph"].parents("failure")))
    with c1:
        st.graphviz_chart(viz.graph_dot(m["graph"], "failure", list(ACTIONABLE), truth, m["conf"],
                                        show_clock=show_clock), width="stretch")
    st.plotly_chart(viz.dynamic_heatmap(rolling["windows"], "failure"), width="stretch")
    st.caption("Each column is the graph re-learned at that time. Watch **ambient_temp → motor_temp** appear "
               "after hour 10,000: the AI detects the hidden fan failure from data alone.")
    with st.expander("Learned structural equations (the twin's mechanisms)"):
        for v in S.VARS:
            mech = m["twin"].mechanisms[v]
            st.code(mech.describe() + f"      # fit R² = {mech.r2:.2f}", language="text")

# =============================================================== 3 what-if
with tabs[3]:
    st.markdown("Move the levers. The twin propagates the change forward hour by hour through the causal "
                "equations (hundreds of simulated futures). Then **verify** it against the real plant.")
    c1, c2 = st.columns([1, 2])
    with c1:
        vals = {}
        for v, spec in ACTIONABLE.items():
            vals[v] = st.slider(f"{spec['label']} ({v})", -30, 30, 0, 1, format="%d%%", key=f"wi_{v}") / 100
        items = tuple((v, x) for v, x in vals.items() if abs(x) > 1e-9)
        iv = {v: {"kind": "scale", "value": x} for v, x in items}
        verify = st.button("✅ Verify against the real plant (ground truth)", type="primary", disabled=not items)
    with c2:
        hist = df.iloc[end - 6:end]
        eff = m["twin"].effect(hist, iv, S.HORIZON) if iv else None
        base_r = m["twin"].rollout(hist, S.HORIZON, 400)
        a, b, c = st.columns(3)
        a.metric("Risk now (twin)", f"{base_r['risk'] * 100:.1f}% / h")
        if eff:
            b.metric("Risk after change (twin)", f"{eff['risk_after'] * 100:.1f}% / h",
                     delta=pct(-eff["relative_reduction"]), delta_color="inverse")
            naive = baseline_model(end).what_if(df.iloc[end - S.HORIZON:end], iv)
            c.metric("Naive ML would say", pct(-naive["relative_reduction"]),
                     help="Gradient-boosting model, edit the input and re-predict")
        tb = tn = None
        if verify and items:
            tr = true_effect(end, items)
            tb, tn = tr["curve_before"], tr["curve_after"]
            st.session_state["last_verify"] = (end, items, tr)
        lv = st.session_state.get("last_verify")
        if lv and lv[0] == end and lv[1] == items and items:
            tr = lv[2]
            tb, tn = tr["curve_before"], tr["curve_after"]
            err = abs(eff["relative_reduction"] - tr["reduction"]) * 100
            st.success(f"**Ground truth:** the real plant's risk changes by **{pct(-tr['reduction'])}** "
                       f"(twin predicted {pct(-eff['relative_reduction'])}, error {err:.1f} points).")
            if end - 1 < 10000 <= end - 1 + S.HORIZON:
                st.caption("⚠️ The hidden fan failure happens inside this 24 h forecast, so the real plant "
                           "behaves differently from what any model trained on past data can know.")
        st.plotly_chart(viz.risk_forecast(base_r, eff["intervened"] if eff else None, "Your change", tb, tn),
                        width="stretch")
        if eff:
            d = pd.DataFrame([{"variable": v, "change (24 h avg)": eff["deltas"][v], "unit": UNITS.get(v, "")}
                              for v in S.VARS if v != "failure" and abs(eff["deltas"][v]) > 1e-3])
            if len(d):
                st.markdown("**How the change propagates (average change over the next 24 h):**")
                d["change (24 h avg)"] = d["change (24 h avg)"].round(3)
                st.dataframe(d, hide_index=True, width="stretch")

# =============================================================== 4 recommendation
with tabs[4]:
    rec, rec_text, rcs = cached_recommendation(end, target)
    with st.container(border=True):
        st.markdown(rec_text)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.plotly_chart(viz.effect_curves(rec.curves, target), width="stretch")
    with c2:
        st.markdown("**Ranked candidates** (cost = size × business cost per %; cutting load costs 3×/% because "
                    "it loses production)")
        st.dataframe(pd.DataFrame([{"action": c.label(), "predicted risk reduction": f"−{c.reduction * 100:.0f}%",
                                    "reaches target": "✅" if c.meets_target else "❌", "cost": round(c.cost, 1)}
                                   for c in rec.candidates]), hide_index=True, width="stretch")
        if rec.best:
            if st.button("✅ Verify recommended action in the real plant", key="ver_rec"):
                tr = true_effect(end, tuple(rec.best.variables.items()))
                st.success(f"Real plant: **−{tr['reduction'] * 100:.0f}%** risk "
                           f"(predicted −{rec.best.reduction * 100:.0f}%).")
    with st.expander("How the recommendation is found"):
        st.markdown(
            "1. For every lever, the twin simulates changes of 2 %, 4 %, … up to 30 % (400 simulated futures each).\n"
            "2. Bisection finds the smallest change that reaches the target, to 0.1 %.\n"
            "3. Candidates are ranked by business cost. If no single lever is enough, pairs are tried.\n"
            "4. The winner is re-simulated in 10 twins learned from bootstrap-resampled data, which gives the "
            "90 % interval and the confidence label.\n"
            "5. Levers whose curve stays flat (no causal path to failure) are reported as *will not help*.")

    # ---------------------------------------------------------- business impact
    if rec.best:
        st.markdown("#### 💰 Business impact of the recommended action")
        st.caption("Risk numbers come from the causal twin. The rupee figures are **your assumptions**: edit them.")
        a, b, c, d = st.columns(4)
        cost_trip = a.number_input("Cost of one trip (₹)", 0, 50_000_000, 150_000, 10_000,
                                   help="Repair + lost production + restart for one unplanned stop")
        prod_hr = b.number_input("Production value per hour at full load (₹)", 0, 10_000_000, 20_000, 1_000,
                                 help="Used to price a load reduction: −1% load loses 1% of this every hour")
        pump_hr = c.number_input("Pump energy cost per hour (₹)", 0, 1_000_000, 300, 50,
                                 help="Used to price a pump-speed increase (simple linear model)")
        days = d.number_input("Days the action is kept", 1, 365, 30)
        trips_day = rec.risk_before * 24
        avoided_day = trips_day * rec.best.reduction
        saved_day = avoided_day * cost_trip
        act_day = 0.0
        for v, x in rec.best.variables.items():
            if v == "load":
                act_day += abs(x) * prod_hr * 24
            elif v == "pump_speed":
                act_day += max(x, 0) * pump_hr * 24
        net = (saved_day - act_day) * days
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Trips avoided per day", f"{avoided_day:.2f}", help=f"{trips_day:.2f} expected per day now")
        k2.metric("Failure cost avoided per day", f"₹{saved_day:,.0f}")
        k3.metric("Cost of the action per day", f"₹{act_day:,.0f}")
        k4.metric(f"Net benefit over {days} days", f"₹{net:,.0f}",
                  delta="worth doing" if net > 0 else "not worth it at these prices",
                  delta_color="normal" if net > 0 else "inverse", delta_arrow="off")
        ineffective = [v for v in ACTIONABLE if v not in rec.best.variables and v in (rec.negligible or [])]
        if ineffective:
            st.caption("Money a correlation-based system would waste: it would also spend on "
                       + ", ".join(f"**{v}**" for v in ineffective) + ", which the twin shows have no causal effect.")

# =============================================================== 5 ask the twin
with tabs[5]:
    from causaltwin.assistant import EXAMPLES, answer_whatif, parse
    st.markdown("Ask in plain English. Every number in the answer is computed by the causal twin "
                "(no language model and no internet needed), and you can verify what-if answers against the real plant.")
    def _use_example():
        if st.session_state.get("ask_ex"):
            st.session_state.ask_q = st.session_state.ask_ex

    st.pills("Examples (click one, or type your own below)", EXAMPLES, key="ask_ex", on_change=_use_example)
    q = st.text_input("Your question", placeholder="e.g. What if I reduce load by 5%?", key="ask_q")
    allowed = [v for v in S.VARS if v != "failure"]
    if q:
        it = parse(q, allowed)
        hist = df.iloc[end - 6:end]
        with st.container(border=True):
            if it.kind == "whatif":
                ans = answer_whatif(m["twin"], hist, it.changes, UNITS, S.HORIZON)
                icon = {"helps": "✅", "negligible": "➖", "makes it worse": "⚠️"}[ans["verdict"]]
                st.markdown(f"**{icon} Verdict: {ans['verdict']}**")
                st.markdown(ans["text"])
                if it.note:
                    st.caption(it.note)
                if st.button("✅ Check this answer against the real plant", key="ask_verify"):
                    tr = true_effect(end, tuple(sorted(it.changes.items())))
                    st.success(f"Real plant: risk changes by **{pct(-tr['reduction'])}** "
                               f"(twin said {pct(-ans['reduction'])}).")
            elif it.kind == "why":
                rec, _, rcs = cached_recommendation(end, target)
                st.markdown(f"Current risk is **{rec.risk_before * 100:.1f}% per hour** "
                            f"(≈ {rec.risk_before * 24:.1f} trips expected in the next 24 h). "
                            "Holding each cause at its typical level would remove:")
                for r in rcs[:4]:
                    st.markdown(f"- **{r['variable']}** (now {r['current']:.2f}, typical {r['typical']:.2f} "
                                f"{UNITS.get(r['variable'], '')}): **{r['contribution'] * 100:.0f}%** of the risk")
                st.caption("Root causes are found by simulated intervention, not by correlation.")
            elif it.kind == "advice":
                _, rec_text, _ = cached_recommendation(end, target)
                st.markdown(rec_text)
            else:
                st.markdown("I did not understand that. Try naming a variable and a change, for example "
                            "*“reduce load by 5%”*, or ask *“why is the risk high?”* or *“what should I do?”*.\n\n"
                            "Variables I know: " + ", ".join(f"`{v}`" for v in allowed))

# =============================================================== 6 correlation vs causation
with tabs[6]:
    corr, imp, rank, rows, auc = corr_vs_cause(end)
    st.markdown("A gradient-boosting model predicts failures well "
                f"(AUC **{auc:.2f}**), but its *what-if* answers are wrong, because prediction ≠ intervention.")
    st.plotly_chart(viz.compare_bars(rows), width="stretch")
    t = pd.DataFrame([{
        "variable": r["variable"],
        "correlation with failure": round(corr[r["variable"]], 3),
        "ML importance rank": rank[r["variable"]],
        "change tested": r["label"],
        "naive ML says": pct(-r["naive"]) + " risk",
        "CausalTwin says": pct(-r["twin"]) + " risk",
        "real plant": pct(-r["true"]) + " risk",
    } for r in rows])
    st.dataframe(t, hide_index=True, width="stretch")
    agg = None
    if evaluation:
        e = pd.DataFrame(evaluation["effects"])
        e["wrong"] = (e["true"].abs() > 0.02) & (e["naive"] * e["true"] < 0)
        agg = e.groupby(["variable", "change"]).agg(true=("true", "mean"), naive=("naive", "mean"),
                                                    twin=("twin", "mean"), wrong=("wrong", "mean"))
    st.markdown(f"- **vibration** is ranked #{rank['vibration']} by the ML model, which claims damping it "
                f"changes risk by {pct(-rows[2]['naive'])}. The real effect is **0%**: it is a *symptom* of a hot "
                "motor, and the twin has no arrow vibration → failure.")
    if agg is not None:
        pw = agg.loc[("pump_speed", 0.10)]
        ld = agg.loc[("load", -0.07)]
        st.markdown(
            f"- **pump speed**: a controller speeds the pump up whenever the coolant is hot, so the pump looks "
            f"*positively* related to failures. Across {len(e[e.variable == 'pump_speed'])} out-of-sample tests the "
            f"naive model gets the **direction wrong {pw['wrong'] * 100:.0f}% of the time** and on average "
            f"predicts {pct(-pw['naive'])} for +10% pump speed (real: {pct(-pw['true'])}; twin: {pct(-pw['twin'])}). "
            "The twin models the feedback loop (coolant_temp → pump_speed) explicitly.\n"
            f"- **load** is the real main lever: −7% load really changes risk by {pct(-ld['true'])} on average; "
            f"the naive model sees only {pct(-ld['naive'])}; the twin predicts {pct(-ld['twin'])}.\n"
            "- **humidity** moves with the weather (a common cause) and has no effect at all; the naive model "
            "still assigns it an effect.")

# =============================================================== 7 evaluation
with tabs[7]:
    if not evaluation:
        st.info("Run `python scripts/precompute.py` to create the evaluation.")
    else:
        ev = pd.DataFrame(evaluation["effects"])
        es = evaluation["effects_summary"]
        a, b, c, d = st.columns(4)
        a.metric("Mean abs. error (twin)", f"{es['twin']['mae_pct_points']:.1f} pts",
                 delta=f"naive {es['naive']['mae_pct_points']:.1f} pts", delta_color="off", delta_arrow="off")
        b.metric("Direction correct (twin)", f"{es['twin']['sign_accuracy'] * 100:.0f}%",
                 delta=f"naive {es['naive']['sign_accuracy'] * 100:.0f}%", delta_color="off", delta_arrow="off")
        c.metric("Rank correlation with truth", f"{es['twin']['spearman']:.2f}",
                 delta=f"naive {es['naive']['spearman']:.2f}", delta_color="off", delta_arrow="off")
        d.metric("Error on decoys (vibration, humidity)", f"{es['twin']['decoy_mae_pct_points']:.1f} pts",
                 delta=f"naive {es['naive']['decoy_mae_pct_points']:.1f} pts", delta_color="off", delta_arrow="off")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(viz.scatter_truth(ev, f"{len(ev)} what-if questions: predicted vs real (out-of-sample)"),
                            width="stretch")
        with c2:
            rr = pd.DataFrame(evaluation["recommendations"])
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 60], y=[0, 60], mode="lines", line=dict(dash="dash", color="#ADB5BD"),
                                     name="perfect"))
            for regime, col in [("A", viz.C_TWIN), ("B", viz.C_ALT)]:
                sub = rr[rr["regime"] == regime]
                fig.add_trace(go.Scatter(x=sub["true"] * 100, y=sub["predicted"] * 100, mode="markers",
                                         text=sub["label"], name=f"regime {regime}",
                                         marker=dict(color=col, size=8, opacity=0.75)))
            fig.update_xaxes(title="real risk reduction (%)")
            fig.update_yaxes(title="predicted risk reduction (%)")
            st.plotly_chart(viz._layout(fig, f"{len(rr)} recommendations: predicted vs real", 420), width="stretch")
        gm = pd.DataFrame([{"window end": x["end"], "precision": x["metrics"]["precision"],
                            "recall": x["metrics"]["recall"], "regime": x["regime"]} for x in rolling["windows"]])
        import plotly.express as px
        fig = px.line(gm, x="window end", y=["precision", "recall"], markers=True,
                      color_discrete_sequence=[viz.C_TWIN, viz.C_ALT])
        fig.add_vline(x=10000, line_dash="dash", line_color=viz.C_RISK, annotation_text="fan fails")
        fig.update_yaxes(title="score")
        st.plotly_chart(viz._layout(fig, "Causal-graph accuracy in every rolling window", 300), width="stretch")
        st.markdown("**Robustness: graph recovery on 5 independently generated plants**")
        st.dataframe(pd.DataFrame(evaluation["graph_seeds"])[["seed", "regime", "precision", "recall", "f1"]].round(2),
                     hide_index=True, width="stretch")

# =============================================================== 8 your data
with tabs[8]:
    st.markdown("Use the same engine on **any** time-series CSV: cloud metrics, energy, logistics, sensors. "
                "One row per time step, numeric columns, and a target column (0/1 events or a KPI to lower).")
    sample = os.path.join(ROOT, "data", "sample_cloud_service.csv")
    if os.path.exists(sample):
        st.download_button("⬇️ Download a sample (cloud micro-service incidents)", open(sample, "rb").read(),
                           "sample_cloud_service.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        u = pd.read_csv(up)
        num = [c for c in u.columns if pd.api.types.is_numeric_dtype(u[c])]
        st.dataframe(u.head(), width="stretch")
        c1, c2, c3 = st.columns(3)
        time_like = [c for c in u.columns if c.lower() in ("hour", "time", "timestamp", "t", "date", "datetime", "step")]
        tgt = c1.selectbox("Target (what you want to prevent)", num, index=len(num) - 1)
        topts = ["(none)"] + list(u.columns)
        tcol = c2.selectbox("Time column (optional)", topts, index=topts.index(time_like[0]) if time_like else 0)
        tau = c3.slider("Max delay to consider (steps)", 1, 6, 3)
        cand = [c for c in num if c not in (tgt, tcol) and c not in time_like]
        feats = st.multiselect("Variables to include", cand, default=cand[:12])
        levers = st.multiselect("Levers you can change", feats, default=feats[:2])
        clock = st.checkbox("Add daily-cycle clock inputs (hourly data)", value=False, disabled=tcol == "(none)")
        rows_max = st.slider("Use the last N rows", 500, max(len(u), 500), min(len(u), 4000), 500)
        if st.button("🔍 Discover causes and recommend", type="primary") and feats:
            d = u.tail(rows_max).reset_index(drop=True).copy()
            d = d.dropna(subset=feats + [tgt])
            if tcol == "(none)" or not pd.api.types.is_numeric_dtype(d[tcol]):
                d["_step"] = np.arange(len(d))
                tc = "_step"
            else:
                tc = tcol
            if clock:
                d = add_time_features(d, tc)
            vars_ = (TIME_VARS if clock else []) + feats + [tgt]
            cfg = DiscoveryConfig(tau_max=tau, sink_vars=[tgt], known_vars=TIME_VARS if clock else [])
            with st.spinner("Running PCMCI …"):
                g = discover(d, vars_, cfg)
            binary = set(np.unique(d[tgt].dropna())) <= {0, 1}
            tw = CausalTwin(g, tgt, binary_vars=[tgt] if binary else [], time_col=tc).fit(d)
            st.graphviz_chart(viz.graph_dot(g, tgt, levers, show_clock=clock), width="stretch")
            hist = d.iloc[-(tw.tau_max + 2):]
            act = {v: {"label": v, "directions": [-1, 1], "max_pct": 30, "cost_per_pct": 1.0} for v in levers}
            # try both directions per lever; keep the helpful one
            best_act = {}
            for v in levers:
                ups = [tw.effect(hist, {v: {"kind": "scale", "value": s * 0.1}}, 24)["relative_reduction"]
                       for s in (-1, 1)]
                best_act[v] = {**act[v], "directions": [-1 if ups[0] >= ups[1] else 1]}
            rec_u = recommend(tw, hist, best_act, target, horizon=24)
            st.markdown(explain_recommendation(rec_u, tw, hist, {}, 24))
            if rec_u.curves:
                st.plotly_chart(viz.effect_curves(rec_u.curves, target), width="stretch")
            with st.expander("Learned equations"):
                for v in vars_:
                    if v in tw.mechanisms:
                        st.code(tw.mechanisms[v].describe(), language="text")
            st.caption("Assumptions (state them in any report): all important common causes are measured, "
                       "effects take ≥ 1 time step, and the system is roughly stable within the window.")

# =============================================================== auto-play tick
if st.session_state.get("playing"):
    import time
    time.sleep(2.0)
    st.session_state["_advance"] = True
    st.rerun()
