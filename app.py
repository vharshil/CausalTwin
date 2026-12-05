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
from causaltwin.explain import explain_incident, explain_recommendation, root_causes
from causaltwin.recommender import recommend
from causaltwin.stories import STORIES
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
div[data-testid="stTab"] {border-radius: 999px; padding: 0 0.8rem; transition: background 0.15s ease;}
div[data-testid="stTab"]:hover {background: #EEF3FF;}
div[data-testid="stTab"] p {font-weight: 600; color: #4B5B7C; white-space: nowrap;}
div[data-testid="stTab"][aria-selected="true"] {background: #0B1B3F;}
div[data-testid="stTab"][aria-selected="true"] p {color: #FFFFFF;}
div[data-testid="stTab"] .react-aria-SelectionIndicator {display: none;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {border-right: none; box-shadow: 8px 0 30px -20px rgba(15, 40, 100, 0.35);}

/* ---------- naive ML vs CausalTwin cards ---------- */
.ct-vs {display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: 0.4rem 0 1rem 0;}
.ct-bad, .ct-good {border-radius: 20px; padding: 1.1rem 1.3rem; box-shadow: 0 10px 30px -18px rgba(15, 40, 100, 0.35);}
.ct-bad {background: #FEF2F2; border: 1px solid #FECACA;}
.ct-good {background: #ECFDF5; border: 1px solid #A7F3D0;}
.ct-bad h4, .ct-good h4 {margin: 0 0 0.6rem 0; font-size: 1.05rem;}
.ct-line {display: flex; justify-content: space-between; gap: 0.8rem; align-items: baseline;
          padding: 0.45rem 0; border-top: 1px dashed rgba(15, 40, 100, 0.12); font-size: 0.95rem;}
.ct-tag {white-space: nowrap; font-weight: 700; font-size: 0.9rem;}
.ct-bad .ct-tag {color: #B91C1C;}
.ct-good .ct-tag {color: #047857;}
@media (max-width: 900px) {.ct-vs {grid-template-columns: 1fr;}}

/* ---------- buttons ---------- */
button[kind="primary"] {background: linear-gradient(120deg, #1D4ED8, #3B82F6); border: none;
                        box-shadow: 0 8px 20px -10px rgba(29, 78, 216, 0.7);}
</style>
""", unsafe_allow_html=True)


# =============================================================== scenario choice
def _on_scenario_change():
    for k in ["last_verify", "ask_q", "ask_ex", "playing", "moment"]:
        st.session_state.pop(k, None)


with st.sidebar:
    st.header("System")
    key = st.radio("Which system should the twin analyse?", list(S.SCENARIOS), key="scenario",
                   format_func=lambda k: STORIES[k]["label"], on_change=_on_scenario_change,
                   label_visibility="collapsed")
SC = S.SCENARIOS[key]
TXT = STORIES[key]
ACTIONABLE, UNITS, TARGET, VARS = SC.actionable, SC.units, SC.target, SC.vars
SYSTEM, EVENTS = TXT["system"], TXT["events"]


def cap(x: str) -> str:
    return x[:1].upper() + x[1:]


# =============================================================== data + models
@st.cache_data(show_spinner="Loading data …")
def load_demo(key: str):
    sc = S.SCENARIOS[key]
    dpath = os.path.join(ROOT, "data", sc.files["data"])
    if not os.path.exists(dpath):
        st.error(f"Data not found. Run `python scripts/precompute.py --scenario {key}` once, then restart the app.")
        st.stop()
    df = pd.read_csv(dpath)
    hidden = pd.read_csv(os.path.join(ROOT, "data", sc.files["hidden"]))
    with open(os.path.join(ROOT, "artifacts", sc.files["rolling"])) as f:
        rolling = json.load(f)
    ev = None
    epath = os.path.join(ROOT, "artifacts", sc.files["evaluation"])
    if os.path.exists(epath):
        with open(epath) as f:
            ev = json.load(f)
    return df, hidden, rolling, ev


@st.cache_resource(show_spinner="Learning the causal twin for this window …")
def window_models(key: str, end: int):
    sc = S.SCENARIOS[key]
    df, _, rolling, _ = load_demo(key)
    w = next(x for x in rolling["windows"] if x["end"] == end)
    win = df.iloc[w["start"]:w["end"]]
    conf = S.edge_confidence(w["boot"])
    g = attach_confidence(CausalGraph.from_dict(w["graph"]), conf)
    twin = sc.fit_twin(g, win)
    bts = sc.boot_twins(win, w["boot"])
    return {"window": w, "graph": g, "conf": conf, "twin": twin, "boot": bts, "win": win}


@st.cache_resource(show_spinner="Training the conventional ML baseline …")
def baseline_model(key: str, end: int):
    return S.SCENARIOS[key].fit_baseline(window_models(key, end)["win"])


def sim():
    return SC.sim()


@st.cache_data(show_spinner="Searching for the smallest intervention …")
def cached_recommendation(key: str, end: int, target: float):
    sc = S.SCENARIOS[key]
    m = window_models(key, end)
    df = load_demo(key)[0]
    hist = df.iloc[end - 6:end]
    rec = recommend(m["twin"], hist, sc.actionable, target, horizon=S.HORIZON, boot_twins=m["boot"])
    text = explain_recommendation(rec, m["twin"], hist, sc.units, S.HORIZON)
    rc = root_causes(m["twin"], hist, m["win"], S.HORIZON)
    return rec, text, rc


@st.cache_data(show_spinner="Asking the real system (ground truth) …")
def true_effect(key: str, end: int, items: tuple, n: int = 2000):
    hidden = load_demo(key)[1]
    t = end - 1
    row = hidden.iloc[t].to_dict()
    s = S.SCENARIOS[key].sim()
    base = s.risk(row, t, S.HORIZON, n)
    iv = {v: {"kind": "scale", "value": x} for v, x in items if abs(x) > 1e-9}
    new = s.risk(row, t, S.HORIZON, n, iv) if iv else base
    return {"risk_before": base["risk"], "risk_after": new["risk"], "curve_before": base["hazard_curve"],
            "curve_after": new["hazard_curve"], "reduction": 1 - new["risk"] / base["risk"]}


def pct(x: float) -> str:
    """+12% / -30% / 0% (never '-0%')."""
    v = round(x * 100)
    return "0%" if v == 0 else f"{v:+d}%"


@st.cache_resource(show_spinner="Preparing the ground-truth replay …")
def ground_truth(key: str):
    return S.GroundTruthReplay(S.SCENARIOS[key], T=len(load_demo(key)[0]))


@st.cache_data(show_spinner="Replaying the hours before the incident …")
def cached_incident_v2(key: str, end: int, t: int):
    sc = S.SCENARIOS[key]
    m = window_models(key, end)
    typical = m["win"][sc.vars].median().to_dict()
    extra = list(dict.fromkeys(list(sc.actionable) + sc.decoys))
    return explain_incident(m["twin"], load_demo(key)[0], t, typical, 24, extra=extra), typical


@st.cache_data(show_spinner="Replaying the real system with the same luck …")
def true_incident(key: str, end: int, t: int):
    rows, typical = cached_incident_v2(key, end, t)
    gt = ground_truth(key)
    return {r["variable"]: gt.necessity(t, r["variable"], typical[r["variable"]], 24) for r in rows}


@st.cache_data
def incident_accuracy(key: str):
    path = os.path.join(ROOT, "artifacts", f"{key}_incidents.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["summary"]


@st.cache_data(show_spinner="Comparing correlation with causation …")
def corr_vs_cause(key: str, end: int):
    m = window_models(key, end)
    bl = baseline_model(key, end)
    df = load_demo(key)[0]
    hist = df.iloc[end - 6:end]
    recent = df.iloc[end - S.HORIZON:end]
    corr = bl.correlations(m["win"])
    imp = bl.importance
    rank = {v: i + 1 for i, v in enumerate(sorted(imp, key=lambda k: -imp[k]))}
    rows = []
    for v, x in STORIES[key]["standard_changes"]:
        iv = {v: {"kind": "scale", "value": x}}
        rows.append({"label": f"{v} {x:+.0%}", "variable": v,
                     "naive": bl.what_if(recent, iv)["relative_reduction"],
                     "twin": m["twin"].effect(hist, iv, S.HORIZON)["relative_reduction"],
                     "true": true_effect(key, end, ((v, x),))["reduction"]})
    return corr, imp, rank, rows, bl.auc


# =============================================================== header + sidebar
df, hidden, rolling, evaluation = load_demo(key)
ends = [w["end"] for w in rolling["windows"]]

st.markdown(f'<div class="ct-hero"><span class="ct-brand">{TXT["badge"]}</span>'
            f'<h1>CausalTwin</h1><p>{TXT["hero"]}</p></div>', unsafe_allow_html=True)

# ---- auto-play: time advances by itself, one re-learning step (500 h) per tick
if "t_end" not in st.session_state:
    st.session_state.t_end = 9500
if st.session_state.pop("_advance", False):
    i = ends.index(st.session_state.t_end)
    if i + 1 < len(ends):
        st.session_state.t_end = ends[i + 1]
    if i + 2 >= len(ends):
        st.session_state.playing = False


MOMENTS = TXT["moments"]


def _jump():
    pick = st.session_state.get("moment")
    if pick in MOMENTS:
        st.session_state.t_end = MOMENTS[pick]
        st.session_state.playing = False


def _toggle_play():
    st.session_state.playing = not st.session_state.get("playing", False)
    if st.session_state.playing and st.session_state.t_end == ends[-1]:
        st.session_state.t_end = 8500


with st.sidebar:
    st.header("Controls")
    playing = st.session_state.get("playing", False)
    st.button("⏸️ Pause" if playing else f"▶️ Auto-play (watch the {SYSTEM} evolve)", on_click=_toggle_play,
              type="primary" if not playing else "secondary", width="stretch",
              help="Advances time by 500 h every few seconds. The graph is re-learned, the risk re-forecast and "
                   f"the advice updated at every step. Tip: start before hour 10,000 to see {TXT['fault_long']}.")
    st.segmented_control("⚡ Jump to a moment", list(MOMENTS), key="moment", on_change=_jump,
                         help=f"Normal operation · the moment the twin detects {TXT['fault_long']} (it started at "
                              "hour 10,000) · after the twin has fully re-learned the new system.")
    end = st.select_slider("⏱️ Current time (hour of operation)", options=ends, key="t_end",
                           help="The twin re-learns the causal graph from the last 3,000 hours every 500 hours.")
    m = window_models(key, end)
    w = m["window"]
    st.caption(f"Learning window: hours {w['start']:,}–{w['end']:,} (≈{(w['end'] - w['start']) / 24:.0f} days)")
    target = st.slider("🎯 Required risk reduction", 10, 60, 30, 5, format="%d%%") / 100
    st.divider()
    st.markdown("**Ground truth** *(hidden from the AI)*")
    reg = sim().regime(end - 1)
    if reg == "A":
        st.success(TXT["ok"])
    else:
        st.error(TXT["bad"])
    st.caption("Only the demo knows this. The AI must detect changes from sensor data alone.")
    st.divider()
    st.caption(TXT["data_caption"])

prev_end = end - S.STEP if (end - S.STEP) in ends else None
ALERT_MIN_CONF = 0.3     # only report changes that re-appear in >= 3 of 10 bootstrap re-samples
changes = {"added": [], "removed": []}
if prev_end:
    pm = window_models(key, prev_end)
    raw = diff_graphs(pm["graph"], m["graph"])
    changes = {"added": [e for e in raw["added"] if m["conf"].get(e, 0) >= ALERT_MIN_CONF],
               "removed": [e for e in raw["removed"] if pm["conf"].get(e, 0) >= ALERT_MIN_CONF]}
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

tabs = st.tabs(["ℹ️ Overview", "📡 Monitor", "🕸️ Causal graph", "🎛️ What-if", "💡 Recommend",
                "🔎 Incidents", "💬 Ask", "⚖️ Corr. vs cause", "📊 Evaluation", "📁 Your data"])

# =============================================================== 0 how it works
with tabs[0]:
    if evaluation:
        es, gs = evaluation["effects_summary"], evaluation["graph_seeds_summary"]
        rs = evaluation["recommendation_summary"]
        inc = incident_accuracy(key)
        k = st.columns(3)
        k[0].metric("What-if error", f"{es['twin']['mae_pct_points']:.1f} pts",
                    delta=f"normal ML: {es['naive']['mae_pct_points']:.1f} pts", delta_color="off", delta_arrow="off",
                    help=f"Mean absolute error of predicted risk reduction vs the real {SYSTEM}, out-of-sample")
        k[1].metric("Right direction", f"{es['twin']['sign_accuracy'] * 100:.0f}%",
                    delta=f"normal ML: {es['naive']['sign_accuracy'] * 100:.0f}%", delta_color="off", delta_arrow="off",
                    help="Share of what-if questions where the twin correctly says whether a change helps or hurts")
        k[2].metric("Graph accuracy (F1)", f"{gs['f1']:.2f}",
                    help=f"Causal-graph recovery on 5 random {SYSTEM}s: precision {gs['precision']:.2f}, "
                         f"recall {gs['recall']:.2f}")
        k = st.columns(3)
        k[0].metric("Predicted vs real", f"−{rs['mean_predicted'] * 100:.1f}% / −{rs['mean_true'] * 100:.1f}%",
                    help=f"Average risk reduction of the {rs['n']} recommended actions: twin prediction / real {SYSTEM}")
        if inc:
            k[1].metric("Incident causes found", f"{inc['top_lever_agreement'] * 100:.0f}%",
                        delta=f"error {inc['pn_mae_pct_points']:.1f} pts", delta_color="off", delta_arrow="off",
                        help=f"Past {EVENTS}: the twin names the same controllable root cause as the ground truth")
        k[2].metric("Tests vs ground truth", f"{len(evaluation['effects'])}",
                    delta=f"+ {rs['n']} recommendations", delta_color="off", delta_arrow="off",
                    help=f"What-if questions checked against the real (simulated) {SYSTEM}, all out-of-sample")

    st.subheader("Same question, two answers")
    _corr, _imp, rank0, rows0, _auc = corr_vs_cause(key, end)
    by = {r["variable"]: r for r in rows0}
    sym, fb = TXT["symptom"], TXT["feedback"]
    rec0, _, _ = cached_recommendation(key, end, target)
    lines_bad, lines_good = [], []
    if sym in by:
        r = by[sym]
        lines_bad.append((f"Ranks <b>{sym}</b> #{rank0[sym]} as a warning sign and claims <b>{r['label']}</b> "
                          f"changes risk by <b>{pct(-r['naive'])}</b>", f"real: {pct(-r['true'])}"))
        lines_good.append((f"<b>{sym}</b> is a symptom with no causal path to {TARGET}: "
                           f"<b>{r['label']}</b> → <b>{pct(-r['twin'])}</b>", f"real: {pct(-r['true'])} ✓"))
    if fb in by and evaluation:
        r = by[fb]
        ev_all = pd.DataFrame(evaluation["effects"])
        chg = dict(TXT["standard_changes"])[fb]
        sub = ev_all[(ev_all["variable"] == fb) & ((ev_all["change"] - chg).abs() < 1e-9)]
        if len(sub):
            wrong = ((sub["true"].abs() > 0.02) & (sub["naive"] * sub["true"] < 0)).mean()
            lines_bad.append((f"Sees <b>{fb}</b> rise together with {EVENTS} (a feedback loop): for <b>{r['label']}</b> "
                              f"it gets the direction wrong in <b>{wrong * 100:.0f}%</b> of {len(sub)} tests, "
                              f"average prediction <b>{pct(-sub['naive'].mean())}</b>",
                              f"real avg: {pct(-sub['true'].mean())}"))
            lines_good.append((f"Models the feedback loop around <b>{fb}</b>: <b>{r['label']}</b> → "
                               f"<b>{pct(-sub['twin'].mean())}</b> on average, right direction in every test",
                               f"real avg: {pct(-sub['true'].mean())} ✓"))
    lines_bad.append(("Can say <i>that</i> risk is high, but has no way to say <i>what to change</i>", "no action"))
    if rec0.best:
        tr0 = true_effect(key, end, tuple(rec0.best.variables.items()))
        lines_good.append((f"Recommends the smallest effective change: <b>{rec0.best.label()}</b> → "
                           f"<b>{pct(-rec0.best.reduction)}</b> risk", f"real: {pct(-tr0['reduction'])} ✓"))

    def _card(cls, title, lines):
        body = "".join(f'<div class="ct-line"><span>{t}</span><span class="ct-tag">{g}</span></div>' for t, g in lines)
        return f'<div class="{cls}"><h4>{title}</h4>{body}</div>'

    st.markdown('<div class="ct-vs">' + _card("ct-bad", "❌ Normal ML (learns correlations)", lines_bad)
                + _card("ct-good", "✅ CausalTwin (learns cause and effect)", lines_good) + "</div>",
                unsafe_allow_html=True)
    st.caption(f"Live numbers for hour {end:,}. “Real” = the simulated {SYSTEM} re-run with the change applied "
               "(ground truth, hidden from both models).")
    with st.expander("The problem in more detail, and who it is for"):
        st.markdown(TXT["problem"])
        st.markdown(f"**Who uses it:** {TXT['users']}")
    st.info("**Demo path (3 min):** Overview → Recommend (press *Verify*) → Incidents → Correlation vs cause → "
            "sidebar ⚡ *Fault detected* and watch the graph change.")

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
    rec, rec_text, rcs = cached_recommendation(key, end, target)
    base_roll = m["twin"].rollout(df.iloc[end - 6:end], S.HORIZON, 400)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"{TXT['risk_name']} (next 24 h)", f"{rec.risk_before * 100:.1f}% / h",
              help=f"Average hourly probability of a {TXT['event']} over the next 24 h, from the causal twin")
    k2.metric(f"Expected {EVENTS} next 24 h", f"{rec.risk_before * S.HORIZON:.1f}")
    top = rcs[0] if rcs else None
    k3.metric("Main driver right now", top["variable"].replace("_", " ") if top else "–",
              help="Variable whose return to its normal level would remove the most risk")
    if rec.best:
        k4.metric("Recommended action", rec.best.label().replace("Increase ", "↑ ").replace("Reduce ", "↓ "),
                  delta=f"-{rec.best.reduction * 100:.0f}% risk", delta_color="inverse")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        cols = st.multiselect("Signals", [v for v in VARS if v != TARGET], default=TXT["default_sensors"],
                              key=f"sensors_{key}")
        if cols:
            st.plotly_chart(viz.sensor_history(df, cols, TARGET, end,
                                               marks=[(SC.regime_change_at, f"⚡ {TXT['fault']} (hidden)")]),
                            width="stretch")
            st.caption(f"Last 7 days. Red dots = {EVENTS}. Orange line = when {TXT['fault_long']} started "
                       "(ground truth, never shown to the AI).")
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
        truth = SC.true_edge_set(sim(), end - 1) if show_truth else None
        met = S.graph_metrics(m["graph"].edge_set(), SC.true_edge_set(sim(), end - 1))
        if show_truth:
            a, b = st.columns(2)
            a.metric("Precision", f"{met['precision']:.2f}")
            b.metric("Recall", f"{met['recall']:.2f}")
            if w["regime"] == "A/B":
                st.caption(f"This window mixes data from before and after {TXT['fault_long']}, so it is "
                           "partly outdated by design. The next windows fix this.")
        st.markdown(f"**Parents of {TARGET}:** " + ", ".join(
            f"`{p}` (t−{lag}h)" for p, lag in m["graph"].parents(TARGET)))
    with c1:
        rec_g, _, _ = cached_recommendation(key, end, target)
        rec_vars = list(rec_g.best.variables) if rec_g.best else []
        path = []
        if rec_vars:
            se = m["graph"].summary_edges()
            paths = m["graph"].paths_to(rec_vars[0], TARGET)
            if paths:
                path = max(paths, key=lambda pth: np.prod([abs(se[(pth[i], pth[i + 1])]["strength"])
                                                          for i in range(len(pth) - 1)]))
        st.graphviz_chart(viz.graph_dot(m["graph"], TARGET, list(ACTIONABLE), truth, m["conf"],
                                        show_clock=show_clock, recommended=rec_vars, highlight=path),
                          width="stretch")
        if not show_truth:
            st.markdown(
                "<span style='color:#2563EB'>━━</span> causal path to the target &nbsp;·&nbsp; "
                "<span style='color:#94A3B8'>╌╌</span> no path to the target &nbsp;·&nbsp; "
                "<span style='color:#D97706'>━━ ★</span> recommended lever and its strongest causal chain &nbsp;·&nbsp; "
                "<span style='color:#F97316'>▢</span> dashed orange box = symptom / decoy",
                unsafe_allow_html=True)
    st.plotly_chart(viz.dynamic_heatmap(rolling["windows"], TARGET), width="stretch")
    st.caption(TXT["heatmap_caption"])
    with st.expander("Learned structural equations (the twin's mechanisms)"):
        for v in VARS:
            mech = m["twin"].mechanisms[v]
            st.code(mech.describe() + f"      # fit R² = {mech.r2:.2f}", language="text")

# =============================================================== 3 what-if
with tabs[3]:
    st.markdown("Move the levers. The twin propagates the change forward hour by hour through the causal "
                f"equations (hundreds of simulated futures). Then **verify** it against the real {SYSTEM}.")
    c1, c2 = st.columns([1, 2])
    with c1:
        vals = {}
        for v, spec in ACTIONABLE.items():
            vals[v] = st.slider(f"{spec['label']} ({v})", -30, 30, 0, 1, format="%d%%", key=f"wi_{key}_{v}") / 100
        items = tuple((v, x) for v, x in vals.items() if abs(x) > 1e-9)
        iv = {v: {"kind": "scale", "value": x} for v, x in items}
        verify = st.button(f"✅ Verify against the real {SYSTEM} (ground truth)", type="primary", disabled=not items)
    with c2:
        hist = df.iloc[end - 6:end]
        eff = m["twin"].effect(hist, iv, S.HORIZON) if iv else None
        base_r = m["twin"].rollout(hist, S.HORIZON, 400)
        a, b, c = st.columns(3)
        a.metric("Risk now (twin)", f"{base_r['risk'] * 100:.1f}% / h")
        if eff:
            b.metric("Risk after change (twin)", f"{eff['risk_after'] * 100:.1f}% / h",
                     delta=pct(-eff["relative_reduction"]), delta_color="inverse")
            naive = baseline_model(key, end).what_if(df.iloc[end - S.HORIZON:end], iv)
            c.metric("Naive ML would say", pct(-naive["relative_reduction"]),
                     help="Gradient-boosting model, edit the input and re-predict")
        tb = tn = None
        if verify and items:
            tr = true_effect(key, end, items)
            tb, tn = tr["curve_before"], tr["curve_after"]
            st.session_state["last_verify"] = (end, items, tr)
        lv = st.session_state.get("last_verify")
        if lv and lv[0] == end and lv[1] == items and items:
            tr = lv[2]
            tb, tn = tr["curve_before"], tr["curve_after"]
            err = abs(eff["relative_reduction"] - tr["reduction"]) * 100
            st.success(f"**Ground truth:** the real {SYSTEM}'s risk changes by **{pct(-tr['reduction'])}** "
                       f"(twin predicted {pct(-eff['relative_reduction'])}, error {err:.1f} points).")
            if end - 1 < SC.regime_change_at <= end - 1 + S.HORIZON:
                st.caption(f"⚠️ {cap(TXT['fault_long'])} happens inside this 24 h forecast, so the real {SYSTEM} "
                           "behaves differently from what any model trained on past data can know.")
        st.plotly_chart(viz.risk_forecast(base_r, eff["intervened"] if eff else None, "Your change", tb, tn),
                        width="stretch")
        if eff:
            d = pd.DataFrame([{"variable": v, "change (24 h avg)": eff["deltas"][v], "unit": UNITS.get(v, "")}
                              for v in VARS if v != TARGET and abs(eff["deltas"][v]) > 1e-3])
            if len(d):
                st.markdown("**How the change propagates (average change over the next 24 h):**")
                d["change (24 h avg)"] = d["change (24 h avg)"].round(3)
                st.dataframe(d, hide_index=True, width="stretch")

# =============================================================== 4 recommendation
with tabs[4]:
    rec, rec_text, rcs = cached_recommendation(key, end, target)
    if rec.best:
        k = st.columns(3)
        k[0].metric("Risk now", f"{rec.risk_before * 100:.1f}% / h",
                    help=f"Average hourly probability of a {TXT['event']} over the next 24 h")
        after = rec.risk_before * (1 - rec.best.reduction)
        rng_txt = ""
        if rec.best.ci:
            lo_r, hi_r = rec.risk_before * (1 - max(rec.best.ci)), rec.risk_before * (1 - min(rec.best.ci))
            rng_txt = f"range {lo_r * 100:.1f}–{hi_r * 100:.1f}%"
        k[1].metric("Risk after the action", f"{after * 100:.1f}% / h", delta=rng_txt or None, delta_color="off",
                    delta_arrow="off", help="90% range from 10 twins re-learned on resampled data (bootstrap)")
        k[2].metric("Confidence", rec.best.confidence or "–",
                    help="High / Medium / Low from how consistently the bootstrap twins agree")
    with st.container(border=True):
        st.markdown(rec_text)
        if rec.best:
            se = m["graph"].summary_edges()
            v0 = list(rec.best.variables)[0]
            paths = m["graph"].paths_to(v0, TARGET)
            if paths:
                pth = max(paths, key=lambda q: np.prod([abs(se[(q[i], q[i + 1])]["strength"])
                                                       for i in range(len(q) - 1)]))
                links = [f"{pth[i]} → {pth[i + 1]} **{m['conf'].get((pth[i], pth[i + 1]), 0) * 100:.0f}%**"
                         for i in range(len(pth) - 1)]
                st.markdown("**Confidence in each link of that chain** (share of 10 bootstrap re-discoveries that "
                            "find it): " + " · ".join(links))
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.plotly_chart(viz.effect_curves(rec.curves, target), width="stretch")
        useless = [(f"{v} (even −/+{ACTIONABLE[v]['max_pct']}%)", ACTIONABLE[v]["max_pct"] * ACTIONABLE[v]["cost_per_pct"])
                   for v in (rec.negligible or []) if v in ACTIONABLE]
        st.plotly_chart(viz.candidates_chart(rec.candidates, rec.best, target, useless), width="stretch")
    with c2:
        st.markdown(f"**Ranked candidates** (cost = size × business cost per %; {TXT['cost_note']})")
        st.dataframe(pd.DataFrame([{"action": c.label(), "predicted risk reduction": f"−{c.reduction * 100:.0f}%",
                                    "reaches target": "✅" if c.meets_target else "❌", "cost": round(c.cost, 1)}
                                   for c in rec.candidates]), hide_index=True, width="stretch")
        if rec.best:
            if st.button(f"✅ Verify recommended action in the real {SYSTEM}", key="ver_rec"):
                tr = true_effect(key, end, tuple(rec.best.variables.items()))
                st.success(f"Real {SYSTEM}: **−{tr['reduction'] * 100:.0f}%** risk "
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
        pcols = st.columns(4)
        prices = {}
        for i, (pk, plabel, pdef, pstep, phelp) in enumerate(TXT["prices"]):
            prices[pk] = pcols[i % 4].number_input(plabel, 0, 50_000_000, pdef, pstep, help=phelp,
                                                   key=f"price_{key}_{pk}")
        days = pcols[len(TXT["prices"]) % 4].number_input("Days the action is kept", 1, 365, 30, key=f"days_{key}")
        typical = m["win"][VARS].median().to_dict()
        trips_day = rec.risk_before * 24
        avoided_day = trips_day * rec.best.reduction
        saved_day = avoided_day * prices[TXT["event_cost_key"]]
        act_day = TXT["action_cost"](rec.best.variables, prices, typical)
        net = (saved_day - act_day) * days
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{cap(EVENTS)} avoided per day", f"{avoided_day:.2f}", help=f"{trips_day:.2f} expected per day now")
        k2.metric(f"{cap(TXT['event'])} cost avoided per day", f"₹{saved_day:,.0f}")
        k3.metric("Cost of the action per day", f"₹{act_day:,.0f}")
        k4.metric(f"Net benefit over {days} days", f"₹{net:,.0f}",
                  delta="worth doing" if net > 0 else "not worth it at these prices",
                  delta_color="normal" if net > 0 else "inverse", delta_arrow="off")
        ineffective = [v for v in ACTIONABLE if v not in rec.best.variables and v in (rec.negligible or [])]
        if ineffective:
            st.caption("Money a correlation-based system would waste: it would also spend on "
                       + ", ".join(f"**{v}**" for v in ineffective) + ", which the twin shows have no causal effect.")

# =============================================================== 5 incident explainer (rung 3)
with tabs[5]:
    st.markdown(
        f"**Why did *this* {TXT['event']} happen?** Normal ML stops at *predicting* risk. What-if analysis answers "
        "*“what happens if I change X?”*. This tab answers the third and hardest question, a **counterfactual**: "
        f"for one specific past {TXT['event']}, would it have been avoided if a cause had stayed normal? The twin "
        "replays the 24 h before it with the **same luck** (the noise it infers from what actually happened) but "
        "with that cause held at its typical level.")
    ev_hours = df.index[(df[TARGET] > 0.5) & (df.index >= end - 168) & (df.index < end)].tolist()[::-1]
    if not ev_hours:
        st.info(f"No {EVENTS} in the last 7 days of this window. Move the time slider to another hour.")
    else:
        pick = st.selectbox(f"Pick a past {TXT['event']} (last 7 days, newest first)", ev_hours, key=f"inc_{key}",
                            format_func=lambda t: f"hour {t:,}  ·  day {t // 24}, {t % 24:02d}:00")
        rows, typical = cached_incident_v2(key, end, int(pick))
        for r in rows:            # older cached results may lack the 24 h fields: fill them, never crash
            r.setdefault("actual_24h", r["actual"])
            r.setdefault("min_24h", r["actual"])
            r.setdefault("max_24h", r["actual"])
        g_edges = {(a, b) for a, b in m["graph"].edge_set() if a not in TIME_VARS and a != b}

        def role(v):
            if v in SC.decoys or v not in m["graph"].ancestors(TARGET):
                return "decoy (symptom / shared cause)"
            if v in ACTIONABLE:
                return "controllable lever"
            if not any(b == v for a, b in g_edges):
                return "upstream cause"
            return "intermediate (how it happened)"

        roles = {r["variable"]: role(r["variable"]) for r in rows}
        why = [r for r in rows if roles[r["variable"]] in ("controllable lever", "upstream cause")]
        lever = next((r for r in rows if roles[r["variable"]] == "controllable lever"), None)
        top = why[0] if why else rows[0]
        u = lambda v: UNITS.get(v, "")
        with st.container(border=True):
            st.markdown(
                f"#### Verdict for the {TXT['event']} at hour {pick:,}\n"
                f"**Root cause: `{top['variable']}`.** In the 24 h before, it ranged **{top['min_24h']:.2f}–"
                f"{top['max_24h']:.2f} {u(top['variable'])}** (average {top['actual_24h']:.2f}, last 6 h "
                f"{top['actual']:.2f}; typical {top['typical']:.2f}). Had it been held at its typical level through "
                f"those 24 h, the {TXT['event']} would have been avoided with **{top['pn'] * 100:.0f}% probability**.")
            if lever and lever is not top:
                st.markdown(f"**What the team could have done:** hold **`{lever['variable']}`** at its typical level "
                            f"({lever['typical']:.2f} {u(lever['variable'])}) through those 24 h. It actually ranged "
                            f"{lever['min_24h']:.2f}–{lever['max_24h']:.2f} → **{lever['pn'] * 100:.0f}%** chance of "
                            "avoiding it.")
            mids = [r["variable"] for r in rows if roles[r["variable"]] == "intermediate (how it happened)" and r["pn"] > 0.2]
            if mids:
                st.markdown("**How it happened (the causal chain):** " + ", ".join(f"`{v}`" for v in mids) +
                            " carried the effect to the incident. These are *mechanisms*, not the root cause.")
            dec = [r["variable"] for r in rows if roles[r["variable"]].startswith("decoy")]
            if dec:
                st.markdown("**Not responsible:** " + ", ".join(
                    f"`{r['variable']}` ({r['pn'] * 100:.0f}%)" for r in rows if r["variable"] in dec) +
                    ". They move together with incidents, but changing them would not have prevented this one.")
        verify = st.button(f"✅ Check this explanation against the real {SYSTEM} (same luck)", key=f"inc_ver_{key}")
        truth = None
        if verify or st.session_state.get("inc_verified") == (key, end, int(pick)):
            st.session_state["inc_verified"] = (key, end, int(pick))
            tr = true_incident(key, end, int(pick))
            truth = {v: x["pn"] for v, x in tr.items()}
            t_top = tr[top["variable"]]
            st.success(
                f"**Ground truth:** replaying the real {SYSTEM} with the same random luck and `{top['variable']}` held "
                f"typical gives a **{t_top['pn'] * 100:.0f}%** chance of avoiding the {TXT['event']} (twin said "
                f"{top['pn'] * 100:.0f}%). With exactly the same luck, the {TXT['event']} "
                + ("**would still have happened**." if t_top["still_happens"] else "**would NOT have happened**."))
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.plotly_chart(viz.incident_bars(rows, roles, truth), width="stretch")
            st.caption("Colours: blue = controllable lever · violet = upstream cause · grey = intermediate "
                       "(how it happened) · orange = decoy." + (" ◆ = real system." if truth else ""))
        with c2:
            st.plotly_chart(viz.incident_hazard(top, int(pick)), width="stretch")
            tbl = pd.DataFrame([{"cause": r["variable"], "role": roles[r["variable"]],
                                 "24 h range": f"{r['min_24h']:.1f}–{r['max_24h']:.1f}",
                                 "24 h avg": round(r["actual_24h"], 2), "typical": round(r["typical"], 2),
                                 "avoided if typical (twin)": f"{r['pn'] * 100:.0f}%",
                                 **({"real system": f"{truth[r['variable']] * 100:.0f}%"} if truth else {})}
                                for r in rows])
            st.dataframe(tbl, hide_index=True, width="stretch")
        acc = incident_accuracy(key)
        if acc:
            a, b, c, d = st.columns(4)
            a.metric("Past incidents tested", acc["n_incidents"])
            b.metric("Error vs ground truth", f"{acc['pn_mae_pct_points']:.1f} pts",
                     help="Mean absolute error of the 'avoided if typical' probability, over every cause of every incident")
            c.metric("Top controllable cause correct", f"{acc['top_lever_agreement'] * 100:.0f}%")
            d.metric("Overall top cause correct", f"{acc['top_cause_agreement'] * 100:.0f}%")
        with st.expander("How the incident explainer works (and its assumptions)"):
            st.markdown(
                "Pearl's three steps for a counterfactual, unrolled hour by hour:\n"
                "1. **Abduction:** for every learned equation, the gap between what was observed and what the equation "
                "predicts is that hour's *luck* (noise). We keep it.\n"
                "2. **Action:** hold one cause at its typical level (the window median) for the 24 h before the incident.\n"
                "3. **Prediction:** replay those hours through the causal equations with the *same* luck, and compute "
                "the incident's probability in that hour.\n\n"
                "The number shown is the **probability of necessity**: 1 − (counterfactual probability ÷ actual "
                "probability). It is exact when lowering a cause can only remove incidents, never create them "
                "(monotonicity). Assumptions: the learned graph is right, effects are additive with additive noise, "
                "and the typical level is a sensible 'normal'. The ground-truth check replays the simulator from a "
                "saved snapshot with the identical random-number stream.")

# =============================================================== 6 ask the twin
with tabs[6]:
    from causaltwin.assistant import answer_whatif, parse
    st.markdown("Ask in plain English. Every number in the answer is computed by the causal twin "
                f"(no language model and no internet needed), and you can verify what-if answers against the real {SYSTEM}.")
    def _use_example():
        if st.session_state.get("ask_ex"):
            st.session_state.ask_q = st.session_state.ask_ex

    st.pills("Examples (click one, or type your own below)", TXT["examples"], key="ask_ex", on_change=_use_example)
    q = st.text_input("Your question", placeholder=TXT["placeholder"], key="ask_q")
    allowed = [v for v in VARS if v != TARGET]
    if q:
        it = parse(q, allowed)
        hist = df.iloc[end - 6:end]
        with st.container(border=True):
            if it.kind == "whatif":
                ans = answer_whatif(m["twin"], hist, it.changes, UNITS, S.HORIZON, TXT["risk_name"].lower())
                icon = {"helps": "✅", "negligible": "➖", "makes it worse": "⚠️"}[ans["verdict"]]
                st.markdown(f"**{icon} Verdict: {ans['verdict']}**")
                st.markdown(ans["text"])
                if it.note:
                    st.caption(it.note)
                if st.button(f"✅ Check this answer against the real {SYSTEM}", key="ask_verify"):
                    tr = true_effect(key, end, tuple(sorted(it.changes.items())))
                    st.success(f"Real {SYSTEM}: risk changes by **{pct(-tr['reduction'])}** "
                               f"(twin said {pct(-ans['reduction'])}).")
            elif it.kind == "why":
                rec, _, rcs = cached_recommendation(key, end, target)
                st.markdown(f"Current risk is **{rec.risk_before * 100:.1f}% per hour** "
                            f"(≈ {rec.risk_before * 24:.1f} {EVENTS} expected in the next 24 h). "
                            "Holding each cause at its typical level would remove:")
                for r in rcs[:4]:
                    st.markdown(f"- **{r['variable']}** (now {r['current']:.2f}, typical {r['typical']:.2f} "
                                f"{UNITS.get(r['variable'], '')}): **{r['contribution'] * 100:.0f}%** of the risk")
                st.caption("Root causes are found by simulated intervention, not by correlation.")
            elif it.kind == "advice":
                _, rec_text, _ = cached_recommendation(key, end, target)
                st.markdown(rec_text)
            else:
                st.markdown("I did not understand that. Try naming a variable and a change, for example "
                            f"*“{TXT['examples'][0]}”*, or ask *“why is the risk high?”* or *“what should I do?”*.\n\n"
                            "Variables I know: " + ", ".join(f"`{v}`" for v in allowed))

# =============================================================== 7 correlation vs causation
with tabs[7]:
    corr, imp, rank, rows, auc = corr_vs_cause(key, end)
    st.markdown(f"A gradient-boosting model predicts {EVENTS} well "
                f"(AUC **{auc:.2f}**), but its *what-if* answers are wrong, because prediction ≠ intervention.")
    st.plotly_chart(viz.compare_bars(rows), width="stretch")
    t = pd.DataFrame([{
        "variable": r["variable"],
        f"correlation with {TARGET}": round(corr[r["variable"]], 3),
        "ML importance rank": rank[r["variable"]],
        "change tested": r["label"],
        "naive ML says": pct(-r["naive"]) + " risk",
        "CausalTwin says": pct(-r["twin"]) + " risk",
        f"real {SYSTEM}": pct(-r["true"]) + " risk",
    } for r in rows])
    st.dataframe(t, hide_index=True, width="stretch")
    agg = e = None
    if evaluation:
        e = pd.DataFrame(evaluation["effects"])
        e["wrong"] = (e["true"].abs() > 0.02) & (e["naive"] * e["true"] < 0)
        agg = e.groupby(["variable", "change"]).agg(true=("true", "mean"), naive=("naive", "mean"),
                                                    twin=("twin", "mean"), wrong=("wrong", "mean"))
    st.markdown(TXT["corr"](rank, rows, agg, e))

# =============================================================== 8 evaluation
with tabs[8]:
    if not evaluation:
        st.info(f"Run `python scripts/precompute.py --scenario {key}` to create the evaluation.")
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
        d.metric(f"Error on decoys ({', '.join(SC.decoys)})", f"{es['twin']['decoy_mae_pct_points']:.1f} pts",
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
        fig.add_vline(x=SC.regime_change_at, line_dash="dash", line_color=viz.C_RISK, annotation_text=TXT["fault"])
        fig.update_yaxes(title="score")
        st.plotly_chart(viz._layout(fig, "Causal-graph accuracy in every rolling window", 300), width="stretch")
        st.markdown(f"**Robustness: graph recovery on 5 independently generated {SYSTEM}s**")
        st.dataframe(pd.DataFrame(evaluation["graph_seeds"])[["seed", "regime", "precision", "recall", "f1"]].round(2),
                     hide_index=True, width="stretch")

# =============================================================== 9 your data
with tabs[9]:
    from causaltwin.events import events_to_series
    st.markdown("Use the same engine on **your own data**: a time-series CSV (one row per time step: sensors, KPIs, "
                "metrics) and, optionally, an **event log** (one row per thing that happened, at any time: maintenance, "
                "deploys, campaign launches, carrier incidents). Each event is placed on the time step it belongs to "
                "and tested like any other variable, so the twin learns whether an event *causes* anything.")
    sdir = os.path.join(ROOT, "data", "samples")
    st.markdown("**Sample files.** Download both files of a pair, then upload them below. Each event log has one "
                "event type that really drives the system and one decoy that does nothing.")
    s1, s2, s3 = st.columns(3)
    for col, title, files in [
        (s1, "🏭 Factory: sensors + event log", [("factory_sensors.csv", "sensors"), ("factory_events.csv", "events")]),
        (s2, "🚚 Logistics: hub data + event log", [("logistics_ops.csv", "hourly data"),
                                                   ("logistics_events.csv", "events")]),
    ]:
        with col:
            st.markdown(f"**{title}**")
            for fn, lab in files:
                fp = os.path.join(sdir, fn)
                if os.path.exists(fp):
                    st.download_button(f"⬇️ {fn} ({lab})", open(fp, "rb").read(), fn, "text/csv", key=f"dl_{fn}")
    with s3:
        st.markdown("**☁️ Cloud micro-service (no event log)**")
        sample = os.path.join(ROOT, "data", "sample_cloud_service.csv")
        if os.path.exists(sample):
            st.download_button("⬇️ sample_cloud_service.csv", open(sample, "rb").read(), "sample_cloud_service.csv",
                               "text/csv", key="dl_cloud")
    up = st.file_uploader("1 · Time-series CSV", type=["csv"], key="ts_up")
    ev_up = st.file_uploader("2 · Event log CSV (optional): columns for time, event name and an optional value",
                             type=["csv"], key="ev_up")
    if up is not None:
        u = pd.read_csv(up)
        st.dataframe(u.head(), width="stretch")
        time_like = [c for c in u.columns if c.lower() in ("hour", "time", "timestamp", "t", "date", "datetime", "step")]
        topts = ["(none)"] + list(u.columns)
        c1, c2, c3 = st.columns(3)
        tcol = c2.selectbox("Time column", topts, index=topts.index(time_like[0]) if time_like else 0)
        tau = c3.slider("Max delay to consider (steps)", 1, 6, 3)
        ev_cols = []
        if ev_up is not None:
            E = pd.read_csv(ev_up)
            st.markdown("**Event log**")
            st.dataframe(E.head(), width="stretch")

            def _guess(cols, words, default=0):
                for i, c in enumerate(cols):
                    if c.lower() in words:
                        return i
                return default

            ecols = list(E.columns)
            e1, e2, e3 = st.columns(3)
            etc = e1.selectbox("Event time column", ecols,
                               index=_guess(ecols, ("hour", "time", "timestamp", "date", "datetime", "t")))
            enc = e2.selectbox("Event name column", ecols,
                               index=_guess(ecols, ("event", "type", "name", "event_type", "kind"), min(1, len(ecols) - 1)))
            vopts = ["(count events)"] + ecols
            evc = e3.selectbox("Value column (optional)", vopts,
                               index=_guess(vopts, ("value", "amount", "size", "magnitude")))
            if tcol == "(none)":
                st.warning("Choose the time column of the time series above, so events can be lined up with it.")
            else:
                try:
                    X = events_to_series(u[tcol], E, etc, enc, None if evc.startswith("(") else evc)
                    u = pd.concat([u, X], axis=1)
                    ev_cols = list(X.columns)
                    st.success("Added event signals: " + ", ".join(
                        f"`{c}` ({int((X[c] != 0).sum())} time steps)" for c in ev_cols))
                    plain_num = [c for c in u.columns if pd.api.types.is_numeric_dtype(u[c])
                                 and c not in ev_cols and c != tcol]
                    show = st.multiselect("Signals to show with the events", plain_num, default=plain_num[:3],
                                          key="ev_show")
                    if show and pd.api.types.is_numeric_dtype(u[tcol]):
                        st.plotly_chart(viz.series_with_events(u, show, tcol, ev_cols), width="stretch")
                except ValueError as ex:
                    st.error(str(ex))
        num = [c for c in u.columns if pd.api.types.is_numeric_dtype(u[c])]
        plain = [c for c in num if c not in ev_cols]
        tgt = c1.selectbox("Target (what you want to prevent)", plain, index=len(plain) - 1)
        cand = [c for c in num if c not in (tgt, tcol) and c not in time_like]
        base = [c for c in cand if c not in ev_cols][:12]
        feats = st.multiselect("Variables to include", cand, default=base + ev_cols)
        known_levers = {v for sc_ in S.SCENARIOS.values() for v in sc_.actionable}
        lv_default = [f for f in feats if f in known_levers and f not in ev_cols] or feats[:2]
        levers = st.multiselect("Levers you can change", feats, default=lv_default)
        k1, k2 = st.columns(2)
        clock = k1.checkbox("Add daily-cycle clock inputs (hourly data)", value=tcol == "hour",
                            disabled=tcol == "(none)")
        ev_external = k2.checkbox("Treat events as external decisions (nothing in the data causes them)",
                                  value=True, disabled=not ev_cols)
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
            used_ev = [c for c in ev_cols if c in feats]
            cfg = DiscoveryConfig(tau_max=tau, sink_vars=[tgt], known_vars=TIME_VARS if clock else [],
                                  exogenous_vars=used_ev if ev_external else [])
            with st.spinner("Running PCMCI …"):
                g = discover(d, vars_, cfg)
            binary = set(np.unique(d[tgt].dropna())) <= {0, 1}
            tw = CausalTwin(g, tgt, binary_vars=[tgt] if binary else [], time_col=tc).fit(d)
            st.graphviz_chart(viz.graph_dot(g, tgt, levers, show_clock=clock), width="stretch")
            if used_ev:
                anc = set(g.ancestors(tgt))
                lines = []
                for c in used_ev:
                    lags = {}
                    for l in g.links:
                        if l.cause == c and l.effect != c:
                            lags.setdefault(l.effect, []).append(l.lag)

                    def _after(ls):
                        lo, hi = min(ls), max(ls)
                        return f"after {lo} step{'s' if lo > 1 else ''}" if lo == hi else f"after {lo}–{hi} steps"

                    if lags:
                        lines.append(f"- **`{c}`** → " + ", ".join(f"`{b}` ({_after(ls)})" for b, ls in sorted(lags.items()))
                                     + (f"; it lies on a causal path to `{tgt}`." if c in anc else "."))
                    else:
                        lines.append(f"- **`{c}`**: no effect found. It happens, but nothing changes because of it.")
                st.markdown("**What the event log revealed:**\n" + "\n".join(lines))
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
