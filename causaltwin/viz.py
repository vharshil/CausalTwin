"""Graph drawing (Graphviz DOT) and Plotly charts for the dashboard."""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import plotly.graph_objects as go

from .discovery import CausalGraph
from .twin import TIME_VARS

C_TWIN = "#2563EB"      # blue   - CausalTwin
C_ALT = "#7C3AED"       # violet - second series
C_NAIVE = "#F97316"     # orange - correlation / naive ML
C_TRUE = "#0B1B3F"      # navy   - ground truth
C_BASE = "#94A3B8"      # grey   - baseline / no action
C_RISK = "#EF4444"      # red    - failure
FONT = "Plus Jakarta Sans, sans-serif"


def graph_dot(graph: CausalGraph, target: str, actionable: List[str],
              truth: Optional[Set[Tuple[str, str]]] = None, conf: Optional[Dict] = None,
              highlight: Optional[List[str]] = None, show_clock: bool = True,
              recommended: Optional[List[str]] = None) -> str:
    """Graphviz description of the causal graph.
    If `truth` is given, edges are coloured: green = correct, orange = spurious,
    red dashed = missed."""
    edges = graph.summary_edges()
    nodes = [v for v in graph.var_names if show_clock or v not in TIME_VARS]
    hl = set()
    if highlight:
        for i in range(len(highlight) - 1):
            hl.add((highlight[i], highlight[i + 1]))
    L = ['digraph G {', 'rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.55;',
         'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, '
         'color="#D6E0F5", fillcolor="#F7F9FF", fontcolor="#0B1B3F"];',
         'edge [fontname="Helvetica", fontsize=9, color="#475569", arrowsize=0.7];']
    anc = set(graph.ancestors(target))
    rec = set(recommended or [])
    for v in nodes:
        attrs = []
        if v == target:
            attrs += ['fillcolor="#FEE2E2"', 'color="#EF4444"', 'penwidth=2', 'fontcolor="#B91C1C"']
        elif v in rec:
            attrs += ['fillcolor="#FEF3C7"', 'color="#D97706"', 'penwidth=3.2', 'fontcolor="#92400E"']
        elif v in TIME_VARS:
            attrs += ['style="rounded,dashed"', 'fontcolor="#64748B"', 'fillcolor="white"']
        elif v not in anc:      # no causal path to the target: symptom or confounded signal
            attrs += ['style="rounded,filled,dashed"', 'fillcolor="#FFF7ED"', 'color="#F97316"', 'fontcolor="#9A3412"']
        elif v in actionable:
            attrs += ['fillcolor="#E8F0FF"', 'color="#2563EB"', 'penwidth=1.6']
        tag = "\\n★ recommended" if v in rec else ("\\n(lever)" if v in actionable else "")
        if v not in anc and v != target and v not in TIME_VARS:
            tag += "\\nno path to " + target.replace("_", " ")
        label = v.replace("_", " ") + tag
        if v in TIME_VARS:
            label = "clock\\n" + v.split("_")[1]
        L.append(f'"{v}" [label="{label}", {", ".join(attrs)}];' if attrs else f'"{v}" [label="{label}"];')
    for (a, b), e in edges.items():
        if a not in nodes or b not in nodes:
            continue
        w = 1.0 + 4.0 * min(abs(e["strength"]), 0.8)
        lab = f'{e["lag"]}h'
        c = conf.get((a, b)) if conf else e.get("confidence")
        if c is not None:
            lab += f' · {c * 100:.0f}%'
        on_path = b == target or b in anc
        color = C_TWIN if on_path else "#94A3B8"
        style = "solid" if on_path else "dashed"
        if not on_path:
            w = max(1.0, w * 0.6)
        if truth is not None:
            color = "#2F9E44" if (a, b) in truth else "#F08C00"
        if (a, b) in hl:
            color, w = "#D97706", w + 2
        L.append(f'"{a}" -> "{b}" [label="{lab}", penwidth={w:.1f}, color="{color}", style={style}];')
    if truth is not None:
        for (a, b) in sorted(truth - set(edges)):
            if a in nodes and b in nodes:
                L.append(f'"{a}" -> "{b}" [label="missed", color="#E03131", style=dashed, fontcolor="#E03131"];')
    L.append("}")
    return "\n".join(L)


def _layout(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15, color="#0B1B3F"), y=0.985, yanchor="top", x=0.01),
                      font=dict(family=FONT, color="#33415C"),
                      height=height + (30 if title else 0),
                      margin=dict(l=10, r=10, t=80 if title else 30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, font=dict(size=11)),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="#EDF1FA", zeroline=False)
    fig.update_yaxes(gridcolor="#EDF1FA", zeroline=False)
    return fig


def risk_forecast(base: dict, new: Optional[dict] = None, new_label: str = "With intervention",
                  truth_base: Optional[np.ndarray] = None, truth_new: Optional[np.ndarray] = None) -> go.Figure:
    h = np.arange(1, len(base["hazard_curve"]) + 1)
    fig = go.Figure()
    lo, hi = base["hazard_band"]
    fig.add_trace(go.Scatter(x=np.r_[h, h[::-1]], y=np.r_[hi, lo[::-1]] * 100, fill="toself",
                             fillcolor="rgba(148,163,184,0.18)", line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=h, y=base["hazard_curve"] * 100, name="No action (twin)",
                             line=dict(color=C_BASE, width=2.5)))
    if new is not None:
        lo, hi = new["hazard_band"]
        fig.add_trace(go.Scatter(x=np.r_[h, h[::-1]], y=np.r_[hi, lo[::-1]] * 100, fill="toself",
                                 fillcolor="rgba(37,99,235,0.15)", line=dict(width=0), hoverinfo="skip",
                                 showlegend=False))
        fig.add_trace(go.Scatter(x=h, y=new["hazard_curve"] * 100, name=f"{new_label} (twin)",
                                 line=dict(color=C_TWIN, width=3)))
    if truth_base is not None:
        fig.add_trace(go.Scatter(x=h, y=truth_base * 100, name="No action (ground truth)",
                                 line=dict(color=C_TRUE, width=1.5, dash="dot")))
    if truth_new is not None:
        fig.add_trace(go.Scatter(x=h, y=truth_new * 100, name=f"{new_label} (ground truth)",
                                 line=dict(color=C_TRUE, width=1.5, dash="dash")))
    fig.update_xaxes(title="hours ahead")
    fig.update_yaxes(title="failure probability per hour (%)", rangemode="tozero")
    return _layout(fig, "Failure-risk forecast, next 24 h (bands = 10–90% of simulated futures)")


def sensor_history(df, cols: List[str], target: str, now: int, hours: int = 168,
                   marks: Optional[List[Tuple[float, str]]] = None) -> go.Figure:
    from plotly.subplots import make_subplots
    d = df.iloc[max(now - hours, 0):now]
    fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[c.replace("_", " ") for c in cols])
    for i, c in enumerate(cols, start=1):
        fig.add_trace(go.Scatter(x=d["hour"], y=d[c], line=dict(color=C_TWIN if i % 2 else C_ALT, width=1.4),
                                 name=c, showlegend=False), row=i, col=1)
        ev = d[d[target] > 0.5]
        fig.add_trace(go.Scatter(x=ev["hour"], y=ev[c], mode="markers", marker=dict(color=C_RISK, size=5),
                                 name="failure", showlegend=(i == 1)), row=i, col=1)
    fig.update_annotations(font_size=11)
    for x, lab in marks or []:
        if d["hour"].iloc[0] <= x <= d["hour"].iloc[-1]:
            fig.add_vline(x=x, line_dash="dash", line_color="#D97706", line_width=2,
                          annotation_text=lab, annotation_position="top left", annotation_font_color="#92400E")
    return _layout(fig, "", height=110 * len(cols) + 40)


def effect_curves(curves: Dict[str, Dict[str, list]], target_reduction: float) -> go.Figure:
    fig = go.Figure()
    palette = [C_TWIN, C_ALT, "#0EA5E9", "#94A3B8", C_NAIVE]
    for k, (v, c) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=np.abs(c["pct"]), y=np.array(c["reduction"]) * 100, mode="lines+markers",
                                 name=f'{v} ({"−" if c["pct"][0] < 0 else "+"})',
                                 line=dict(color=palette[k % len(palette)], width=2.5)))
    fig.add_hline(y=target_reduction * 100, line_dash="dash", line_color=C_RISK,
                  annotation_text=f"target −{target_reduction * 100:.0f}%", annotation_position="top left")
    fig.update_xaxes(title="size of change (%)")
    fig.update_yaxes(title="predicted risk reduction (%)")
    return _layout(fig, "How much risk each lever removes (causal twin)")


def compare_bars(rows: List[dict]) -> go.Figure:
    labels = [r["label"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=[r["naive"] * 100 for r in rows], name="Naive ML (correlation)",
                         marker_color=C_NAIVE))
    fig.add_trace(go.Bar(x=labels, y=[r["twin"] * 100 for r in rows], name="CausalTwin", marker_color=C_TWIN))
    if rows and rows[0].get("true") is not None:
        fig.add_trace(go.Bar(x=labels, y=[r["true"] * 100 for r in rows], name="Ground truth",
                             marker_color=C_TRUE))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(title="predicted risk reduction (%)  (negative = risk goes UP)")
    fig.add_hline(y=0, line_color="#94A3B8")
    return _layout(fig, "Same question, three answers: what happens to failure risk?", height=380)


def scatter_truth(ev, title: str) -> go.Figure:
    fig = go.Figure()
    lim = [min(-0.4, ev[["true", "twin", "naive"]].min().min()) * 100, max(ev[["true", "twin", "naive"]].max().max(), 0.9) * 100]
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(color="#ADB5BD", dash="dash"),
                             name="perfect"))
    fig.add_trace(go.Scatter(x=ev["true"] * 100, y=ev["naive"] * 100, mode="markers", name="Naive ML",
                             marker=dict(color=C_NAIVE, size=6, opacity=0.6), text=ev["label"]))
    fig.add_trace(go.Scatter(x=ev["true"] * 100, y=ev["twin"] * 100, mode="markers", name="CausalTwin",
                             marker=dict(color=C_TWIN, size=6, opacity=0.8), text=ev["label"]))
    fig.update_xaxes(title="TRUE risk reduction in the real plant (%)")
    fig.update_yaxes(title="PREDICTED risk reduction (%)")
    return _layout(fig, title, height=420)


def dynamic_heatmap(windows: List[dict], target: str) -> go.Figure:
    """Edge strength in every window -> shows links appearing/disappearing over time."""
    keys = set()
    for w in windows:
        for l in w["graph"]["links"]:
            if l["cause"] != l["effect"] and l["cause"] not in TIME_VARS:
                keys.add((l["cause"], l["effect"]))
    keys = sorted(keys, key=lambda k: (k[1] != target, k[1], k[0]))
    Z = np.zeros((len(keys), len(windows)))
    for j, w in enumerate(windows):
        best = {}
        for l in w["graph"]["links"]:
            k = (l["cause"], l["effect"])
            if k in keys:
                best[k] = max(best.get(k, 0), abs(l["strength"]))
        for i, k in enumerate(keys):
            Z[i, j] = best.get(k, 0)
    x = [f'{w["end"]}' for w in windows]
    y = [f"{a} → {b}" for a, b in keys]
    fig = go.Figure(go.Heatmap(z=Z, x=x, y=y, colorscale=[[0, "#F7F9FF"], [0.05, "#C7D7FE"], [1, C_TWIN]],
                               colorbar=dict(title="strength"), hovertemplate="%{y}<br>window ending h%{x}<br>strength %{z:.2f}<extra></extra>"))
    fig.update_xaxes(title="window ending at hour", type="category")
    return _layout(fig, "Dynamic causal graph: link strength in every re-learning window", height=60 + 22 * len(keys))


ROLE_COLORS = {"controllable lever": C_TWIN, "upstream cause": C_ALT, "intermediate (how it happened)": "#94A3B8",
               "decoy (symptom / shared cause)": C_NAIVE}


def incident_bars(rows: List[dict], roles: Dict[str, str], truth: Optional[Dict[str, float]] = None) -> go.Figure:
    """Probability that the incident would have been avoided, per cause (twin, and truth if given)."""
    rs = list(reversed(rows))
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[r["variable"] for r in rs], x=[r["pn"] * 100 for r in rs], orientation="h",
                         name="CausalTwin", showlegend=False,
                         marker_color=[ROLE_COLORS.get(roles[r["variable"]], C_TWIN) for r in rs],
                         text=[f'{r["pn"] * 100:.0f}%' for r in rs], textposition="outside",
                         hovertext=[roles[r["variable"]] for r in rs]))
    if truth:
        fig.add_trace(go.Scatter(y=[r["variable"] for r in rs], x=[truth[r["variable"]] * 100 for r in rs],
                                 mode="markers", name="Real system (same luck)",
                                 marker=dict(symbol="diamond", size=11, color=C_TRUE)))
    fig.update_xaxes(title="chance the incident would have been avoided (%)", range=[0, 112])
    return _layout(fig, "Chance the incident is avoided if the cause stays normal",
                   height=60 + 34 * len(rows))


def incident_hazard(row: dict, event_hour: int) -> go.Figure:
    h = np.arange(event_hour - len(row["hazard_actual"]) + 1, event_hour + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h, y=np.asarray(row["hazard_actual"]) * 100, name="What actually happened",
                             line=dict(color=C_RISK, width=3)))
    fig.add_trace(go.Scatter(x=h, y=np.asarray(row["hazard_cf"]) * 100,
                             name=f'Counterfactual: {row["variable"]} kept normal',
                             line=dict(color=C_TWIN, width=3, dash="dash")))
    fig.add_vline(x=event_hour, line_dash="dot", line_color=C_TRUE, annotation_text="incident")
    fig.update_xaxes(title="hour")
    fig.update_yaxes(title="probability of the event that hour (%)", rangemode="tozero")
    return _layout(fig, "Last 24 h: actual vs counterfactual (same luck)", height=320)


def candidates_chart(cands, best, target_reduction: float, useless=None) -> go.Figure:
    """Every candidate action: business cost vs predicted risk reduction. The smallest-cost action that
    reaches the target is the recommendation."""
    fig = go.Figure()
    for ok, name, col in [(True, "reaches the target", C_TWIN), (False, "not enough", "#94A3B8")]:
        cs = [c for c in cands if c.meets_target == ok]
        fig.add_trace(go.Scatter(x=[c.cost for c in cs], y=[c.reduction * 100 for c in cs], mode="markers",
                                 name=name, marker=dict(color=col, size=11, opacity=0.85),
                                 text=[c.label() for c in cs], hovertemplate="%{text}<br>cost %{x:.1f}<br>−%{y:.0f}% risk<extra></extra>"))
    if useless:
        fig.add_trace(go.Scatter(x=[u[1] for u in useless], y=[0.0] * len(useless), mode="markers+text",
                                 name="no causal effect", text=[u[0] for u in useless], textposition="top center",
                                 marker=dict(symbol="x", size=12, color=C_NAIVE), textfont=dict(size=10, color="#9A3412")))
    if best is not None:
        fig.add_trace(go.Scatter(x=[best.cost], y=[best.reduction * 100], mode="markers+text", name="chosen",
                                 marker=dict(symbol="star", size=22, color="#D97706", line=dict(color="#92400E", width=1)),
                                 text=[best.label()], textposition="bottom right", textfont=dict(size=11)))
    fig.add_hline(y=target_reduction * 100, line_dash="dash", line_color=C_RISK,
                  annotation_text=f"target −{target_reduction * 100:.0f}%", annotation_position="top left")
    fig.update_xaxes(title="business cost of the action (size × cost per %)", rangemode="tozero")
    fig.update_yaxes(title="predicted risk reduction (%)", rangemode="tozero")
    return _layout(fig, "Why this action: the cheapest one that reaches the target", height=340)


EVENT_COLORS = ["#D97706", "#7C3AED", "#0EA5E9", "#EC4899", "#64748B"]


def series_with_events(d, cols: List[str], time_col: str, event_cols: List[str], last: int = 336) -> go.Figure:
    """Time series (stacked) with the event log drawn as markers on the same timeline."""
    from plotly.subplots import make_subplots
    d = d.tail(last)
    fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[c.replace("_", " ") for c in cols])
    for i, c in enumerate(cols, start=1):
        fig.add_trace(go.Scatter(x=d[time_col], y=d[c], line=dict(color=C_TWIN if i % 2 else C_ALT, width=1.4),
                                 name=c, showlegend=False), row=i, col=1)
    for k, e in enumerate(event_cols):
        hits = d[d[e] != 0]
        for j, x in enumerate(hits[time_col]):
            fig.add_vline(x=x, line_dash="dot", line_width=1.2, line_color=EVENT_COLORS[k % len(EVENT_COLORS)])
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=e.replace("event_", "⚑ "),
                                 line=dict(color=EVENT_COLORS[k % len(EVENT_COLORS)], dash="dot")))
    fig.update_annotations(font_size=11)
    return _layout(fig, "Signals with the event log on the same timeline (last two weeks)",
                   height=110 * len(cols) + 80)
