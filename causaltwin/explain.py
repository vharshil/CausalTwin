"""
Confidence and explanation layer (step 4).

Produces plain-English, verifiable explanations:
  * WHY is the risk high right now?  -> interventional root-cause analysis:
    for each upstream cause, simulate "what if it were at its normal level?"
    The causes whose normalisation lowers risk most are the root causes.
  * WHY does the recommendation work? -> trace the effect along the causal
    chain (e.g. load -> motor_current -> motor_temp -> failure) using the
    twin's own simulated changes of each intermediate variable.
  * WHY do some popular "fixes" NOT work? -> variables with no causal path to
    failure (symptoms and confounded signals).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .discovery import CausalGraph
from .recommender import Recommendation
from .twin import CausalTwin, TIME_VARS


def root_causes(twin: CausalTwin, history: pd.DataFrame, reference: pd.DataFrame,
                horizon: int = 24, n_paths: int = 300, seed: int = 0) -> List[dict]:
    """Rank ancestors of the target by how much risk would drop if each were held
    at its typical (median) level for the next `horizon` hours."""
    base = twin.rollout(history, horizon, n_paths, None, seed)["risk"]
    out = []
    for v in twin.graph.ancestors(twin.target):
        if v in TIME_VARS:
            continue
        med = float(reference[v].median())
        cur = float(history[v].iloc[-1])
        r = twin.rollout(history, horizon, n_paths, {v: {"kind": "set", "value": med}}, seed)["risk"]
        out.append({"variable": v, "current": cur, "typical": med,
                    "risk_if_normal": r, "contribution": 1 - r / max(base, 1e-12)})
    return sorted(out, key=lambda d: -d["contribution"])


def chain_trace(twin: CausalTwin, history: pd.DataFrame, interventions: Dict[str, dict],
                horizon: int = 24, n_paths: int = 300, seed: int = 0) -> Dict[str, float]:
    eff = twin.effect(history, interventions, horizon, n_paths, seed)
    return eff["deltas"]


def explain_recommendation(rec: Recommendation, twin: CausalTwin, history: pd.DataFrame,
                           units: Optional[Dict[str, str]] = None, horizon: int = 24) -> str:
    units = units or {}
    g: CausalGraph = twin.graph
    tgt = twin.target
    lines = []
    lines.append(f"**Current {tgt} risk:** {rec.risk_before * 100:.1f}% per time step on average over the next "
                 f"{horizon} steps (≈ {rec.risk_before * horizon:.1f} expected events).")
    if rec.best is None:
        lines.append("No actionable variable has a causal path to failure in the current graph.")
        return "\n\n".join(lines)
    b = rec.best
    after = rec.risk_before * (1 - b.reduction)
    s = (f"**Recommended:** {b.label()} → risk {rec.risk_before * 100:.1f}% → {after * 100:.1f}% "
         f"(**−{b.reduction * 100:.0f}%**)")
    if b.ci:
        s += (f", 90% bootstrap interval −{min(b.ci) * 100:.0f}% to −{max(b.ci) * 100:.0f}% · "
              f"confidence **{b.confidence}**")
    lines.append(s + ".")
    deltas = chain_trace(twin, history, {v: {"kind": "scale", "value": x} for v, x in b.variables.items()},
                         horizon)
    for v in b.variables:
        paths = g.paths_to(v, tgt)
        if not paths:
            continue
        se = g.summary_edges()
        # strongest chain = largest product of link strengths
        paths = sorted(paths, key=lambda pth: -np.prod([abs(se[(pth[i], pth[i + 1])]["strength"])
                                                         for i in range(len(pth) - 1)]))
        p = paths[0]
        steps = []
        for node in p:
            if node == tgt:
                steps.append(f"{tgt} risk −{b.reduction * 100:.0f}%")
            else:
                d = deltas.get(node, 0.0)
                steps.append(f"{node} {d:+.2f} {units.get(node, '')}".strip().replace("+-", "-"))
        lines.append("**Why it works (strongest causal chain, average change over the next "
                     f"{horizon} steps):** " + " → ".join(steps))
        if len(paths) > 1:
            lines.append("Other causal routes: " + "; ".join(" → ".join(pp) for pp in paths[1:3]))
    others = [c for c in rec.candidates[1:4] if c.meets_target]
    if others:
        lines.append("**Alternatives that also reach the target:** " +
                     "; ".join(f"{c.label()} (−{c.reduction * 100:.0f}%, cost {c.cost:.0f})" for c in others))
    if rec.negligible:
        why = []
        for v in rec.negligible:
            kids = [b2 for (a2, b2) in g.edge_set() if a2 == v]
            pars = [a2 for (a2, b2) in g.edge_set() if b2 == v and a2 not in TIME_VARS]
            if pars:
                why.append(f"**{v}** is only *correlated* with {tgt}: it is driven by {', '.join(pars)} "
                           f"(which also drives {tgt}), but has no causal path to {tgt} itself")
            else:
                why.append(f"**{v}** has no causal path to {tgt}")
        lines.append("**Changes that would NOT help:** " + "; ".join(why) +
                     ". A correlation-based model would wrongly rank these as important.")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------- rung 3: why did THIS incident happen?
def explain_incident(twin: CausalTwin, data: pd.DataFrame, event_pos: int, typical: Dict[str, float],
                     hours: int = 24, extra: Optional[List[str]] = None) -> List[dict]:
    """For one past event, ask for every candidate cause: "had it stayed at its typical level for
    the `hours` before, would the event have been avoided?"  Returns one row per cause with the
    probability of necessity (pn), sorted from most to least responsible.

    Candidates are the ancestors of the target in the learned graph (plus `extra`, e.g. decoy
    levers, which correctly come out at 0 because they have no causal path to the target)."""
    cands = [v for v in twin.graph.ancestors(twin.target) if v not in TIME_VARS]
    for v in extra or []:
        if v not in cands and v != twin.target and v in twin.var_names:
            cands.append(v)
    rows = []
    for v in cands:
        cf = twin.counterfactual(data, event_pos, {v: {"kind": "set", "value": typical[v]}}, hours)
        actual = float(np.mean(cf["actual_values"][v][-6:]))     # the 6 h right before the event matter most
        rows.append({"variable": v, "actual": actual, "actual_24h": float(np.mean(cf["actual_values"][v])),
                     "min_24h": float(np.min(cf["actual_values"][v])), "max_24h": float(np.max(cf["actual_values"][v])),
                     "typical": float(typical[v]),
                     "pn": cf["pn"], "h_actual": cf["h_actual"], "h_cf": cf["h_cf"],
                     "hazard_actual": cf["hazard_actual"], "hazard_cf": cf["hazard_cf"]})
    rows.sort(key=lambda r: -r["pn"])
    return rows
