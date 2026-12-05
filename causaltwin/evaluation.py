"""
Evaluation against ground truth (step 5).

Because the plant is simulated, we can check the AI's "what if" answers against
what REALLY happens when the intervention is applied to the true simulator,
starting from exactly the same plant state. All tests are out-of-sample: the
twin is learned only from data BEFORE the tested moment.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

INTERVENTION_SET = [
    ("load", -0.03), ("load", -0.07), ("load", -0.15),
    ("pump_speed", +0.10), ("pump_speed", +0.25),
    ("vibration", -0.20), ("humidity", -0.20),
]


def evaluate_effects(sim, df: pd.DataFrame, hidden: pd.DataFrame, twin, baseline, times: List[int],
                     interventions=INTERVENTION_SET, horizon: int = 24, n_true: int = 2000,
                     n_twin: int = 400) -> pd.DataFrame:
    rows = []
    for t in times:
        hrow = hidden.iloc[t].to_dict()
        hist = df.iloc[t - 5:t + 1]
        recent = df.iloc[t - horizon + 1:t + 1]
        true_base = sim.risk(hrow, t, horizon, n_true)["risk"]
        for v, x in interventions:
            iv = {v: {"kind": "scale", "value": x}}
            true_r = 1 - sim.risk(hrow, t, horizon, n_true, iv)["risk"] / true_base
            tw = twin.effect(hist, iv, horizon, n_twin)["relative_reduction"]
            nv = baseline.what_if(recent, iv)["relative_reduction"]
            rows.append({"t": t, "regime": sim.regime(t), "variable": v, "change": x,
                         "label": f"{v} {x:+.0%}", "true": true_r, "twin": tw, "naive": nv,
                         "true_base_risk": true_base})
    return pd.DataFrame(rows)


def summarize_effects(ev: pd.DataFrame, decoys=("vibration", "humidity")) -> Dict[str, Dict[str, float]]:
    out = {}
    for m in ["twin", "naive"]:
        err = (ev[m] - ev["true"]).abs()
        nonzero = ev["true"].abs() > 0.02
        sign_ok = np.sign(ev.loc[nonzero, m]) == np.sign(ev.loc[nonzero, "true"])
        decoy = ev["variable"].isin(list(decoys))
        out[m] = {
            "mae_pct_points": float(err.mean() * 100),
            "sign_accuracy": float(sign_ok.mean()),
            "spearman": float(spearmanr(ev[m], ev["true"]).statistic),
            "decoy_mae_pct_points": float(err[decoy].mean() * 100),
        }
    return out


def evaluate_recommendations(sim, hidden: pd.DataFrame, recs: List[dict], horizon: int = 24,
                             n_true: int = 2000) -> pd.DataFrame:
    """recs: [{"t": t, "variables": {...}, "predicted": r}] -> add true reduction."""
    out = []
    for r in recs:
        hrow = hidden.iloc[r["t"]].to_dict()
        base = sim.risk(hrow, r["t"], horizon, n_true)["risk"]
        iv = {v: {"kind": "scale", "value": x} for v, x in r["variables"].items()}
        tr = 1 - sim.risk(hrow, r["t"], horizon, n_true, iv)["risk"] / base
        out.append({**r, "true": tr, "regime": sim.regime(r["t"])})
    return pd.DataFrame(out)
