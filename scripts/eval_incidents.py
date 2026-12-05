"""
How accurate is the Incident explainer (rung 3: "why did THIS failure happen?")?

For past failure events, the twin estimates, for every candidate cause, the probability that the
event would have been avoided had that cause stayed at its typical level for the 24 h before
(probability of necessity, PN). The ground truth replays the real simulated system with exactly the
same random luck and the cause held typical.

    python scripts/eval_incidents.py                 # both scenarios (~1 min)
    python scripts/eval_incidents.py --scenario logistics

Output: artifacts/<scenario>_incidents.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from causaltwin import scenario as S  # noqa: E402
from causaltwin.discovery import CausalGraph  # noqa: E402
from causaltwin.explain import explain_incident  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def run(key: str, per_window: int = 3, hours: int = 24, seed: int = 0) -> dict:
    t0 = time.time()
    sc = S.SCENARIOS[key]
    df = pd.read_csv(os.path.join(ROOT, "data", sc.files["data"]))
    with open(os.path.join(ROOT, "artifacts", sc.files["rolling"])) as f:
        windows = json.load(f)["windows"]
    gt = S.GroundTruthReplay(sc, T=len(df))
    sim = sc.sim()
    rng = np.random.default_rng(seed)
    extra = list(dict.fromkeys(list(sc.actionable) + sc.decoys))
    rows, events = [], []
    for w in windows:
        end = w["end"]
        if sim.regime(w["start"]) != sim.regime(end - 1):
            continue                                    # skip windows that straddle the hidden fault
        win = df.iloc[w["start"]:end]
        twin = sc.fit_twin(CausalGraph.from_dict(w["graph"]), win)
        typical = win[sc.vars].median().to_dict()
        cand = df.index[(df[sc.target] > 0.5) & (df.index >= end - 168) & (df.index < end)].to_numpy()
        if len(cand) == 0:
            continue
        for t in sorted(rng.choice(cand, min(per_window, len(cand)), replace=False).tolist()):
            expl = explain_incident(twin, df, int(t), typical, hours, extra=extra)
            truth = {r["variable"]: gt.necessity(int(t), r["variable"], typical[r["variable"]], hours) for r in expl}
            for r in expl:
                rows.append({"t": int(t), "regime": sim.regime(int(t)), "variable": r["variable"],
                             "twin_pn": r["pn"], "true_pn": truth[r["variable"]]["pn"],
                             "is_lever": r["variable"] in sc.actionable, "is_decoy": r["variable"] in sc.decoys})
            tw_top = expl[0]["variable"]
            tr_top = max(truth, key=lambda v: truth[v]["pn"])
            levers = [r for r in expl if r["variable"] in sc.actionable and r["variable"] not in sc.decoys]
            tw_lever = max(levers, key=lambda r: r["pn"])["variable"] if levers else None
            tr_lever = max((v for v in truth if v in sc.actionable and v not in sc.decoys),
                           key=lambda v: truth[v]["pn"], default=None)
            events.append({"t": int(t), "regime": sim.regime(int(t)), "twin_top": tw_top, "true_top": tr_top,
                           "twin_top_lever": tw_lever, "true_top_lever": tr_lever,
                           "h_twin": expl[0]["h_actual"], "h_true": float(gt.hazard[int(t)])})
    r = pd.DataFrame(rows)
    e = pd.DataFrame(events)
    err = (r.twin_pn - r.true_pn).abs()
    summary = {
        "n_incidents": int(len(e)), "n_pairs": int(len(r)),
        "pn_mae_pct_points": float(err.mean() * 100),
        "pn_spearman": float(spearmanr(r.twin_pn, r.true_pn).statistic),
        "top_cause_agreement": float((e.twin_top == e.true_top).mean()),
        "top_lever_agreement": float((e.twin_top_lever == e.true_top_lever).mean()),
        "decoy_twin_pn_max": float(r.loc[r.is_decoy, "twin_pn"].max()) if r.is_decoy.any() else 0.0,
        "hazard_mae_pct_points": float((e.h_twin - e.h_true).abs().mean() * 100),
        "runtime_seconds": time.time() - t0,
    }
    out = {"summary": summary, "pairs": r.to_dict(orient="records"), "events": e.to_dict(orient="records")}
    with open(os.path.join(ROOT, "artifacts", f"{key}_incidents.json"), "w") as f:
        json.dump(out, f, default=lambda o: bool(o) if isinstance(o, (np.bool_,)) else float(o))
    print(key, json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="all", choices=["all"] + sorted(S.SCENARIOS))
    a = ap.parse_args()
    for k in (sorted(S.SCENARIOS) if a.scenario == "all" else [a.scenario]):
        run(k)
