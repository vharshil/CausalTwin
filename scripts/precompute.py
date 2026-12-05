"""
Generate the dataset and precompute everything the dashboard shows.

    python scripts/precompute.py                          # factory scenario (~10 min on a laptop)
    python scripts/precompute.py --scenario logistics     # logistics scenario
    python scripts/precompute.py --quick                  # fewer bootstrap runs (~3 min)

Outputs (file names per scenario, see causaltwin/scenario.py):
    data/<scenario>.csv           observed data (what the AI sees)
    data/<scenario>_hidden.csv    hidden system state (only for ground-truth checks)
    artifacts/...rolling.json     dynamic causal graph (one graph per window) + bootstrap runs
    artifacts/...evaluation.json  accuracy vs ground truth, vs the naive ML baseline
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from causaltwin import scenario as S  # noqa: E402
from causaltwin.discovery import CausalGraph, discover  # noqa: E402
from causaltwin.evaluation import evaluate_effects, evaluate_recommendations, summarize_effects  # noqa: E402
from causaltwin.recommender import recommend  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main(quick: bool = False, scenario: str = "factory"):
    sc = S.SCENARIOS[scenario]
    t_start = time.time()
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "artifacts"), exist_ok=True)
    n_boot = 5 if quick else 10

    print("1/4 Generating data ...")
    sim, df, hidden = sc.make_data()
    df.to_csv(os.path.join(ROOT, "data", sc.files["data"]), index=False, float_format="%.4f")
    hidden.to_csv(os.path.join(ROOT, "data", sc.files["hidden"]), index=False, float_format="%.6f")

    print("2/4 Rolling causal discovery + bootstrap confidence ...")
    ends = list(range(S.WINDOW, len(df) + 1, S.STEP))
    windows = []
    for k, end in enumerate(ends):
        win = df.iloc[end - S.WINDOW:end]
        g = discover(win, sc.all_vars, sc.discovery, window=(end - S.WINDOW, end))
        boots = sc.bootstrap_graphs(win, n_boot=n_boot, seed=end)
        regimes = {sim.regime(end - S.WINDOW), sim.regime(end - 1)}
        truth = sc.true_edge_set(sim, end - 1)
        m = S.graph_metrics(g.edge_set(), truth)
        windows.append({"start": end - S.WINDOW, "end": end, "graph": g.to_dict(), "boot": boots,
                        "regime": "/".join(sorted(regimes)),
                        "metrics": {k2: v for k2, v in m.items()}})
        print(f"   window {end - S.WINDOW:>5}-{end:<5} regime {'/'.join(sorted(regimes)):<3} "
              f"P={m['precision']:.2f} R={m['recall']:.2f}  ({time.time() - t_start:.0f}s)")
    with open(os.path.join(ROOT, "artifacts", sc.files["rolling"]), "w") as f:
        json.dump({"window": S.WINDOW, "step": S.STEP, "windows": windows}, f, default=list)

    print("3/4 What-if accuracy vs ground truth (out-of-sample) ...")
    rng = np.random.default_rng(0)
    by_end = {w["end"]: w for w in windows}
    eval_frames, rec_rows = [], []
    test_ends = [e for e in ends if (sim.regime(e - S.WINDOW) == sim.regime(e - 1)) and e + S.STEP <= len(df)]
    test_ends = test_ends[::2] if quick else test_ends
    for end in test_ends:
        w = by_end[end]
        win = df.iloc[end - S.WINDOW:end]
        g = CausalGraph.from_dict(w["graph"])
        twin = sc.fit_twin(g, win)
        base = sc.fit_baseline(win)
        times = sorted(rng.choice(np.arange(end + 24, min(end + S.STEP, len(df) - 30)), 3, replace=False).tolist())
        eval_frames.append(evaluate_effects(sim, df, hidden, twin, base, times, interventions=sc.interventions))
        bts = sc.boot_twins(win, w["boot"])
        for t in times:
            rec = recommend(twin, df.iloc[t - 5:t + 1], sc.actionable, 0.30, boot_twins=bts)
            if rec.best:
                rec_rows.append({"t": int(t), "variables": rec.best.variables, "label": rec.best.label(),
                                 "predicted": rec.best.reduction, "ci": rec.best.ci,
                                 "risk_before_pred": rec.risk_before})
        print(f"   tested window ending {end}  ({time.time() - t_start:.0f}s)")
    ev = pd.concat(eval_frames, ignore_index=True)
    recs = evaluate_recommendations(sim, hidden, rec_rows)

    print("4/4 Graph recovery across 5 independent random seeds ...")
    seeds = []
    for seed in [1, 2, 3, 4, 5]:
        sim_s, df_s, _ = sc.make_data(seed=seed)
        for lo, hi in [(6000, 9000), (11000, 14000)]:
            g = discover(df_s.iloc[lo:hi], sc.all_vars, sc.discovery)
            m = S.graph_metrics(g.edge_set(), sc.true_edge_set(sim_s, hi - 1))
            seeds.append({"seed": seed, "regime": sim_s.regime(hi - 1), **{k: m[k] for k in ["precision", "recall", "f1"]},
                          "missed": m["missed"], "spurious": m["spurious"]})
    sd = pd.DataFrame(seeds)

    out = {
        "effects": ev.to_dict(orient="records"),
        "effects_summary": summarize_effects(ev, sc.decoys),
        "recommendations": recs.to_dict(orient="records"),
        "recommendation_summary": {
            "n": int(len(recs)),
            "mean_predicted": float(recs["predicted"].mean()),
            "mean_true": float(recs["true"].mean()),
            "share_true_ge_20pct": float((recs["true"] >= 0.20).mean()),
            "share_true_positive": float((recs["true"] > 0).mean()),
        },
        "graph_seeds": sd.to_dict(orient="records"),
        "graph_seeds_summary": {"precision": float(sd.precision.mean()), "recall": float(sd.recall.mean()),
                                "f1": float(sd.f1.mean())},
        "runtime_seconds": time.time() - t_start,
    }
    with open(os.path.join(ROOT, "artifacts", sc.files["evaluation"]), "w") as f:
        json.dump(out, f, default=lambda o: list(o) if isinstance(o, (tuple, set)) else float(o))
    print(json.dumps({k: out[k] for k in ["effects_summary", "recommendation_summary", "graph_seeds_summary"]}, indent=2))
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenario", default="factory", choices=sorted(S.SCENARIOS))
    a = ap.parse_args()
    main(a.quick, a.scenario)
