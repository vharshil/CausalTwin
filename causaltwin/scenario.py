"""One place that wires the factory scenario together (data, settings, models)."""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from .baseline import CorrelationalBaseline
from .discovery import CausalGraph, DiscoveryConfig, block_bootstrap_indices, discover
from .simulator import ACTIONABLE, UNITS, VARS, FactorySimulator
from .twin import TIME_VARS, CausalTwin, add_time_features

import numpy as np

TARGET = "failure"
WINDOW = 3000        # hours of history used to (re)learn the twin  (~4 months)
STEP = 500           # re-learn every 500 hours (~3 weeks)
HORIZON = 24         # hours ahead
ALL_VARS: List[str] = TIME_VARS + VARS
DISCOVERY = DiscoveryConfig(tau_max=3, sink_vars=[TARGET], known_vars=TIME_VARS)


def make_data(T: int = 14000, seed: int = 11, regime_change_at: int = 10000):
    sim = FactorySimulator(regime_change_at=regime_change_at)
    df, hidden, hazard = sim.generate(T, seed=seed)
    df = add_time_features(df)
    df["true_hazard"] = hazard
    return sim, df, hidden


def true_edge_set(sim: FactorySimulator, t: int) -> set:
    e = {(a, b) for a, _, b in sim.true_edges(t)}
    e.add(("tod_sin", "ambient_temp"))
    e.add(("tod_cos", "ambient_temp"))
    return e


def graph_metrics(found: set, truth: set, physical_only: bool = True) -> Dict[str, float]:
    if physical_only:
        found = {e for e in found if e[0] not in TIME_VARS}
        truth = {e for e in truth if e[0] not in TIME_VARS}
    tp = len(found & truth)
    prec = tp / len(found) if found else 1.0
    rec = tp / len(truth) if truth else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp,
            "missed": sorted(truth - found), "spurious": sorted(found - truth)}


def fit_twin(graph: CausalGraph, data: pd.DataFrame) -> CausalTwin:
    return CausalTwin(graph, TARGET).fit(data)


def boot_twins(window_df: pd.DataFrame, boot_graphs: List[dict]) -> List[CausalTwin]:
    """Rebuild bootstrap twins from stored graphs + the seed used to resample."""
    out = []
    win = window_df.reset_index(drop=True)
    for bg in boot_graphs:
        g = CausalGraph.from_dict(bg["graph"])
        idx = block_bootstrap_indices(len(win), bg["block"], np.random.default_rng(bg["seed"]))
        out.append(CausalTwin(g, TARGET).fit(win.iloc[idx].reset_index(drop=True)))
    return out


def fit_baseline(data: pd.DataFrame) -> CorrelationalBaseline:
    return CorrelationalBaseline([v for v in VARS if v != TARGET], TARGET).fit(data)


def bootstrap_graphs(window_df: pd.DataFrame, n_boot: int = 10, block: int = 200, seed: int = 0) -> List[dict]:
    """Like discovery.bootstrap_discovery but stores only seeds (small files)."""
    win = window_df.reset_index(drop=True)
    out = []
    for b in range(n_boot):
        s = seed * 1000 + b
        idx = block_bootstrap_indices(len(win), block, np.random.default_rng(s))
        g = discover(win.iloc[idx].reset_index(drop=True), ALL_VARS, DISCOVERY)
        out.append({"seed": s, "block": block, "graph": g.to_dict()})
    return out


def edge_confidence(boot_graphs: List[dict]) -> Dict[tuple, float]:
    counts: Dict[tuple, int] = {}
    for bg in boot_graphs:
        g = CausalGraph.from_dict(bg["graph"])
        for e in g.edge_set():
            counts[e] = counts.get(e, 0) + 1
    n = max(len(boot_graphs), 1)
    return {e: c / n for e, c in counts.items()}
