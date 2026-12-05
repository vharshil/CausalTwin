"""Wires each demo scenario together: simulator, variables, levers, discovery settings, files.

Two scenarios run on the SAME causal engine (discovery -> twin -> what-if -> recommender):
    factory    - industrial motor + cooling loop (predictive maintenance)
    logistics  - city fulfilment hub + last-mile delivery (late deliveries)

The module-level names at the bottom (VARS, make_data, fit_twin, ...) are the
factory scenario, kept for backwards compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from . import logistics as _log
from . import simulator as _fac
from .baseline import CorrelationalBaseline
from .discovery import CausalGraph, DiscoveryConfig, block_bootstrap_indices, discover
from .twin import TIME_VARS, CausalTwin, add_time_features

WINDOW = 3000        # hours of history used to (re)learn the twin  (~4 months)
STEP = 500           # re-learn every 500 hours (~3 weeks)
HORIZON = 24         # hours ahead


@dataclass
class Scenario:
    key: str
    name: str
    make_sim: Callable[..., object]
    vars: List[str]
    units: Dict[str, str]
    actionable: Dict[str, dict]
    target: str
    clock_edges: List[Tuple[str, str]]                 # which variables follow the daily clock (for the truth set)
    interventions: List[Tuple[str, float]]             # what-if questions used in the evaluation
    decoys: List[str]                                  # variables with no causal effect on the target
    files: Dict[str, str]                              # data / hidden / rolling / evaluation file names
    regime_change_at: int = 10000
    window: int = WINDOW
    step: int = STEP
    horizon: int = HORIZON
    discovery: DiscoveryConfig = field(default=None)

    def __post_init__(self):
        if self.discovery is None:
            self.discovery = DiscoveryConfig(tau_max=3, sink_vars=[self.target], known_vars=TIME_VARS)

    # ------------------------------------------------------------------ data
    @property
    def all_vars(self) -> List[str]:
        return TIME_VARS + self.vars

    @property
    def features(self) -> List[str]:
        return [v for v in self.vars if v != self.target]

    def sim(self):
        return self.make_sim(regime_change_at=self.regime_change_at)

    def make_data(self, T: int = 14000, seed: int = 11):
        sim = self.make_sim(regime_change_at=self.regime_change_at)
        df, hidden, hazard = sim.generate(T, seed=seed)
        df = add_time_features(df)
        df["true_hazard"] = hazard
        return sim, df, hidden

    def true_edge_set(self, sim, t: int) -> set:
        e = {(a, b) for a, _, b in sim.true_edges(t)}
        for v in self.clock_edges:
            e.add(("tod_sin", v))
            e.add(("tod_cos", v))
        return e

    # ------------------------------------------------------------------ models
    def fit_twin(self, graph: CausalGraph, data: pd.DataFrame) -> CausalTwin:
        return CausalTwin(graph, self.target).fit(data)

    def boot_twins(self, window_df: pd.DataFrame, boot_graphs: List[dict]) -> List[CausalTwin]:
        """Rebuild bootstrap twins from stored graphs + the seed used to resample."""
        out = []
        win = window_df.reset_index(drop=True)
        for bg in boot_graphs:
            g = CausalGraph.from_dict(bg["graph"])
            idx = block_bootstrap_indices(len(win), bg["block"], np.random.default_rng(bg["seed"]))
            out.append(CausalTwin(g, self.target).fit(win.iloc[idx].reset_index(drop=True)))
        return out

    def fit_baseline(self, data: pd.DataFrame) -> CorrelationalBaseline:
        return CorrelationalBaseline(self.features, self.target).fit(data)

    def bootstrap_graphs(self, window_df: pd.DataFrame, n_boot: int = 10, block: int = 200,
                         seed: int = 0) -> List[dict]:
        """Like discovery.bootstrap_discovery but stores only seeds (small files)."""
        win = window_df.reset_index(drop=True)
        out = []
        for b in range(n_boot):
            s = seed * 1000 + b
            idx = block_bootstrap_indices(len(win), block, np.random.default_rng(s))
            g = discover(win.iloc[idx].reset_index(drop=True), self.all_vars, self.discovery)
            out.append({"seed": s, "block": block, "graph": g.to_dict()})
        return out


FACTORY = Scenario(
    key="factory",
    name="Factory: motor + cooling loop",
    make_sim=_fac.FactorySimulator,
    vars=list(_fac.VARS), units=dict(_fac.UNITS), actionable=dict(_fac.ACTIONABLE), target="failure",
    clock_edges=["ambient_temp"],
    interventions=[("load", -0.03), ("load", -0.07), ("load", -0.15), ("pump_speed", +0.10),
                   ("pump_speed", +0.25), ("vibration", -0.20), ("humidity", -0.20)],
    decoys=["vibration", "humidity"],
    files={"data": "factory.csv", "hidden": "factory_hidden.csv",
           "rolling": "rolling.json", "evaluation": "evaluation.json"},
)

LOGISTICS = Scenario(
    key="logistics",
    name="Logistics: fulfilment hub + last-mile delivery",
    make_sim=_log.LogisticsSimulator,
    vars=list(_log.VARS), units=dict(_log.UNITS), actionable=dict(_log.ACTIONABLE), target="sla_breach",
    clock_edges=["order_volume", "road_congestion"],
    interventions=[("staffing", +0.05), ("staffing", +0.15), ("dispatch_freq", +0.10), ("dispatch_freq", +0.25),
                   ("stock_cover", +0.20), ("expedite_rate", +0.20), ("order_volume", -0.07),
                   ("complaints", -0.20), ("road_congestion", -0.20)],
    decoys=["complaints"],
    files={"data": "logistics.csv", "hidden": "logistics_hidden.csv",
           "rolling": "logistics_rolling.json", "evaluation": "logistics_evaluation.json"},
)

SCENARIOS: Dict[str, Scenario] = {s.key: s for s in (FACTORY, LOGISTICS)}


# ---------------------------------------------------------------------- shared helpers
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


def edge_confidence(boot_graphs: List[dict]) -> Dict[tuple, float]:
    counts: Dict[tuple, int] = {}
    for bg in boot_graphs:
        g = CausalGraph.from_dict(bg["graph"])
        for e in g.edge_set():
            counts[e] = counts.get(e, 0) + 1
    n = max(len(boot_graphs), 1)
    return {e: c / n for e, c in counts.items()}


# ---------------------------------------------------------------------- factory defaults (backwards compatible)
VARS = FACTORY.vars
TARGET = FACTORY.target
ALL_VARS: List[str] = FACTORY.all_vars
DISCOVERY = FACTORY.discovery


def make_data(T: int = 14000, seed: int = 11, regime_change_at: int = 10000):
    sim = _fac.FactorySimulator(regime_change_at=regime_change_at)
    df, hidden, hazard = sim.generate(T, seed=seed)
    df = add_time_features(df)
    df["true_hazard"] = hazard
    return sim, df, hidden


def true_edge_set(sim, t: int) -> set:
    return FACTORY.true_edge_set(sim, t)


def fit_twin(graph: CausalGraph, data: pd.DataFrame) -> CausalTwin:
    return FACTORY.fit_twin(graph, data)


def boot_twins(window_df: pd.DataFrame, boot_graphs: List[dict]) -> List[CausalTwin]:
    return FACTORY.boot_twins(window_df, boot_graphs)


def fit_baseline(data: pd.DataFrame) -> CorrelationalBaseline:
    return FACTORY.fit_baseline(data)


def bootstrap_graphs(window_df: pd.DataFrame, n_boot: int = 10, block: int = 200, seed: int = 0) -> List[dict]:
    return FACTORY.bootstrap_graphs(window_df, n_boot, block, seed)
