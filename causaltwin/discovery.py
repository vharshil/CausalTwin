"""
Causal discovery for time series (step 1 of the twin).

We use PCMCI (Runge et al., Science Advances 2019) from the open-source
`tigramite` library. For every pair of variables X, Y and every delay tau, it
asks: "Is X(t - tau) still informative about Y(t) after we account for
everything else that could explain Y (its other causes) and X (its causes)?"
If yes, we keep the arrow X --(tau)--> Y.

That conditioning step is what separates causes from mere correlations:
  * vibration correlates with failure, but once motor_temp is known,
    vibration tells us nothing more -> no arrow.
  * humidity correlates with failure only through ambient_temp -> no arrow.

Extras on top of plain PCMCI:
  * background knowledge: the failure event is a "sink" (it cannot cause sensor
    readings in our data, because the machine restarts after a trip)
  * Benjamini-Hochberg false-discovery-rate correction (fewer false arrows)
  * rolling windows -> a DYNAMIC graph that updates as the plant changes
  * block bootstrap -> a confidence score for every arrow
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

from tigramite import data_processing as pp  # noqa: E402
from tigramite.independence_tests.parcorr import ParCorr  # noqa: E402
from tigramite.pcmci import PCMCI  # noqa: E402


@dataclass
class DiscoveryConfig:
    tau_max: int = 3            # look up to 3 hours back
    pc_alpha: float = 0.05      # significance for the candidate-parent search (PC1 stage)
    alpha_level: float = 0.01   # significance for the final link test (MCI stage)
    fdr_method: str = "fdr_bh"  # correct for testing hundreds of links at once
    sink_vars: List[str] = field(default_factory=list)       # cannot cause anything
    exogenous_vars: List[str] = field(default_factory=list)  # nothing (except their own past) causes them
    known_vars: List[str] = field(default_factory=list)      # deterministic inputs (clock): nothing causes them


@dataclass
class Link:
    cause: str
    effect: str
    lag: int
    strength: float   # partial correlation (MCI value), sign = direction of effect
    pvalue: float
    confidence: Optional[float] = None   # bootstrap frequency in [0, 1]

    @property
    def is_auto(self) -> bool:
        return self.cause == self.effect


@dataclass
class CausalGraph:
    var_names: List[str]
    links: List[Link]
    window: Tuple[int, int] = (0, 0)

    # -- queries ----------------------------------------------------------
    def parents(self, var: str) -> List[Tuple[str, int]]:
        return [(l.cause, l.lag) for l in self.links if l.effect == var]

    def cross_links(self) -> List[Link]:
        return [l for l in self.links if not l.is_auto]

    def summary_edges(self) -> Dict[Tuple[str, str], dict]:
        """Collapse lags: one edge per (cause, effect) with its strongest lag."""
        out: Dict[Tuple[str, str], dict] = {}
        for l in self.cross_links():
            key = (l.cause, l.effect)
            if key not in out or abs(l.strength) > abs(out[key]["strength"]):
                out[key] = {"lag": l.lag, "strength": l.strength, "pvalue": l.pvalue,
                            "confidence": l.confidence, "lags": []}
            out[key]["lags"] = sorted(set(out[key]["lags"] + [l.lag]))
        return out

    def edge_set(self) -> set:
        return set(self.summary_edges().keys())

    def paths_to(self, source: str, target: str, max_len: int = 6) -> List[List[str]]:
        """All directed paths source -> ... -> target in the summary graph."""
        adj: Dict[str, List[str]] = {}
        for (a, b) in self.edge_set():
            adj.setdefault(a, []).append(b)
        paths, stack = [], [(source, [source])]
        while stack:
            node, path = stack.pop()
            if node == target and len(path) > 1:
                paths.append(path)
                continue
            if len(path) > max_len:
                continue
            for nxt in adj.get(node, []):
                if nxt not in path:
                    stack.append((nxt, path + [nxt]))
        return sorted(paths, key=len)

    def ancestors(self, target: str) -> List[str]:
        anc, frontier = set(), {target}
        edges = self.edge_set()
        while frontier:
            new = {a for (a, b) in edges if b in frontier and a not in anc and a != target}
            anc |= new
            frontier = new
        return sorted(anc)

    # -- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return {"var_names": self.var_names, "window": list(self.window),
                "links": [asdict(l) for l in self.links]}

    @staticmethod
    def from_dict(d: dict) -> "CausalGraph":
        return CausalGraph(d["var_names"], [Link(**l) for l in d["links"]], tuple(d.get("window", (0, 0))))


# -------------------------------------------------------------------------
def _link_assumptions(var_names: List[str], cfg: DiscoveryConfig) -> Dict[int, dict]:
    """Encode background knowledge for tigramite. A link that is not listed is forbidden."""
    N = len(var_names)
    sink = {var_names.index(v) for v in cfg.sink_vars if v in var_names}
    exo = {var_names.index(v) for v in cfg.exogenous_vars if v in var_names}
    known = {var_names.index(v) for v in cfg.known_vars if v in var_names}
    la: Dict[int, dict] = {}
    for j in range(N):
        la[j] = {}
        if j in known:
            continue                           # the clock is not caused by anything
        for i in range(N):
            if i in sink:
                continue                       # sinks cause nothing (not even themselves)
            if j in exo and i != j:
                continue                       # exogenous: only own past
            for tau in range(1, cfg.tau_max + 1):
                la[j][(i, -tau)] = "-?>"
    return la


def discover(data: pd.DataFrame, var_names: List[str], cfg: Optional[DiscoveryConfig] = None,
             window: Tuple[int, int] = (0, 0)) -> CausalGraph:
    """Run PCMCI on `data[var_names]` and return the discovered lagged causal graph."""
    cfg = cfg or DiscoveryConfig()
    X = data[var_names].to_numpy(dtype=float)
    # constant columns break the tests; tiny jitter keeps them harmless
    sd = X.std(axis=0)
    if np.any(sd == 0):
        X = X + np.random.default_rng(0).normal(0, 1e-6, X.shape)
    df = pp.DataFrame(X, var_names=var_names)
    pcmci = PCMCI(dataframe=df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pcmci.run_pcmci(tau_min=1, tau_max=cfg.tau_max, pc_alpha=cfg.pc_alpha,
                          alpha_level=cfg.alpha_level, fdr_method=cfg.fdr_method,
                          link_assumptions=_link_assumptions(var_names, cfg))
    g, val, p = res["graph"], res["val_matrix"], res["p_matrix"]
    links = []
    N = len(var_names)
    for i in range(N):
        for j in range(N):
            for tau in range(1, cfg.tau_max + 1):
                if g[i, j, tau] == "-->":
                    links.append(Link(var_names[i], var_names[j], tau, float(val[i, j, tau]), float(p[i, j, tau])))
    return CausalGraph(list(var_names), links, window)


def rolling_discovery(data: pd.DataFrame, var_names: List[str], window: int = 3000, step: int = 1000,
                      cfg: Optional[DiscoveryConfig] = None, progress=None) -> List[CausalGraph]:
    """Re-learn the causal graph on a sliding window -> the dynamic causal graph."""
    T = len(data)
    starts = list(range(0, max(T - window, 0) + 1, step))
    if starts and starts[-1] + window < T:
        starts.append(T - window)
    graphs = []
    for k, s in enumerate(starts):
        graphs.append(discover(data.iloc[s:s + window], var_names, cfg, window=(s, s + window)))
        if progress:
            progress((k + 1) / len(starts))
    return graphs


def block_bootstrap_indices(T: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T - block, n_blocks)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:T]


def bootstrap_discovery(data: pd.DataFrame, var_names: List[str], cfg: Optional[DiscoveryConfig] = None,
                        n_boot: int = 20, block: int = 200, seed: int = 0, progress=None
                        ) -> Tuple[Dict[Tuple[str, str], float], List[Tuple[CausalGraph, np.ndarray]]]:
    """Re-run discovery on resampled data (blocks of consecutive hours keep the
    time structure). Edge confidence = share of runs in which the edge appears.
    Returns (edge_confidence, [(graph_b, row_indices_b), ...])."""
    rng = np.random.default_rng(seed)
    data = data.reset_index(drop=True)
    counts: Dict[Tuple[str, str], int] = {}
    runs = []
    for b in range(n_boot):
        idx = block_bootstrap_indices(len(data), block, rng)
        g = discover(data.iloc[idx].reset_index(drop=True), var_names, cfg)
        runs.append((g, idx))
        for e in g.edge_set():
            counts[e] = counts.get(e, 0) + 1
        if progress:
            progress((b + 1) / n_boot)
    conf = {e: c / n_boot for e, c in counts.items()}
    return conf, runs


def attach_confidence(graph: CausalGraph, conf: Dict[Tuple[str, str], float]) -> CausalGraph:
    for l in graph.links:
        l.confidence = conf.get((l.cause, l.effect), 0.0) if not l.is_auto else None
    return graph


def diff_graphs(old: CausalGraph, new: CausalGraph) -> Dict[str, List[Tuple[str, str]]]:
    """What changed between two windows of the dynamic graph."""
    a, b = old.edge_set(), new.edge_set()
    return {"added": sorted(b - a), "removed": sorted(a - b)}
