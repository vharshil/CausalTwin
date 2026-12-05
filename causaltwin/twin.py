"""
The Causal Digital Twin (step 2): a learned, simulate-able model of the plant.

For every variable we learn ONE equation that uses only its discovered causes
(its parents in the causal graph, at their discovered lags):

    motor_temp(t) = a + b * motor_temp(t-1) + c * coolant_temp(t-1) + d * motor_current(t-1) + noise
    P(failure at t) = sigmoid(a + b * motor_temp(t-1) + c * motor_current(t-1))

Because each equation only contains real causes, we can do what a normal ML
model cannot: INTERVENE. "What if load were 7 % lower?" means replacing the
load equation's output and letting the change flow forward through the other
equations hour by hour (Pearl's do-operator, unrolled in time).
Variables that are not ancestors of failure (e.g. vibration) cannot change the
failure risk in the twin, which matches reality.

Uncertainty comes from Monte Carlo: we simulate hundreds of possible futures,
re-using the model's own residual noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

from .discovery import CausalGraph


TIME_VARS = ["tod_sin", "tod_cos"]


def add_time_features(df: pd.DataFrame, time_col: str = "hour", period: float = 24.0) -> pd.DataFrame:
    """Time of day as two smooth known inputs (sin/cos). The future clock is
    always known, so the twin may use it when it simulates forward."""
    out = df.copy()
    h = out[time_col].to_numpy(dtype=float)
    out["tod_sin"] = np.sin(2 * np.pi * (h % period) / period)
    out["tod_cos"] = np.cos(2 * np.pi * (h % period) / period)
    return out


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


@dataclass
class Mechanism:
    var: str
    parents: List[tuple]          # [(parent_name, lag)]
    intercept: float
    coefs: np.ndarray
    residuals: np.ndarray         # empirical noise for Monte Carlo
    binary: bool
    r2: float                     # fit quality (pseudo-R2 for binary)

    def describe(self, units: Optional[Dict[str, str]] = None) -> str:
        terms = [f"{c:+.3f}·{p}(t-{lag})" for (p, lag), c in zip(self.parents, self.coefs)]
        rhs = f"{self.intercept:.3f} " + " ".join(terms) if terms else f"{self.intercept:.3f}"
        if self.binary:
            return f"P({self.var}(t)) = sigmoid({rhs})"
        return f"{self.var}(t) = {rhs} + noise"


class CausalTwin:
    def __init__(self, graph: CausalGraph, target: str, binary_vars: Optional[List[str]] = None,
                 bounds: Optional[Dict[str, tuple]] = None, time_col: str = "hour", period: float = 24.0):
        self.graph = graph
        self.var_names = list(graph.var_names)
        self.target = target
        self.binary_vars = set(binary_vars or [target])
        self.tau_max = max([l.lag for l in graph.links] + [1])
        self.mechanisms: Dict[str, Mechanism] = {}
        self.bounds = bounds or {}
        self.time_col, self.period = time_col, period
        self.known_vars = [v for v in TIME_VARS if v in self.var_names]

    # ------------------------------------------------------------------ fit
    def fit(self, data: pd.DataFrame) -> "CausalTwin":
        X = data[self.var_names].to_numpy(dtype=float)
        T, L = len(X), self.tau_max
        idx = {v: i for i, v in enumerate(self.var_names)}
        for v in self.var_names:
            pars = sorted(self.graph.parents(v), key=lambda p: (idx[p[0]], p[1]))
            y = X[L:, idx[v]]
            if pars:
                F = np.column_stack([X[L - lag:T - lag, idx[p]] for p, lag in pars])
            else:
                F = np.zeros((len(y), 0))
            if v in self.binary_vars:
                if F.shape[1] and 0 < y.mean() < 1:
                    m = LogisticRegression(C=100.0, max_iter=2000).fit(F, y)
                    b0, b = float(m.intercept_[0]), m.coef_[0].copy()
                    p = m.predict_proba(F)[:, 1]
                else:
                    pm = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
                    b0, b, p = float(np.log(pm / (1 - pm))), np.zeros(0), np.full(len(y), pm)
                ll = np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
                pm = y.mean()
                ll0 = len(y) * (pm * np.log(pm + 1e-12) + (1 - pm) * np.log(1 - pm + 1e-12))
                r2 = float(1 - ll / ll0) if ll0 != 0 else 0.0
                res = np.zeros(1)
            else:
                if F.shape[1]:
                    m = LinearRegression().fit(F, y)
                    b0, b = float(m.intercept_), m.coef_.copy()
                    pred = m.predict(F)
                else:
                    b0, b, pred = float(y.mean()), np.zeros(0), np.full(len(y), y.mean())
                res = y - pred
                r2 = float(1 - res.var() / (y.var() + 1e-12))
            self.mechanisms[v] = Mechanism(v, pars, b0, np.asarray(b, float), res, v in self.binary_vars, r2)
            if v not in self.bounds:
                lo, hi = float(np.min(X[:, idx[v]])), float(np.max(X[:, idx[v]]))
                pad = 0.3 * (hi - lo)
                self.bounds[v] = (lo - pad, hi + pad)
        return self

    # ------------------------------------------------------------------ simulate
    def rollout(self, history: pd.DataFrame, horizon: int = 24, n_paths: int = 400,
                interventions: Optional[Dict[str, dict]] = None, seed: int = 0) -> Dict[str, object]:
        """Simulate `n_paths` possible futures from the last rows of `history`.

        interventions: {var: {"kind": "scale"|"shift"|"set", "value": float}}
          scale  -> var becomes (1 + value) x what it would naturally have been
          shift  -> natural value + value
          set    -> fixed at value (classic do(X = x))
        Returns risk = mean hourly probability of the target over the horizon.
        """
        iv = interventions or {}
        rng = np.random.default_rng(seed)
        names, L, V = self.var_names, self.tau_max, len(self.var_names)
        idx = {v: i for i, v in enumerate(names)}
        hist = history[names].to_numpy(dtype=float)[-L:]
        buf = np.zeros((n_paths, L + horizon, V))
        buf[:, :L, :] = hist[None, :, :]
        nat = buf.copy()        # "natural" values (what would have happened without intervention)
        hazard = np.zeros((horizon, n_paths))
        t_last = float(history[self.time_col].iloc[-1]) if self.time_col in history else None
        for k in range(horizon):
            t = L + k
            if self.known_vars and t_last is not None:
                hh = (t_last + k + 1) % self.period
                clock = {"tod_sin": np.sin(2 * np.pi * hh / self.period),
                         "tod_cos": np.cos(2 * np.pi * hh / self.period)}
                for v in self.known_vars:
                    buf[:, t, idx[v]] = clock[v]
                    nat[:, t, idx[v]] = clock[v]
            # draw noise for every variable in a fixed order -> common random numbers
            noise = {v: rng.choice(self.mechanisms[v].residuals, n_paths) for v in names}
            u = rng.random(n_paths)
            for v in names:
                if v in self.known_vars and t_last is not None:
                    continue
                m = self.mechanisms[v]
                j = idx[v]
                val = np.full(n_paths, m.intercept)
                for (p, lag), c in zip(m.parents, m.coefs):
                    # a variable's own past is taken from its NATURAL trajectory, so a
                    # "7 % lower" intervention means 7 % lower than it would have been,
                    # not compounding 7 % every hour
                    src = nat if (p == v and v in iv) else buf
                    val = val + c * src[:, t - lag, idx[p]]
                if m.binary:
                    h = _sigmoid(val)
                    if v == self.target:
                        hazard[k] = h
                    natural = (u < h).astype(float)
                else:
                    natural = val + noise[v]
                lo, hi = self.bounds.get(v, (-np.inf, np.inf))
                natural = np.clip(natural, lo, hi)
                nat[:, t, j] = natural
                actual = natural
                if v in iv:
                    kind, x = iv[v].get("kind", "scale"), float(iv[v]["value"])
                    if kind == "scale":
                        actual = natural * (1.0 + x)
                    elif kind == "shift":
                        actual = natural + x
                    elif kind == "set":
                        actual = np.full(n_paths, x)
                buf[:, t, j] = actual
                if v == self.target and (v in iv or not m.binary):
                    hazard[k] = actual          # continuous target: "risk" = its mean level
        means = {v: float(buf[:, L:, idx[v]].mean()) for v in names}
        return {"risk": float(hazard.mean()), "hazard_curve": hazard.mean(axis=1),
                "hazard_band": np.percentile(hazard, [10, 90], axis=1),
                "paths": hazard.mean(axis=0), "means": means,
                "trajectories": {v: buf[:, L:, idx[v]].mean(axis=0) for v in names}}

    def effect(self, history: pd.DataFrame, interventions: Dict[str, dict], horizon: int = 24,
               n_paths: int = 400, seed: int = 0) -> Dict[str, object]:
        base = self.rollout(history, horizon, n_paths, None, seed)
        new = self.rollout(history, horizon, n_paths, interventions, seed)
        rel = 1.0 - new["risk"] / max(base["risk"], 1e-12)
        return {"baseline": base, "intervened": new, "risk_before": base["risk"],
                "risk_after": new["risk"], "relative_reduction": rel,
                "deltas": {v: new["means"][v] - base["means"][v] for v in self.var_names}}

    # ------------------------------------------------------------------ counterfactual (rung 3)
    def counterfactual(self, data: pd.DataFrame, event_pos: int, interventions: Dict[str, dict],
                       hours: int = 24) -> Dict[str, object]:
        """Would THIS event (target = 1 at row `event_pos`) still have happened if ... ?

        Pearl's three steps, unrolled in time:
          1. abduction  - recover the noise ("luck") of every continuous mechanism from what was
                          actually observed: residual = observed - prediction from observed causes
          2. action     - apply the intervention in the `hours` rows before the event
                          (typically {var: {"kind": "set", "value": its typical level}})
          3. prediction - replay those hours with the SAME noise, then compute the event hazard

        For the binary event, the only unknown is the uniform draw u with event <=> u < hazard.
        Given that the event happened, u ~ Uniform(0, h_actual), so
            P(event would still have happened) = min(h_cf, h_actual) / h_actual
            probability of necessity  PN      = 1 - that
        (exact under monotonicity: a lower hazard can only remove events, never add them).
        """
        names, L = self.var_names, self.tau_max
        idx = {v: i for i, v in enumerate(names)}
        start = event_pos - hours
        if start - L < 0:
            raise ValueError("not enough history before the event")
        X = data[names].to_numpy(dtype=float)[start - L:event_pos + 1]
        cf = X.copy()

        def pred(buf: np.ndarray, r: int, m: Mechanism) -> float:
            val = m.intercept
            for (p, lag), c in zip(m.parents, m.coefs):
                val += c * buf[r - lag, idx[p]]
            return val

        for r in range(L, L + hours):                       # the hours before the event
            for v in names:
                if v in self.known_vars or v == self.target:
                    continue                                # clock is fixed; the event itself is a sink
                m, j = self.mechanisms[v], idx[v]
                if m.binary:
                    continue
                resid = X[r, j] - pred(X, r, m)              # 1. abduction
                natural = pred(cf, r, m) + resid             # 3. prediction with the same luck
                if v in interventions:                       # 2. action
                    kind, x = interventions[v].get("kind", "set"), float(interventions[v]["value"])
                    natural = x if kind == "set" else (natural * (1 + x) if kind == "scale" else natural + x)
                cf[r, j] = natural

        mt = self.mechanisms[self.target]
        rows = range(L, L + hours + 1)
        h_act = np.array([_sigmoid(pred(X, r, mt)) for r in rows])
        h_cf = np.array([_sigmoid(pred(cf, r, mt)) for r in rows])
        ha, hc = float(h_act[-1]), float(h_cf[-1])
        still = min(hc, ha) / ha if ha > 0 else 1.0
        return {"h_actual": ha, "h_cf": hc, "pn": 1.0 - still, "p_still": still,
                "hazard_actual": h_act, "hazard_cf": h_cf,
                "cf_values": {v: cf[L:L + hours, idx[v]] for v in names},
                "actual_values": {v: X[L:L + hours, idx[v]] for v in names}}

    def describe(self, units=None) -> List[str]:
        return [self.mechanisms[v].describe(units) for v in self.var_names]
