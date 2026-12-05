"""
Intervention recommendation engine (step 3).

Question: "What is the SMALLEST change we can make that brings the failure
risk down by at least X %?"

For each variable an operator can change we:
  1. sweep the size of the change (1 %, 2 %, ... up to the allowed maximum),
     simulating each one in the causal twin
  2. use bisection to find the smallest size that reaches the target, to 0.1 %
  3. rank the candidates by business cost (size x cost per %)
If no single change is enough, we try pairs of changes.

Every recommendation comes with a confidence interval computed by re-running
the same simulation on twins learned from bootstrap-resampled data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .twin import CausalTwin


@dataclass
class Candidate:
    variables: Dict[str, float]          # var -> signed fraction, e.g. {"load": -0.068}
    reduction: float                     # predicted relative risk reduction
    risk_after: float
    cost: float
    meets_target: bool
    ci: Optional[tuple] = None           # (low, high) relative reduction
    confidence: Optional[str] = None

    def label(self) -> str:
        parts = []
        for v, x in self.variables.items():
            verb = "Increase" if x > 0 else "Reduce"
            parts.append(f"{verb} {v} by {abs(x) * 100:.1f}%")
        return " + ".join(parts)


@dataclass
class Recommendation:
    risk_before: float
    target_reduction: float
    best: Optional[Candidate]
    candidates: List[Candidate]
    curves: Dict[str, Dict[str, list]]   # var -> {"pct": [...], "reduction": [...]}
    negligible: List[str] = field(default_factory=list)


def _iv(vars_: Dict[str, float]) -> Dict[str, dict]:
    return {v: {"kind": "scale", "value": x} for v, x in vars_.items()}


def recommend(twin: CausalTwin, history: pd.DataFrame, actionable: Dict[str, dict],
              target_reduction: float = 0.30, horizon: int = 24, n_paths: int = 400,
              seed: int = 0, grid_step: int = 2, boot_twins: Optional[List[CausalTwin]] = None
              ) -> Recommendation:
    base = twin.rollout(history, horizon, n_paths, None, seed)["risk"]

    def red(vars_: Dict[str, float], tw: CausalTwin = twin) -> float:
        b = base if tw is twin else tw.rollout(history, horizon, n_paths, None, seed)["risk"]
        r = tw.rollout(history, horizon, n_paths, _iv(vars_), seed)["risk"]
        return 1.0 - r / max(b, 1e-12)

    curves: Dict[str, Dict[str, list]] = {}
    singles: List[Candidate] = []
    negligible: List[str] = []
    for v, spec in actionable.items():
        if v not in twin.var_names:
            continue
        for d in spec.get("directions", [-1, 1]):
            pcts = list(range(grid_step, int(spec.get("max_pct", 30)) + 1, grid_step))
            reds = [red({v: d * p / 100}) for p in pcts]
            curves[v] = {"pct": [d * p for p in pcts], "reduction": reds}
            if max(reds) < 0.02:
                negligible.append(v)
                continue
            hit = next((k for k, r in enumerate(reds) if r >= target_reduction), None)
            if hit is None:
                p = pcts[int(np.argmax(reds))]
                x = d * p / 100
                singles.append(Candidate({v: x}, max(reds), base * (1 - max(reds)),
                                         p * spec.get("cost_per_pct", 1.0), False))
                continue
            lo = 0.0 if hit == 0 else pcts[hit - 1]
            hi = pcts[hit]
            for _ in range(7):                       # bisection to ~0.1 %
                mid = (lo + hi) / 2
                if red({v: d * mid / 100}) >= target_reduction:
                    hi = mid
                else:
                    lo = mid
            r = red({v: d * hi / 100})
            singles.append(Candidate({v: round(d * hi / 100, 4)}, r, base * (1 - r),
                                     hi * spec.get("cost_per_pct", 1.0), True))

    cands = sorted(singles, key=lambda c: (not c.meets_target, c.cost))
    # pairs if no single lever is enough
    if not any(c.meets_target for c in cands):
        levers = [c for c in singles]
        for a in range(len(levers)):
            for b in range(a + 1, len(levers)):
                va, vb = list(levers[a].variables)[0], list(levers[b].variables)[0]
                da = np.sign(levers[a].variables[va]); db = np.sign(levers[b].variables[vb])
                for pa in range(5, int(actionable[va]["max_pct"]) + 1, 5):
                    for pb in range(5, int(actionable[vb]["max_pct"]) + 1, 5):
                        x = {va: da * pa / 100, vb: db * pb / 100}
                        r = red(x)
                        if r >= target_reduction:
                            cost = pa * actionable[va].get("cost_per_pct", 1) + pb * actionable[vb].get("cost_per_pct", 1)
                            cands.append(Candidate(x, r, base * (1 - r), cost, True))
                            break
        cands = sorted(cands, key=lambda c: (not c.meets_target, c.cost))

    best = cands[0] if cands else None
    # confidence interval from bootstrap twins
    if best is not None and boot_twins:
        reds = np.array([red(best.variables, tw) for tw in boot_twins])
        lo, hi = np.percentile(reds, [5, 95])
        best.ci = (float(lo), float(hi))
        share = float(np.mean(reds >= target_reduction * 0.5))
        best.confidence = "High" if lo > 0.1 and share > 0.9 else ("Medium" if lo > 0 else "Low")
    return Recommendation(base, target_reduction, best, cands, curves, negligible)
