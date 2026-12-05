"""
The "conventional ML" baseline we compare against.

This is what most predictive-maintenance projects do: train a strong classifier
(gradient boosting) on the sensor readings, look at feature importance, and
answer "what if" questions by editing an input and re-running the model.

That works for PREDICTING failures, but it answers "what if" questions wrongly,
because the model learned correlations:
  * it relies heavily on vibration (a symptom), so it claims damping vibration
    prevents failures
  * it sees that the pump runs fast when failures happen, so it claims speeding
    the pump up INCREASES failures (the opposite of the truth)
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


class CorrelationalBaseline:
    def __init__(self, features: List[str], target: str, seed: int = 0):
        self.features, self.target = list(features), target
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4,
                                                    random_state=seed)
        self.auc = None

    def fit(self, data: pd.DataFrame) -> "CorrelationalBaseline":
        n = len(data)
        cut = int(n * 0.8)
        X, y = data[self.features].to_numpy(float), data[self.target].to_numpy(int)
        self.model.fit(X[:cut], y[:cut])
        if 0 < y[cut:].mean() < 1:
            self.auc = float(roc_auc_score(y[cut:], self.model.predict_proba(X[cut:])[:, 1]))
        pi = permutation_importance(self.model, X[cut:], y[cut:], scoring="roc_auc", n_repeats=5,
                                    random_state=0)
        self.importance = dict(zip(self.features, pi.importances_mean))
        self.model.fit(X, y)
        return self

    def correlations(self, data: pd.DataFrame) -> Dict[str, float]:
        return {f: float(np.corrcoef(data[f], data[self.target])[0, 1]) for f in self.features}

    def risk(self, rows: pd.DataFrame) -> float:
        return float(self.model.predict_proba(rows[self.features].to_numpy(float))[:, 1].mean())

    def what_if(self, rows: pd.DataFrame, interventions: Dict[str, dict]) -> Dict[str, float]:
        """Naive what-if: edit the input columns, re-predict. (This is the mistake.)"""
        base = self.risk(rows)
        mod = rows.copy()
        for v, spec in interventions.items():
            if v not in self.features:
                continue
            kind, x = spec.get("kind", "scale"), float(spec["value"])
            if kind == "scale":
                mod[v] = mod[v] * (1 + x)
            elif kind == "shift":
                mod[v] = mod[v] + x
            else:
                mod[v] = x
        new = self.risk(mod)
        return {"risk_before": base, "risk_after": new, "relative_reduction": 1 - new / max(base, 1e-12)}
