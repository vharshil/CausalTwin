"""
Ground-truth "plant" simulator for CausalTwin.

This is NOT the AI. It plays the role of the real factory machine so that we
can (1) generate realistic sensor data and (2) check whether the AI's causal
predictions are correct, because here we know the true cause-and-effect
structure.

Time step: 1 hour. Every causal effect acts with a 1-hour delay (lag 1).

True causal structure (regime A = normal operation)

    ambient_temp ──► humidity                (humidity is a confounded DECOY)
    ambient_temp ──► coolant_temp
    coolant_temp ──► pump_speed              (feedback controller)
    pump_speed   ──► coolant_flow ──► coolant_temp
    load         ──► motor_current
    coolant_temp ──► motor_temp
    motor_current──► motor_temp
    motor_temp   ──► vibration               (vibration is a SYMPTOM / DECOY)
    motor_temp   ──► failure
    motor_current──► failure

Regime B (cooling-fan failure, starts at `regime_change_at`):
    NEW link ambient_temp ──► motor_temp, the motor runs hotter, and it becomes
    more sensitive to coolant temperature.

Three traps for a correlation-based model:
  * vibration   - strongly correlated with failure but only a symptom
  * humidity    - correlated through the shared cause ambient_temp
  * pump_speed  - POSITIVELY correlated with failure (the controller speeds the
                  pump up when things get hot), although raising it REDUCES failures
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

VARS: List[str] = [
    "ambient_temp",
    "humidity",
    "load",
    "pump_speed",
    "coolant_flow",
    "coolant_temp",
    "motor_current",
    "motor_temp",
    "vibration",
    "failure",
]

UNITS = {
    "ambient_temp": "°C",
    "humidity": "%",
    "load": "%",
    "pump_speed": "%",
    "coolant_flow": "L/min",
    "coolant_temp": "°C",
    "motor_current": "A",
    "motor_temp": "°C",
    "vibration": "mm/s",
    "failure": "event",
}

# Variables an operator can change, how, and what each % of change costs.
# cost_per_pct reflects business impact (cutting load loses production).
ACTIONABLE = {
    "load": {"label": "Production load setpoint", "directions": [-1], "max_pct": 30, "cost_per_pct": 3.0},
    "pump_speed": {"label": "Coolant pump speed", "directions": [+1], "max_pct": 30, "cost_per_pct": 1.0},
    "vibration": {"label": "Vibration (add dampers)", "directions": [-1], "max_pct": 30, "cost_per_pct": 1.0},
    "humidity": {"label": "Humidity (dehumidifier)", "directions": [-1], "max_pct": 30, "cost_per_pct": 1.0},
}

# Edges as (cause, lag, effect). Self-loops (autocorrelation) are listed separately.
_EDGES_A = [
    ("ambient_temp", 1, "humidity"),
    ("ambient_temp", 1, "coolant_temp"),
    ("coolant_temp", 1, "pump_speed"),
    ("pump_speed", 1, "coolant_flow"),
    ("coolant_flow", 1, "coolant_temp"),
    ("load", 1, "motor_current"),
    ("coolant_temp", 1, "motor_temp"),
    ("motor_current", 1, "motor_temp"),
    ("motor_temp", 1, "vibration"),
    ("motor_temp", 1, "failure"),
    ("motor_current", 1, "failure"),
]
_EDGES_B_EXTRA = [("ambient_temp", 1, "motor_temp")]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class FactorySimulator:
    """Vectorised simulator: every array has shape (n_paths,)."""

    regime_change_at: Optional[int] = 10000
    name: str = "Industrial motor + cooling loop"
    var_names: List[str] = field(default_factory=lambda: list(VARS))
    target: str = "failure"
    units: Dict[str, str] = field(default_factory=lambda: dict(UNITS))
    actionable: Dict[str, dict] = field(default_factory=lambda: dict(ACTIONABLE))

    # ------------------------------------------------------------------ truth
    def regime(self, t: int) -> str:
        if self.regime_change_at is not None and t >= self.regime_change_at:
            return "B"
        return "A"

    def true_edges(self, t: int = 0) -> List[Tuple[str, int, str]]:
        """Cross-variable causal links that are TRUE at time t."""
        edges = list(_EDGES_A)
        if self.regime(t) == "B":
            edges += _EDGES_B_EXTRA
        return edges

    # ------------------------------------------------------------------ state
    def initial_state(self, n_paths: int = 1) -> Dict[str, np.ndarray]:
        z = lambda v: np.full(n_paths, float(v))
        return {
            "ambient_temp": z(28.0), "humidity": z(55.0), "load": z(72.0),
            "pump_speed": z(55.0), "coolant_flow": z(44.0), "coolant_temp": z(38.0),
            "motor_current": z(22.0), "motor_temp": z(71.0), "vibration": z(2.0),
            "failure": z(0.0),
            # hidden (unobserved) parts of the plant
            "_w": z(0.0),            # weather noise
            "_plan": z(72.0),        # production plan level
            "_load_nat": z(72.0),    # load as operators would have run it
            "_hum_nat": z(55.0),     # humidity without dehumidifier
        }

    # ------------------------------------------------------------------ step
    def step(self, s: Dict[str, np.ndarray], t: int, rng: np.random.Generator,
             interventions: Optional[Dict[str, dict]] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Advance one hour. Returns (new_state, failure_hazard)."""
        iv = interventions or {}
        P = s["ambient_temp"].shape[0]
        n = lambda sd: rng.normal(0.0, sd, P)
        B = self.regime(t) == "B"
        new: Dict[str, np.ndarray] = {}

        # --- exogenous weather: daily cycle + slow random weather
        w = 0.92 * s["_w"] + n(0.7)
        new["_w"] = w
        new["ambient_temp"] = 28.0 + 5.0 * np.sin(2 * np.pi * (t % 24) / 24.0) + w

        # --- humidity (driven by ambient, has no effect on the machine)
        hum_nat = 0.6 * s["_hum_nat"] + 0.4 * (55.0 + 1.5 * (s["ambient_temp"] - 28.0)) + n(1.2)
        new["_hum_nat"] = hum_nat
        new["humidity"] = self._apply(iv, "humidity", hum_nat, 0, 100)

        # --- production plan changes every 8-hour shift
        plan = s["_plan"].copy()
        if t % 8 == 0:
            plan = np.clip(rng.normal(72.0, 8.0, P), 45, 95)
        new["_plan"] = plan
        load_nat = 0.6 * s["_load_nat"] + 0.4 * plan + n(2.0)
        new["_load_nat"] = load_nat
        new["load"] = self._apply(iv, "load", load_nat, 0, 110)

        # --- coolant pump: feedback controller reacting to coolant temperature
        pump_nat = np.clip(55.0 + 4.0 * (s["coolant_temp"] - 38.0) + n(4.0), 20, 100)
        new["pump_speed"] = self._apply(iv, "pump_speed", pump_nat, 0, 100)

        # --- coolant loop
        flow = 0.8 * s["pump_speed"] + n(1.5)
        new["coolant_flow"] = self._apply(iv, "coolant_flow", flow, 0, None)
        ct_target = s["ambient_temp"] + 10.0 - 0.3 * (s["coolant_flow"] - 44.0)
        ct = 0.6 * s["coolant_temp"] + 0.4 * ct_target + n(0.6)
        new["coolant_temp"] = self._apply(iv, "coolant_temp", ct, None, None)

        # --- motor
        cur = 4.0 + 0.25 * s["load"] + n(1.2)
        new["motor_current"] = self._apply(iv, "motor_current", cur, 0, None)
        mt_target = s["coolant_temp"] + 1.5 * s["motor_current"]
        if B:  # cooling fan failed: hotter, ambient leaks in, coolant matters more
            mt_target = mt_target + 0.5 * (s["ambient_temp"] - 28.0) + 3.0 * (s["coolant_temp"] - 38.0)
        mt = 0.5 * s["motor_temp"] + 0.5 * mt_target + n(1.3)
        new["motor_temp"] = self._apply(iv, "motor_temp", mt, None, None)

        # --- vibration: a symptom of motor temperature, causes nothing
        vib = 2.0 + 0.08 * (s["motor_temp"] - 71.0) + n(0.06)
        new["vibration"] = self._apply(iv, "vibration", vib, 0, None)

        # --- failure hazard (probability of a trip in this hour)
        logit = -3.6 + 0.30 * (s["motor_temp"] - 71.0) + 0.45 * (s["motor_current"] - 22.0)
        hazard = _sigmoid(logit)
        new["failure"] = (rng.random(P) < hazard).astype(float)
        return new, hazard

    @staticmethod
    def _apply(iv, var, natural, lo, hi):
        """Apply an intervention to a variable's natural value."""
        x = natural
        if var in iv:
            spec = iv[var]
            kind, val = spec.get("kind", "scale"), float(spec["value"])
            if kind == "scale":      # e.g. value=-0.07 -> 7 % lower than it would have been
                x = natural * (1.0 + val)
            elif kind == "shift":
                x = natural + val
            elif kind == "set":
                x = np.full_like(natural, val)
        if lo is not None or hi is not None:
            x = np.clip(x, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
        return x

    # ------------------------------------------------------------------ data
    def generate(self, T: int = 14000, seed: int = 7, burn_in: int = 200) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Generate T hours of observational data.

        Returns (observed_df, hidden_state_df, hazard). hidden_state_df lets the
        simulator restart from any hour (used to verify what-if predictions).
        """
        rng = np.random.default_rng(seed)
        s = self.initial_state(1)
        for k in range(burn_in):
            s, _ = self.step(s, k - burn_in, rng)
        rows, hidden, haz = [], [], []
        for t in range(T):
            s, h = self.step(s, t, rng)
            rows.append({v: float(s[v][0]) for v in self.var_names})
            hidden.append({k: float(v[0]) for k, v in s.items()})
            haz.append(float(h[0]))
        df = pd.DataFrame(rows)
        df.insert(0, "hour", np.arange(T))
        return df, pd.DataFrame(hidden), np.array(haz)

    # ------------------------------------------------------------------ truth what-if
    def risk(self, hidden_row: Dict[str, float], t0: int, horizon: int = 24, n_paths: int = 2000,
             interventions: Optional[Dict[str, dict]] = None, seed: int = 123) -> Dict[str, object]:
        """TRUE failure risk = average hourly failure probability over the next
        `horizon` hours (= expected failures / horizon), starting
        from the plant's state at hour t0, with an optional intervention.
        The same seed gives the same random noise (common random numbers), so
        baseline vs intervention differences are not noise."""
        rng = np.random.default_rng(seed)
        s = {k: np.full(n_paths, float(v)) for k, v in hidden_row.items()}
        hz = np.zeros((horizon, n_paths))
        means = {v: np.zeros(n_paths) for v in self.var_names}
        for k in range(1, horizon + 1):
            s, h = self.step(s, t0 + k, rng, interventions)
            hz[k - 1] = h
            for v in self.var_names:
                means[v] += s[v] / horizon
        return {"risk": float(hz.mean()), "hazard_curve": hz.mean(axis=1),
                "paths": hz.mean(axis=0),
                "means": {v: float(np.mean(m)) for v, m in means.items()}}
