"""
Ground-truth simulator for the LOGISTICS scenario: a city fulfilment hub and its
last-mile delivery network (think of one e-commerce dark store / sort centre).

Like `simulator.py`, this is NOT the AI. It plays the real operation so we can
(1) generate realistic hourly data and (2) check the AI's what-if answers,
because here we know the true cause-and-effect structure.

Time step: 1 hour. Every causal effect acts with a 1-hour delay (lag 1).
Failure event: `sla_breach` = an hour in which on-time delivery falls below the
promised service level (customers get their parcel late).

True causal structure (regime A = normal operation, contracted carrier)

    festival_promo ──► order_volume          (festival season / sale campaigns)
    festival_promo ──► road_congestion       (shoppers + traffic: SHARED CAUSE)
    order_volume   ──► backlog ◄── staffing  (orders waiting to be picked)
    order_volume   ──► stockout_rate ◄── stock_cover
    backlog        ──► expedite_rate         (FEEDBACK: managers expedite when backlog is high)
    backlog        ──► delivery_delay
    stockout_rate  ──► delivery_delay
    dispatch_freq  ──► delivery_delay        (more van departures per hour = less waiting)
    expedite_rate  ──► delivery_delay        (express shipments are faster: reduces delay)
    delivery_delay ──► complaints            (SYMPTOM)
    delivery_delay ──► sla_breach

Regime B (carrier strike, starts at `regime_change_at`): the contracted carrier
stops; a backup fleet delivers in daytime traffic. NEW link
road_congestion ──► delivery_delay, everything runs slower, and dispatch
frequency matters more (the backup fleet has smaller vans).

Three traps for a correlation-based model:
  * complaints      - the strongest warning sign, but only a symptom of delays;
                      adding call-centre agents does not deliver parcels faster
  * road_congestion - correlated with breaches only because festivals cause both
                      (in normal operation the carrier delivers off-peak)
  * expedite_rate   - POSITIVELY correlated with breaches (managers expedite when
                      the backlog is high), although expediting REDUCES delays
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

VARS: List[str] = [
    "festival_promo",
    "order_volume",
    "staffing",
    "backlog",
    "stock_cover",
    "stockout_rate",
    "dispatch_freq",
    "expedite_rate",
    "road_congestion",
    "delivery_delay",
    "complaints",
    "sla_breach",
]

UNITS = {
    "festival_promo": "index",
    "order_volume": "orders/h",
    "staffing": "pickers",
    "backlog": "orders",
    "stock_cover": "days",
    "stockout_rate": "%",
    "dispatch_freq": "vans/h",
    "expedite_rate": "%",
    "road_congestion": "index",
    "delivery_delay": "h",
    "complaints": "per h",
    "sla_breach": "event",
}

# Levers a hub manager can pull, the direction that could help, and business cost per 1 %.
ACTIONABLE = {
    "staffing": {"label": "Pickers on shift", "directions": [+1], "max_pct": 30, "cost_per_pct": 2.0},
    "dispatch_freq": {"label": "Van departures per hour", "directions": [+1], "max_pct": 30, "cost_per_pct": 1.5},
    "stock_cover": {"label": "Buffer stock (days of cover)", "directions": [+1], "max_pct": 30, "cost_per_pct": 1.0},
    "expedite_rate": {"label": "Share of orders sent express", "directions": [+1], "max_pct": 30, "cost_per_pct": 2.5},
    "order_volume": {"label": "Orders accepted (throttle promos)", "directions": [-1], "max_pct": 30,
                     "cost_per_pct": 4.0},
    "complaints": {"label": "Complaints (add call-centre agents)", "directions": [-1], "max_pct": 30,
                   "cost_per_pct": 1.0},
}

_EDGES_A = [
    ("festival_promo", 1, "order_volume"),
    ("festival_promo", 1, "road_congestion"),
    ("order_volume", 1, "backlog"),
    ("staffing", 1, "backlog"),
    ("order_volume", 1, "stockout_rate"),
    ("stock_cover", 1, "stockout_rate"),
    ("backlog", 1, "expedite_rate"),
    ("backlog", 1, "delivery_delay"),
    ("stockout_rate", 1, "delivery_delay"),
    ("dispatch_freq", 1, "delivery_delay"),
    ("expedite_rate", 1, "delivery_delay"),
    ("delivery_delay", 1, "complaints"),
    ("delivery_delay", 1, "sla_breach"),
]
_EDGES_B_EXTRA = [("road_congestion", 1, "delivery_delay")]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class LogisticsSimulator:
    """Vectorised simulator: every array has shape (n_paths,). Same interface as FactorySimulator."""

    regime_change_at: Optional[int] = 10000
    name: str = "City fulfilment hub + last-mile delivery"
    var_names: List[str] = field(default_factory=lambda: list(VARS))
    target: str = "sla_breach"
    units: Dict[str, str] = field(default_factory=lambda: dict(UNITS))
    actionable: Dict[str, dict] = field(default_factory=lambda: dict(ACTIONABLE))

    # ------------------------------------------------------------------ truth
    def regime(self, t: int) -> str:
        if self.regime_change_at is not None and t >= self.regime_change_at:
            return "B"
        return "A"

    def true_edges(self, t: int = 0) -> List[Tuple[str, int, str]]:
        edges = list(_EDGES_A)
        if self.regime(t) == "B":
            edges += _EDGES_B_EXTRA
        return edges

    # ------------------------------------------------------------------ state
    def initial_state(self, n_paths: int = 1) -> Dict[str, np.ndarray]:
        z = lambda v: np.full(n_paths, float(v))
        return {
            "festival_promo": z(30.0), "order_volume": z(120.0), "staffing": z(40.0), "backlog": z(200.0),
            "stock_cover": z(10.0), "stockout_rate": z(8.0), "dispatch_freq": z(12.0), "expedite_rate": z(15.0),
            "road_congestion": z(50.0), "delivery_delay": z(3.0), "complaints": z(8.0), "sla_breach": z(0.0),
            # hidden parts of the operation
            "_promo_plan": z(30.0),     # marketing calendar
            "_staff_plan": z(40.0),     # shift roster
            "_stock_plan": z(10.0),     # replenishment policy
            "_disp_plan": z(12.0),      # fleet schedule
            "_staff_nat": z(40.0), "_stock_nat": z(10.0), "_disp_nat": z(12.0),
            "_ov_nat": z(120.0), "_rc_nat": z(50.0),
        }

    # ------------------------------------------------------------------ step
    def step(self, s: Dict[str, np.ndarray], t: int, rng: np.random.Generator,
             interventions: Optional[Dict[str, dict]] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Advance one hour. Returns (new_state, breach_hazard)."""
        iv = interventions or {}
        P = s["order_volume"].shape[0]
        n = lambda sd: rng.normal(0.0, sd, P)
        B = self.regime(t) == "B"
        day = np.sin(2 * np.pi * ((t % 24) - 8) / 24.0)          # peaks mid-afternoon
        new: Dict[str, np.ndarray] = {}

        # --- marketing calendar: campaigns and festival weeks (new plan every 3 days)
        promo_plan = s["_promo_plan"].copy()
        if t % 72 == 0:
            promo_plan = np.clip(rng.normal(30.0, 14.0, P), 5, 75)
        new["_promo_plan"] = promo_plan
        promo = 0.85 * s["festival_promo"] + 0.15 * promo_plan + n(1.5)
        new["festival_promo"] = self._apply(iv, "festival_promo", promo, 0, 100)

        # --- demand: daily rhythm + campaigns
        # (own past taken from the NATURAL trajectory: "7 % fewer orders" means 7 % below what would have come)
        ov = 0.5 * s["_ov_nat"] + 0.5 * (120.0 + 25.0 * day + 0.9 * (s["festival_promo"] - 30.0)) + n(6.0)
        new["_ov_nat"] = ov
        new["order_volume"] = self._apply(iv, "order_volume", ov, 0, None)

        # --- shift roster (new roster every 8-hour shift)
        staff_plan = s["_staff_plan"].copy()
        if t % 8 == 0:
            staff_plan = np.clip(rng.normal(40.0, 6.0, P), 22, 60)
        new["_staff_plan"] = staff_plan
        staff_nat = 0.6 * s["_staff_nat"] + 0.4 * staff_plan + n(1.5)
        new["_staff_nat"] = staff_nat
        new["staffing"] = self._apply(iv, "staffing", staff_nat, 0, None)

        # --- warehouse backlog: orders in, pickers clear them
        bl_target = 200.0 + 3.0 * (s["order_volume"] - 120.0) - 6.0 * (s["staffing"] - 40.0)
        bl = 0.6 * s["backlog"] + 0.4 * bl_target + n(10.0)
        new["backlog"] = self._apply(iv, "backlog", bl, 0, None)

        # --- inventory policy (reviewed weekly)
        stock_plan = s["_stock_plan"].copy()
        if t % 168 == 0:
            stock_plan = np.clip(rng.normal(10.0, 3.0, P), 3, 20)
        new["_stock_plan"] = stock_plan
        stock_nat = 0.8 * s["_stock_nat"] + 0.2 * stock_plan + n(0.4)
        new["_stock_nat"] = stock_nat
        new["stock_cover"] = self._apply(iv, "stock_cover", stock_nat, 0.5, None)

        so = 0.5 * s["stockout_rate"] + 0.5 * (8.0 - 0.6 * (s["stock_cover"] - 10.0)
                                               + 0.05 * (s["order_volume"] - 120.0)) + n(0.6)
        new["stockout_rate"] = self._apply(iv, "stockout_rate", so, 0, 100)

        # --- fleet schedule: van departures per hour (new schedule every shift)
        disp_plan = s["_disp_plan"].copy()
        if t % 8 == 4:
            disp_plan = np.clip(rng.normal(12.0, 2.5, P), 5, 20)
        new["_disp_plan"] = disp_plan
        disp_nat = 0.6 * s["_disp_nat"] + 0.4 * disp_plan + n(0.8)
        new["_disp_nat"] = disp_nat
        new["dispatch_freq"] = self._apply(iv, "dispatch_freq", disp_nat, 0.5, None)

        # --- managers expedite more orders when the backlog grows (feedback controller)
        ex = np.clip(15.0 + 0.05 * (s["backlog"] - 200.0) + n(1.5), 0, 60)
        new["expedite_rate"] = self._apply(iv, "expedite_rate", ex, 0, 100)

        # --- city traffic: rush hours + festival shoppers
        rush = np.sin(2 * np.pi * ((t % 24) - 12) / 24.0)
        rc = 0.6 * s["_rc_nat"] + 0.4 * (50.0 + 12.0 * rush + 0.45 * (s["festival_promo"] - 30.0)) + n(3.0)
        new["_rc_nat"] = rc
        new["road_congestion"] = self._apply(iv, "road_congestion", rc, 0, 100)

        # --- delivery delay (average hours late per delivered order)
        dd_target = (3.0 + 0.010 * (s["backlog"] - 200.0) + 0.15 * (s["stockout_rate"] - 8.0)
                     - 0.12 * (s["dispatch_freq"] - 12.0) - 0.06 * (s["expedite_rate"] - 15.0))
        if B:  # carrier strike: backup fleet in daytime traffic, smaller vans
            dd_target = (dd_target + 0.2 + 0.03 * (s["road_congestion"] - 50.0)
                         - 0.10 * (s["dispatch_freq"] - 12.0))
        dd = 0.5 * s["delivery_delay"] + 0.5 * dd_target + n(0.15)
        new["delivery_delay"] = self._apply(iv, "delivery_delay", dd, 0, None)

        # --- complaints: a symptom of late parcels, causes nothing
        cp = 8.0 + 4.0 * (s["delivery_delay"] - 3.0) + n(0.8)
        new["complaints"] = self._apply(iv, "complaints", cp, 0, None)

        # --- SLA breach hazard
        logit = -3.0 + 2.6 * (s["delivery_delay"] - 3.0)
        hazard = _sigmoid(logit)
        new["sla_breach"] = (rng.random(P) < hazard).astype(float)
        return new, hazard

    @staticmethod
    def _apply(iv, var, natural, lo, hi):
        x = natural
        if var in iv:
            spec = iv[var]
            kind, val = spec.get("kind", "scale"), float(spec["value"])
            if kind == "scale":
                x = natural * (1.0 + val)
            elif kind == "shift":
                x = natural + val
            elif kind == "set":
                x = np.full_like(natural, val)
        if lo is not None or hi is not None:
            x = np.clip(x, lo if lo is not None else -np.inf, hi if hi is not None else np.inf)
        return x

    # ------------------------------------------------------------------ data
    def generate(self, T: int = 14000, seed: int = 7, burn_in: int = 300) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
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
        """TRUE breach risk = average hourly breach probability over the next `horizon` hours."""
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
