"""
Sample "time series + event log" pairs for the dashboard's Your data tab (heterogeneous data).

Each system gets two files: hourly readings, and an irregular event log with one REAL cause and one
DECOY. The real events come from the simulators' hidden plans, so their effect is genuine; the decoy
events are random, so the engine should find no arrow from them.

    factory_sensors.csv  + factory_events.csv
        production_plan_change  (logged ~45 min before the shift starts; value = change of the plan, %)
                                 -> should be found as a cause of `load`
        safety_inspection       (random)  -> no effect
    logistics_ops.csv    + logistics_events.csv
        promo_plan_update       (marketing calendar change, logged ~30 min before; value = change)
                                 -> should be found as a cause of `festival_promo`
        app_release             (random)  -> no effect

    python scripts/make_event_samples.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from causaltwin import scenario as S  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "data", "samples")
LO, HI = 3000, 7000          # 4,000 hours of normal operation


def _events(hidden: pd.DataFrame, plan_col: str, every: int, offset: int, name: str, lead: float) -> list:
    ev = []
    for t in range(max(LO, 1), HI):
        if t % every == offset:
            d = float(hidden[plan_col].iloc[t] - hidden[plan_col].iloc[t - 1])
            if abs(d) > 1e-9:
                ev.append({"hour": round(t - lead, 2), "event": name, "value": round(d, 2)})
    return ev


def _decoys(name: str, mean_gap: float, rng) -> list:
    t, ev = LO + rng.exponential(mean_gap), []
    while t < HI:
        ev.append({"hour": round(t, 2), "event": name, "value": 1.0})
        t += rng.exponential(mean_gap)
    return ev


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(5)
    specs = {
        "factory": ("factory_sensors.csv", "factory_events.csv", "_plan", 8, 0, "production_plan_change",
                    "safety_inspection", 30.0),
        "logistics": ("logistics_ops.csv", "logistics_events.csv", "_promo_plan", 72, 0, "promo_plan_update",
                      "app_release", 40.0),
    }
    for key, (fs, fe, plan, every, off, real, decoy, gap) in specs.items():
        sc = S.SCENARIOS[key]
        df = pd.read_csv(os.path.join(ROOT, "data", sc.files["data"]))
        hidden = pd.read_csv(os.path.join(ROOT, "data", sc.files["hidden"]))
        df.iloc[LO:HI][["hour"] + sc.vars].to_csv(os.path.join(OUT, fs), index=False, float_format="%.4f")
        lead = 0.75 if key == "factory" else 0.5
        ev = pd.DataFrame(_events(hidden, plan, every, off, real, lead) + _decoys(decoy, gap, rng))
        ev.sort_values("hour").to_csv(os.path.join(OUT, fe), index=False)
        print(key, fs, HI - LO, "rows;", fe, ev.event.value_counts().to_dict())


if __name__ == "__main__":
    main()
