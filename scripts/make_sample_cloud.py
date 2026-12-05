"""
Second, unrelated scenario to show the engine is general: a cloud micro-service.

    traffic -> cpu -> latency -> sla_breach
    cache_size -> cache_hit_rate -> db_load -> latency
    replicas -> cpu              (autoscaler: cpu -> replicas, a feedback loop)
    latency -> error_log_rate    (DECOY: a symptom engineers often alert on)

    python scripts/make_sample_cloud.py   -> data/sample_cloud_service.csv
"""
import os

import numpy as np
import pandas as pd


def make(T: int = 5000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = dict(traffic=50.0, cache_size=8.0, cache_hit_rate=0.6, db_load=30.0, replicas=6.0, cpu=60.0,
             latency_ms=110.0, error_log_rate=22.0)
    rows = []
    cache_plan = 8.0
    for t in range(T + 100):
        if t % 168 == 0:
            cache_plan = float(np.clip(rng.normal(8, 2), 4, 14))
        n = {}
        n["traffic"] = 50 + 20 * np.sin(2 * np.pi * ((t - 8) % 24) / 24) + 0.0 * s["traffic"] + rng.normal(0, 4)
        n["cache_size"] = 0.7 * s["cache_size"] + 0.3 * cache_plan + rng.normal(0, 0.4)
        n["cache_hit_rate"] = float(np.clip(0.6 + 0.04 * (s["cache_size"] - 8) - 0.002 * (s["traffic"] - 50)
                                            + rng.normal(0, 0.03), 0.05, 0.98))
        n["db_load"] = 0.5 * s["db_load"] + 0.5 * (s["traffic"] * (1 - s["cache_hit_rate"]) * 1.5) + rng.normal(0, 2)
        n["replicas"] = float(np.clip(6 + 0.12 * (s["cpu"] - 60) + rng.normal(0, 0.6), 2, 16))
        n["cpu"] = 0.5 * s["cpu"] + 0.5 * (60 + 1.1 * (s["traffic"] - 50) - 5.0 * (s["replicas"] - 6)) + rng.normal(0, 3)
        n["latency_ms"] = 0.5 * s["latency_ms"] + 0.5 * (110 + 1.2 * (s["cpu"] - 60) + 1.5 * (s["db_load"] - 30)) + rng.normal(0, 4)
        n["error_log_rate"] = 0.2 * s["latency_ms"] + rng.normal(0, 0.8)
        p = 1 / (1 + np.exp(-(-3.0 + 0.06 * (s["latency_ms"] - 110))))
        n["sla_breach"] = float(rng.random() < p)
        s = n
        if t >= 100:
            rows.append({"hour": t - 100, **{k: round(v, 4) for k, v in n.items()}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "data", "sample_cloud_service.csv")
    df = make()
    df.to_csv(out, index=False)
    print(out, df.shape, "breach rate", df.sla_breach.mean().round(3))
