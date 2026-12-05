"""Tests for the Incident explainer (counterfactuals) and event-log ingestion. Run with:  pytest -q"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

from causaltwin import scenario as S  # noqa: E402
from causaltwin.discovery import CausalGraph, DiscoveryConfig, discover  # noqa: E402
from causaltwin.events import events_to_series  # noqa: E402
from causaltwin.explain import explain_incident  # noqa: E402
from causaltwin.twin import TIME_VARS, add_time_features  # noqa: E402


def _load(key):
    sc = S.SCENARIOS[key]
    df = pd.read_csv(os.path.join(ROOT, "data", sc.files["data"]))
    with open(os.path.join(ROOT, "artifacts", sc.files["rolling"])) as f:
        windows = json.load(f)["windows"]
    return sc, df, windows


@pytest.mark.parametrize("key", ["factory", "logistics"])
def test_replay_reproduces_recorded_data(key):
    sc, df, _ = _load(key)
    gt = S.GroundTruthReplay(sc, T=len(df))
    assert np.abs(gt.hazard - df["true_hazard"].to_numpy()).max() < 1e-4      # csv keeps 4 decimals
    assert (gt.event == df[sc.target].to_numpy()).all()
    t = 9394
    assert abs(gt.replay(t)["hazard"] - gt.hazard[t]) < 1e-12                   # no intervention = same history


@pytest.mark.parametrize("key", ["factory", "logistics"])
def test_incident_explanations_match_ground_truth(key):
    sc, df, windows = _load(key)
    w = next(x for x in windows if x["end"] == 9500)
    win = df.iloc[w["start"]:w["end"]]
    twin = sc.fit_twin(CausalGraph.from_dict(w["graph"]), win)
    typical = win[sc.vars].median().to_dict()
    gt = S.GroundTruthReplay(sc, T=len(df))
    events = df.index[(df[sc.target] > 0.5) & (df.index >= 9300) & (df.index < 9500)][:4]
    assert len(events) > 0
    errs = []
    for t in events:
        rows = explain_incident(twin, df, int(t), typical, extra=list(sc.actionable) + sc.decoys)
        for r in rows:
            true_pn = gt.necessity(int(t), r["variable"], typical[r["variable"]])["pn"]
            errs.append(abs(r["pn"] - true_pn))
            if r["variable"] in sc.decoys:
                assert r["pn"] == 0.0 and true_pn == 0.0                  # decoys never explain an incident
    assert np.mean(errs) < 0.08, np.mean(errs)


def test_events_are_placed_on_the_right_time_step():
    times = pd.Series([0, 1, 2, 3, 4], dtype=float)
    ev = pd.DataFrame({"t": [0.5, 2.0, 2.9, 9.0, -1.0], "name": ["Deploy", "deploy", "Alarm", "Alarm", "Alarm"],
                       "v": [1, 2, 5, 7, 9]})
    X = events_to_series(times, ev, "t", "name", "v")
    assert list(X.columns) == ["event_alarm", "event_deploy"]
    assert X["event_alarm"].tolist() == [0, 0, 5, 0, 0]      # 9.0 is after the series, -1.0 before it
    Y = events_to_series(times, ev.assign(name=ev.name.str.lower()), "t", "name")
    assert Y["event_deploy"].tolist() == [1, 0, 1, 0, 0]     # counts when no value column is given


def test_datetime_event_logs():
    times = pd.Series(pd.date_range("2026-12-01", periods=4, freq="h").astype(str))
    ev = pd.DataFrame({"when": ["2026-12-01 01:40", "2026-12-01 03:05"], "what": ["maintenance", "maintenance"]})
    X = events_to_series(times, ev, "when", "what")
    assert X["event_maintenance"].tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize("ts,ev,tgt,real,effect,decoy", [
    ("factory_sensors.csv", "factory_events.csv", "failure", "event_production_plan_change", "load",
     "event_safety_inspection"),
    ("logistics_ops.csv", "logistics_events.csv", "sla_breach", "event_promo_plan_update", "festival_promo",
     "event_app_release"),
])
def test_engine_finds_real_events_and_ignores_decoys(ts, ev, tgt, real, effect, decoy):
    d = pd.read_csv(os.path.join(ROOT, "data", "samples", ts))
    E = pd.read_csv(os.path.join(ROOT, "data", "samples", ev))
    X = events_to_series(d["hour"], E, "hour", "event", "value")
    d = add_time_features(pd.concat([d, X], axis=1), "hour")
    feats = [c for c in d.columns if c not in ("hour", tgt) and c not in TIME_VARS]
    cfg = DiscoveryConfig(tau_max=3, sink_vars=[tgt], known_vars=TIME_VARS, exogenous_vars=list(X.columns))
    g = discover(d, TIME_VARS + feats + [tgt], cfg)
    edges = g.edge_set()
    assert (real, effect) in edges
    assert not any(a == decoy for a, b in edges)
    assert real in g.ancestors(tgt)
