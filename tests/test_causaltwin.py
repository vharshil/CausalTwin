"""Run with:  pytest -q"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from causaltwin import scenario as S  # noqa: E402
from causaltwin.baseline import CorrelationalBaseline  # noqa: E402
from causaltwin.discovery import discover  # noqa: E402
from causaltwin.recommender import recommend  # noqa: E402
from causaltwin.simulator import ACTIONABLE, VARS  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    sim, df, hidden = S.make_data(T=14000, seed=11)
    out = {"sim": sim, "df": df, "hidden": hidden}
    for name, (lo, hi) in {"A": (7000, 10000), "B": (11000, 14000)}.items():
        win = df.iloc[lo:hi]
        g = discover(win, S.ALL_VARS, S.DISCOVERY)
        out[name] = {"win": win, "graph": g, "twin": S.fit_twin(g, win)}
    return out


def test_simulator_decoys_have_no_true_effect(setup):
    sim, hidden = setup["sim"], setup["hidden"]
    t = 9000
    base = sim.risk(hidden.iloc[t].to_dict(), t, n_paths=500)["risk"]
    for v in ["vibration", "humidity"]:
        r = sim.risk(hidden.iloc[t].to_dict(), t, n_paths=500,
                     interventions={v: {"kind": "scale", "value": -0.3}})["risk"]
        assert abs(r - base) < 1e-12


def test_discovery_recovers_true_graph(setup):
    for name, t in [("A", 9999), ("B", 13999)]:
        m = S.graph_metrics(setup[name]["graph"].edge_set(), S.true_edge_set(setup["sim"], t))
        assert m["precision"] >= 0.9 and m["recall"] >= 0.9, m


def test_decoys_are_not_causes_of_failure(setup):
    for name in ["A", "B"]:
        edges = setup[name]["graph"].edge_set()
        assert ("vibration", "failure") not in edges
        assert ("humidity", "failure") not in edges
        assert ("motor_temp", "failure") in edges


def test_new_link_detected_after_fan_failure(setup):
    assert ("ambient_temp", "motor_temp") not in setup["A"]["graph"].edge_set()
    assert ("ambient_temp", "motor_temp") in setup["B"]["graph"].edge_set()


def test_twin_matches_ground_truth_effect(setup):
    sim, df, hidden = setup["sim"], setup["df"], setup["hidden"]
    twin = setup["A"]["twin"]
    t = 9990
    iv = {"load": {"kind": "scale", "value": -0.07}}
    true_base = sim.risk(hidden.iloc[t].to_dict(), t)["risk"]
    true_red = 1 - sim.risk(hidden.iloc[t].to_dict(), t, interventions=iv)["risk"] / true_base
    pred_red = twin.effect(df.iloc[t - 5:t + 1], iv)["relative_reduction"]
    assert abs(pred_red - true_red) < 0.10
    assert twin.effect(df.iloc[t - 5:t + 1], {"vibration": {"kind": "scale", "value": -0.3}})["relative_reduction"] == pytest.approx(0, abs=1e-9)


def test_recommendation_changes_with_regime(setup):
    df = setup["df"]
    rec_a = recommend(setup["A"]["twin"], df.iloc[9994:10000], ACTIONABLE, 0.30)
    rec_b = recommend(setup["B"]["twin"], df.iloc[13994:14000], ACTIONABLE, 0.30)
    assert list(rec_a.best.variables) == ["load"]
    assert list(rec_b.best.variables) == ["pump_speed"]
    assert "vibration" in rec_a.negligible and "humidity" in rec_a.negligible


def test_naive_model_is_fooled_by_vibration(setup):
    win = setup["A"]["win"]
    bl = CorrelationalBaseline([v for v in VARS if v != "failure"], "failure").fit(win)
    top = max(bl.importance, key=bl.importance.get)
    assert top in ("vibration", "motor_temp")
    naive = bl.what_if(win.iloc[-24:], {"vibration": {"kind": "scale", "value": -0.2}})["relative_reduction"]
    assert naive > 0.1   # the naive model wrongly thinks damping vibration helps


def test_assistant_parser():
    from causaltwin.assistant import parse
    allowed = ["load", "pump_speed", "vibration", "humidity", "motor_temp"]
    assert parse("What if I reduce load by 5%?", allowed).changes == {"load": -0.05}
    assert parse("increase pump speed by 15%", allowed).changes == {"pump_speed": 0.15}
    assert parse("cut load 3% and raise the pump 10%", allowed).changes == {"load": -0.03, "pump_speed": 0.10}
    assert parse("Will damping vibration by 20% help?", allowed).changes == {"vibration": -0.20}
    assert parse("Why is the risk high?", allowed).kind == "why"
    assert parse("What should I do?", allowed).kind == "advice"
    assert parse("hello", allowed).kind == "unknown"
