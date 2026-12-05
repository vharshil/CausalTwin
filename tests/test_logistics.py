"""Tests for the logistics scenario (fulfilment hub + last-mile delivery). Run with:  pytest -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from causaltwin import scenario as S  # noqa: E402
from causaltwin.discovery import discover  # noqa: E402
from causaltwin.recommender import recommend  # noqa: E402

SC = S.LOGISTICS


@pytest.fixture(scope="module")
def setup():
    sim, df, hidden = SC.make_data(T=14000, seed=11)
    out = {"sim": sim, "df": df, "hidden": hidden}
    for name, (lo, hi) in {"A": (6000, 9000), "B": (11000, 14000)}.items():
        win = df.iloc[lo:hi]
        g = discover(win, SC.all_vars, SC.discovery)
        out[name] = {"win": win, "graph": g, "twin": SC.fit_twin(g, win)}
    return out


def _true_reduction(sim, hidden, t, var, x, n=800):
    row = hidden.iloc[t].to_dict()
    base = sim.risk(row, t, n_paths=n)["risk"]
    new = sim.risk(row, t, n_paths=n, interventions={var: {"kind": "scale", "value": x}})["risk"]
    return 1 - new / base


def test_complaints_are_a_pure_symptom(setup):
    """Cutting complaints (more call-centre agents) changes nothing in the real hub."""
    assert abs(_true_reduction(setup["sim"], setup["hidden"], 8000, "complaints", -0.3)) < 1e-12


def test_congestion_matters_only_after_the_strike(setup):
    sim, hidden = setup["sim"], setup["hidden"]
    assert abs(_true_reduction(sim, hidden, 8000, "road_congestion", -0.2)) < 1e-12      # normal operation
    assert _true_reduction(sim, hidden, 12000, "road_congestion", -0.2) > 0.1            # carrier strike


def test_expediting_trap(setup):
    """Express share is POSITIVELY correlated with breaches, yet raising it reduces breaches."""
    win = setup["A"]["win"]
    assert win["expedite_rate"].corr(win["sla_breach"]) > 0.05
    assert _true_reduction(setup["sim"], setup["hidden"], 8000, "expedite_rate", +0.2) > 0.05


def test_discovery_recovers_true_graph(setup):
    for name, t in [("A", 8999), ("B", 13999)]:
        m = S.graph_metrics(setup[name]["graph"].edge_set(), SC.true_edge_set(setup["sim"], t))
        assert m["precision"] >= 0.85 and m["recall"] >= 0.9, m


def test_decoys_are_not_causes_and_strike_link_is_found(setup):
    a, b = setup["A"]["graph"].edge_set(), setup["B"]["graph"].edge_set()
    for edges in (a, b):
        assert ("complaints", "sla_breach") not in edges        # a symptom is never found as a cause
        assert ("delivery_delay", "sla_breach") in edges
    assert ("road_congestion", "delivery_delay") not in a
    assert ("road_congestion", "delivery_delay") in b


def test_twin_says_decoys_do_nothing(setup):
    twin, df = setup["A"]["twin"], setup["df"]
    hist = df.iloc[8994:9000]
    for v in ["complaints", "road_congestion"]:
        eff = twin.effect(hist, {v: {"kind": "scale", "value": -0.2}}, 24)
        assert abs(eff["relative_reduction"]) < 1e-9, v


def test_recommendation_really_helps(setup):
    sim, df, hidden = setup["sim"], setup["df"], setup["hidden"]
    t = 8990
    rec = recommend(setup["A"]["twin"], df.iloc[t - 5:t + 1], SC.actionable, 0.25)
    assert rec.best is not None
    assert "complaints" not in rec.best.variables
    row = hidden.iloc[t].to_dict()
    base = sim.risk(row, t, n_paths=1500)["risk"]
    iv = {v: {"kind": "scale", "value": x} for v, x in rec.best.variables.items()}
    true_red = 1 - sim.risk(row, t, n_paths=1500, interventions=iv)["risk"] / base
    assert true_red > 0.10, (rec.best.label(), true_red)
