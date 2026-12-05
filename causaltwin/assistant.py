"""'Ask the twin': answer plain-English questions with the causal twin.

Deliberately rule-based (no LLM, no API key): the parser turns a question into one of
three intents, and every number in the answer comes from the twin itself.

    what-if   "what if I reduce load by 5%?"      -> do(load = 0.95 * load), simulate 24 h
    why       "why is the risk high?"             -> interventional root causes
    advice    "what should I do?"                 -> the recommender's smallest intervention
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .twin import CausalTwin

SYNONYMS: Dict[str, List[str]] = {
    "load": ["load", "production", "throughput", "setpoint"],
    "pump_speed": ["pump", "pump speed", "pump_speed", "coolant pump"],
    "vibration": ["vibration", "vibrations", "damper", "dampers", "shaking"],
    "humidity": ["humidity", "humid", "dehumidifier", "moisture"],
    "ambient_temp": ["ambient", "ambient temp", "ambient_temp", "room temperature", "weather"],
    "coolant_temp": ["coolant temp", "coolant_temp", "coolant temperature"],
    "coolant_flow": ["flow", "coolant flow", "coolant_flow"],
    "motor_current": ["current", "motor current", "motor_current", "amps"],
    "motor_temp": ["motor temp", "motor_temp", "motor temperature", "temperature"],
    # logistics scenario
    "festival_promo": ["festival", "promo", "promos", "promotion", "promotions", "campaign", "sale", "festival_promo"],
    "order_volume": ["orders", "order volume", "order_volume", "demand", "order intake"],
    "staffing": ["staffing", "staff", "pickers", "picker", "workers", "headcount", "labour", "labor"],
    "backlog": ["backlog", "queue", "pending orders"],
    "stock_cover": ["stock cover", "stock_cover", "buffer stock", "stock", "inventory", "safety stock", "buffer"],
    "stockout_rate": ["stockout", "stockouts", "stock-out", "stock-outs", "out of stock", "stockout_rate"],
    "dispatch_freq": ["dispatch", "dispatches", "vans", "van departures", "departures", "trucks", "dispatch_freq"],
    "expedite_rate": ["expedite", "expediting", "express", "expedited", "expedite_rate"],
    "road_congestion": ["traffic", "congestion", "road congestion", "road_congestion"],
    "delivery_delay": ["delay", "delays", "delivery delay", "lateness", "delivery_delay"],
    "complaints": ["complaints", "complaint"],
}
DOWN = ["reduce", "lower", "decrease", "cut", "drop", "less", "fewer", "slow", "damp", "minus", "down",
        "stop", "throttle", "remove", "-"]
UP = ["increase", "raise", "boost", "more", "speed up", "higher", "add", "hire", "extra", "plus", "up", "+"]


@dataclass
class Intent:
    kind: str                                   # "whatif" | "why" | "advice" | "unknown"
    changes: Dict[str, float] = field(default_factory=dict)
    note: str = ""


def _find_vars(q: str, allowed: List[str]) -> List[tuple]:
    """Return (position, var) for every variable mentioned, longest synonym first."""
    hits = []
    taken = []
    pairs = sorted(((s, v) for v, ss in SYNONYMS.items() if v in allowed for s in ss), key=lambda p: -len(p[0]))
    for syn, var in pairs:
        for m in re.finditer(r"(?<![a-z_])" + re.escape(syn) + r"(?![a-z_])", q):
            if any(a <= m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            hits.append((m.start(), var))
    seen, out = set(), []
    for pos, v in sorted(hits):
        if v not in seen:
            seen.add(v)
            out.append((pos, v))
    return out


def _direction(text: str, last: bool) -> int:
    """+1 / -1 from the verb nearest the variable (prefix match: 'reducing', 'damping' count); 0 if none."""
    found = []
    for words, s in ((UP, 1), (DOWN, -1)):
        for w in words:
            pat = r"(?<![a-z])" + re.escape(w) if len(w) > 1 else re.escape(w) + r"\s*\d"
            found += [(m.start(), s) for m in re.finditer(pat, text)]
    if not found:
        return 0
    return sorted(found)[-1 if last else 0][1]


def parse(question: str, allowed: List[str]) -> Intent:
    q = " " + question.lower().strip() + " "
    vars_ = _find_vars(q, allowed)
    if re.search(r"\bwhy\b|root cause|cause of|driving|driver", q) and not re.search(r"\d", q):
        return Intent("why")
    if not vars_:
        if re.search(r"what should|recommend|advice|suggest|fix|prevent|best action|how (do|can) i", q):
            return Intent("advice")
        return Intent("unknown")
    changes, notes = {}, []
    for i, (pos, var) in enumerate(vars_):
        end = vars_[i + 1][0] if i + 1 < len(vars_) else len(q)
        start = vars_[i - 1][0] if i > 0 else 0
        seg_after, seg_before = q[pos:end], q[start:pos]
        num_pat = r"(\d+(?:\.\d+)?)\s*(%|percent|pct)?"
        before = list(re.finditer(num_pat, seg_before))          # nearest number BEFORE the variable
        num = re.search(num_pat, seg_after) or (before[-1] if before else None)
        mag = float(num.group(1)) / 100 if num else 0.10
        if not num:
            notes.append(f"no size given for {var}, assumed 10%")
        sign = _direction(seg_before, last=True) or _direction(seg_after, last=False) or 1
        changes[var] = float(np.clip(sign * mag, -0.5, 0.5))
    return Intent("whatif", changes, "; ".join(notes))


def _pct(x: float) -> str:
    v = round(x * 100)
    return "0%" if v == 0 else f"{v:+d}%"


def answer_whatif(twin: CausalTwin, history: pd.DataFrame, changes: Dict[str, float],
                  units: Dict[str, str], horizon: int = 24, risk_name: str = "failure risk") -> Dict[str, object]:
    iv = {v: {"kind": "scale", "value": x} for v, x in changes.items()}
    eff = twin.effect(history, iv, horizon)
    g = twin.graph
    tgt = twin.target
    red = eff["relative_reduction"]
    desc = " and ".join(f"{'increase' if x > 0 else 'reduce'} **{v}** by {abs(x) * 100:.1f}%"
                        for v, x in changes.items())
    lines = [f"If you {desc}, the twin predicts {risk_name} changes by **{_pct(-red)}** "
             f"({eff['risk_before'] * 100:.1f}% → {eff['risk_after'] * 100:.1f}% per hour, next {horizon} h)."]
    for v in changes:
        paths = g.paths_to(v, tgt)
        if not paths:
            lines.append(f"• **{v}** has no causal path to {tgt} in the learned graph, so changing it does not "
                         f"change the risk. If it correlates with failures, it is a symptom or shares a cause.")
            continue
        p = min(paths, key=len)
        steps = [f"{n} {eff['deltas'].get(n, 0.0):+.2f} {units.get(n, '')}".strip() if n != tgt
                 else f"{tgt} risk {_pct(-red)}" for n in p]
        lines.append(f"• Causal chain: " + " → ".join(steps))
    if abs(red) < 0.02:
        verdict = "negligible"
    elif red > 0:
        verdict = "helps"
    else:
        verdict = "makes it worse"
    return {"text": "\n\n".join(lines), "verdict": verdict, "reduction": red, "effect": eff}


EXAMPLES = [
    "What if I reduce load by 5%?",
    "What happens if I increase pump speed by 15%?",
    "Will damping vibration by 20% help?",
    "Why is the risk high right now?",
    "What should I do?",
]
