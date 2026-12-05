"""Scenario-specific wording for the dashboard: the problem story, the three traps,
business-impact prices and the 'Ask the twin' examples. The causal engine never
reads this file; it only changes what the user sees."""
from __future__ import annotations

from typing import Callable, Dict, List


def pct(x: float) -> str:
    """+12% / -30% / 0% (never '-0%')."""
    v = round(x * 100)
    return "0%" if v == 0 else f"{v:+d}%"


# ------------------------------------------------------------------ correlation-vs-causation narratives
def _factory_corr(rank: Dict[str, int], rows: List[dict], agg, e) -> str:
    out = [f"- **vibration** is ranked #{rank['vibration']} by the ML model, which claims damping it changes risk by "
           f"{pct(-rows[2]['naive'])}. The real effect is **0%**: it is a *symptom* of a hot motor, and the twin has "
           "no arrow vibration → failure."]
    if agg is not None:
        pw, ld = agg.loc[("pump_speed", 0.10)], agg.loc[("load", -0.07)]
        out.append(
            f"- **pump speed**: a controller speeds the pump up whenever the coolant is hot, so the pump looks "
            f"*positively* related to failures. Across {len(e[e.variable == 'pump_speed'])} out-of-sample tests the "
            f"naive model gets the **direction wrong {pw['wrong'] * 100:.0f}% of the time** and on average predicts "
            f"{pct(-pw['naive'])} for +10% pump speed (real: {pct(-pw['true'])}; twin: {pct(-pw['twin'])}). "
            "The twin models the feedback loop (coolant_temp → pump_speed) explicitly.")
        out.append(f"- **load** is the real main lever: −7% load really changes risk by {pct(-ld['true'])} on average; "
                   f"the naive model sees only {pct(-ld['naive'])}; the twin predicts {pct(-ld['twin'])}.")
    out.append("- **humidity** moves with the weather (a common cause) and has no effect at all; the naive model "
               "still assigns it an effect.")
    return "\n".join(out)


def _logistics_corr(rank: Dict[str, int], rows: List[dict], agg, e) -> str:
    out = [f"- **complaints** are ranked #{rank['complaints']} by the ML model, which claims cutting them by 20% "
           f"changes breach risk by {pct(-rows[2]['naive'])}. The real effect is **0%**: complaints are a *symptom* "
           "of late parcels. Hiring more call-centre agents does not deliver anything faster."]
    if agg is not None:
        ex, st_ = agg.loc[("expedite_rate", 0.20)], agg.loc[("staffing", 0.15)]
        out.append(
            f"- **expediting**: managers send more orders by express *when the backlog is already high*, so express "
            f"shipments look *positively* related to late deliveries. Across {len(e[e.variable == 'expedite_rate'])} "
            f"out-of-sample tests the naive model gets the **direction wrong {ex['wrong'] * 100:.0f}% of the time** and "
            f"on average predicts {pct(-ex['naive'])} for +20% expediting (real: {pct(-ex['true'])}; twin: "
            f"{pct(-ex['twin'])}). The twin models the feedback loop (backlog → expedite_rate) explicitly.")
        out.append(f"- **staffing** is a real lever: +15% pickers really changes breach risk by {pct(-st_['true'])} on "
                   f"average; the naive model sees {pct(-st_['naive'])}; the twin predicts {pct(-st_['twin'])}.")
    out.append("- **road congestion** rises in festival season, exactly when orders peak (a *shared cause*), so it "
               "looks related. In normal operation the contracted carrier delivers off-peak and traffic has **no "
               "effect**. After the carrier strike it becomes a real cause, and the twin detects that new arrow from "
               "data alone.")
    return "\n".join(out)


# ------------------------------------------------------------------ business impact: cost of an action per day
def _factory_action_cost(variables: Dict[str, float], prices: Dict[str, float], typical: Dict[str, float]) -> float:
    c = 0.0
    for v, x in variables.items():
        if v == "load":
            c += abs(x) * prices["prod_hr"] * 24
        elif v == "pump_speed":
            c += max(x, 0) * prices["pump_hr"] * 24
    return c


def _logistics_action_cost(variables: Dict[str, float], prices: Dict[str, float], typical: Dict[str, float]) -> float:
    c = 0.0
    for v, x in variables.items():
        extra = abs(x) * typical.get(v, 0.0)            # extra units per hour (or days of cover)
        if v == "staffing":
            c += extra * prices["picker_hr"] * 24
        elif v == "dispatch_freq":
            c += extra * prices["van_trip"] * 24
        elif v == "expedite_rate":
            c += extra / 100 * typical.get("order_volume", 120) * prices["express_fee"] * 24
        elif v == "stock_cover":
            c += extra * prices["stock_day"]
        elif v == "order_volume":
            c += extra * prices["margin"] * 24
        elif v == "complaints":
            c += extra * prices["agent_hr"] * 24 / 6       # one agent handles ~6 complaints per hour
    return c


STORIES: Dict[str, dict] = {
    "factory": {
        "label": "🏭 Factory: motor + cooling loop",
        "badge": "🏭 Predictive maintenance · industrial motor + cooling loop",
        "hero": "Finds <b>why</b> a machine is failing, simulates <b>what-if</b> interventions, and recommends the "
                "<b>smallest change</b> that prevents the failure, instead of only predicting it.",
        "system": "plant", "symptom": "vibration", "feedback": "pump_speed",
        "moments": {"✅ Normal": 9500, "⚡ Fault detected": 12500, "🔁 Adapted": 13500},
        "event": "trip", "events": "trips", "risk_name": "Failure risk",
        "ok": "Plant condition: normal operation",
        "bad": "Plant condition: cooling fan FAILED at hour 10,000",
        "fault": "fan fails", "fault_long": "the hidden cooling-fan failure",
        "data_caption": "Data: simulated industrial motor + cooling loop, 1 row per hour, 10 sensors. "
                        "Causal discovery: PCMCI (tigramite).",
        "problem": (
            "A normal ML model says *“failure probability is 82 %”*. It cannot say **what to change**, "
            "because it learns correlations. In this plant:\n"
            "- **vibration** is the #1 warning sign, but it is only a *symptom* of a hot motor; damping it does nothing\n"
            "- **pump speed** is *higher* when failures happen (a controller speeds it up when things get hot), "
            "so a correlational model says “slow the pump down”, which makes failures *worse*\n"
            "- **humidity** moves with the weather, which also heats the coolant, so it looks related but isn't\n\n"
            "CausalTwin learns the **cause-and-effect graph** from the sensor history and turns it into a "
            "simulate-able twin, so it can answer *“what happens if we change X by 7 %?”* correctly."),
        "users": "Maintenance engineers, plant operators and reliability teams.",
        "default_sensors": ["ambient_temp", "load", "pump_speed", "motor_temp", "vibration"],
        "standard_changes": [("load", -0.07), ("pump_speed", +0.10), ("vibration", -0.20), ("humidity", -0.20)],
        "heatmap_caption": "Each column is the graph re-learned at that time. Watch **ambient_temp → motor_temp** "
                           "appear after hour 10,000: the AI detects the hidden fan failure from data alone.",
        "cost_note": "cutting load costs 3×/% because it loses production",
        "examples": ["What if I reduce load by 5%?", "What happens if I increase pump speed by 15%?",
                     "Will damping vibration by 20% help?", "Why is the risk high right now?", "What should I do?"],
        "placeholder": "e.g. What if I reduce load by 5%?",
        "corr": _factory_corr,
        "prices": [("trip_cost", "Cost of one trip (₹)", 150_000, 10_000,
                    "Repair + lost production + restart for one unplanned stop"),
                   ("prod_hr", "Production value per hour at full load (₹)", 20_000, 1_000,
                    "Used to price a load reduction: −1% load loses 1% of this every hour"),
                   ("pump_hr", "Pump energy cost per hour (₹)", 300, 50,
                    "Used to price a pump-speed increase (simple linear model)")],
        "event_cost_key": "trip_cost",
        "action_cost": _factory_action_cost,
    },
    "logistics": {
        "label": "🚚 Logistics: hub + last-mile delivery",
        "badge": "🚚 Last-mile logistics · city fulfilment hub",
        "hero": "Finds <b>why</b> deliveries are running late, simulates <b>what-if</b> decisions (staff, vans, stock, "
                "express), and recommends the <b>smallest change</b> that keeps the delivery promise, instead of "
                "only predicting the next breach.",
        "system": "hub", "symptom": "complaints", "feedback": "expedite_rate",
        "moments": {"✅ Normal": 9500, "⚡ Fault detected": 10500, "🔁 Adapted": 13000},
        "event": "SLA breach", "events": "SLA breaches", "risk_name": "Late-delivery risk",
        "ok": "Hub condition: contracted carrier running normally",
        "bad": "Hub condition: carrier STRIKE since hour 10,000 (backup fleet in daytime traffic)",
        "fault": "carrier strike", "fault_long": "the hidden carrier strike",
        "data_caption": "Data: simulated city fulfilment hub + last-mile delivery, 1 row per hour, 12 signals "
                        "(orders, pickers, backlog, stock, vans, express share, traffic, delay, complaints). "
                        "Causal discovery: PCMCI (tigramite).",
        "problem": (
            "A normal ML model says *“late-delivery risk is high today”*. It cannot say **what to change**, "
            "because it learns correlations. In this hub:\n"
            "- **customer complaints** are the #1 warning sign, but they are only a *symptom* of late parcels; "
            "adding call-centre agents delivers nothing faster\n"
            "- **express shipping** is *higher* when deliveries are late (managers expedite when the backlog grows), "
            "so a correlational model says “stop expediting”, which makes delays *worse*\n"
            "- **road congestion** peaks in festival season together with orders (a *shared cause*), so it looks "
            "related, but the contracted carrier delivers off-peak and traffic has no effect … until a carrier "
            "strike changes the system\n\n"
            "CausalTwin learns the **cause-and-effect graph** from the hub's hourly data and turns it into a "
            "simulate-able twin, so it can answer *“what happens if we add 10 % more pickers?”* correctly."),
        "users": "Hub managers, last-mile operations teams, e-commerce and quick-commerce companies, 3PL providers.",
        "default_sensors": ["festival_promo", "order_volume", "backlog", "expedite_rate", "delivery_delay",
                            "complaints"],
        "standard_changes": [("staffing", +0.15), ("expedite_rate", +0.20), ("complaints", -0.20),
                             ("road_congestion", -0.20)],
        "heatmap_caption": "Each column is the graph re-learned at that time. Watch **road_congestion → "
                           "delivery_delay** appear after hour 10,000: the AI detects the hidden carrier strike from "
                           "data alone.",
        "cost_note": "throttling orders costs 4×/% because it loses sales; express shipping 2.5×/%",
        "examples": ["What if I add 10% more pickers?", "What if we increase dispatch by 20%?",
                     "Will adding call-centre agents to cut complaints by 20% help?",
                     "What if I stop expediting by 20%?", "Why is the risk high right now?", "What should I do?"],
        "placeholder": "e.g. What if I add 10% more pickers?",
        "corr": _logistics_corr,
        "prices": [("breach_cost", "Cost of one SLA-breach hour (₹)", 60_000, 5_000,
                    "Refunds, penalty payments to the platform and lost repeat customers for one breach hour"),
                   ("picker_hr", "Picker cost per hour (₹)", 250, 25, "Wage per extra picker-hour"),
                   ("van_trip", "Cost per extra van departure (₹)", 700, 50, "Driver + fuel for one extra trip"),
                   ("express_fee", "Express premium per order (₹)", 45, 5, "Extra carrier fee per expedited order"),
                   ("stock_day", "Holding cost per extra day of stock, per day (₹)", 4_000, 500,
                    "Warehouse space + capital tied up"),
                   ("margin", "Margin per order (₹)", 80, 10, "Profit lost per order you do not accept"),
                   ("agent_hr", "Call-centre agent cost per hour (₹)", 200, 25, "Only relevant for the complaints decoy")],
        "event_cost_key": "breach_cost",
        "action_cost": _logistics_action_cost,
    },
}
