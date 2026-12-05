# CausalTwin: technical design and how to explain it

This file explains every part so that you can defend it to judges and interviewers.

## 1. The plant (ground truth): `simulator.py`

Hourly simulation of an industrial motor with a coolant loop. Every effect has a 1-hour delay.

```
ambient_temp ─► humidity                    (decoy: shares a cause)
ambient_temp ─► coolant_temp ─► pump_speed  (feedback controller)
pump_speed ─► coolant_flow ─► coolant_temp
load ─► motor_current ─► motor_temp ─► vibration   (decoy: symptom)
coolant_temp ─► motor_temp
motor_temp, motor_current ─► failure (logistic hazard)
```
**Regime B (hour ≥ 10,000):** the cooling fan fails. A new link `ambient_temp → motor_temp` appears, and the motor
becomes 3× more sensitive to coolant temperature. The AI is never told this.

Interventions are applied to a variable's **natural** value (`scale`: ×(1+δ), `shift`: +δ, `set`: =x).
`risk()` restarts the plant from its exact hidden state and simulates 2,000 futures with the same random numbers
with and without the intervention (common random numbers), so differences are not noise.

**Risk metric:** average hourly failure probability over the next 24 h (= expected failures ÷ 24). A
"probability of ≥ 1 failure" metric saturates near 100% and hides real improvements.

### 1b. Second scenario, logistics: `logistics.py`

Hourly simulation of a city fulfilment hub and its last-mile delivery. The failure event is `sla_breach`: an hour in
which on-time delivery falls below the promised service level. Same interface as the factory simulator, so the whole
engine (discovery, twin, what-if, recommender, evaluation) runs on it unchanged.

```
festival_promo ─► order_volume ─► backlog ◄─ staffing
festival_promo ─► road_congestion                 (decoy: shares a cause with orders)
order_volume, stock_cover ─► stockout_rate
backlog ─► expedite_rate                          (feedback: managers expedite when backlog is high)
backlog, stockout_rate, dispatch_freq, expedite_rate ─► delivery_delay
delivery_delay ─► complaints                      (decoy: symptom)
delivery_delay ─► sla_breach (logistic hazard)
```
**Regime B (hour ≥ 10,000):** the contracted carrier goes on strike and a backup fleet delivers in daytime traffic.
A new link `road_congestion → delivery_delay` appears, delays rise, and van departures matter more. The AI is never
told this.

Levers and their business cost per 1 % (used to rank recommendations): pickers on shift (2.0), van departures (1.5),
buffer stock (1.0), share sent express (2.5), throttling accepted orders (4.0, lost sales), and the decoy
"complaints" (call-centre agents, 1.0). All wording for the dashboard lives in `stories.py`; the engine never reads it.

## 2. Causal discovery: `discovery.py`

**PCMCI** (Runge et al., 2019) via `tigramite`:
1. **PC1 stage:** for each variable Y, find a small set of candidate parents among all X(t−τ), τ = 1..3,
   by iteratively removing X if it is independent of Y given other candidates (`pc_alpha = 0.05`).
2. **MCI stage:** test X(t−τ) ⟂ Y(t) | parents(Y) ∪ parents(X(t−τ)). Conditioning on both sides removes
   autocorrelation and common-cause effects. That is why vibration and humidity get no arrow to failure.

Additions:
- **Partial correlation (ParCorr)** test: fast and well calibrated for linear-Gaussian-like relations.
- **Benjamini–Hochberg FDR** on the ~300 link tests per window. Without it, about 3 false arrows per window appear
  by chance. With it there are almost none (we measured this).
- **Background knowledge:** `failure` is a *sink* (a trip cannot cause the sensor values we log, because the machine
  restarts), and the clock (`tod_sin`, `tod_cos`) cannot be caused by anything.
- **Rolling windows:** 3,000 h, re-learned every 500 h → the **dynamic causal graph**.
- **Block bootstrap:** resample 200-hour blocks 10×, rerun PCMCI. Edge confidence = share of runs containing the edge.

Why the clock inputs: without them, the twin cannot know that ambient temperature rises during the day and
under-forecasts risk. The future clock is always known, so using it is legitimate.

## 3. The causal twin: `twin.py`

For every variable, regress it on **only its discovered parents** at their lags:
- continuous sensors → linear regression; residuals are stored as the noise distribution
- binary failure → logistic regression (a discrete-time hazard model)

**What-if rollout** (Monte Carlo, 400 futures, 24 steps):
- each hour, compute every variable from its parents' past values plus a resampled residual
- apply the intervention to the intervened variable's natural value
- a variable's own past is taken from its *natural* trajectory, so "7% lower load" means 7% lower than it would have
  been, not 7% compounding every hour
- the same random numbers are used with and without the intervention, so the difference is the causal effect
- risk = mean hourly failure probability

This is Pearl's **do-operator unrolled in time**: replace one equation, keep the others, simulate.
Variables with no causal path to failure (vibration, humidity) mathematically cannot change risk in the twin.

## 4. Recommender: `recommender.py`

For each lever (variable, allowed direction): sweep 2%, 4%, … 30% → curve of risk reduction. Find the first step
that reaches the target, then bisection (7 steps, ~0.1% precision) for the **smallest** sufficient change.
Rank by cost = size × business cost per % (load = 3/%, because it loses production; others = 1/%). If no single lever
works, search pairs. **Confidence:** re-simulate the winner on 10 bootstrap twins → 5–95% interval. The label is High
if the lower bound > 10% and > 90% of twins agree.

## 5. Explanations: `explain.py`

- **Strongest causal chain** from the lever to failure, with the simulated average change of every intermediate variable.
- **Interventional root-cause analysis:** for each ancestor of failure, simulate holding it at its typical (median)
  level. Rank by how much risk that removes. This answers "why is risk high *now*?" with interventions, not correlations.
- **Will not help:** levers whose effect curve is flat. Each is explained as "only correlated: driven by X, no causal path".

## 5b. Incident explainer, rung 3 (counterfactuals): `twin.counterfactual`, `explain.explain_incident`

Question: *for this one past failure, would it have been avoided if cause X had stayed normal?*
1. **Abduction:** for each learned equation and each of the 24 hours before the event, the residual
   (observed − predicted from observed causes) is that hour's luck. Keep it.
2. **Action:** set X to its typical level (window median) in those hours.
3. **Prediction:** replay the equations with the same residuals and compute the event's hazard in its hour.

The event is drawn as `u < hazard`. Given it happened, `u ~ Uniform(0, h_actual)`, so the probability it would still
happen is `min(h_cf, h_actual) / h_actual`, and the **probability of necessity** is one minus that (exact under
monotonicity). Causes are labelled controllable lever / upstream cause / intermediate (mechanism) / decoy.

**Ground truth:** `scenario.GroundTruthReplay` re-runs the simulator from a snapshot (state + random-number generator
state, saved every 250 h) with the identical random stream and X held typical. Without intervention it reproduces the
recorded data exactly. `scripts/eval_incidents.py` scores 54 incidents per system (see README).

## 5c. Event logs: `events.py`

An event log (time, event name, optional value) becomes one column per event type: events are placed on the last time
step at or before them (numeric hours or dates), summing values or counting events. In the dashboard events can be
declared external (nothing in the data may cause them), and PCMCI tests them like any variable.

## 6. Evaluation: `evaluation.py`, `scripts/precompute.py`

- **Out-of-sample:** the twin learned from window [t−3000, t) is tested at random hours t+24 … t+500.
- 7 standard interventions × 3 times × 17 windows = **357 what-if questions**. Each is compared with the real plant.
- **51 recommendations** were re-applied to the real plant: predicted −30.1%, real −29.4% on average.
- **Graph recovery** on 5 fresh random plants × 2 regimes: precision 0.98, recall 1.00.
- **Baseline:** HistGradientBoosting on same-time sensors (AUC 0.78–0.91), permutation importance, and the
  standard "edit an input, re-predict" what-if.

---

## Interview / judge Q&A (practise these out loud)

**Q: What is the difference between correlation and causation here?**
Vibration rises before failures, so it *predicts* failure. But if we physically damp vibration, the motor is just as hot,
so failures don't change. Causation means "if I change X, Y changes". We test that with interventions in the twin and
verify them in the plant.

**Q: How does PCMCI decide an arrow exists?**
It checks whether X's past still carries information about Y after conditioning on Y's other causes and X's own causes.
If the partial correlation is significant after FDR correction, the arrow stays. Vibration's information about failure
disappears once motor_temp is known.

**Q: What assumptions do you rely on?**
No hidden common causes (causal sufficiency), effects have at least a 1-hour delay, the system is approximately stable
inside each window, and faithfulness. We state these openly. Rolling windows handle slow change.

**Q: Why not just use a big neural network?**
A predictive model, however big, learns P(failure | sensors). Interventions need P(failure | do(X)). Without a causal
structure the two differ: our gradient-boosting baseline predicts well (AUC up to 0.91) but its what-if answers are
36 points off on average and wrong in direction 30% of the time.

**Q: How do you know your recommendation is right?**
Because the plant is simulated, we restart it from the exact same state, apply the recommended action, and measure.
Across 51 recommendations: predicted −30.1%, real −29.4%.

**Q: How would this work on a real factory?**
Same pipeline on the plant historian data. Verification happens with small controlled experiments (A/B on shifts), and
operators add background knowledge (e.g. which variables are setpoints). The "Your data" tab already runs on any CSV.

**Q: What is the do-operator?**
do(X = x) means *forcing* X to a value, cutting the arrows into X (for example, the controller that normally sets pump speed),
instead of *observing* X = x. The twin implements it by replacing X's equation.

**Q: How is "smallest intervention" defined?**
The minimum size (in %) per lever that reaches the target risk reduction, found by bisection, ranked by a business-cost
weight per %.

**Q: What would you improve with more time?**
PCMCI+ for same-hour effects, non-linear mechanisms (gradient boosting per node), latent-confounder detection (LPCMCI),
streaming incremental updates, and real plant data.

**Q: Which parts did AI help you write?**
Be honest. Say which parts you used an assistant for, and show that you can explain each module (this document).
