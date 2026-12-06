# 🧭 CausalTwin: AI that discovers *why* a system is failing

**SNH'26 · Track: AI · Problem statement SNH-AI-01 (CausalTwin)**

> Most AI predicts *what* will happen. CausalTwin finds **why** it happens, simulates **what-if** interventions,
> and recommends the **smallest change** that prevents the failure, then **proves it** against ground truth.

**Live demo:** [causaltwin.streamlit.app](https://causaltwin.streamlit.app)  ·  **Demo video:** [youtu.be/r7tc-VDZ09s](https://youtu.be/r7tc-VDZ09s)

![CausalTwin dashboard](docs/screenshots/live_monitor.png)

**At a glance**
- **One causal engine, two complete systems:** an industrial motor with its cooling loop (predictive maintenance) and a
  city fulfilment hub with last-mile delivery (late deliveries). Both are simulated with a known ground truth.
- **All three rungs of the ladder of causation:** *predict* the risk, *intervene* (what-if and the smallest fix), and
  *explain a specific past failure* (counterfactual Incident explainer).
- **Every claim is verified** against the real (simulated) system. Normal ML is shown side by side, getting the same
  questions wrong.
- **Heterogeneous data:** sensor time series, failure events and uploaded **event logs** (maintenance, campaigns, deploys).
- Runs on a laptop CPU, with no paid APIs and no pre-trained models. 23 automated tests.

---

## How it meets the problem statement

| SNH-AI-01 asks for | Where it is |
|---|---|
| Ingest heterogeneous time-series and event data | Sensor/KPI series + failure events; **event-log upload** in *Your data* (`events.py`) |
| Discover causal relationships | PCMCI with FDR control and bootstrap edge confidence (`discovery.py`), tab *Causal graph* |
| Separate correlation from intervention-based causality | Three traps per system, normal ML side by side (tabs *Overview*, *Corr. vs cause*) |
| Continuously construct and update the causal representation | Re-learned every 500 h, change alerts, two hidden faults; sidebar **⚡ Fault detected** and auto-play |
| Simulate what-if interventions and predict downstream effects | Monte Carlo do-operator with propagation table (tab *What-if*), one-click ground-truth check |
| Recommend the smallest intervention | Cost-ranked minimal-change search with a cost-vs-effect chart (tab *Recommend*) |
| Confidence / explanation layer | Bootstrap risk range, per-link confidence, causal chains, "will not help" list, ₹ business impact |
| Demonstration on a simulated or real dataset | Two simulated systems with ground truth + a cloud CSV example + your own CSV |
| *Beyond the brief* | **Incident explainer** (counterfactual "why did this failure happen?"), offline **Ask the twin** |

## Using the dashboard

Pick the system in the sidebar (**🏭 Factory** or **🚚 Logistics**), then:

| Tab | What you see |
|---|---|
| ℹ️ Overview | Six headline results and *Same question, two answers*: normal ML vs CausalTwin on live numbers |
| 📡 Monitor | Current risk, main driver, recommended action, 24 h risk forecast with and without the action |
| 🕸️ Causal graph | The learned graph: blue = causal path, dashed = no path, ★ = recommended lever; dynamic heatmap over time |
| 🎛️ What-if | Move any lever, see the predicted effect and how it propagates, then **Verify** against ground truth |
| 💡 Recommend | Smallest effective action, risk range, link confidence, cost-vs-effect chart, ₹ business impact |
| 🔎 Incidents | Pick a past failure: which cause made it happen, verified by replaying the system with the same luck |
| 💬 Ask | Plain-English questions ("what if I add 10% more pickers?"), answered offline by the twin |
| ⚖️ Corr. vs cause | Where a gradient-boosting model gets the direction wrong, and why |
| 📊 Evaluation | Every out-of-sample test against ground truth |
| 📁 Your data | Upload your own time series and event log; sample files for both systems |

**Fastest demo:** sidebar **⚡ Fault detected** (jumps to the moment the twin detects the hidden fault): a yellow
alert reports the new causal link, and the advice changes. **✅ Normal** and **🔁 Adapted** jump before the fault and after the twin re-learns.

| What-if: move a lever, then verify against ground truth | Recommend: the cheapest action that reaches the target |
|---|---|
| ![](docs/screenshots/what_if.png) | ![](docs/screenshots/recommendation.png) |

## The problem

A conventional ML model says *"failure probability is 82%"*. Ask it *"what should we change?"* and it fails,
because it learned **correlations**. Our simulated industrial motor contains three classic traps:

| Variable | What correlation says | What is actually true |
|---|---|---|
| `vibration` | #1 warning sign → "damp the vibration" | A **symptom** of a hot motor. Damping it changes nothing. |
| `pump_speed` | Higher when failures happen → "slow the pump" | A controller speeds it up *because* it is hot. Faster pump **cools** the motor. |
| `humidity` | Correlated with failures | Only shares a cause (weather). **No effect.** |

## The solution

CausalTwin learns a **causal graph** from sensor history, turns it into a **simulate-able digital twin**, and uses it to
answer intervention questions:

> *"Reducing **load by 2.9%** is predicted to reduce failure risk by **30%** (90% bootstrap interval 15–32%).
> Damping **vibration** produces **0%** improvement: it is a symptom, not a cause."*
> Applying that action to the real (simulated) plant from the same moment gives **−30%**.

After a hidden **cooling-fan failure** at hour 10,000, the twin detects a **new causal link**
(`ambient_temp → motor_temp`) from data alone, re-learns itself, and switches its advice to
**"increase pump speed by 11.4%"**.

| Headline results, all checked against ground truth | The learned causal graph (★ recommended lever, dashed = decoys) |
|---|---|
| ![](docs/screenshots/overview.png) | ![](docs/screenshots/causal_graph.png) |

## Results (all out-of-sample, against ground truth)

Ground truth comes from re-running the simulated plant from the exact same state with the intervention applied.

| Metric | **CausalTwin** | Naive ML (gradient boosting + "edit the input") |
|---|---|---|
| What-if error (mean abs., percentage points) | **1.6** | 36.5 |
| Direction correct (helps vs hurts) | **100%** | 70% |
| Rank correlation with true effects | **0.99** | 0.00 |
| Error on decoy variables | **0.0** | 43.1 |
| Recommended actions: predicted vs real risk reduction | **−30.1% vs −29.4%** | n/a |
| Causal-graph F1 on 5 independently generated plants | **0.99** (P 0.98, R 1.00) | n/a |

357 what-if questions and 51 recommendations, across 17 time windows and two plant regimes. Reproduce with
`python scripts/precompute.py`.

## Second system: last-mile logistics (same engine, no code changes)

To show the engine is not tied to one machine, the dashboard has a second, fully evaluated scenario: a **city
fulfilment hub and its last-mile delivery** (e-commerce / quick-commerce). The failure event is an **SLA breach**: an
hour in which on-time delivery drops below the promised service level. It has the same three traps:

| Variable | What correlation says | What is actually true |
|---|---|---|
| `complaints` | #1 warning sign → "add call-centre agents" | A **symptom** of late parcels. Cutting complaints delivers nothing faster. |
| `expedite_rate` | Higher when deliveries are late → "stop expediting" | Managers expedite *because* the backlog is high. More express shipping **reduces** delays. |
| `road_congestion` | Correlated with late deliveries | Shares a cause (festival season) with orders. **No effect**, until a carrier strike changes the system. |

At hour 10,000 a hidden **carrier strike** forces a backup fleet into daytime traffic. The twin detects the new link
`road_congestion → delivery_delay` from data alone and shifts its advice towards **more van departures**.

| Metric (out-of-sample, vs ground truth) | **CausalTwin** | Naive ML |
|---|---|---|
| What-if error (mean abs., percentage points) | **2.0** | 31.0 |
| Direction correct (helps vs hurts) | **99%** | 38% |
| Rank correlation with true effects | **0.96** | −0.46 |
| Error on the decoy (complaints) | **0.8** | 46.9 |
| Recommended actions: predicted vs real breach-risk reduction | **−30.0% vs −29.5%** (all 51 help) | n/a |
| Causal-graph F1 on 5 independently generated hubs | **0.97** (P 0.95, R 1.00) | n/a |

459 what-if questions and 51 recommendations. Reproduce with `python scripts/precompute.py --scenario logistics`.
Choose the system in the dashboard's sidebar.

![Logistics causal graph](docs/screenshots/logistics_graph.png)

## Why did *this* failure happen? The Incident explainer (rung 3 of the ladder of causation)

Most AI stops at **prediction** ("82% failure risk"). What-if analysis reaches **intervention** ("what if load were 7%
lower?"). CausalTwin also answers the hardest question, a **counterfactual** about one specific past event:
*"Would the trip at 14:00 have been avoided if load had stayed normal?"*

For any past failure, the twin (1) infers the noise, the "luck", that produced what actually happened (abduction),
(2) holds one cause at its typical level for the 24 h before (action), and (3) replays those hours with the same luck
(prediction). The result is the **probability of necessity**: the chance the event would have been avoided. It separates
**root causes** (controllable levers, upstream causes) from **mechanisms** (intermediate variables) and **decoys** (0%).

Because the system is simulated, every explanation can be checked against the real system, replayed with **exactly
the same random numbers** and the cause held normal.

| Incident explainer vs ground truth (54 past incidents per system) | Factory | Logistics |
|---|---|---|
| Error of "chance it would have been avoided" (mean abs., pts) | **3.7** | **0.7** |
| Top controllable cause identified correctly | **100%** | **98%** |
| Top cause overall identified correctly | **89%** | **100%** |

Reproduce with `python scripts/eval_incidents.py`.

![Incident explainer](docs/screenshots/incident_explainer.png)

## Architecture

```mermaid
flowchart LR
    A[Sensor + event<br/>time series] --> B[1 · Causal discovery<br/>PCMCI + FDR<br/>rolling windows]
    B --> C[2 · Causal twin<br/>learned structural equations]
    C --> D[3 · What-if simulator<br/>Monte Carlo, do-operator]
    D --> E[4 · Recommender<br/>smallest intervention]
    E --> F[5 · Confidence & explanation<br/>bootstrap, causal chains,<br/>root causes]
    B -. bootstrap .-> F
    G[(Ground-truth plant<br/>simulator)] -. verification only .-> D
```

| # | Component | File | What it does |
|---|---|---|---|
| 0 | Plant simulator | `causaltwin/simulator.py` | Industrial motor + cooling loop with known true causes, 3 decoys, feedback controller, hidden fan failure. Plays the "real plant" for verification. |
| 1 | Causal discovery | `causaltwin/discovery.py` | **PCMCI** (tigramite) with partial-correlation tests, lags 1–3 h, Benjamini–Hochberg FDR, background knowledge (failure is a sink, clock is exogenous). Rolling windows → **dynamic graph**. Block bootstrap → **edge confidence**. |
| 2 | Causal twin | `causaltwin/twin.py` | One structural equation per variable using only its discovered parents (linear for sensors, logistic hazard for failure). |
| 3 | What-if simulator | `causaltwin/twin.py` | Applies interventions (`scale`, `shift`, `set` = do(X=x)) and propagates them forward hour by hour over 400 Monte Carlo futures with empirical residual noise. |
| 4 | Recommender | `causaltwin/recommender.py` | Sweeps each lever, uses bisection to find the **smallest** change reaching the target, ranks by business cost, tries pairs if needed. |
| 5 | Confidence & explanation | `causaltwin/explain.py` | Bootstrap intervals, confidence label, strongest causal chain, *interventional* root-cause ranking, list of changes that will **not** help. |
| – | Baseline | `causaltwin/baseline.py` | Gradient boosting + permutation importance + naive what-if, for comparison. |
| – | Evaluation | `causaltwin/evaluation.py` | Predicted vs true effects, recommendation accuracy, graph precision/recall. |
| 6 | Incident explainer | `twin.py` (`counterfactual`), `explain.py` (`explain_incident`), `scenario.py` (`GroundTruthReplay`) | Rung 3: for one past failure, the probability it would have been avoided had each cause stayed normal (abduction → action → prediction), verified by replaying the simulator with the same random numbers. |
| – | Event logs | `causaltwin/events.py` | Irregular event logs (maintenance, deploys, campaigns) turned into per-step signals and tested like any variable. |
| – | Ask the twin | `causaltwin/assistant.py` | Offline plain-English questions ("what if I reduce load by 5%?", "why is risk high?") answered by the twin, with a causal chain and one-click ground-truth check. No LLM or API key. |
| – | Dashboard | `app.py` | Streamlit app with 10 tabs, a system switcher, one-click fault moments, auto-play, and a business-impact panel (₹ saved). |

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Quick start

```bash
git clone https://github.com/vharshil/CausalTwin.git
cd CausalTwin
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/precompute.py                          # optional: factory data + results are in the repo (~8 min)
python scripts/precompute.py --scenario logistics     # optional: logistics data + results (~10 min)
streamlit run app.py
pytest -q                                             # 23 tests
```

## Project structure

```
causaltwin/
├── app.py                      # Streamlit dashboard
├── causaltwin/
│   ├── simulator.py            # ground-truth factory plant (for data + verification)
│   ├── logistics.py            # ground-truth fulfilment hub + last-mile delivery
│   ├── discovery.py            # PCMCI, rolling windows, bootstrap
│   ├── twin.py                 # learned structural causal model + Monte Carlo what-if
│   ├── recommender.py          # minimal-intervention search
│   ├── explain.py              # explanations, root causes, incident explanations (counterfactuals)
│   ├── events.py               # event logs -> time series
│   ├── assistant.py            # "Ask the twin" question parser
│   ├── baseline.py             # conventional ML comparison
│   ├── evaluation.py           # accuracy vs ground truth
│   ├── scenario.py             # the two scenarios: variables, levers, discovery settings, files
│   ├── stories.py              # scenario wording for the dashboard (traps, prices, examples)
│   └── viz.py                  # graphs and charts
├── scripts/
│   ├── precompute.py           # generate data + all results
│   ├── fdr_experiment.py       # why multiple-testing correction matters
│   ├── eval_incidents.py       # incident explainer vs ground truth
│   ├── make_event_samples.py   # sample time series + event log pairs
│   └── make_sample_cloud.py    # third example (cloud micro-service)
├── data/                       # generated datasets (+ data/samples: time series + event logs)
├── artifacts/                  # precomputed graphs and evaluation
├── tests/                      # factory, logistics, incident explainer + event logs
└── docs/                       # architecture notes and screenshots
```

## Works on any time series

The **Your data** tab runs the same engine on any CSV. `data/sample_cloud_service.csv` (traffic, cache, replicas, CPU,
latency, SLA breaches) is included. The engine finds *cache_size → cache_hit_rate → db_load → latency → SLA breach* and
flags `error_log_rate` as a symptom that will not help.

**Event logs (heterogeneous data).** Next to the time series you can upload an **event log**: one row per thing that
happened, at any time (maintenance, deploys, campaign launches, carrier incidents), with an optional value. Each event
is placed on its time step and tested like any other variable. Sample pairs are included for both systems in
`data/samples/`: in the factory the engine finds `production_plan_change → load` and reports `safety_inspection` as
having no effect; in logistics it finds `promo_plan_update → festival_promo` and ignores `app_release`.

## Assumptions and limitations

- **Causal sufficiency:** all important common causes are measured. Hidden confounders can create false arrows.
- **Time-lagged effects:** effects take ≥ 1 time step. Instantaneous effects would need PCMCI+.
- **Approximate stationarity within a window:** handled by rolling re-learning. Windows that straddle a change are
  partly outdated, and the dashboard shows that explicitly.
- Mechanisms are linear/logistic for interpretability. Swapping in non-linear regressors is a small change in `twin.py`.
- Both demo systems are **simulated**, because only a simulator gives us ground truth to verify interventions and
  counterfactuals. No real customer data is used. The next step is a pilot on real plant or hub data, where the
  *Your data* tab already runs the full engine.
- The Incident explainer's probability of necessity assumes monotonicity (lowering a cause cannot create an event)
  and additive noise in the learned equations.

## Third-party technologies and AI disclosure

| Item | Use | License |
|---|---|---|
| [tigramite](https://github.com/jakobrunge/tigramite) 5.2 (J. Runge) | PCMCI causal discovery | GPL-3.0 |
| scikit-learn | Linear/logistic mechanisms, gradient-boosting baseline | BSD-3 |
| NumPy, pandas, SciPy | Numerics | BSD |
| Streamlit | Dashboard | Apache-2.0 |
| Plotly | Charts | MIT |
| Graphviz (rendered in browser by Streamlit) | Graph drawing | EPL |

- **Datasets:** both datasets are synthetic and generated by this repository's own simulators. No external data.
- **Models:** no pre-trained models or paid AI APIs are used at runtime. Every model is trained from scratch on the data.
- **AI-assisted development:** an AI coding assistant (Claude by Anthropic) was used to help design and write parts of
  the code and documentation. I reviewed, ran, tested and can explain every component.
- **Method reference:** J. Runge et al., *Detecting and quantifying causal associations in large nonlinear time series
  datasets*, Science Advances 5(11), 2019. Pearl's do-calculus for the intervention semantics.

## License

GPL-3.0 (required because the project uses tigramite, which is GPL-3.0).
