# Demo video script (target 3:30, hard max 5:00)

Record the **live Streamlit app** in a browser at 100% zoom, 1920×1080. Speak slowly. Rehearse twice first.

| Time | Screen | What you say (adapt to your words) |
|---|---|---|
| 0:00–0:20 | Your face or title slide → app header | "Hi, I'm ___. This is CausalTwin for SNH-AI-01. Most AI can predict that a machine will fail. My project answers the harder question: **why**, and **what is the smallest change that prevents it**." |
| 0:20–0:50 | **How it works** tab | "Here's the trap. Vibration is the top warning sign, but it's a symptom. Pump speed looks linked to failures because a controller speeds it up when it's hot. A normal ML model gets both wrong. CausalTwin learns cause and effect from sensor history with PCMCI, builds a simulate-able twin, and tests interventions." Point at the 5-step pipeline. |
| 0:50–1:20 | **Live monitor** | "This is the plant right now: failure risk per hour, the main driver, and the recommended action. The root-cause table is interventional: for each cause, we simulate putting it back to normal and see how much risk disappears." |
| 1:20–1:50 | **Causal graph** → toggle *Compare with ground truth* | "This is the graph the AI discovered: delays and bootstrap confidence on every arrow. Vibration has **no** arrow to failure. When I compare with the true plant, every link is correct." |
| 1:50–2:30 | **Recommendation** | Read the recommendation sentence out loud. "Reduce load by 2.9%: 30% less risk, with a 90% interval. Here's the causal chain. And here's what will NOT help: vibration and humidity, with the reason." Point at the effect curves. Press **Verify recommended action** → "the real plant confirms it." |
| 2:30–3:00 | **What-if simulator** | Move *pump speed* to +12%. "The twin predicts minus 18%." Press **Verify** → "the real plant gives minus 16%. Under 2 points of error." Point at the naive-ML number. |
| 3:00–3:25 | **Correlation vs causation** | "Same questions, three answers. Orange is the ML model: it claims damping vibration cuts risk by 68%. Truth: zero. And the real main lever, load, it underestimates by half. The twin matches the truth." |
| 3:25–3:50 | Sidebar slider → move to **14000** → Causal graph heatmap + alert | "Now the cooling fan fails at hour 10,000, and the AI is never told. The graph re-learns, a new arrow ambient temperature → motor temperature appears, and the recommendation switches to increasing pump speed." |
| 3:50–4:15 | **Evaluation** | "Across 357 out-of-sample what-if tests: 1.6 points error vs 36.5 for ML, and the right direction 100% of the time. 51 recommendations: predicted minus 30%, real minus 29%." |
| 4:15–4:30 | GitHub README | "Everything is open source and reproducible with one script. It also runs on any CSV, for example cloud incidents. Thank you." |

## Recording tips
- Use **OBS Studio** (free) or the Windows **Snipping Tool → Record** / macOS **Shift-Cmd-5**.
- Open the app 2 minutes before recording, so the cache is warm and clicks are instant.
- Close notifications. Use a headset mic in a quiet room.
- Upload to **YouTube as Unlisted** (or Google Drive with "Anyone with the link"). Test the link in an incognito window.
