# jeju-netzero-rl

**An AI operating model for Jeju's power grid on the way to net-zero.**
It combines reinforcement learning (RL), a neuro-symbolic rule layer and an LLM so that the grid operator can use not only numbers (demand, generation) but also external information such as weather forecasts, warnings and news about incidents.

---

## 1. The problem

### 1.1 Net-zero means replacing fossil power with renewables

To reach net-zero, the electricity that now comes from burning fossil fuels has to come from carbon-free sources. In practice this means far more wind and solar.

### 1.2 But renewable power is unstable

Fossil plants produce what the operator asks for. Wind and solar produce what the weather gives:

- **It varies.** Solar drops to zero every night and falls on cloudy days. Wind can change a lot within hours.
- **It is hard to predict.** Forecasts help, but they are often wrong, especially a day or more ahead.
- **It does not follow demand.** Solar peaks at noon while demand peaks in the evening. Windy nights can produce power nobody needs.

A power grid must keep supply and demand equal **every second**. When renewables produce too little, other sources have to cover it quickly. When they produce too much, the extra has to go somewhere, or it is wasted.

### 1.3 Jeju shows what happens when this is not solved

Jeju is an island with a high share of wind and solar, and only limited ways to absorb the swings:

- **Limited link to the mainland.** Jeju trades power with the mainland only through a few HVDC cables with fixed capacity.
- **Must-run fossil plants.** To stay stable against sudden faults, Jeju keeps about **250 MW of thermal generation running at all times**, even when renewables could cover demand.
- **Little storage.** There are few places to store surplus electricity for later.

As a result, when there is too much renewable power, the operator has to order wind and solar farms to stop. This is called **curtailment**. In Jeju it grew from **3 times in 2015 (wind only) to about 181 times in 2023 (wind and solar)**. Clean electricity is thrown away while fossil plants keep running. The more renewables are added, the worse this gets, so the instability of renewables itself becomes an obstacle to net-zero.

### 1.4 What has to be solved: operating the grid flexibly under uncertainty

To use more renewable power, the grid needs to be run more cleverly with the resources it has:

- charge storage when there is surplus and discharge it when there is shortage,
- decide in advance which thermal units to start or keep running,
- adjust how much power to import from or send to the mainland,
- keep enough **reserve** (spare capacity) in case something fails.

These decisions depend on each other and on the future. Emptying storage now may cause a shortage tomorrow evening, and a thermal unit has to be started hours before it is needed. So the operator has to plan ahead while not knowing exactly what will happen.

### 1.5 Why reinforcement learning, and where it falls short

RL is good at this kind of problem. It learns, through many simulated trials, which decisions lead to good results in the long run. But RL has two weak points that matter for a grid:

1. **It struggles with external information.** RL learns from numeric patterns in its state. Information that arrives as forecasts, warnings or text (such as "a typhoon is coming tomorrow" or "a transmission line will be under maintenance") is hard to feed into it in a useful way.
2. **It is weak against events it has never seen.** Rare events like a cable fault or a severe storm appear only a few times in the data, so RL cannot learn them well from experience.

There is also no answer key for external information. Nobody can label "this news is important" or "this forecast should be trusted 70%". Whether a piece of information was useful can only be judged by its **result**: did curtailment, CO₂ or blackouts go down?

### 1.6 Goal of this project

Build an RL-based grid operating model that can also use external information, and learn from results how much to rely on it. Then use the model to test how Jeju's grid behaves today and under its 2030 renewable plan.

---

## 2. The proposed model

```mermaid
flowchart LR
    subgraph T3["Track 3 · when an event happens"]
        NEWS["Notices / breaking news"] --> LLM["LLM<br/>event type + urgency"]
        LLM --> R3["Bounded rules<br/>pre-adjust imports and storage"]
    end
    subgraph T2["Track 2 · every day"]
        FC["Weather forecast<br/>+ forecast-error signal C"] --> M["Rule M(x, C)<br/>how much to trust the forecast"]
        RL2["RL-2<br/>learns M's coefficients"] -.-> M
    end
    subgraph T1["Track 1 · every hour"]
        X["Grid state x"] --> RL1["RL-1<br/>operating direction"]
        RL1 --> MPC["MPC optimizer<br/>24 h plan, hard limits"]
    end
    M -- "adjusted forecast (D)" --> MPC
    R3 -- "pre-adjustment" --> MPC
    MPC --> GRID["Jeju grid simulator<br/>cost · CO₂ · curtailment · reserve"]
    GRID -. "reward" .-> RL1
    GRID -. "reward" .-> RL2
```

The model is split into three tracks that run on different time scales.

| Track | When | What it does |
|---|---|---|
| **Track 1: RL-1 (operation)** | every hour | RL-1 looks at the current state of the grid and sets the operating direction. An optimizer (MPC) then makes a 24-hour plan under that direction that lowers cost, CO₂ and curtailed power together. |
| **Track 2: forecast trust (M + RL-2)** | every day | A rule M looks at the current state x and a forecast-error signal C and decides how much to trust the weather forecast. RL-2 learns the coefficients of M (how to intervene in each situation) from the operating results. |
| **Track 3: incident response (LLM)** | when an event happens | An LLM reads notices or breaking news and extracts the event type and urgency. Rules then adjust mainland imports and stored energy **before** the incident hits. |

### How the parts fit together (neuro-symbolic)

- The **LLM never controls the grid directly.** It only turns text into a small, fixed-format signal C (type, direction, strength, timing).
- The **intervention layer M** turns that signal and the current state into a bounded adjustment D = M(x, C).
- The **symbolic system** (the MPC optimizer) uses D when planning: f(x; D). Physical limits and supply-demand balance are always enforced here.
- **RL-2** learns how M should react, using the operating outcome as the reward. This is how "which information to use, in what situation, and how much" is learned without labels.

### Design principles

1. **Safe intervention.** Whatever the AI decides, the optimizer always keeps supply and demand balanced and respects equipment limits.
2. **Learning how much to trust information.** How much to rely on forecasts is learned per situation from rewards, not fixed by hand.
3. **Handling events never seen before.** An unseen incident can still be taken into account in advance through its text description, and the size of the adjustment is capped.
4. **Separate learning per track.** Each track is trained on its own, so for the 2030 equipment scenario only RL-1 had to be retrained.

---

## 3. Data and setup

- Jeju hourly generation and demand, 2022–2024 (KPX, KEPCO)
- KMA weather observations and warnings, numerical weather forecasts (Open-Meteo)
- **Train on 2022–2023, evaluate on 2024**
- CO₂ = (island thermal generation + mainland imports) × 0.45 tCO₂/MWh
- 2030 scenario: Jeju CFI 2030 planned capacity (total 4,085 MW; wind 2.35 GW, solar 1.41 GW), about 54% renewable share of demand
- The grid is modeled by our own simulator (`구현/arch/`). Some values, such as the 250 MW must-run level, are simulator settings.

## 4. Results

### 4.1 Jeju today: what the operating AI improves

| Metric | Result | Compared with |
|---|---|---|
| Reserve shortfall (not enough spare capacity for faults) | **39% lower** | operation without AI |
| Annual CO₂ | **about 1,000 t lower** | without any new equipment |
| Blackout during a full transmission-line loss (simulated) | **67% lower** | when the incident is known 6 hours ahead |

- Adding weather information (Track 2) cut reserve shortfall by a further 24% compared with RL alone.
- On incident texts written in a style it had never seen, the LLM correctly identified 33 of 36 incidents and did not mistake any of 24 unrelated texts for an incident.

### 4.2 At the 2030 renewable target: why storage is needed

- If only renewable capacity is added, **35% of the electricity that could be produced is curtailed**. The operating AI can only use surplus power if there is somewhere to put it.
- With AI alone, CO₂ barely goes down. When storage is expanded as well, the same AI cuts an extra **15,000 t of CO₂ per year**.
- For the same equipment investment, **storage + AI cuts about twice as much CO₂ as building more renewables**.

Details and exact conditions are in `설계/30_종합결과.md`, `설계/36_CO2_화석총량_재계산.md` and `설계/37_CFI설비_재계산.md`.

---

## 5. Repository layout

```
구현/              main implementation
  arch/            simulator (env, system), MPC, forecasting, intervention (M), RL-2, RAG, feedback
  data/            data collection and processing scripts (raw data not included)
  tests/           invariant tests
  runs/            small experiment outputs (json, csv, md, figures)
  *.py             experiment scripts (u1_rl1: RL-1, u5_rl2: RL-2, track3_*: Track 3, t3v3_*: stress scenarios, ...)
구현_순차/          copy used for renewable expansion, sequential training and equipment budget analysis
설계/              design notes, in Korean (00 problem definition -> 05 final architecture -> later reviews and experiments)
뉴로심볼릭.md       note on the neuro-symbolic injection idea
```

Folder names: 구현 = implementation, 구현_순차 = implementation (sequential), 설계 = design.

## 6. Running

```bash
cd 구현
pip install -r requirements_freeze.txt
pytest tests
```

Data is not included in this repository. It can be downloaded or rebuilt with the scripts in `구현/data/`.

- Generation and demand: KPX and KEPCO public data
- Weather observations and warnings: KMA API Hub. Put `KMA_AUTH_KEY=...` in `구현/.env`.
- Numerical weather forecasts: Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0)

News articles and LLM extraction results are not included for copyright reasons.

## Glossary

| Term | Meaning |
|---|---|
| Curtailment | Ordering wind or solar plants to stop because the grid cannot take their power |
| Must-run | Thermal units kept running at all times for grid stability |
| Reserve | Spare capacity kept ready in case a plant or line fails |
| HVDC | High-voltage direct current cables linking Jeju to the mainland |
| MPC | Model predictive control: an optimizer that plans the next hours and re-plans every step |
| Neuro-symbolic | Combining a learned/neural part (LLM, RL) with explicit rules and equations |
