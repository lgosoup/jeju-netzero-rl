"""Walking skeleton (검증 2): run every architecture element once, end to end, on synthetic data.
Checks that the pieces connect and measures cost. Not a performance result."""
import time, json, sys
import numpy as np
from stable_baselines3 import SAC
from arch import synth, rag, feedback as FB, rl2
from arch.config import D_IDENTITY, D_BOUNDS, D_PARAMS, D_CHANNEL, CHANNELS, HORIZONS, N_CELLS, E_CAP
from arch.env import IslandEnv, Schedule, rollout
from arch.intervene import InterventionModel

SAC_STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
T0 = time.time()
timing, report = {}, {}


def lap(name, t):
    timing[name] = round(time.time() - t, 2)
    print(f"[{timing[name]:7.2f}s] {name}", flush=True)
    return time.time()


t = time.time()
data = synth.make_island(days=60, seed=1)
corpus = synth.make_corpus(data, lead=36, seed=1)
t = lap("data+corpus", t)

# ---- information layer: as-of C for every hour (cached once; no LLM calls inside learning loops)
C_t, recs_t = [], []
for h in range(data.T):
    C, recs = rag.signals_at(corpus, h)
    C_t.append(C)
    recs_t.append(recs)
C_t = np.array(C_t)
points = rl2.decision_points(C_t, recs_t)
report["n_docs"] = len(corpus)
report["n_decisions"] = len(points)
report["events"] = [(e.kind, e.start, e.realized) for e in data.events]
t = lap("info layer (C for all hours)", t)

# ---- S1: RL-1 pretraining with D domain randomization
env = IslandEnv(data, randomize_D=True, episode_len=48, seed=0)
sac = SAC("MlpPolicy", env, learning_starts=200, batch_size=128, verbose=0, seed=0, device="cuda")
t1 = time.time()
sac.learn(total_timesteps=SAC_STEPS)
report["sec_per_env_step"] = round((time.time() - t1) / SAC_STEPS, 4)
t = lap(f"S1 RL-1 SAC {SAC_STEPS} steps", t)
policy = lambda o: sac.predict(o, deterministic=True)[0]

# ---- reference SoC trajectory under B0 (no intervention)
env0 = IslandEnv(data)
L = data.T - 24 - 2
_, _, socs = rollout(env0, policy, 0, L, 0.5 * E_CAP)
soc_ref = np.array(socs + [socs[-1]] * 30)
t = lap("B0 reference rollout", t)

# ---- S2: RL-2 (CEM on M) with counterfactual reward
best_score, best_theta = rl2.cem(data, policy, C_t, points, soc_ref, iters=2, pop=6, elite=2)
t = lap("S2 RL-2 CEM", t)

# ---- baselines on the same decision points
def rule_D(C, alpha=1.0):  # B2 fixed C->D rule (g=m=1); B3 = global trust alpha on top of B2
    D = dict(D_IDENTITY)
    vals = C[:N_CELLS]
    if not np.any(vals):
        return D
    for k in D_PARAMS:
        lo, hi, ident = D_BOUNDS[k]
        ch, mode = D_CHANNEL[k]
        i = CHANNELS.index(ch)
        s = float(np.sum(vals[i * len(HORIZONS):(i + 1) * len(HORIZONS)]))
        if mode == "signed" and s != 0:
            D[k] = ident + alpha * ((hi if s > 0 else lo) - ident)
        elif (mode == "neg" and s < 0) or (mode == "pos" and s > 0):
            D[k] = ident + alpha * (hi - ident)
        elif mode == "abs" and s != 0:
            D[k] = ident + alpha * (hi - ident)
    return D

def score_sched(sched):
    return float(np.sum(rl2.counterfactual(data, policy, sched, points, soc_ref)))

results = {}
results["B0 (no info)"] = 0.0
results["B2 fixed rule"] = score_sched(Schedule([(tt, rule_D(C_t[tt]), ws, we) for tt, ws, we in points]))
results["B3 global trust a=0.5"] = score_sched(Schedule([(tt, rule_D(C_t[tt], 0.5), ws, we) for tt, ws, we in points]))
model = InterventionModel(best_theta)
sched, diag = rl2.build_schedule(model, data, C_t, points, lambda tt: soc_ref[tt])
dJ = rl2.counterfactual(data, policy, sched, points, soc_ref)
results["Proposed M(x,C) [CEM]"] = float(np.sum(dJ))
report["sum_dJ_vs_B0"] = {k: round(v, 4) for k, v in results.items()}
t = lap("baselines B2/B3/Proposed", t)

# ---- feedback: logs -> K1/K2/K4 -> promotion -> RL-1 obs slots
logs = FB.make_logs(points, diag, dJ, recs_t, data.events)
K = FB.knowledge(logs, data.T)
report["K1_reliability"] = {k: round(v, 2) for k, v in K["K1"].items()}
report["K2_importance_by_channel"] = {ch: round(float(np.sum(K["K2"][i * 3:(i + 1) * 3])), 4)
                                      for i, ch in enumerate(CHANNELS)}
report["promoted"] = FB.promoted(K)
promo = FB.promo_provider(C_t, logs)
env_p = IslandEnv(data, schedule=sched, promo=promo, episode_len=48, seed=1)
obs, _ = env_p.reset(start=data.T // 2)
report["obs_dim_unchanged_after_promotion"] = obs.shape == env.observation_space.shape
sac.set_env(env_p)
sac.learn(total_timesteps=200, reset_num_timesteps=False)  # S1' retrain with promoted slots
t = lap("feedback + promotion + RL-1 retrain", t)

# ---- per-decision diagnostics (H1 flavour: same channel, different state -> different D?)
report["decisions"] = [dict(t=int(d["t"]), soc=round(float(soc_ref[d["t"]] / E_CAP), 2),
                            a_on=[CHANNELS[i // 3] + str(i % 3) for i in np.where(d["a"] > 0.5)[0]],
                            D={k: round(v, 3) for k, v in d["D"].items() if abs(v - D_IDENTITY[k]) > 1e-3},
                            dJ=round(float(j), 4)) for d, j in zip(diag, dJ)]
report["timing_sec"] = timing
report["total_sec"] = round(time.time() - T0, 1)
json.dump(report, open("skeleton_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps({k: report[k] for k in ("n_decisions", "sec_per_env_step", "sum_dJ_vs_B0", "K1_reliability",
                                          "promoted", "obs_dim_unchanged_after_promotion", "total_sec")},
                 ensure_ascii=False, indent=1, default=str))
