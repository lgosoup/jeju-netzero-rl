"""U1: RL-1 alone on real Jeju data. Train 2022-2023, evaluate full-year 2024.
R0 rule (direct) / R1 MPC-only (fixed params) / R2 SAC-only (direct) / R3 SAC+MPC (with D domain randomization).
usage: python u1_rl1.py [steps]"""
import sys, json, time, pathlib
import numpy as np
from stable_baselines3 import SAC
from arch import real
from arch.env import IslandEnv, rollout, rl1_to_action
from arch.config import E_CAP, MUST_RUN

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
OUT = pathlib.Path("runs/u1"); OUT.mkdir(parents=True, exist_ok=True)
data = real.load()
(tr0, tr1), (te0, te1) = real.split_hours(data)
EVAL_LEN = te1 - te0 - 80


def r0_rule(o):
    surplus = o[4] * 300 + o[5] * 600 + MUST_RUN - o[6] * 1000
    if surplus > 0:
        return np.array([min(1.0, surplus / 100), 1.0, 1.0 if surplus > 100 else -1.0])
    return np.array([max(-1.0, surplus / 100), -1.0, -1.0])


R1_ACTION = rl1_to_action(dict(soc_value=1.0, rho=0.05, kappa=0.3, tau=0.0, hvdc_margin=0.0))
R1B_ACTION = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.3, tau=0.0, hvdc_margin=0.0))


def evaluate(name, policy, mode):
    t = time.time()
    env = IslandEnv(data, mode=mode)
    total, infos, _ = rollout(env, policy, te0, EVAL_LEN, 0.5 * E_CAP)
    agg = {k: float(np.sum([i[k] for i in infos])) for k in ("curtail", "thermal", "co2", "dr", "export", "unserved")}
    res = dict(name=name, gain_vs_noflex=round(total, 2), cost=round(float(np.sum([i["cost"] for i in infos])), 0), curtail_MWh=round(agg["curtail"], 1),
               curtail_hours=int(np.sum([i["curtail"] > 0 for i in infos])),
               thermal_extra_MWh=round(agg["thermal"], 1), co2_t=round(agg["co2"], 1), dr_MWh=round(agg["dr"], 1),
               export_MWh=round(agg["export"], 1), unserved_MWh=round(agg["unserved"], 2),
               eval_sec=round(time.time() - t, 1))
    print(res, flush=True)
    return res


def train(mode, randomize):
    env = IslandEnv(data, mode=mode, randomize_D=randomize, episode_len=168, t_range=(tr0, tr1), seed=0)
    m = SAC("MlpPolicy", env, learning_starts=2000, batch_size=256, buffer_size=200_000, gamma=0.995, verbose=0, seed=0, device="cuda")
    t = time.time()
    m.learn(total_timesteps=STEPS)
    print(f"trained {mode} in {time.time() - t:.0f}s", flush=True)
    m.save(OUT / f"sac_{mode}")
    return lambda o: m.predict(o, deterministic=True)[0]


results = [evaluate("R0 rule", r0_rule, "direct"),
           evaluate("R1 MPC-only (soc_value .5)", lambda o: R1_ACTION, "mpc"),
           evaluate("R1b MPC-only (soc_value .1)", lambda o: R1B_ACTION, "mpc")]
results.append(evaluate("R2 SAC-only", train("direct", False), "direct"))
results.append(evaluate("R3 SAC+MPC (RL-1)", train("mpc", True), "mpc"))
json.dump(results, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
