"""U1 (v2): RL-1 on simulator v2. Residual SAC around the best fixed MPC setting (T1), fixed ent_coef, gamma 0.98.
Eval full-year 2024: R0 rule / R1* best fixed MPC / R3 residual SAC+MPC.  usage: python u1b_rl1.py [steps]"""
import sys, json, time, pathlib
import numpy as np
from stable_baselines3 import SAC
from arch import real
from arch.env import IslandEnv, rollout, rl1_to_action
from arch.config import E_CAP
from arch import system as S

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
OUT = pathlib.Path("runs/u1v2"); OUT.mkdir(parents=True, exist_ok=True)
data = real.load()
(tr0, tr1), (te0, te1) = real.split_hours(data)
EVAL_LEN = te1 - te0 - 80
BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))


def r0_rule(o):
    surplus = o[4] * 300 + o[5] * 600 + S.MUST_RUN - o[6] * 1000
    if surplus > 0:
        return np.array([min(1.0, surplus / 100), 1.0, 1.0 if surplus > 100 else -1.0])
    return np.array([max(-1.0, surplus / 100), -1.0, -1.0])


def evaluate(name, policy, env):
    t = time.time()
    total, infos, _ = rollout(env, policy, te0, EVAL_LEN, 0.5 * E_CAP)
    s = lambda k: float(np.sum([i[k] for i in infos]))
    res = dict(name=name, gain_vs_noflex=round(total, 2), cost=round(s("cost"), 0), curtail_MWh=round(s("curtail"), 1),
               thermal_MWh=round(s("thermal"), 0), import_MWh=round(s("imp"), 0), co2_t=round(s("co2"), 0),
               reserve_short_MWh=round(s("reserve_short"), 1), unserved_MWh=round(s("unserved"), 2),
               dr_MWh=round(s("dr"), 1), eval_sec=round(time.time() - t, 1))
    print(res, flush=True)
    return res


results = [evaluate("R0 rule", r0_rule, IslandEnv(data, mode="direct")),
           evaluate("R1* best fixed MPC", lambda o: BEST, IslandEnv(data, mode="mpc"))]
env = IslandEnv(data, mode="mpc", episode_len=168, t_range=(tr0, tr1), seed=0, base_action=BEST, res_scale=0.4)
m = SAC("MlpPolicy", env, learning_starts=2000, batch_size=256, buffer_size=200_000, gamma=0.98, ent_coef=0.02,
        verbose=0, seed=0, device="cuda")
t = time.time(); m.learn(total_timesteps=STEPS); print(f"trained in {time.time() - t:.0f}s", flush=True)
m.save(OUT / "sac_residual")
results.append(evaluate("R3 RL-1 residual SAC+MPC", lambda o: m.predict(o, deterministic=True)[0],
                        IslandEnv(data, mode="mpc", base_action=BEST, res_scale=0.4)))
json.dump(results, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
