"""Diagnose RL-1: local minimum vs reward-scale/entropy problem.
1) what does the trained SAC actually output (action stats, mapped params) on 2024
2) entropy coefficient and Q scale at the end of training
3) landscape: fixed-parameter grid on a 2024 sample (parallel) -> is there a much better fixed point, where is SAC?"""
import itertools, json, pathlib, multiprocessing as mp
import numpy as np
from stable_baselines3 import SAC
from arch import real
from arch.env import IslandEnv, rollout, action_to_rl1, rl1_to_action
from arch.config import E_CAP, RL1_PARAMS

OUT = pathlib.Path("runs/diag"); OUT.mkdir(parents=True, exist_ok=True)
_W = {}


def _init():
    _W["data"] = real.load()
    _W["env"] = IslandEnv(_W["data"], mode="mpc")


def _eval_fixed(args):
    a, starts, L = args
    a = np.asarray(a, np.float32)
    return float(sum(rollout(_W["env"], lambda o: a, s, L, 0.5 * E_CAP)[0] for s in starts))


if __name__ == "__main__":
    data = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(data)
    m = SAC.load("runs/u1/sac_mpc.zip", device="cpu")
    rep = {"ent_coef": float(np.exp(m.log_ent_coef.detach().numpy()).item()) if m.log_ent_coef is not None else None}

    # 1) action statistics on 2024
    env = IslandEnv(data, mode="mpc")
    obs, _ = env.reset(start=te0, soc=0.5 * E_CAP)
    acts, qs = [], []
    import torch
    for i in range(24 * 120):
        a, _ = m.predict(obs, deterministic=True)
        acts.append(a)
        if i % 24 == 0:
            with torch.no_grad():
                ot = torch.as_tensor(obs[None]); at = torch.as_tensor(a[None])
                qs.append(float(m.critic(ot, at)[0].item()))
        obs, r, d, _, _ = env.step(a)
    acts = np.array(acts)
    params = [action_to_rl1(a) for a in acts]
    rep["action_mean"] = acts.mean(0).round(3).tolist()
    rep["action_std"] = acts.std(0).round(3).tolist()
    rep["param_mean"] = {k: round(float(np.mean([p[k] for p in params])), 3) for k in RL1_PARAMS}
    rep["param_std"] = {k: round(float(np.std([p[k] for p in params])), 3) for k in RL1_PARAMS}
    rep["q_mean"] = round(float(np.mean(qs)), 3)

    # 3) landscape on a sample of 2024 weeks with surplus risk + random weeks
    rng = np.random.default_rng(0)
    hot = env._hot[(env._hot > te0) & (env._hot < te1 - 300)]
    starts = sorted(set(rng.choice(hot, 6, replace=False).tolist() + rng.integers(te0, te1 - 300, 4).tolist()))
    L = 168
    grid = {"soc_value": [0.1, 0.3, 0.5, 0.7], "rho": [0.0, 0.15], "kappa": [0.0, 0.5, 1.0],
            "tau": [0.0, 100.0], "hvdc_margin": [0.0, 0.25]}
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    with mp.get_context("spawn").Pool(4, initializer=_init) as pool:
        vals = pool.map(_eval_fixed, [(rl1_to_action(c).tolist(), starts, L) for c in combos], chunksize=4)
        sac_mean = pool.map(_eval_fixed, [(acts.mean(0).tolist(), starts, L)])[0]
    sac_policy = float(sum(rollout(IslandEnv(data, mode="mpc"), lambda o: m.predict(o, deterministic=True)[0],
                                   s, L, 0.5 * E_CAP)[0] for s in starts))
    order = np.argsort(vals)[::-1]
    rep["grid_top5"] = [dict(combos[i], score=round(vals[i], 2)) for i in order[:5]]
    rep["grid_worst3"] = [dict(combos[i], score=round(vals[i], 2)) for i in order[-3:]]
    rep["R1b_like"] = round(vals[combos.index(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))], 2)
    rep["sac_policy_score"] = round(sac_policy, 2)
    rep["sac_mean_action_fixed_score"] = round(sac_mean, 2)
    # sensitivity: average score by value of each parameter
    rep["marginal"] = {k: {str(v): round(float(np.mean([vals[i] for i, c in enumerate(combos) if c[k] == v])), 2)
                           for v in grid[k]} for k in grid}
    json.dump(rep, open(OUT / "rl1_diag.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
