"""Acceptance T1 (설계/13 §9): is RL-1's fixed-parameter landscape still flat under simulator v2?
Grid over the 5 RL-1 parameters on 10 sample weeks of 2024 (6 surplus-risk + 4 random), parallel."""
import itertools, json, os, pathlib, multiprocessing as mp
import numpy as np
from arch import real
from arch.env import IslandEnv, rollout, rl1_to_action
from arch.config import E_CAP

_W = {}


def _init():
    _W["data"] = real.load()
    _W["env"] = IslandEnv(_W["data"], mode="mpc")


def _eval(args):
    a, starts, L = args
    a = np.asarray(a, np.float32)
    return float(sum(rollout(_W["env"], lambda o: a, s, L, 0.5 * E_CAP)[0] for s in starts))


if __name__ == "__main__":
    d = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(d)
    env = IslandEnv(d, mode="mpc")
    rng = np.random.default_rng(0)
    hot = env._hot[(env._hot > te0) & (env._hot < te1 - 300)]
    starts = sorted(set(rng.choice(hot, 6, replace=False).tolist() + rng.integers(te0, te1 - 300, 4).tolist()))
    grid = {"soc_value": [0.0, 0.8, 1.3, 2.0], "rho": [0.0, 0.2, 0.5], "kappa": [0.0, 0.5, 1.0],
            "tau": [0.0, 100.0], "hvdc_margin": [0.0, 0.25]}
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    with mp.get_context("spawn").Pool(9, initializer=_init) as pool:
        vals = pool.map(_eval, [(rl1_to_action(c).tolist(), starts, 168) for c in combos], chunksize=4)
    vals = np.array(vals)
    order = np.argsort(vals)[::-1]
    ref = vals[combos.index(dict(soc_value=0.0, rho=0.0, kappa=0.0, tau=0.0, hvdc_margin=0.0))]
    rep = dict(best=[dict(combos[i], score=round(vals[i], 2)) for i in order[:5]],
               worst=[dict(combos[i], score=round(vals[i], 2)) for i in order[-3:]],
               all_zero=round(float(ref), 2), spread=round(float(vals.max() - vals.min()), 2),
               spread_pct_of_best=round(float(100 * (vals.max() - vals.min()) / abs(vals.max())), 1),
               marginal={k: {str(v): round(float(np.mean([vals[i] for i, c in enumerate(combos) if c[k] == v])), 2)
                             for v in grid[k]} for k in grid})
    pathlib.Path("runs/accept").mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(f"runs/accept/t1{os.environ.get('FORECASTER', '')}.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
