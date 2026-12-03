"""Information-arbitration experiment (설계/25). RL-2 = CMA-ES over theta of M(x, C) (arch/arbitrate.py).
Train/val = alternating 10-day segments of 2023H2 (B2' is out-of-sample there; its models saw 2022-01..2023-06 only),
test = full 2024 (opened once at the end). Policy = residual RL-1 (fixed, same for every arm).
Arms: S0 persistence only (w=0) | S1 B2' only (w=1) | hand (B2' wind+demand) | global (one trust level per channel,
H2 baseline) | state M(x) | full M(x, C) (news) ; ablation full - state = news contribution.
usage: python arb_exp.py [maxiter]  -> runs/arb/*.json"""
import sys, json, time, pathlib, multiprocessing as mp
import numpy as np

OUT = pathlib.Path("runs/arb"); OUT.mkdir(parents=True, exist_ok=True)
_G = {}


def _init():
    from arch import real, arbitrate as A, rl2_par as P
    from arch.env import rl1_to_action
    d = real.load(b2p=False)
    pers = A.persistence_cache(d)
    b2p = {ch: np.load(f"data/processed/b2pcf_{ch}.npy") for ch in A.CH}   # cross-fitted (설계/27)
    C = np.load("data/processed/C_sonnet.npy")
    X, N = A.features(d, pers, b2p, C)
    _G.update(d=d, pers=pers, b2p=b2p, X=X, N=N, pol=P.NumpyPolicy("runs/u5v2/rl1_residual.npz"),
              BEST=rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0)))


def _eval(args):
    theta, variant, segs = args
    from arch import arbitrate as A
    from arch.env import IslandEnv, rollout
    from arch.config import E_CAP
    d = _G["d"]
    A.attach(d, A.Arbiter(theta, _G["X"], _G["N"], variant), _G["pers"], _G["b2p"])
    env = IslandEnv(d, mode="mpc", base_action=_G["BEST"], res_scale=0.4)
    tot, extra = 0.0, {"reserve_short": 0.0, "curtail": 0.0, "co2": 0.0}
    for s, L in segs:
        g, inf, _ = rollout(env, lambda o: _G["pol"](o), s, L, 0.5 * E_CAP)
        tot += g
        for k in extra: extra[k] += float(np.sum([i[k] for i in inf]))
    return tot, extra


def const_theta(w, kap=(1.0, 1.0, 1.0)):
    from arch import arbitrate as A
    lg = lambda p: 30.0 if p >= 1 else -30.0 if p <= 0 else np.log(p / (1 - p))
    th = np.zeros((len(A.CH), A.PER_CH))
    for i, (wi, ki) in enumerate(zip(w, kap)):
        th[i, A.NX] = lg(wi)
        th[i, 2 * A.NX + 1] = lg(ki / 2.0)
    return th.ravel()


if __name__ == "__main__":
    import cma
    import pandas as pd
    from arch import real, arbitrate as A
    maxiter = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    d = real.load(b2p=False); ix = d.index
    a = int(np.searchsorted(ix, np.datetime64("2023-07-01"))); b = int(np.searchsorted(ix, np.datetime64("2023-12-28")))
    segs = [(s, 240) for s in range(a, b - 240, 240)]
    train, val = segs[0::2], segs[1::2]
    (_, _), (te0, te1) = real.split_hours(d)
    test = [(te0, te1 - te0 - 80)]
    log = {"train": train, "val": val}
    with mp.get_context("spawn").Pool(12, initializer=_init) as pool:
        fixed = {"S0_persistence": const_theta([0, 0, 0]), "S1_b2p": const_theta([1, 1, 1]),
                 "hand_wind_demand": const_theta([1, 0, 1])}
        res = {}
        for arm in ("global", "state", "full"):
            es = cma.CMAEvolutionStrategy(np.zeros(A.N_THETA), 1.0, {"popsize": 12, "seed": 1, "maxiter": maxiter,
                                                                     "verbose": -9})
            best = (-1e18, None, -1)
            hist = []
            while not es.stop():
                X = es.ask()
                f = pool.map(_eval, [(x, arm, train) for x in X])
                es.tell(X, [-v[0] for v in f])
                fav = es.mean.copy()
                v = pool.map(_eval, [(fav, arm, val)])[0][0]
                hist.append(dict(it=es.countiter, train_best=round(max(z[0] for z in f), 2), val_mean=round(v, 2)))
                if v > best[0]:
                    best = (v, fav, es.countiter)
                print(arm, hist[-1], flush=True)
            res[arm] = dict(val=round(best[0], 2), it=best[2], theta=best[1].tolist(), hist=hist)
            json.dump(res, open(OUT / "train.json", "w"), indent=1)
        arms = {**{k: (v, "full") for k, v in fixed.items()}, **{k: (np.array(r["theta"]), k) for k, r in res.items()}}
        names = list(arms)
        vv = pool.map(_eval, [(arms[n][0], arms[n][1], val) for n in names])
        tt = pool.map(_eval, [(arms[n][0], arms[n][1], test) for n in names])
        table = [dict(arm=n, val=round(v[0], 2), test=round(t[0], 2), **{f"test_{k}": round(x, 0) for k, x in t[1].items()})
                 for n, v, t in zip(names, vv, tt)]
    json.dump(table, open(OUT / "result.json", "w"), indent=1)
    print(pd.DataFrame(table).to_string(index=False))
