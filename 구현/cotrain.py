"""Track-2 co-training (설계/27 결정: 트랙 2 C = raw). RL-1 residual SAC retrained INSIDE the arbitrated-forecast world,
then RL-2 (theta of Arbiter2, raw C) re-optimized for the new RL-1. Control: RL-1 retrained in the persistence world
(same steps, same seed) to separate "retraining noise" from "learning with weather".
usage:
  python cotrain.py train WORLD SEED [STEPS]   WORLD = arb | pers  -> runs/cotrain/rl1_{WORLD}_s{SEED}.npz
  python cotrain.py rl2 SEEDS [MAXITER]        -> theta1 per seed (CMA from theta0) + val/test table, runs/cotrain/result.json"""
import os, sys, json, time, pathlib, multiprocessing as mp
import numpy as np

OUT = pathlib.Path("runs/cotrain"); OUT.mkdir(parents=True, exist_ok=True)
_G = {}


def theta0():
    """RL-2 result of arb2 (raw arm): seed with the best validation score."""
    th = {}
    for f in ("runs/arb2/train.json", "runs/arb2_s234/train.json"):
        th.update(json.load(open(f))["arms"])
    k = max((k for k in th if k.startswith("raw_")), key=lambda k: th[k]["val"])
    return np.array(th[k]["theta"]), k


def world(theta, arm="raw"):
    """data with Arbiter2 attached (arm 'pers' = persistence only)."""
    from arb2_exp import load_judgments, const_theta
    from arch import real, arbitrate as A
    d = real.load(b2p=False)
    pers = A.persistence_cache(d)
    b2p = {ch: np.load(f"data/processed/b2pcf_{ch}.npy") for ch in A.CH}
    X, _ = A.features(d, pers, b2p, np.load("data/processed/C_sonnet.npy"))
    idx = json.load(open("data/packets/index.json", encoding="utf-8"))
    CB, CS = A.packet_C(d, load_judgments("data/packets_out/rawC.jsonl"), idx)
    if arm == "pers":
        A.attach(d, A.Arbiter2(const_theta([0, 0, 0]), X, CB, CS, "state"), pers, b2p)
    else:
        A.attach(d, A.Arbiter2(theta, X, CB, CS, "full"), pers, b2p)
    return d, dict(pers=pers, b2p=b2p, X=X, CB=CB, CS=CS)


def train(w, seed, steps):
    from stable_baselines3 import SAC
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rl1_to_action
    best = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    d, _ = world(theta0()[0], w)
    (tr0, tr1), _ = real.split_hours(d)
    env = IslandEnv(d, mode="mpc", episode_len=168, t_range=(tr0, tr1), seed=seed, base_action=best, res_scale=0.4)
    m = SAC("MlpPolicy", env, learning_starts=2000, batch_size=256, buffer_size=200_000, gamma=0.98, ent_coef=0.02,
            verbose=0, seed=seed, device="cuda")
    t = time.time(); m.learn(total_timesteps=steps)
    z = OUT / f"sac_{w}_s{seed}.zip"; m.save(z)
    P.export_sac(z, OUT / f"rl1_{w}_s{seed}.npz")
    print(f"trained {w} s{seed} {steps} steps in {time.time() - t:.0f}s", flush=True)


def _init():
    from arch import rl2_par as P, arbitrate as A
    from arch.env import rl1_to_action
    d, aux = world(theta0()[0])
    pols = {"old": P.NumpyPolicy("runs/u5v2/rl1_residual.npz")}
    for f in OUT.glob("rl1_*.npz"):
        pols[f.stem[4:]] = P.NumpyPolicy(str(f))
    _G.update(d=d, pols=pols, **aux,
              BEST=rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0)))


def _eval(args):
    theta, pol, segs = args
    from arch import arbitrate as A
    from arch.env import IslandEnv, rollout
    d, g = _G["d"], _G
    A.attach(d, A.Arbiter2(theta, g["X"], g["CB"], g["CS"], "full"), g["pers"], g["b2p"])
    env = IslandEnv(d, mode="mpc", base_action=g["BEST"], res_scale=0.4)
    p = g["pols"][pol]
    tot, daily = 0.0, []
    for s, L in segs:
        r_, inf, _ = rollout(env, lambda o: p(o), s, L, 0.5 * 400.0)
        tot += r_
        r = np.array([(i["cost0"] - i["cost"]) * 0.01 for i in inf])
        daily += list(r[: len(r) // 24 * 24].reshape(-1, 24).sum(1))
    return tot, daily


def splits():
    from arch import real
    d = real.load(b2p=False); ix = d.index
    a = int(np.searchsorted(ix, np.datetime64("2022-01-10"))); b = int(np.searchsorted(ix, np.datetime64("2023-12-25")))
    sel = [(s, 240) for s in range(a, b - 240, 240)][::3]
    (_, _), (te0, te1) = real.split_hours(d)
    return sel[0::2], sel[1::2], [(te0 + 24, te1 - te0 - 24 * 4)]


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 100_000)
        sys.exit()
    import cma
    seeds = int(sys.argv[2]); maxiter = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    th0, src = theta0()
    train_s, val_s, test_s = splits()
    res = {"theta0_from": src, "theta1": {}}
    with mp.get_context("spawn").Pool(12, initializer=_init) as pool:
        for s in range(seeds):
            pol = f"arb_s{s}"
            es = cma.CMAEvolutionStrategy(th0, 0.4, {"popsize": 12, "seed": s + 1, "maxiter": maxiter, "verbose": -9})
            best = (pool.map(_eval, [(th0, pol, val_s)])[0][0], th0.copy(), 0)
            while not es.stop():
                Xs = es.ask()
                f = pool.map(_eval, [(x, pol, train_s) for x in Xs])
                es.tell(Xs, [-v[0] for v in f])
                v = pool.map(_eval, [(es.mean.copy(), pol, val_s)])[0][0]
                if v > best[0]:
                    best = (v, es.mean.copy(), es.countiter)
            res["theta1"][pol] = dict(val=round(best[0], 2), it=best[2], theta=best[1].tolist())
            print(pol, "theta1 val", round(best[0], 2), "it", best[2], flush=True)
            json.dump(res, open(OUT / "train.json", "w"), indent=1)
        rows = [("old+theta0", th0, "old")]
        for s in range(seeds):
            rows += [(f"pers_s{s}+theta0", th0, f"pers_s{s}"), (f"arb_s{s}+theta0", th0, f"arb_s{s}"),
                     (f"arb_s{s}+theta1", np.array(res["theta1"][f"arb_s{s}"]["theta"]), f"arb_s{s}")]
        vv = pool.map(_eval, [(t, p, val_s) for _, t, p in rows])
        tt = pool.map(_eval, [(t, p, test_s) for _, t, p in rows])
    table = {n: dict(val=round(v[0], 2), test=round(t[0], 2), test_daily=t[1]) for (n, _, _), v, t in zip(rows, vv, tt)}
    json.dump(table, open(OUT / "result.json", "w"))
    for n in table:
        print(f"{n:20s} val {table[n]['val']:8.2f}  test {table[n]['test']:8.2f}")
