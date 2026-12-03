"""Track-2 RL-2 experiment (설계/28): M(x, C) = Arbiter2 (w from state, kap from C-spread + state, beta from C-bias),
optimized by CMA-ES on operating reward. RL-1 fixed (residual SAC). Forecast sources: persistence + cross-fitted B2'.
Arms: state (x only, no C) | llm (LLM packet C) | raw (same-schema non-LLM C) | placebo (LLM C shifted +28 days)
Fixed baselines: persistence only, B2' wind+demand (hand), B2' all.
Train/val: alternating 10-day segments of 2022-2023 (12 each, spread over the 2 years). Test: 2024 once.
usage: python arb2_exp.py SEEDS MAXITER   -> runs/arb2/result.json"""
import os, sys, json, glob, pathlib, multiprocessing as mp
import numpy as np

OUT = pathlib.Path(os.environ.get("ARB2_OUT", "runs/arb2")); OUT.mkdir(parents=True, exist_ok=True)
_G = {}


def load_judgments(pattern):
    J = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                try:
                    r = json.loads(l); J.setdefault(r["id"], r)
                except Exception:
                    pass
    return J


def _init():
    from arch import real, arbitrate as A, rl2_par as P
    from arch.env import rl1_to_action
    d = real.load(b2p=False)
    pers = A.persistence_cache(d)
    b2p = {ch: np.load(f"data/processed/b2pcf_{ch}.npy") for ch in A.CH}
    X, _ = A.features(d, pers, b2p, np.load("data/processed/C_sonnet.npy"))
    idx = json.load(open("data/packets/index.json", encoding="utf-8"))
    C = {}
    C["llm"] = A.packet_C(d, load_judgments("data/packets_out/full_b*.jsonl"), idx)
    C["raw"] = A.packet_C(d, load_judgments("data/packets_out/rawC.jsonl"), idx)
    C["placebo"] = ({k: np.roll(v, 24 * 28) for k, v in C["llm"][0].items()},
                    {k: np.roll(v, 24 * 28) for k, v in C["llm"][1].items()})
    z = {k: np.zeros(d.T) for k in A.CH}
    C["state"] = (z, z)
    _G.update(d=d, pers=pers, b2p=b2p, X=X, C=C, pol=P.NumpyPolicy("runs/u5v2/rl1_residual.npz"),
              BEST=rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0)))


def _eval(args):
    theta, arm, segs = args
    from arch import arbitrate as A
    from arch.env import IslandEnv, rollout
    from arch.config import E_CAP
    d = _G["d"]
    CB, CS = _G["C"][arm if arm in _G["C"] else "state"]
    A.attach(d, A.Arbiter2(theta, _G["X"], CB, CS, "state" if arm == "state" else "full"), _G["pers"], _G["b2p"])
    env = IslandEnv(d, mode="mpc", base_action=_G["BEST"], res_scale=0.4)
    tot, daily = 0.0, []
    for s, L in segs:
        g, inf, _ = rollout(env, lambda o: _G["pol"](o), s, L, 0.5 * 400.0)
        tot += g
        r = np.array([(i["cost0"] - i["cost"]) * 0.01 for i in inf])
        daily += list(r[: len(r) // 24 * 24].reshape(-1, 24).sum(1))
    return tot, daily


def const_theta(w, kap=1.0):
    from arch import arbitrate as A
    th = np.zeros((len(A.CH), A.PER_CH2))
    lg = lambda p: 30.0 if p >= 1 else -30.0 if p <= 0 else np.log(p / (1 - p))
    for i, wi in enumerate(w):
        th[i, 0] = lg(wi); th[i, 3] = lg(kap / 2)
    return th.ravel()


if __name__ == "__main__":
    import cma
    from arch import real, arbitrate as A
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    maxiter = int(sys.argv[2]) if len(sys.argv) > 2 else 25
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    d = real.load(b2p=False); ix = d.index
    a = int(np.searchsorted(ix, np.datetime64("2022-01-10"))); b = int(np.searchsorted(ix, np.datetime64("2023-12-25")))
    allseg = [(s, 240) for s in range(a, b - 240, 240)]
    sel = allseg[::3]                                   # every 3rd segment -> 24 segments over 2 years
    train, val = sel[0::2], sel[1::2]
    (_, _), (te0, te1) = real.split_hours(d)
    test = [(te0 + 24, te1 - te0 - 24 * 4)]
    res = {"train": train, "val": val, "arms": {}}
    if (OUT / "train.json").exists():                 # resume: keep finished arms
        res["arms"] = json.load(open(OUT / "train.json"))["arms"]
    with mp.get_context("spawn").Pool(int(os.environ.get("ARB2_WORKERS", "12")), initializer=_init) as pool:
        fixed = {"persistence": const_theta([0, 0, 0]), "hand_wind_demand": const_theta([1, 0, 1]),
                 "b2p_all": const_theta([1, 1, 1])}
        for arm in ("state", "llm", "raw", "placebo"):
            for seed in range(seed0, seed0 + seeds):
                if f"{arm}_s{seed}" in res["arms"]:
                    continue
                x0 = const_theta([0.9, 0.5, 0.9])
                es = cma.CMAEvolutionStrategy(x0, 0.8, {"popsize": 12, "seed": seed + 1, "maxiter": maxiter, "verbose": -9})
                best = (-1e18, None, 0)
                while not es.stop():
                    Xs = es.ask()
                    f = pool.map(_eval, [(x, arm, train) for x in Xs])
                    es.tell(Xs, [-v[0] for v in f])
                    v = pool.map(_eval, [(es.mean.copy(), arm, val)])[0][0]
                    if v > best[0]:
                        best = (v, es.mean.copy(), es.countiter)
                res["arms"][f"{arm}_s{seed}"] = dict(arm=arm, seed=seed, val=round(best[0], 2), it=best[2], theta=best[1].tolist())
                print(arm, seed, "val", round(best[0], 2), "it", best[2], flush=True)
                json.dump(res, open(OUT / "train.json", "w"), indent=1)
        names = list(fixed) + list(res["arms"])
        thetas = [(fixed[n], "state") if n in fixed else (np.array(res["arms"][n]["theta"]), res["arms"][n]["arm"]) for n in names]
        vv = pool.map(_eval, [(t, a_, val) for t, a_ in thetas])
        tt = pool.map(_eval, [(t, a_, test) for t, a_ in thetas])
    table = {n: dict(val=round(v[0], 2), test=round(t[0], 2), test_daily=t[1]) for n, v, t in zip(names, vv, tt)}
    json.dump(table, open(OUT / "result.json", "w"))
    for n in names:
        print(f"{n:22s} val {table[n]['val']:8.2f}  test {table[n]['test']:8.2f}")
