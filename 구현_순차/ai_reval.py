"""Re-evaluate saved AI policies with W_CURT = 1 (common goal) and full physical metrics, plus energy balance.
usage: python ai_reval.py -> runs/budget/reval.jsonl"""
import os, sys, json, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
os.chdir(pathlib.Path(__file__).resolve().parent)
OUT = pathlib.Path("runs/budget")


def jobs():
    fr = {(r["lam0"], r["tag"]): r for r in map(json.loads, open(OUT / "frontier.jsonl", encoding="utf-8"))}
    J = []
    for lam in (0.7, 1.0):
        for tag in ("none", "ess+1600"):
            c = fr[(lam, tag)]
            J.append(dict(lam=lam, tag=tag, arm="base", npz=None, E=c["E"], P=c["P"], bp=c["base_param"], seed=-1))
            for s in (0, 1, 2):
                old = OUT / f"ai_{tag}_s{s}.npz" if lam == 1.0 else OUT / f"ai_l{lam}_{tag}_s{s}.npz"
                J.append(dict(lam=lam, tag=tag, arm="W1", npz=str(old), E=c["E"], P=c["P"], bp=c["base_param"], seed=s))
                if tag == "ess+1600":
                    for suf, arm in (("_wc4", "W4"), ("_wc4n", "W4n")):
                        J.append(dict(lam=lam, tag=tag, arm=arm, npz=str(OUT / f"ai{suf}_l{lam}_{tag}_s{s}.npz"), E=c["E"], P=c["P"], bp=c["base_param"], seed=s))
    return J


def one(c):
    import numpy as np
    from arch import config as K, system as S, real, rl2_par as P
    import re_scan as R
    from arch.env import IslandEnv, rollout, rl1_to_action
    assert S.W_CURT == 1.0 and K.E_CAP == c["E"]
    d, _, _ = R.world(c["lam"], "base")
    (_, _), (te0, te1) = real.split_hours(d)
    a = rl1_to_action(dict(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0), **c["bp"]))
    env = IslandEnv(d, mode="mpc", base_action=a, res_scale=0.4)
    s, L = te0 + 24, te1 - te0 - 24 * 4
    pol = P.NumpyPolicy(c["npz"]) if c["npz"] else (lambda o: np.zeros(5, np.float32))
    tot, inf, soc = rollout(env, pol, s, L, 0.5 * K.E_CAP)
    Sm = lambda k: float(np.sum([i[k] for i in inf]))
    avail = float(np.sum(d.wind[s:s + L] + d.pv[s:s + L]))
    return {k: c[k] for k in ("lam", "tag", "arm", "seed")} | dict(score=round(tot, 1), curtail=round(Sm("curtail")), avail=round(avail), co2=round(Sm("co2")),
            imp=round(Sm("imp")), thermal=round(Sm("thermal")), export=round(Sm("export")), dr=round(Sm("dr")), op=round(Sm("fuel") + Sm("startup")),
            res=round(Sm("reserve_short"), 1), uns=round(Sm("unserved"), 2), soc_end=round(float(soc[-1])), c=round(Sm("c")), dis=round(Sm("dis")))


def launch(c):
    env = dict(os.environ, ESS_E=str(c["E"]), ESS_P=str(c["P"]), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("W_CURT", None); env.pop("REWARD_SCALE", None)
    o = subprocess.run([sys.executable, __file__, "one", json.dumps(c)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    L = [l for l in o.stdout.splitlines() if l.startswith("{")]
    rec = json.loads(L[-1]) if L else dict(c, error=o.stderr[-400:])
    with open(OUT / "reval.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        print(json.dumps(one(json.loads(sys.argv[2]))), flush=True); sys.exit()
    with ThreadPoolExecutor(12) as p:
        list(p.map(launch, jobs()))
