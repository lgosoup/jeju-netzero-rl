"""Step 1 of the 2030-goal retrain: fixed MPC with a stronger curtailment penalty W_CURT (env, read at import -> one
subprocess per value). Worlds: current Jeju, RE 46%/52% with ESS 400 and +1.6 GWh; baseline settings tuned in budget_scan.
usage: python curt_scan.py -> runs/curt/scan.jsonl"""
import os, sys, json, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
os.chdir(pathlib.Path(__file__).resolve().parent)
OUT = pathlib.Path("runs/curt"); OUT.mkdir(parents=True, exist_ok=True)
WC = [1.0, 2.0, 4.0, 8.0, 16.0]


def worlds():
    fr = {(r["lam0"], r["tag"]): r for r in map(json.loads, open("runs/budget/frontier.jsonl", encoding="utf-8"))}
    out = [dict(lam=0.0, tag="now", E=400, P=100.0, base_param=dict(soc_value=0.0, hvdc_margin=0.0))]
    for lam in (0.7, 1.0):
        for tag in ("none", "ess+1600"):
            r = fr[(lam, tag)]
            out.append(dict(lam=lam, tag=tag, E=r["E"], P=r["P"], base_param=r["base_param"]))
    return out


def one(c, wc):
    import numpy as np
    from arch import config as K, system as S
    assert S.W_CURT == wc and K.E_CAP == c["E"], "env"
    import re_scan as R
    from arch import real
    from arch.env import IslandEnv, rollout, rl1_to_action
    d, _, _ = R.world(c["lam"], "base")
    (_, _), (te0, te1) = real.split_hours(d)
    a = rl1_to_action(dict(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0), **c["base_param"]))
    env = IslandEnv(d, mode="mpc", base_action=a, res_scale=0.4)
    s, L = te0 + 24, te1 - te0 - 24 * 4
    tot, inf, _ = rollout(env, lambda o: np.zeros(5, np.float32), s, L, 0.5 * K.E_CAP)
    Sm = lambda k: float(np.sum([i[k] for i in inf]))
    avail = float(np.sum(d.wind[s:s + L] + d.pv[s:s + L]))
    return dict(lam=c["lam"], tag=c["tag"], wc=wc, curtail=round(Sm("curtail")), curtail_rate=round(Sm("curtail") / avail, 4),
                co2=round(Sm("co2")), co2_island=round(Sm("co2") - S.EF_IMP * Sm("imp")), imp=round(Sm("imp")), thermal=round(Sm("thermal")),
                export=round(Sm("export")), dr=round(Sm("dr")), op_cost=round(Sm("fuel") + Sm("startup")),
                reserve_short=round(Sm("reserve_short"), 1), unserved=round(Sm("unserved"), 2))


def launch(a):
    c, wc = a
    env = dict(os.environ, ESS_E=str(c["E"]), ESS_P=str(c["P"]), W_CURT=str(wc), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    o = subprocess.run([sys.executable, __file__, "one", json.dumps(c), str(wc)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    L = [l for l in o.stdout.splitlines() if l.startswith("{")]
    rec = json.loads(L[-1]) if L else dict(c, wc=wc, error=o.stderr[-500:])
    with open(OUT / "scan.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "one":
        print(json.dumps(one(json.loads(sys.argv[2]), float(sys.argv[3]))), flush=True); sys.exit()
    with ThreadPoolExecutor(10) as p:
        list(p.map(launch, [(c, w) for c in worlds() for w in WC]))
