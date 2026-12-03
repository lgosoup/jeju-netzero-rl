"""설계/35: cost-vs-CO2 trade-off by sweeping the carbon weight W_CO2 (env, read at import -> one subprocess per value)
in the operator objective. Current Jeju (lambda 0), 2024 test, track-2 world ('final'), fixed MPC; plus one point for
RL-1 (trained at W_CO2 0.5) in the same world. Cost = fuel + import + no-load + start-up + DR (relative units, CO2 term
and penalties excluded). CO2 reported as island (thermal + must-run) and consumption (+ import 0.45).
usage: python pareto_co2.py -> runs/pareto/sweep.jsonl"""
import os, sys, json, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
os.chdir(pathlib.Path(__file__).resolve().parent)
OUT = pathlib.Path("runs/pareto"); OUT.mkdir(parents=True, exist_ok=True)
WS = [0.0, 0.07, 0.1, 0.25, 0.5, 0.7, 1.0, 1.5, 2.0, 4.0, 8.0]
RL1 = "runs/u5v2/rl1_residual.npz"


def one(w, ai):
    import numpy as np
    from arch import system as S, config as K
    assert abs(S.W_CO2 - w) < 1e-12 and abs(S.UC_IMP - (S.C_IMP + w * S.EF_IMP)) < 1e-12, "W_CO2 env"
    import re_scan as R
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    d, _, _ = R.world(0.0, "final")
    (_, _), (te0, te1) = real.split_hours(d)
    a = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc", base_action=a, res_scale=0.4)
    pol = P.NumpyPolicy(RL1) if ai else (lambda o: np.zeros(5, np.float32))
    s, L = te0 + 24, te1 - te0 - 24 * 4
    tot, inf, _ = rollout(env, pol, s, L, 0.5 * K.E_CAP)
    Sm = lambda k: float(np.sum([i[k] for i in inf]))
    co2 = Sm("co2"); imp = Sm("imp")
    daily = lambda k: np.array([i[k] for i in inf][: L // 24 * 24]).reshape(-1, 24).sum(1).round(2).tolist()
    return dict(w=w, ai=ai, uc_vec=[round(x, 3) for x in S.UC_VEC], op_cost=round(Sm("fuel") + Sm("startup")),
                co2_cons=round(co2), co2_island=round(co2 - S.EF_IMP * imp), imp=round(imp),
                reserve_short=round(Sm("reserve_short"), 1), unserved=round(Sm("unserved"), 2),
                curtail=round(Sm("curtail")), dr=round(Sm("dr")), score=round(tot, 2),
                d_cost=daily("fuel"), d_co2=daily("co2"))


def launch(args):
    w, ai = args
    env = dict(os.environ, W_CO2=str(w), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    o = subprocess.run([sys.executable, __file__, "one", str(w), str(int(ai))], env=env, capture_output=True, text=True)
    lines = [l for l in o.stdout.splitlines() if l.startswith("{")]
    rec = json.loads(lines[-1]) if lines else dict(w=w, ai=ai, error=o.stderr[-800:])
    with open(OUT / "sweep.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print({k: rec.get(k) for k in ("w", "ai", "op_cost", "co2_island", "co2_cons", "reserve_short", "error")}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "one":
        print(json.dumps(one(float(sys.argv[2]), bool(int(sys.argv[3])))), flush=True)
        sys.exit()
    jobs = [(w, False) for w in WS] + [(0.5, True)]
    if os.environ.get("PARETO_FINE") == "1":     # finer grid across the two regime switches
        jobs = [(round(w, 3), False) for w in list(np.arange(0.11, 0.25, 0.01)) + list(np.arange(1.05, 1.5, 0.05))]
    with ThreadPoolExecutor(10) as p:
        list(p.map(launch, jobs))
