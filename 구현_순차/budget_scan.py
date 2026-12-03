"""설계/34 stage 1: deterministic hardware frontier (no AI). For base points lambda in {0.4, 0.7, 1.0} and small
increments (RE +0.1 lambda, ESS, HVDC export, flexible demand, must-run reduction), tune the fixed-MPC baseline per
configuration on 2023 (grid over soc_value x hvdc_margin), then evaluate it on 2024. One subprocess per configuration so
hardware env vars (ESS_E, ESS_P, X_MAX, R_MAX, MUST_RUN) are read fresh at import; the worker asserts them.
usage: python budget_scan.py            -> runs/budget/frontier.jsonl
       python budget_scan.py one JSON   (internal: one configuration)"""
import os, sys, json, time, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
os.chdir(pathlib.Path(__file__).resolve().parent)
OUT = pathlib.Path(os.environ.get("BUDGET_OUT", "runs/budget")); OUT.mkdir(parents=True, exist_ok=True)
GRID = [dict(soc_value=s, hvdc_margin=h) for s in (0.0, 1.0, 2.0) for h in (0.0, 0.1)]


def configs():
    out = []
    for lam in (0.4, 0.7, 1.0):
        base = dict(lam=lam, lam0=lam, E=400, P=100, X=100, R=40, MR=250)
        add = lambda tag, **kw: out.append(dict(base, tag=tag, **kw))
        add("none")
        add("re+0.1", lam=round(lam + 0.1, 1))
        for e in (400, 800, 1600):
            add(f"ess+{e}", E=400 + e, P=(400 + e) / 4)
        add("ess+800_8h", E=1200, P=100 + 800 / 8)
        for x in (200, 400):
            add(f"x+{x}", X=100 + x)
        for r in (100, 200):
            add(f"dr+{r}", R=40 + r)
        for m in (50, 100):
            add(f"mr-{m}", MR=250 - m)
    return out


def one(c):
    import numpy as np
    from arch import config as K, system as S
    assert (K.E_CAP, K.P_ESS, K.X_MAX, K.R_MAX, S.MUST_RUN) == (c["E"], c["P"], c["X"], c["R"], c["MR"]), "hardware env"
    import re_scan as R
    from arch import real
    from arch.env import IslandEnv, rollout, rl1_to_action
    d, _, _ = R.world(c["lam"], "base")
    (tr0, tr1), (te0, te1) = real.split_hours(d)
    zero = lambda o: np.zeros(5, np.float32)

    def run(p, s, L):
        a = rl1_to_action(dict(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0), **p))
        env = IslandEnv(d, mode="mpc", base_action=a, res_scale=0.4)
        return rollout(env, zero, s, L, 0.5 * K.E_CAP)

    tune = [(run(p, tr1 - 8760, 8760 - 96)[0], i) for i, p in enumerate(GRID)]      # 2023 (last train year)
    bi = max(tune)[1]
    s, L = te0 + 24, te1 - te0 - 24 * 4
    tot, inf, _ = run(GRID[bi], s, L)
    Sm = lambda k: float(np.sum([i[k] for i in inf]))
    avail = float(np.sum(d.wind[s:s + L] + d.pv[s:s + L])); dem = float(np.sum(d.demand[s:s + L]))
    return dict(c, base_param=GRID[bi], tune=[round(t, 1) for t, _ in sorted(tune, key=lambda z: z[1])], score=round(tot, 2),
                co2=round(Sm("co2")), curtail=round(Sm("curtail")), curtail_rate=round(Sm("curtail") / avail, 4),
                re_share=round((avail - Sm("curtail")) / dem, 4), export=round(Sm("export")), dr=round(Sm("dr")),
                imp=round(Sm("imp")), thermal=round(Sm("thermal")), reserve_short=round(Sm("reserve_short"), 1),
                unserved=round(Sm("unserved"), 2), avail_re=round(avail), hours=L)


def launch(c):
    env = dict(os.environ, ESS_E=str(c["E"]), ESS_P=str(c["P"]), X_MAX=str(c["X"]), R_MAX=str(c["R"]),
               MUST_RUN=str(c["MR"]), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    o = subprocess.run([sys.executable, __file__, "one", json.dumps(c)], env=env, capture_output=True, text=True)
    lines = [l for l in o.stdout.splitlines() if l.startswith("{")]
    rec = json.loads(lines[-1]) if lines else dict(c, error=o.stderr[-500:])
    rec["time"] = time.strftime("%H:%M:%S")
    with open(OUT / "frontier.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec.get("lam"), rec.get("tag"), rec.get("co2"), rec.get("curtail_rate"), rec.get("error", "")[:200], flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        print(json.dumps(one(json.loads(sys.argv[2]))), flush=True)
        sys.exit()
    todo = configs()
    with ThreadPoolExecutor(int(os.environ.get("BUDGET_WORKERS", "10"))) as p:
        list(p.map(launch, todo))
