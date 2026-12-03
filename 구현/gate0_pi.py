"""Gate 0 (설계/22b): value of perfect information in the CURRENT simulator, no signals involved.
Full-year 2024 rollouts with the trained residual RL-1, base forecast vs truth over the first L hours of every
forecast (L = 6, 24, 72). Value = gain(truth) - gain(base). Run the same script after S to compare.
usage: python gate0_pi.py [tag]   -> runs/gate0_{tag}.json"""
import sys, json, time
import multiprocessing as mp
import numpy as np


def run(args):
    L, tag = args[:2]
    import os
    for kv in args[2:]:
        k, v = kv.split("="); os.environ[k] = v
    from arch import real, forecast as F, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from arch.config import E_CAP
    d = real.load()
    (_, _), (te0, te1) = real.split_hours(d)
    BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    pol = P.NumpyPolicy("runs/u5v2/rl1_residual.npz")
    orig = F.base_forecast
    if L > 0:
        def fc(data, t, hours=24):
            out = orig(data, t, hours)
            idx = np.minimum(np.arange(t, t + hours), data.T - 1)
            m = np.arange(hours) < L
            for n in ("wind", "pv", "demand"):
                true = getattr(data, n)[idx]
                out[n] = tuple(np.where(m, true, q) for q in out[n])
            return out
        F.base_forecast = fc
    if os.environ.get("POLICY") == "R1":          # fixed MPC (no RL-1; needed before RL-1 is retrained on S)
        env, pol = IslandEnv(d, mode="mpc"), (lambda o, a=BEST: a)
    else:
        env = IslandEnv(d, mode="mpc", base_action=BEST, res_scale=0.4)
    t = time.time()
    total, inf, _ = rollout(env, lambda o: pol(o), te0, te1 - te0 - 80, 0.5 * E_CAP)
    s = lambda k: float(np.sum([i[k] for i in inf]))
    return dict(L=L, gain=round(total, 2), cost=round(s("cost"), 0), curtail=round(s("curtail"), 0),
                reserve_short=round(s("reserve_short"), 0), co2=round(s("co2"), 0),
                startup=round(s("startup"), 0) if "startup" in inf[0] else 0, dev=round(s("dev"), 0) if "dev" in inf[0] else 0,
                sec=round(time.time() - t))


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "sim_v2"
    extra = sys.argv[2:]                          # e.g. SIM=S TRIP_P=0.1 POLICY=R1
    with mp.get_context("spawn").Pool(4) as p:
        res = p.map(run, [(L, tag, *extra) for L in (0, 6, 24, 72)])
    base = res[0]["gain"]
    for r in res:
        r["value_vs_base"] = round(r["gain"] - base, 2)
        r["value_pct_of_flex_gain"] = round(100 * (r["gain"] - base) / max(abs(base), 1e-9), 2)
    json.dump(res, open(f"runs/gate0_{tag}.json", "w"), indent=1)
    for r in res:
        print(r)
