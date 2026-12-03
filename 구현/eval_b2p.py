"""Operational value of the B2' forecaster (NWP-ML blend) vs persistence base, full-year 2024, current simulator.
Policies: R1* best fixed MPC, RL-1 residual SAC (trained on the persistence base; no retraining yet).
Also perfect-information value on top of B2' (gate-0 style) to see how much room remains for other information."""
import json, multiprocessing as mp
import numpy as np


def run(args):
    fcst, pol_name, L = args[:3]
    import os
    os.environ["FORECASTER"] = fcst
    os.environ["B2P_CH"] = args[3] if len(args) > 3 else "wind,pv,demand"
    from arch import real, forecast as F, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from arch.config import E_CAP
    d = real.load()
    (_, _), (te0, te1) = real.split_hours(d)
    BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    if L > 0:
        orig = F.base_forecast
        def fc(data, t, hours=24):
            out = orig(data, t, hours)
            idx = np.minimum(np.arange(t, t + hours), data.T - 1)
            m = np.arange(hours) < L
            for n in ("wind", "pv", "demand"):
                out[n] = tuple(np.where(m, getattr(data, n)[idx], q) for q in out[n])
            return out
        F.base_forecast = fc
    if pol_name == "R1*":
        env, pol = IslandEnv(d, mode="mpc"), (lambda o: BEST)
    else:
        npol = P.NumpyPolicy("runs/u5v2/rl1_residual.npz")
        env, pol = IslandEnv(d, mode="mpc", base_action=BEST, res_scale=0.4), (lambda o: npol(o))
    total, inf, _ = rollout(env, pol, te0, te1 - te0 - 80, 0.5 * E_CAP)
    s = lambda k: float(np.sum([i[k] for i in inf]))
    return dict(forecaster=(fcst or "persistence") + (":" + args[3] if len(args) > 3 else ""), policy=pol_name, perfect_h=L, gain=round(total, 2),
                cost=round(s("cost"), 0), curtail_MWh=round(s("curtail"), 0), co2_t=round(s("co2"), 0),
                reserve_short_MWh=round(s("reserve_short"), 0), thermal_MWh=round(s("thermal"), 0),
                import_MWh=round(s("imp"), 0))


if __name__ == "__main__":
    import sys
    jobs = [(f, p, 0) for f in ("", "b2p") for p in ("R1*", "RL-1")] + [("b2p", "RL-1", 24)]
    if len(sys.argv) > 1:                       # e.g. "wind,demand": B2' on these channels only
        jobs = [("b2p", p, 0, sys.argv[1]) for p in ("R1*", "RL-1")]
    with mp.get_context("spawn").Pool(5) as pool:
        res = pool.map(run, jobs)
    json.dump(res, open(f"runs/eval_b2p{('_' + sys.argv[1].replace(',', '_')) if len(sys.argv) > 1 else ''}.json", "w"), indent=1)
    for r in res:
        print(r)
