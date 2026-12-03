"""Value-of-information curve: forecast = base + alpha * (truth - base) on leads 0..L-1, alpha in {0,.25,.5,.75,1}.
Linear -> partial forecast improvements pay proportionally; convex/threshold -> only near-perfect info pays.
Full-year 2024, residual RL-1, current simulator, persistence base."""
import json, multiprocessing as mp, numpy as np

def run(args):
    alpha, L = args
    import os; os.environ["FORECASTER"] = ""
    from arch import real, forecast as F, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from arch.config import E_CAP
    d = real.load(); (_, _), (te0, te1) = real.split_hours(d)
    BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    orig = F.base_forecast
    def fc(data, t, hours=24):
        out = orig(data, t, hours)
        idx = np.minimum(np.arange(t, t + hours), data.T - 1)
        m = (np.arange(hours) < L) * alpha
        for n in ("wind", "pv", "demand"):
            tr = getattr(data, n)[idx]
            out[n] = tuple(q + m * (tr - out[n][1]) for q in out[n])     # shift the whole band toward truth
        return out
    F.base_forecast = fc
    pol = P.NumpyPolicy("runs/u5v2/rl1_residual.npz")
    env = IslandEnv(d, mode="mpc", base_action=BEST, res_scale=0.4)
    total, inf, _ = rollout(env, lambda o: pol(o), te0, te1 - te0 - 80, 0.5 * E_CAP)
    return dict(alpha=alpha, L=L, gain=round(total, 2),
                reserve_short=round(float(np.sum([i["reserve_short"] for i in inf])), 0),
                curtail=round(float(np.sum([i["curtail"] for i in inf])), 0))

if __name__ == "__main__":
    jobs = [(a, 6) for a in (0.25, 0.5, 0.75, 0.9)] + [(a, 24) for a in (0.5,)]
    with mp.get_context("spawn").Pool(5) as p:
        res = p.map(run, jobs)
    json.dump(res, open("runs/info_curve.json", "w"), indent=1)
    for r in res: print(r)
    print("reference: alpha=0 gain 495.55, alpha=1 (L=6) 1073.32")
