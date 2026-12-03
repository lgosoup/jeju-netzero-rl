"""PV paradox check: does PERFECT PV information (median = truth at every lead, band unchanged or zero-width) also
worsen operations? If yes, the simulator/MPC structure (not the forecaster) is what penalizes better PV forecasts."""
import os, numpy as np, multiprocessing as mp
def run(arg):
    ch, mode = arg
    os.environ["FORECASTER"] = ""
    from arch import real, forecast as F
    from arch.env import IslandEnv, rollout, rl1_to_action
    d = real.load(); (_, _), (te0, _) = real.split_hours(d)
    orig = F.base_forecast
    if ch:
        def fc(data, t, hours=24):
            out = orig(data, t, hours); idx = np.minimum(np.arange(t, t + hours), data.T - 1); tr = getattr(data, ch)[idx]
            lo, med, hi = out[ch]
            out[ch] = (tr - (med - lo), tr, tr + (hi - med)) if mode == "keepband" else (tr, tr, tr)
            return out
        F.base_forecast = fc
    act = rl1_to_action(dict(soc_value=0.0, rho=0.2, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    _, inf, _ = rollout(IslandEnv(d, mode="mpc"), lambda o: act, te0 + 24 * 90, 24 * 60, 200.0)
    s = lambda k: round(float(np.sum([i[k] for i in inf])), 1)
    return dict(case=f"{ch or 'none'}:{mode}", cost=s("cost"), thermal=s("thermal"), imp=s("imp"),
                reserve_short=s("reserve_short"), curtail=s("curtail"))
if __name__ == "__main__":
    jobs = [("", ""), ("pv", "keepband"), ("pv", "exact"), ("wind", "keepband"), ("demand", "keepband")]
    with mp.get_context("spawn").Pool(5) as p:
        for r in p.map(run, jobs): print(r)
