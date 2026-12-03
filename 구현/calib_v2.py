"""Calibration check of simulator v2 against verified KPX figures (설계/14): full-year rollouts with the fixed MPC
policy (R1b), one process per year. Targets: wind curtailment 104/117/51 times, 25.6/26.2/9.4 GWh (2022/23/24);
HVDC share ~30% (2024), thermal ~49% (2024); reserve shortfall 1-5% of hours."""
import json, multiprocessing as mp
import numpy as np


def run_year(year):
    from arch import real
    from arch.env import IslandEnv, rollout, rl1_to_action
    d = real.load()
    idx = np.where(d.index.year == year)[0]
    t0, L = int(idx[0]), int(min(len(idx), d.T - 80 - idx[0]))
    act = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.3, tau=0.0, hvdc_margin=0.0))
    _, inf, _ = rollout(IslandEnv(d, mode="mpc"), lambda o: act, t0, L, 200.0)
    curt = np.array([i["curtail"] for i in inf])
    n = (len(curt) // 24) * 24
    days = curt[:n].reshape(-1, 24).sum(1) > 1e-6
    dem = d.demand[t0:t0 + L].sum()
    must = 250.0 * L
    thermal = sum(i["thermal"] for i in inf) + must
    imp = sum(i["imp"] for i in inf)
    return dict(year=year, curtail_GWh=round(curt.sum() / 1e3, 2), curtail_hours=int((curt > 1e-6).sum()),
                curtail_days=int(days.sum()), thermal_share=round(thermal / dem, 3), import_share=round(imp / dem, 3),
                renew_share=round(float((d.wind[t0:t0 + L] + d.pv[t0:t0 + L]).sum() - curt.sum()) / dem, 3),
                reserve_short_hours_pct=round(100 * np.mean([i["reserve_short"] > 1e-6 for i in inf]), 2),
                unserved_MWh=round(sum(i["unserved"] for i in inf), 1),
                diesel_like_hours_pct=None)


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(3) as p:
        res = p.map(run_year, [2022, 2023, 2024])
    print(json.dumps(res, indent=1))
    json.dump(res, open("runs/calib_v2.json", "w"), indent=1)
