"""U4: can information value pass through the D space on real data?
For 2024 decision points: (a) best D from a candidate grid per decision (upper bound of D space),
(b) perfect foresight inside the decision window only (upper bound of any event information).
usage: python u4_oracle.py [workers] [policy: r1b|sac]"""
import sys, json, itertools, pathlib
import numpy as np
from arch import real, forecast as F
from arch import rl2_par as P
from arch.config import D_IDENTITY, CHANNELS, N_CELLS
from arch.env import rl1_to_action, Schedule, rollout

WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
POL = sys.argv[2] if len(sys.argv) > 2 else "r1b"
OUT = pathlib.Path("runs/u4"); OUT.mkdir(parents=True, exist_ok=True)

# v2: one-at-a-time knob probes + scenario combos (surplus / shortage / typhoon)
PROBES = {"beta_wind": [0.5, 1.15], "sigma_wind": [2.5], "beta_demand": [0.9, 1.1], "p_typhoon": [0.3],
          "soc_floor": [0.25, 0.5], "soc_cap": [0.6, 0.3], "w_absorb": [3.0], "res_add": [60.0, 150.0]}
GRID = [dict(D_IDENTITY, **{k: v}) for k, vs in PROBES.items() for v in vs]
GRID += [dict(D_IDENTITY, soc_cap=0.4, w_absorb=3.0),
         dict(D_IDENTITY, soc_floor=0.4, res_add=100.0, beta_demand=1.1),
         dict(D_IDENTITY, beta_wind=0.5, p_typhoon=0.3, res_add=100.0, soc_floor=0.3)]
GRID_NAMES = [f"{k}={v}" for k, vs in PROBES.items() for v in vs] + ["combo_surplus", "combo_shortage", "combo_typhoon"]


def _oracle_job(job):
    """perfect foresight of wind/pv/demand inside [ws, we], base forecast elsewhere"""
    t, length, soc0, ws, we = job
    d = P._W["data"]
    orig = F.base_forecast

    def fc(data, tt, hours=24):
        out = orig(data, tt, hours)
        idx = np.arange(tt, tt + hours)
        m = (idx >= ws) & (idx <= we)
        j = np.minimum(idx, data.T - 1)
        for n in ("wind", "pv", "demand"):
            true = getattr(data, n)[j]
            out[n] = tuple(np.where(m, true, q) for q in out[n])
        return out
    F.base_forecast = fc
    try:
        env = P._W["env"]
        env.schedule = Schedule([])
        J, _, _ = rollout(env, P._W["policy"], t, length, soc0)
    finally:
        F.base_forecast = orig
    return J


if __name__ == "__main__":
    data = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(data)
    spec = ("npz", "runs/u5/rl1_policy.npz") if POL == "sac" else \
        ("fixed", rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.3, tau=0.0, hvdc_margin=0.0)).tolist())
    C, records, active = P.load_signals()
    pts = P.decision_points(C, records, active, (te0, te1 - 200))
    soc_ref = P.soc_reference(data, spec, (0, data.T - 200), OUT / f"soc_ref_v2_{POL}.npy")
    pool = P.Pool(spec, WORKERS)
    J0 = P.baseline_J(pool, data, pts, soc_ref)
    jobs = [(t, P.seg_len(t, we, data.T), float(soc_ref[t]), [(t, D, ws, we)]) for (t, ws, we) in pts for D in GRID]
    Js = np.array([r[0] for r in pool.run(jobs)]).reshape(len(pts), len(GRID))
    best = Js.max(1) - J0
    orc = np.array(pool.pool.map(_oracle_job, [(t, P.seg_len(t, we, data.T), float(soc_ref[t]), ws, we)
                                                for (t, ws, we) in pts])) - J0
    pool.close()
    chans = [sorted({records[k]["channel"] + ("+" if records[k]["direction"] > 0 else "-") for k in active[t]})
             for (t, _, _) in pts]
    rng = np.random.default_rng(0)

    def ci(x):
        if len(x) == 0:
            return [0.0, 0.0]
        bs = [rng.choice(x, len(x)).sum() for _ in range(1000)]
        return [round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]
    by = {}
    for ch in sorted({c for cs in chans for c in cs}):
        m = np.array([ch in c for c in chans])
        by[ch] = dict(n=int(m.sum()), grid_best=round(float(best[m].sum()), 2), grid_best_ci=ci(best[m]),
                      foresight=round(float(orc[m].sum()), 2), foresight_ci=ci(orc[m]))
    knob = {GRID_NAMES[j]: dict(sum=round(float((Js[:, j] - J0).sum()), 2),
                                pos_share=round(float(np.mean(Js[:, j] - J0 > 1e-6)), 3),
                                neg_share=round(float(np.mean(Js[:, j] - J0 < -1e-6)), 3)) for j in range(len(GRID))}
    res = dict(n=len(pts), grid_best_sum=round(float(best.sum()), 2), foresight_sum=round(float(orc.sum()), 2),
               share_captured=round(float(best.sum() / max(orc.sum(), 1e-9)), 3),
               decisions_with_positive_best=round(float(np.mean(best > 1e-6)), 3), by_channel=by, knob_probes=knob)
    json.dump(res, open(OUT / f"oracle_v2_{POL}.json", "w"), indent=1)
    np.save(OUT / f"best_{POL}.npy", best); np.save(OUT / f"foresight_{POL}.npy", orc)
    print(json.dumps(res, indent=1))
