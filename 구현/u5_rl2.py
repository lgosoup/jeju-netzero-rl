"""U5: RL-2 (learn M = what / when / how much) by isolated counterfactual reward + CMA-ES, parallel.
Train decisions: 2022-2023. Evaluate on 2024 decisions: B0 / B2 fixed rule / B3 global trust / Proposed.
usage: python u5_rl2.py [iters] [workers] [policy: r1b|sac]"""
import sys, json, time, pathlib
import numpy as np
import cma
from arch import real
from arch.config import D_IDENTITY, D_BOUNDS, D_PARAMS, D_CHANNEL, CHANNELS, HORIZONS, N_CELLS
from arch.env import rl1_to_action
from arch import rl2_par as P
from arch.intervene import InterventionModel

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
POL = sys.argv[3] if len(sys.argv) > 3 else "r1b"
POP, BATCH = 16, 48
LAM = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0005   # gate cost; must be small vs per-decision dJ (~1e-2)
OUT = pathlib.Path("runs/u5"); OUT.mkdir(parents=True, exist_ok=True)


def rule_D(C, alpha=1.0):
    """B2 (alpha=1) fixed C->D rule; B3 = global trust alpha."""
    D = dict(D_IDENTITY)
    vals = C[:N_CELLS]
    for k in D_PARAMS:
        lo, hi, ident = D_BOUNDS[k]
        ch, mode = D_CHANNEL[k]
        i = CHANNELS.index(ch)
        s = float(np.sum(vals[i * len(HORIZONS):(i + 1) * len(HORIZONS)]))
        st = min(1.0, abs(s))
        tgt = None
        if mode == "signed" and s != 0:
            tgt = hi if s > 0 else lo
        elif (mode == "neg" and s < 0) or (mode == "pos" and s > 0) or (mode == "abs" and s != 0):
            tgt = hi if ident == lo else lo
        if tgt is not None:
            D[k] = ident + alpha * st * (tgt - ident)
    return D


if __name__ == "__main__":
    t0 = time.time()
    data = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(data)
    if POL == "sac":
        P.export_sac("runs/u1/sac_mpc.zip", OUT / "rl1_policy.npz")
        spec = ("npz", str(OUT / "rl1_policy.npz"))
    else:
        spec = ("fixed", rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.3, tau=0.0, hvdc_margin=0.0)).tolist())
    C, records, active = P.load_signals()
    tr_pts = P.decision_points(C, records, active, (tr0, tr1 - 200))
    te_pts = P.decision_points(C, records, active, (te0, te1 - 200))
    print(f"decisions train={len(tr_pts)} test={len(te_pts)}", flush=True)
    soc_ref = P.soc_reference(data, spec, (0, data.T - 200), OUT / f"soc_ref_{POL}.npy")
    print(f"soc ref ready {time.time() - t0:.0f}s", flush=True)

    pool = P.Pool(spec, WORKERS)
    J0_tr = P.baseline_J(pool, data, tr_pts, soc_ref)
    J0_te = P.baseline_J(pool, data, te_pts, soc_ref)
    print(f"baselines cached {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(0)
    es = cma.CMAEvolutionStrategy(np.zeros(InterventionModel.n_params()), 0.5,
                                  {"popsize": POP, "seed": 1, "verbose": -9, "CMA_diagonal": True})
    hist = []
    for it in range(ITERS):
        idx = rng.choice(len(tr_pts), size=min(BATCH, len(tr_pts)), replace=False)
        pts = [tr_pts[i] for i in idx]
        cands = es.ask()
        all_decs, slices = [], []
        for th in cands:
            decs, diag = P.decisions_for(InterventionModel(th), data, C, pts, soc_ref)
            slices.append((len(all_decs), len(decs), float(np.mean([d["g"].sum() for d in diag]))))
            all_decs += decs
        jobs = [(t, P.seg_len(t, we, data.T), float(soc_ref[t]), [(t, D, ws, we)]) for (t, D, ws, we) in all_decs]
        Js = np.array([r[0] for r in pool.run(jobs)])
        fit = []
        for (s, n, gmean) in slices:
            dJ = Js[s:s + n] - J0_tr[idx]
            fit.append(-(float(np.mean(dJ)) - LAM * gmean))
        es.tell(cands, fit)
        hist.append(dict(it=it, best=-min(fit), mean=-float(np.mean(fit)), sec=round(time.time() - t0)))
        print(hist[-1], flush=True)
    theta = es.result.xbest
    np.save(OUT / f"theta_{POL}_lam{LAM}.npy", theta)

    # ---- evaluation on 2024 decisions (isolated counterfactual, vs no intervention)
    res = {}
    for name, fn in [("B2 fixed rule", lambda c, x: rule_D(c, 1.0)),
                     ("B3 global trust 0.5", lambda c, x: rule_D(c, 0.5)),
                     ("Proposed M(x,C)", None)]:
        if fn is None:
            decs, diag = P.decisions_for(InterventionModel(theta), data, C, te_pts, soc_ref)
        else:
            decs = [(t, fn(C[t], None), ws, we) for (t, ws, we) in te_pts]
        dJ, raw = P.isolated_dJ(pool, data, decs, soc_ref, J0_te)
        res[name] = dict(sum_dJ=round(float(dJ.sum()), 2), mean_dJ=round(float(dJ.mean()), 4),
                         pos_share=round(float(np.mean(dJ > 1e-6)), 3), neg_share=round(float(np.mean(dJ < -1e-6)), 3))
        if fn is None:
            np.save(OUT / f"test_dJ_{POL}_lam{LAM}.npy", dJ)
            gates = np.array([d["a"] for d in diag])
            res[name]["mean_input_gate_by_channel"] = {ch: round(float(gates[:, i * 3:(i + 1) * 3].mean()), 3)
                                                       for i, ch in enumerate(CHANNELS)}
    pool.close()
    out = dict(policy=POL, n_train=len(tr_pts), n_test=len(te_pts), history=hist, test=res, sec=round(time.time() - t0))
    json.dump(out, open(OUT / f"results_{POL}_lam{LAM}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
