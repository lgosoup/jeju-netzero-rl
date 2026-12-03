"""U5 (v2): RL-2 learns M (what / when / how much) on top of the TRAINED residual RL-1, simulator v2.
- train decisions 2022 + 2023H1 (stratified minibatches by signal type), validation 2023H2, test 2024
- CMA-ES (diagonal), isolated counterfactual reward vs no intervention, parallel workers
- safety valve: final theta = best of {CMA best, CMA mean, theta_off (no information)} on validation
- test: B2 fixed rule / B3 global trust / Proposed / Placebo (Proposed fed time-shuffled C: confound check)
usage: python u5b_rl2.py [iters] [workers]"""
import sys, json, time, pathlib
import numpy as np
import cma
from arch import real, rl2_par as P
from arch.config import D_IDENTITY, D_BOUNDS, D_PARAMS, D_CHANNEL, CHANNELS, HORIZONS, N_CELLS
from arch.env import rl1_to_action
from arch.intervene import InterventionModel, IN_DIM, N_CH, S0

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 9
POP, BATCH, LAM = 16, 48, 0.0005
OUT = pathlib.Path("runs/u5v2"); OUT.mkdir(parents=True, exist_ok=True)
BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))


def rule_D(C, alpha=1.0):
    D = dict(D_IDENTITY)
    vals = C[:N_CELLS]
    for k in D_PARAMS:
        lo, hi, ident = D_BOUNDS[k]
        ch, mode = D_CHANNEL[k]
        i = CHANNELS.index(ch)
        s = float(np.sum(vals[i * len(HORIZONS):(i + 1) * len(HORIZONS)]))
        st = min(1.0, abs(s) / S0)
        tgt = None
        if mode == "signed" and s != 0:
            tgt = hi if s > 0 else lo
        elif (mode == "neg" and s < 0) or (mode == "pos" and s > 0) or (mode == "abs" and s != 0):
            tgt = hi if ident == lo else lo
        if tgt is not None:
            D[k] = ident + alpha * st * (tgt - ident)
    return D


def theta_off():
    th = np.zeros(InterventionModel.n_params())
    k = IN_DIM + 1
    th[:N_CH * k].reshape(N_CH, k)[:, -1] = -50.0
    return th


def group_of(t, records, active):
    ks = active[t]
    r = max((records[k] for k in ks), key=lambda r: r["intensity"])
    return r["channel"] + ("+" if r["direction"] > 0 else "-")


def eval_theta_on(pool, data, C, pts, soc_ref, J0, theta):
    decs, diag = P.decisions_for(InterventionModel(theta), data, C, pts, soc_ref)
    dJ, _ = P.isolated_dJ(pool, data, decs, soc_ref, J0)
    return dJ, diag


if __name__ == "__main__":
    t0 = time.time()
    data = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(data)
    P.export_sac("runs/u1v2/sac_residual.zip", OUT / "rl1_residual.npz")
    spec = ("npz", str(OUT / "rl1_residual.npz"), BEST.tolist(), 0.4)
    C, records, active = P.load_signals()
    all_tr = P.decision_points(C, records, active, (tr0, tr1 - 200))
    cut = int(np.searchsorted(data.index, np.datetime64("2023-07-01")))
    tr_pts = [p for p in all_tr if p[0] < cut]
    va_pts = [p for p in all_tr if p[0] >= cut]
    te_pts = P.decision_points(C, records, active, (te0, te1 - 200))
    print(f"decisions train={len(tr_pts)} val={len(va_pts)} test={len(te_pts)}", flush=True)
    soc_ref = P.soc_reference(data, spec, (0, data.T - 200), OUT / "soc_ref.npy")
    pool = P.Pool(spec, WORKERS)
    J0_tr = P.baseline_J(pool, data, tr_pts, soc_ref)
    J0_va = P.baseline_J(pool, data, va_pts, soc_ref)
    J0_te = P.baseline_J(pool, data, te_pts, soc_ref)
    print(f"baselines cached {time.time() - t0:.0f}s", flush=True)

    groups = {}
    for i, (t, _, _) in enumerate(tr_pts):
        groups.setdefault(group_of(t, records, active), []).append(i)
    rng = np.random.default_rng(0)
    es = cma.CMAEvolutionStrategy(np.zeros(InterventionModel.n_params()), 0.5,
                                  {"popsize": POP, "seed": 1, "verbose": -9, "CMA_diagonal": True})
    hist = []
    for it in range(ITERS):
        per = max(1, BATCH // len(groups))
        idx = np.array(sorted({j for g in groups.values() for j in rng.choice(g, min(per, len(g)), replace=False)}))
        pts = [tr_pts[i] for i in idx]
        cands = es.ask()
        all_decs, slices = [], []
        for th in cands:
            decs, diag = P.decisions_for(InterventionModel(th), data, C, pts, soc_ref)
            slices.append((len(all_decs), len(decs), float(np.mean([d["g"].sum() for d in diag]))))
            all_decs += decs
        jobs = [(t, P.seg_len(t, we, data.T), float(soc_ref[t]), [(t, D, ws, we)]) for (t, D, ws, we) in all_decs]
        Js = np.array([r[0] for r in pool.run(jobs)])
        fit = [-(float(np.mean(Js[s:s + n] - J0_tr[idx])) - LAM * gm) for (s, n, gm) in slices]
        es.tell(cands, fit)
        hist.append(dict(it=it, best=round(-min(fit), 4), mean=round(-float(np.mean(fit)), 4),
                         sec=round(time.time() - t0)))
        print(hist[-1], flush=True)

    # ---- safety valve on validation
    cand = {"cma_best": es.result.xbest, "cma_mean": es.mean, "off": theta_off()}
    val = {k: float(eval_theta_on(pool, data, C, va_pts, soc_ref, J0_va, th)[0].sum()) for k, th in cand.items()}
    chosen = max(val, key=val.get)
    theta = cand[chosen]
    np.save(OUT / "theta.npy", theta)
    print("validation", {k: round(v, 2) for k, v in val.items()}, "chosen", chosen, flush=True)

    # ---- test 2024
    res = {}
    def summarize(dJ):
        return dict(sum_dJ=round(float(dJ.sum()), 2), mean_dJ=round(float(dJ.mean()), 4),
                    pos_share=round(float(np.mean(dJ > 1e-6)), 3), neg_share=round(float(np.mean(dJ < -1e-6)), 3))
    for name, alpha in (("B2 fixed rule", 1.0), ("B3 global trust 0.5", 0.5)):
        decs = [(t, rule_D(C[t], alpha), ws, we) for (t, ws, we) in te_pts]
        res[name] = summarize(P.isolated_dJ(pool, data, decs, soc_ref, J0_te)[0])
    dJ, diag = eval_theta_on(pool, data, C, te_pts, soc_ref, J0_te, theta)
    res["Proposed M(x,C)"] = summarize(dJ)
    gates = np.array([d["a"] for d in diag])
    res["Proposed M(x,C)"]["mean_input_gate"] = {ch: round(float(gates[:, i * 3:(i + 1) * 3].max(1).mean()), 3)
                                                 for i, ch in enumerate(CHANNELS)}
    np.save(OUT / "test_dJ.npy", dJ)
    # placebo: same theta, C taken from a random other test decision (timing broken) -> gains should vanish
    perm = rng.permutation(len(te_pts))
    Cp = C.copy()
    for (t, _, _), j in zip(te_pts, perm):
        Cp[t] = C[te_pts[j][0]]
    dJp, _ = eval_theta_on(pool, data, Cp, te_pts, soc_ref, J0_te, theta)
    res["Placebo (shuffled C)"] = summarize(dJp)
    pool.close()
    out = dict(n=dict(train=len(tr_pts), val=len(va_pts), test=len(te_pts)), history=hist, validation=val,
               chosen=chosen, test=res, sec=round(time.time() - t0))
    json.dump(out, open(OUT / "results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
