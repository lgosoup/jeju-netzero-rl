"""Diagnosis after the RL-2 benchmark (all methods failed to generalize to validation):
does ANY simple, fixed (signal type -> knob value) rule help consistently on train / val / test?
Rule r = (channel-direction cd, knob k, value v): at a decision whose active records include cd, set D[k] = v
(others identity). Isolated counterfactual dJ vs no intervention, same RL-1, same cached baselines.
usage: SIGNALS=_sonnet python u5d_rules.py [workers]"""
import os, sys, json, pathlib
import numpy as np
from arch import rl2_par as P
from arch.config import D_IDENTITY
import u5c_bench as B

PROBES = {"beta_wind": [0.7, 1.15], "sigma_wind": [2.0], "beta_demand": [0.95, 1.05], "p_typhoon": [0.2],
          "soc_floor": [0.3], "soc_cap": [0.6], "w_absorb": [2.0], "res_add": [50.0]}
CDS = ["wind+", "wind-", "pv+", "pv-", "demand+", "demand-", "grid+", "grid-"]

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    ev = B.Evaluator(workers)
    R, A = ev.R, ev.A

    def cds_at(t):
        return {R[k]["channel"] + ("+" if R[k]["direction"] > 0 else "-") for k in A[t]}

    splits = {"tr": ev.tr, "va": ev.va, "te": ev.te}
    jobs, meta = [], []
    for cd in CDS:
        for k, vs in PROBES.items():
            for v in vs:
                D = dict(D_IDENTITY, **{k: v})
                for sp, pts in splits.items():
                    for i, (t, ws, we) in enumerate(pts):
                        if cd in cds_at(t):
                            jobs.append((t, P.seg_len(t, we, ev.data.T), float(ev.soc_ref[t]), [(t, D, ws, we)]))
                            meta.append((cd, k, v, sp, i))
    print("rollouts", len(jobs), flush=True)
    Js = [r[0] for r in ev.pool.run(jobs)]
    ev.pool.close()
    agg = {}
    for (cd, k, v, sp, i), J in zip(meta, Js):
        key = f"{cd} | {k}={v}"
        a = agg.setdefault(key, {s: [] for s in splits})
        a[sp].append(J - ev.J0[sp][i])
    rows = []
    for key, a in agg.items():
        row = dict(rule=key)
        for sp in splits:
            x = np.array(a[sp]) if a[sp] else np.zeros(1)
            row[f"{sp}_n"] = len(a[sp]); row[f"{sp}_sum"] = round(float(x.sum()), 3)
            row[f"{sp}_pos"] = round(float(np.mean(x > 1e-6)), 2)
        row["consistent"] = all(row[f"{sp}_sum"] > 0 for sp in splits)
        rows.append(row)
    rows.sort(key=lambda r: -(r["tr_sum"] + r["va_sum"]))
    out = pathlib.Path(f"runs/diag_rules{B.SUF}.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1)
    print("consistent (positive on train, val AND test):")
    for r in rows:
        if r["consistent"]:
            print(f"  {r['rule']:32s} tr {r['tr_sum']:8.2f} ({r['tr_n']})  va {r['va_sum']:8.2f} ({r['va_n']})  te {r['te_sum']:8.2f} ({r['te_n']})")
    print("top by train+val:")
    for r in rows[:12]:
        print(f"  {r['rule']:32s} tr {r['tr_sum']:8.2f}  va {r['va_sum']:8.2f}  te {r['te_sum']:8.2f}")
