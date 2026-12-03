"""Control for the oracle: how much 'best-of-grid' gain appears with NO information?
Same grid of fixed D, same window shapes, evaluated (a) at real signal decision times and (b) at random times
shifted by whole days (hour of day preserved). If (b) ~ (a), the oracle's value is selection on noise / generic
'intervention sometimes helps', not information.  usage: SIGNALS=_sonnet python u4c_control.py [workers]"""
import os, sys, json
import numpy as np
from arch import rl2_par as P
import u5c_bench as B
from u4_oracle import GRID, GRID_NAMES

if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    ev = B.Evaluator(workers)
    T = ev.data.T
    rng = np.random.default_rng(0)
    real_pts = ev.va + ev.te
    lo, hi = ev.va[0][0], ev.te[-1][0]
    rand_pts = []
    for (t, ws, we) in real_pts:
        sh = 24 * int(rng.integers((lo - t) // 24, (hi - t) // 24 + 1))
        rand_pts.append((t + sh, ws + sh, we + sh))
    out = {}
    for name, pts in (("signal_times", real_pts), ("random_times", rand_pts)):
        J0 = P.baseline_J(ev.pool, ev.data, pts, ev.soc_ref)
        jobs = [(t, P.seg_len(t, we, T), float(ev.soc_ref[t]), [(t, D, ws, we)]) for (t, ws, we) in pts for D in GRID]
        Js = np.array([r[0] for r in ev.pool.run(jobs)]).reshape(len(pts), len(GRID)) - J0[:, None]
        best = Js.max(1)
        out[name] = dict(n=len(pts), best_sum=round(float(best.sum()), 2), best_pos=round(float(np.mean(best > 1e-6)), 3),
                         per_knob={GRID_NAMES[j]: round(float(Js[:, j].sum()), 2) for j in range(len(GRID))})
        print(name, {k: out[name][k] for k in ("n", "best_sum", "best_pos")}, flush=True)
    ev.pool.close()
    a, b = out["signal_times"]["best_sum"], out["random_times"]["best_sum"]
    out["information_share_of_oracle"] = round((a - b) / a, 3) if a else None
    json.dump(out, open(f"runs/u4_control{B.SUF}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "random_times"}, indent=1)[:1500])
