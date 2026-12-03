"""Track-2 step 1: does ANY planning quantile make the B2' PV forecast pay? (설계/27 PV diagnosis)
Grid over (w_pv in {0,1}) x (kap_pv in {0, .25, .5, 1, 1.5, 2}); wind/demand fixed at B2' (w=1), kap 1.
Evaluated on 2023H2 (16 x 10-day segments, B2' out-of-sample). 2024 is NOT touched (final test only).
Policy = residual RL-1 (fixed). Output runs/arb/pv_quantile.json"""
import json, multiprocessing as mp, numpy as np
import arb_exp as E

if __name__ == "__main__":
    from arch import real
    d = real.load(b2p=False); ix = d.index
    a = int(np.searchsorted(ix, np.datetime64("2023-07-01"))); b = int(np.searchsorted(ix, np.datetime64("2023-12-28")))
    segs = [(s, 240) for s in range(a, b - 240, 240)]
    grid = [(w, k) for w in (0.0, 1.0) for k in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)]
    with mp.get_context("spawn").Pool(12, initializer=E._init) as pool:
        res = pool.map(E._eval, [(E.const_theta([1, w, 1], [1, k, 1]), "full", segs) for w, k in grid])
        ref = pool.map(E._eval, [(E.const_theta([0, 0, 0]), "full", segs)])[0]
    out = [dict(w_pv=w, kap_pv=k, gain=round(r[0], 2), **{kk: round(v) for kk, v in r[1].items()}) for (w, k), r in zip(grid, res)]
    out.append(dict(w_pv="all persistence", kap_pv=1, gain=round(ref[0], 2), **{kk: round(v) for kk, v in ref[1].items()}))
    json.dump(out, open("runs/arb/pv_quantile.json", "w"), indent=1)
    for r in out: print(r)
