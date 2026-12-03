"""Signal reliability on real data: hit rate vs chance (same-shape record at a random time, hour of day preserved).
Reports decision-level lift (record x decision pairs) and record-level lift (each record once).
usage: SIGNALS=_sonnet python signal_lift.py [tag]  -> runs/signal_reliability{suffix}{tag}.txt"""
import os, sys, collections
import numpy as np
from arch import real, rl2_par as P, feedback as FB

suffix = os.environ.get("SIGNALS", ""); tag = sys.argv[1] if len(sys.argv) > 1 else ""
d = real.load(); C, R, A = P.load_signals()
pts = P.decision_points(C, R, A, (0, d.T - 300))
rng = np.random.default_rng(0)
NSHIFT = 10
hit, base, rhit, rbase = (collections.defaultdict(list) for _ in range(4))
seen = set()
for (t, ws, we) in pts:
    for k in A[t]:
        r = R[k]
        ok = FB.realized_real(d, r, t, ws, we)
        if ok is None:
            continue
        key = r["channel"] + ("+" if r["direction"] > 0 else "-")
        oks = []
        for _ in range(NSHIFT):                       # several random shifts -> stable chance estimate
            sh = FB.chance_shift(rng, t, d.T - 400)
            o2 = FB.realized_real(d, FB.shifted(r, sh), t + sh, ws + sh, we + sh)
            if o2 is not None:
                oks.append(o2)
        hit[key].append(ok)
        base[key] += oks
        if k not in seen:
            seen.add(k); rhit[key].append(ok); rbase[key] += oks
f = lambda h, b: np.mean(h) / max(np.mean(b), 1e-9) if b else float("nan")
lines = [f"{k:8s} hit {np.mean(hit[k]):.2f}  chance {np.mean(base[k]):.2f}  lift {f(hit[k], base[k]):.2f}  n={len(hit[k])}"
         f"   | record-level lift {f(rhit[k], rbase[k]):.2f} n={len(rhit[k])}" for k in sorted(hit)]
open(f"runs/signal_reliability{suffix}{tag}.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
