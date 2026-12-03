"""Is information worth anything in this environment? Per-decision best D from a candidate grid (upper bound of D-space)
vs perfect-foresight forecast (upper bound of any information)."""
import itertools, numpy as np
from arch import synth, rag, rl2, forecast as F
from arch.config import D_IDENTITY, E_CAP
from arch.env import IslandEnv, Schedule, rollout
data = synth.make_island(days=60, seed=1); corpus = synth.make_corpus(data, lead=36, seed=1)
C_t, recs_t = zip(*[rag.signals_at(corpus, h) for h in range(data.T)]); C_t = np.array(C_t)
points = rl2.decision_points(C_t, list(recs_t))
pol = lambda o: np.array([0.0, -1, 0, 1, -1])  # fixed mid policy: soc_target .5, rho 0, kappa .5, tau max, margin 0
soc_ref = np.full(data.T + 50, 0.5 * E_CAP)
grid = [dict(D_IDENTITY, beta_wind=bw, sigma_wind=sw, p_typhoon=pt, soc_floor=sf, w_absorb=wa, beta_demand=bd, soc_cap=sc)
        for bw, sw, pt, sf, wa, bd, sc in itertools.product([0.3, 1.0], [1, 3], [0, 0.3], [0, 0.5], [1, 3], [1.0, 1.15], [1.0, 0.6, 0.3])]
env = IslandEnv(data)
best_total = 0.0
for (t, ws, we) in points:
    L = min(we + 24, data.T - 26) - t
    env.schedule = Schedule([]); j0, _, _ = rollout(env, pol, t, L, soc_ref[t])
    best = max((rollout(IslandEnv(data, schedule=Schedule([(t, D, ws, we)])), pol, t, L, soc_ref[t])[0] - j0, i)
               for i, D in enumerate(grid))
    best_total += best[0]
    kinds = [e.kind for e in data.events if e.start <= we and e.start + e.duration >= ws]
    print(t, kinds, "best dJ=%.4f" % best[0], {k: v for k, v in grid[best[1]].items() if v != D_IDENTITY[k]})
print("sum best-in-grid dJ:", round(best_total, 4))
# perfect foresight upper bound: replace base forecast with truth
orig = F.base_forecast
def truth(d, t, rng=None):
    idx = np.minimum(np.arange(t, t + 24), d.T - 1)
    return {n: (getattr(d, n)[idx],) * 3 for n in ("wind", "pv", "demand")}
tot = 0.0
for (t, ws, we) in points:
    L = min(we + 24, data.T - 26) - t
    F.base_forecast = orig; env = IslandEnv(data); j0, _, _ = rollout(env, pol, t, L, soc_ref[t])
    F.base_forecast = truth; j1, _, _ = rollout(IslandEnv(data), pol, t, L, soc_ref[t]); tot += j1 - j0
F.base_forecast = orig
print("sum perfect-foresight dJ:", round(tot, 4))
