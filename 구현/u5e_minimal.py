"""설계/21 M3: minimal intervention model, static first, then state-conditioned (user's neuro-symbolic idea).
Small-amplitude, direction-specific levers matched to what the signals can support (19c):
  demand+ : beta_demand = 1 + 0.03 * g_d+ * s      demand- : beta_demand = 1 - 0.03 * g_d- * s
  grid-   : res_add = 60 MW * g_r * s              wind+   : beta_wind = 1 + 0.05 * g_w * s
  s = signal strength in [0,1] (sum |C| of the channel / S0, capped), only when the forecast net surplus inside the
  window comes within +-120 MW of the boundary (otherwise identity). Gains g in [0,1] (static) or
  g(x) = sigmoid(w.x + b) (state-conditioned). Learnable sign is NOT needed: each lever is one-directional by design.
Static: coordinate search over gains on the full training set -> validation picks -> test. Then state-conditioned
via CMA-ES (diag) on the full training set with validation selection and the 'off' safety valve.
usage: SIGNALS=_sonnet_fw python u5e_minimal.py [workers] [cma_iters]"""
import os, sys, json, time, pathlib
import numpy as np
from arch import rl2_par as P, forecast as F, system as S
from arch.config import D_IDENTITY, CHANNELS, HORIZONS, N_CELLS, H_OUT
from arch.intervene import S0
from arch.rl2 import m_state
import u5c_bench as B

LEVERS = ("d+", "d-", "r", "w")
BAND = 120.0


def strengths(C):
    v = C[:N_CELLS]
    out = {}
    for ch in CHANNELS:
        i = CHANNELS.index(ch)
        s = float(np.sum(v[i * len(HORIZONS):(i + 1) * len(HORIZONS)]))
        out[ch] = (min(1.0, max(s, 0) / S0), min(1.0, max(-s, 0) / S0))     # (positive part, negative part)
    return out


def near_boundary(data, t, ws, we):
    fc = F.base_forecast(data, t, H_OUT)
    a, b = max(ws - t, 0), min(we - t + 1, H_OUT)
    if b <= a:
        return False
    sur = fc["wind"][1][a:b] + fc["pv"][1][a:b] + S.MUST_RUN - fc["demand"][1][a:b]
    imp = getattr(data, "imp_cap", None)
    margin = sur if imp is None else np.minimum(np.abs(sur), np.abs(sur + imp[t + a:t + b]))
    return bool(np.min(np.abs(margin)) <= BAND)


def make_D(g, s):
    D = dict(D_IDENTITY)
    D["beta_demand"] = 1 + 0.03 * g["d+"] * s["demand"][0] - 0.03 * g["d-"] * s["demand"][1]
    D["res_add"] = 60.0 * g["r"] * s["grid"][1]
    D["beta_wind"] = 1 + 0.05 * g["w"] * s["wind"][0]
    return D


class Gains:
    """static: theta = 4 logits; state-conditioned: theta = 4 x (6+1)"""
    def __init__(self, theta, state=False):
        self.th, self.state = np.asarray(theta, float), state

    def __call__(self, x):
        if not self.state:
            z = self.th
        else:
            W = self.th.reshape(4, 7)
            z = W @ np.concatenate([x, [1.0]])
        return dict(zip(LEVERS, 1 / (1 + np.exp(-np.clip(z, -30, 30)))))


def decisions(ev, gains, pts):
    out = []
    for (t, ws, we) in pts:
        if not near_boundary(ev.data, t, ws, we):
            out.append((t, dict(D_IDENTITY), ws, we)); continue
        g = gains(m_state(ev.data, t, ev.soc_ref[t]))
        out.append((t, make_D(g, strengths(ev.C[t])), ws, we))
    return out


def dJ(ev, gains, split):
    pts = getattr(ev, split)
    d = decisions(ev, gains, pts)
    act = [i for i, (t, D, ws, we) in enumerate(d) if D != D_IDENTITY]
    res = np.zeros(len(pts))
    if act:
        jobs = [(d[i][0], P.seg_len(d[i][0], d[i][3], ev.data.T), float(ev.soc_ref[d[i][0]]), [d[i]]) for i in act]
        Js = np.array([r[0] for r in ev.pool.run(jobs)])
        res[act] = Js - ev.J0[split][act]
        ev.used += len(jobs)
    return res


def summ(x):
    return dict(sum=round(float(x.sum()), 3), pos=round(float(np.mean(x > 1e-6)), 3),
                neg=round(float(np.mean(x < -1e-6)), 3), n_act=int(np.sum(np.abs(x) > 1e-9)))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    t0 = time.time()
    ev = B.Evaluator(workers)
    out = {"n": dict(tr=len(ev.tr), va=len(ev.va), te=len(ev.te))}
    # ---- static: coordinate search, each lever alone (levers act on mostly disjoint decisions)
    LOGIT = {0.0: -30.0, 0.25: -1.1, 0.5: 0.0, 1.0: 30.0}
    static = {}
    for lv_i, lv in enumerate(LEVERS):
        rows = []
        for gval, lg in LOGIT.items():
            th = np.full(4, -30.0); th[lv_i] = lg
            r = {sp: summ(dJ(ev, Gains(th), sp)) for sp in ("tr", "va")}
            rows.append(dict(g=gval, **{f"{sp}_{k}": v for sp in r for k, v in r[sp].items()}))
            print(lv, rows[-1], flush=True)
        static[lv] = rows
    # choose per lever by TRAIN, confirm on VAL (keep lever only if val sum > 0)
    chosen = {}
    for lv in LEVERS:
        best = max(static[lv], key=lambda r: r["tr_sum"])
        chosen[lv] = best["g"] if (best["g"] > 0 and best["va_sum"] > 0) else 0.0
    th_static = np.array([LOGIT[chosen[lv]] for lv in LEVERS])
    out["static"] = dict(by_lever=static, chosen=chosen,
                         test=summ(dJ(ev, Gains(th_static), "te")), val=summ(dJ(ev, Gains(th_static), "va")))
    print("STATIC", out["static"]["chosen"], out["static"]["val"], out["static"]["test"], flush=True)
    # ---- state-conditioned (user's neuro-symbolic): CMA-ES on full train, val selection + safety valve
    import cma
    th0 = np.zeros((4, 7)); th0[:, -1] = th_static.clip(-5, 5)
    es = cma.CMAEvolutionStrategy(th0.ravel(), 0.5, {"popsize": 8, "seed": 1, "verbose": -9, "CMA_diagonal": True})
    best_val, best_th, curve = out["static"]["val"]["sum"], None, []
    for it in range(iters):
        cands = es.ask()
        fit = [-float(dJ(ev, Gains(c, state=True), "tr").sum()) for c in cands]
        es.tell(cands, fit)
        v = float(dJ(ev, Gains(es.mean, state=True), "va").sum())
        curve.append(dict(it=it, train_best=round(-min(fit), 3), val=round(v, 3)))
        print("SC", curve[-1], flush=True)
        if v > best_val:
            best_val, best_th = v, np.array(es.mean)
    if best_th is not None:
        out["state_conditioned"] = dict(curve=curve, chosen="learned", val=round(best_val, 3),
                                        test=summ(dJ(ev, Gains(best_th, state=True), "te")))
        np.save(f"runs/minimal_sc{B.SUF}.npy", best_th)
    else:
        out["state_conditioned"] = dict(curve=curve, chosen="static (no val improvement)", test=out["static"]["test"])
    ev.pool.close()
    out["sec"] = round(time.time() - t0)
    json.dump(out, open(f"runs/minimal{B.SUF}.json", "w", encoding="utf-8"), indent=1)
    print("RESULT", json.dumps({k: out[k] for k in ("n",)}), "static", out["static"]["test"],
          "sc", out["state_conditioned"]["test"])
