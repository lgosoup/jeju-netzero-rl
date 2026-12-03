"""RL-2: learn M (what / when / how much) by counterfactual reward + CEM policy search."""
import numpy as np
from . import forecast as F
from .config import H, E_CAP, D_IDENTITY, N_CELLS
from .env import IslandEnv, Schedule, rollout
from .intervene import InterventionModel


def m_state(data, t, soc):
    """M's x: uses the UNCORRECTED forecast (no D -> x -> D loop)."""
    hod = t % 24
    s = F.surplus_summary(F.base_forecast(data, t))
    return np.concatenate([[soc / E_CAP, np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], s])


def decision_points(C_t: np.ndarray, recs_t: list):
    """Decision when the validated signal set changes and is non-empty. Window = union of record windows."""
    out, prev = [], None
    for t in range(len(C_t)):
        key = tuple(sorted(r["doc_id"] for r in recs_t[t]))
        if key != prev and np.any(C_t[t][:N_CELLS]):
            onsets = [t + r["onset_h"] for r in recs_t[t]]
            ends = [t + r["onset_h"] + r["duration_h"] for r in recs_t[t]]
            out.append((t, max(t, min(onsets)), max(ends)))
        prev = key
    return out


def build_schedule(model, data, C_t, points, soc_at):
    decs, diag = [], []
    for (t, ws, we) in points:
        D, a, g = model(m_state(data, t, soc_at(t)), C_t[t])
        decs.append((t, D, ws, we))
        diag.append(dict(t=t, D=D, a=a, g=g))
    return Schedule(decs), diag


def counterfactual(data, policy, sched: Schedule, points, soc_ref, tail=24):
    """dJ_i = J(D_i) - J(D_prev) on the same data/seed, from the same starting SoC. Requires exogeneity."""
    env = IslandEnv(data)
    dJ = []
    for i, (t, ws, we) in enumerate(points):
        length = min(we + tail, data.T - H - 2) - t
        if length <= 0:
            dJ.append(0.0)
            continue
        prev = Schedule(sched.decisions[:i])          # baseline = previously active D (identity if none)
        cur = Schedule(sched.decisions[:i + 1])
        env.schedule = cur
        j1, _, _ = rollout(env, policy, t, length, soc_ref[t])
        env.schedule = prev
        j0, _, _ = rollout(env, policy, t, length, soc_ref[t])
        dJ.append(j1 - j0)
    return np.array(dJ)


def evaluate_theta(theta, data, policy, C_t, points, soc_ref, lam=0.01):
    model = InterventionModel(theta)
    sched, diag = build_schedule(model, data, C_t, points, lambda t: soc_ref[t])
    dJ = counterfactual(data, policy, sched, points, soc_ref)
    gate_cost = sum(float(np.sum(d["g"])) for d in diag)
    return float(np.sum(dJ)) - lam * gate_cost, dJ, diag


def cem(data, policy, C_t, points, soc_ref, iters=2, pop=6, elite=2, sigma=0.5, seed=0, log=print):
    rng = np.random.default_rng(seed)
    n = InterventionModel.n_params()
    mu, sd = np.zeros(n), np.full(n, sigma)
    best = (-np.inf, None)
    for it in range(iters):
        thetas = mu + sd * rng.standard_normal((pop, n))
        scores = [evaluate_theta(th, data, policy, C_t, points, soc_ref)[0] for th in thetas]
        order = np.argsort(scores)[::-1][:elite]
        mu, sd = thetas[order].mean(0), thetas[order].std(0) + 0.05
        if scores[order[0]] > best[0]:
            best = (scores[order[0]], thetas[order[0]])
        log(f"  CEM iter {it}: best={max(scores):.4f} mean={np.mean(scores):.4f}")
    return best
