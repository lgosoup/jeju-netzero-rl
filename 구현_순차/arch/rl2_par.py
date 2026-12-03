"""RL-2 on real data, parallel. Counterfactual segment rollouts run in a worker pool (one env per process, no torch).

Decision points come from the as-of signal stream (data/processed/C.npy + signals.json): a decision is made when
the set of active records changes, at most once per MIN_GAP hours. Training uses the *isolated* counterfactual
(decision i alone vs no intervention) so the baseline rollouts can be cached; final evaluation can use the
sequential form (vs previously active D)."""
import json, pathlib, multiprocessing as mp
import numpy as np
from . import real
from .config import H_OUT, E_CAP, N_CELLS, D_IDENTITY
from .env import IslandEnv, Schedule, rollout
from .intervene import InterventionModel
from .rl2 import m_state

ROOT = pathlib.Path(__file__).resolve().parents[1]
MIN_GAP = 6
TAIL = 24
MAX_SEG = 96

_W = {}


# ---------------- RL-1 policy as numpy (exported from SB3 SAC actor) ----------------
def export_sac(model_path, out_path):
    from stable_baselines3 import SAC
    sd = SAC.load(model_path, device="cpu").actor.state_dict()
    np.savez(out_path, **{k: v.numpy() for k, v in sd.items()})


class NumpyPolicy:
    def __init__(self, path):
        w = np.load(path)
        self.layers = [(w["latent_pi.0.weight"], w["latent_pi.0.bias"]), (w["latent_pi.2.weight"], w["latent_pi.2.bias"])]
        self.mu = (w["mu.weight"], w["mu.bias"])

    def __call__(self, o):
        h = np.asarray(o, np.float32)
        for W, b in self.layers:
            h = np.maximum(W @ h + b, 0)
        return np.tanh(self.mu[0] @ h + self.mu[1])


def make_policy(spec):
    kind, val = spec[0], spec[1]
    if kind == "npz":
        return NumpyPolicy(val)
    a = np.asarray(val, np.float32)
    return lambda o: a


def make_env(data, spec):
    """spec = (kind, value[, base_action, res_scale]); residual RL-1 needs the same base/scale as in training."""
    env = IslandEnv(data, mode="mpc")
    if len(spec) > 2:
        env.base_action, env.res_scale = np.asarray(spec[2], np.float32), float(spec[3])
    return env


# ---------------- workers ----------------
def _init(policy_spec):
    _W["data"] = real.load()
    _W["policy"] = make_policy(policy_spec)
    _W["env"] = make_env(_W["data"], policy_spec)


def _segment(job):
    t, length, soc0, decisions = job
    env = _W["env"]
    env.schedule = Schedule(decisions)
    J, infos, _ = rollout(env, _W["policy"], t, length, soc0)
    return J, float(sum(i["curtail"] for i in infos)), float(sum(i["thermal"] for i in infos))


class Pool:
    def __init__(self, policy_spec, workers=8):
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_init, initargs=(policy_spec,))

    def run(self, jobs):
        return self.pool.map(_segment, jobs, chunksize=max(1, len(jobs) // (8 * 8)))

    def close(self):
        self.pool.close()
        self.pool.join()


# ---------------- signals & decisions ----------------
def load_signals(suffix=None):
    """suffix: '' (Haiku extraction) or '_sonnet'. Default from env SIGNALS (so scripts can switch without edits)."""
    import os
    suffix = os.environ.get("SIGNALS", "") if suffix is None else suffix
    C = np.load(ROOT / "data" / "processed" / f"C{suffix}.npy")
    sig = json.load(open(ROOT / "data" / "processed" / f"signals{suffix}.json", encoding="utf-8"))
    return C, sig["records"], sig["active"]


def decision_points(C, records, active, t_range):
    out, last_set, last_t = [], None, -10 ** 9
    for t in range(*t_range):
        cur = tuple(active[t])
        if not cur or not np.any(C[t][:N_CELLS]):
            last_set = cur
            continue
        if cur != last_set and t - last_t >= MIN_GAP:
            ws = max(t, min(records[k]["onset_abs"] for k in cur))
            we = min(t + H_OUT, max(records[k]["end_abs"] for k in cur))
            if we > t:
                out.append((t, ws, we))
                last_t = t
            last_set = cur
    return out


def seg_len(t, we, T):
    return int(min(max(we - t + TAIL, 1), MAX_SEG, T - H_OUT - 2 - t))


def soc_reference(data, policy_spec, t_range, cache):
    if pathlib.Path(cache).exists():
        return np.load(cache)
    env = make_env(data, policy_spec)
    _, _, socs = rollout(env, make_policy(policy_spec), t_range[0], t_range[1] - t_range[0], 0.5 * E_CAP)
    ref = np.full(data.T + 1, 0.5 * E_CAP)
    ref[t_range[0]:t_range[0] + len(socs)] = socs
    np.save(cache, ref)
    return ref


# ---------------- RL-2 objective ----------------
def decisions_for(model, data, C, points, soc_ref):
    decs, diag = [], []
    for (t, ws, we) in points:
        D, a, g = model(m_state(data, t, soc_ref[t]), C[t])
        decs.append((t, D, ws, we))
        diag.append(dict(t=t, D=D, a=a, g=g))
    return decs, diag


def baseline_J(pool, data, points, soc_ref):
    jobs = [(t, seg_len(t, we, data.T), float(soc_ref[t]), []) for (t, ws, we) in points]
    return np.array([r[0] for r in pool.run(jobs)])


def isolated_dJ(pool, data, decs, soc_ref, J0):
    jobs = [(t, seg_len(t, we, data.T), float(soc_ref[t]), [(t, D, ws, we)]) for (t, D, ws, we) in decs]
    res = pool.run(jobs)
    return np.array([r[0] for r in res]) - J0, res
