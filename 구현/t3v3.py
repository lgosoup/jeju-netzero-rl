"""Track 3 v3 (설계/31): synthetic out-of-training scenarios on the v2 world (track 2 as deployed, RL-1 frozen).
Scenario = truth change + timing; the response D (from the LLM context via M) is a schedule of bounded adjustments.
Kinds: imp_loss (HVDC import lost, MW cut), exp_loss (reverse export lost in surplus), demand_up (extra MW), none.
Worker API (spawn pool): _init(), _run((scenario, D or None, plan)) -> metrics; plan = list of (t_dec, ws, we)."""
import numpy as np
import track3_cf as T

_W = T._W


def _init():
    T._init()
    _W["d"].demand = np.array(_W["d"].demand, dtype=float, copy=True)   # writable (scenario injection)
    _W["ref"] = np.load("runs/track3/soc_ref.npy")


def apply_truth(d, sc):
    a, b = sc["t_on"], sc["t_on"] + sc["dur"]
    d.imp_cap_true = d.imp_cap.copy(); d.x_cap_true = d.x_cap.copy()
    saved = d.demand[a:b].copy()
    if sc["truth"] == "imp_loss":
        d.imp_cap_true[a:b] = np.maximum(d.imp_cap_true[a:b] - sc["mw"], 0)
    elif sc["truth"] == "exp_loss":
        d.x_cap_true[a:b] = np.maximum(d.x_cap_true[a:b] - sc["mw"], 0)
    elif sc["truth"] == "demand_up":
        d.demand[a:b] = d.demand[a:b] + sc["mw"]
    return saved


def revert(d, sc, saved):
    a, b = sc["t_on"], sc["t_on"] + sc["dur"]
    if sc["truth"] == "demand_up":
        d.demand[a:b] = saved
    d.imp_cap_true = None; d.x_cap_true = None


def schedule(D, t_dec, ws, we):
    from arch.config import D_IDENTITY
    if D is None or t_dec is None:
        return []
    dec = [(t, D, max(t, ws), we) for t in range(t_dec, we, 6)]
    return dec + [(we, dict(D_IDENTITY), we, we + 1)]


def _run(job):
    from arch.env import Schedule, rollout
    sc, D, (t_dec, ws, we) = job
    d, env = _W["d"], _W["env"]
    t0 = min(sc["t_on"] - 24, sc["t_text"])               # same window for base and response (lead up to 72 h)
    L = int(sc["t_on"] + sc["dur"] + 48 - t0)
    saved = apply_truth(d, sc)
    try:
        env.schedule = Schedule(schedule(D, t_dec, ws, we))
        J, inf, socs = rollout(env, _W["pol"], t0, L, float(_W["ref"][t0]))
    finally:
        revert(d, sc, saved)
    s = lambda k: float(sum(i[k] for i in inf))
    return dict(J=J, unserved=s("unserved"), res=s("reserve_short"), curt=s("curtail"), co2=s("co2"))
