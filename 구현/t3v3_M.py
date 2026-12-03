"""Track 3 v3 neuro-symbolic mapping M (설계/31), FIXED before any simulation: C (LLM context) -> D schedule.
Families (one per kind) and the strength grid are pre-registered here; tuning picks one grid point per kind.
 imp_loss : plan as if import is reduced:  imp_derate = k            in [onset-2, onset+dur+6]
 exp_loss : make room before the window:   soc_cap = 1-k, w_absorb = w in [onset-2, onset+dur+6] (soc_cap acts before ws)
 demand_up: shift demand forecast:         beta_demand = 1 + k*(mag+1)/3
 gate     : act only if relevant and urgency >= u_min and conf >= c_min (else C = 0 -> identity)."""
from arch.config import D_IDENTITY

GRID = {"imp_loss": [dict(k=k, u_min=u, c_min=c) for k in (0.5, 1.0) for u in (1, 2) for c in (0.3, 0.6)],
        "exp_loss": [dict(k=k, w=w, u_min=u, c_min=0.3) for k in (0.3, 0.6) for w in (1.0, 2.0) for u in (1, 2)],
        "demand_up": [dict(k=k, u_min=u, c_min=c) for k in (0.05, 0.1, 0.15) for u in (0, 1) for c in (0.3, 0.6)]}
PRE, POST = 2, 6


def D_from_C(C, p, t_now):
    """returns (D, (t_dec, ws, we)) or (None, (None,)*3)."""
    kind = C.get("kind")
    if not C.get("relevant") or kind not in GRID or C.get("urgency", 0) < p["u_min"] or C.get("conf", 0) < p["c_min"]:
        return None, (None, None, None)
    D = dict(D_IDENTITY)
    if kind == "imp_loss":
        D["imp_derate"] = p["k"]
    elif kind == "exp_loss":
        D["soc_cap"] = 1 - p["k"]; D["w_absorb"] = p["w"]
    else:
        D["beta_demand"] = 1 + p["k"] * (C.get("magnitude", 1) + 1) / 3
    ws = t_now + max(int(C.get("onset_h", 0)) - PRE, 0)
    we = t_now + int(C.get("onset_h", 0)) + int(C.get("duration_h", 12)) + POST
    return D, (t_now, ws, max(we, ws + 1))
