"""Shared island-system model (v2, 설계/13). Both the planner (mpc.py) and the truth (env.py) read costs and
reserve rules from here, so their objectives cannot drift apart.

Costs are relative units (curtailing 1 MWh of renewables = 1). All values are public-source-based assumptions
(설계/14_레퍼런스.md): thermal capacities from KPX 제주본부 2024 운영실적 (기력 350, 복합 493, 내연 80 MW),
fuel-cost ORDER verified (내연 > 중유 기력 > LNG), absolute ratios assumed."""
from dataclasses import dataclass
import numpy as np

W_CURT, W_CO2, LAMBDA_DR, W_UNSERVED, W_DEG = float(__import__("os").environ.get("W_CURT", "1.0")), float(__import__("os").environ.get("W_CO2", "0.5")), 0.3, 50.0, 0.02   # W_CO2 env: 설계/35 carbon-price sweep
W_RES = 2.0                      # per MWh of reserve shortfall
MUST_RUN = float(__import__("os").environ.get("MUST_RUN", "250"))   # always-on thermal (LNG 150 + steam 100), cost exogenous; env for 설계/34
MR_OIL = max(100.0 - (250.0 - MUST_RUN), 0.0); MR_LNG = MUST_RUN - MR_OIL    # reduction removes oil steam first
EF_MR = 0.4 * MR_LNG + 0.7 * MR_OIL                                          # must-run tCO2/h (설계/34: now counted)


@dataclass(frozen=True)
class Block:
    name: str
    P: float      # dispatchable capacity above must-run (MW)
    m: float      # min stable output ratio when on
    c: float      # marginal fuel cost (rel/MWh)
    c0: float     # no-load cost per MW of committed capacity per hour (start-up folded in)
    ramp: float   # MW/h
    ef: float     # tCO2/MWh

    @property
    def unit_cost(self):
        return self.c + W_CO2 * self.ef


BLOCKS = (
    Block("LNG_CC", 343.0, 0.4, 1.00, 0.10, 300.0, 0.40),     # 복합 493 − must-run share 150
    Block("Oil_ST", 250.0, 0.5, 1.40, 0.15, 120.0, 0.70),     # 기력 350 − must-run share 100
    Block("Diesel", 80.0, 0.0, 2.50, 0.00, 80.0, 0.75),       # 내연 80
)
B = len(BLOCKS)
P_VEC = np.array([b.P for b in BLOCKS])
M_VEC = np.array([b.m for b in BLOCKS])
RAMP_VEC = np.array([b.ramp for b in BLOCKS])
UC_VEC = np.array([b.unit_cost for b in BLOCKS])
C0_VEC = np.array([b.c0 for b in BLOCKS])
EF_VEC = np.array([b.ef for b in BLOCKS])

C_IMP, EF_IMP = 1.03, 0.45          # unit cost 1.255 > LNG 1.20: LNG first, then import (KPX 2024 mix: 복합 26.6% vs HVDC 29.6%)
UC_IMP = C_IMP + W_CO2 * EF_IMP

# ---- S (설계/22 사전등록 사양, fixed before any signal experiment)
SU_VEC = np.array([343.0 * 1.00 * 1, 250.0 * 1.40 * 2, 0.0])   # start-up cost per full start: LNG 1h, oil 2h of rated fuel
LNG_LEAD = 3                     # LNG commitment for hour h is fixed at h-3
OIL_DECIDE_HOUR = 18             # oil commitment for day d+1 fixed at 18:00 of day d (one level per day >= 12h min up)
IMP_RAMP = 150.0                 # HVDC MW/h
DEV_COST = float(__import__("os").environ.get("S_DEV", "0.2")) * UC_IMP   # per MWh real-time import deviation from the hour-ahead plan (설계/22: 선택·약하게; S_DEV=0 variant also reported)
TRIP_LINE = 300.0                # HVDC #2 operational import lost on a typhoon trip
TRIP_HOLD = 12                   # hours the line stays out after the gust episode ends

# reserve: largest single contingency (biggest HVDC line in use) or a base, plus gust stress (typhoon)
R_BASE, SHARE_BIG, R_GUST, G_CUT = 100.0, 0.6, 80.0, 22.0


def reserve_req(imp, gust_flag, add=0.0):
    return np.maximum(SHARE_BIG * imp, R_BASE) + R_GUST * gust_flag + add


def reserve_avail(g, on, c, d, soc_start, p_ess, eta):
    th = np.sum(np.minimum(P_VEC * on - g, RAMP_VEC))
    ess = min(p_ess - d + c, soc_start * eta)
    return float(th + max(ess, 0.0))


def hour_cost(k, g, on, imp, r, u, v, c, d):
    return float(W_CURT * k + np.dot(UC_VEC, g) + np.dot(C0_VEC * P_VEC, on) + UC_IMP * imp
                 + LAMBDA_DR * r + W_UNSERVED * u + W_RES * v + W_DEG * (c + d))


def static_cost0(avail, demand, imp_cap):
    """No-flexibility static merit-order dispatch (exogenous data only -> reward baseline).
    Ramp/commitment ignored, reserve excluded (any exogenous baseline leaves the optimal policy unchanged)."""
    net = demand - avail - MUST_RUN
    if net <= 0:
        return W_CURT * min(-net, avail)
    cost, rest = 0.0, net
    for uc, cap in sorted([(UC_IMP, imp_cap)] + [(b.unit_cost + b.c0, b.P) for b in BLOCKS]):
        q = min(rest, cap)
        cost += uc * q
        rest -= q
        if rest <= 0:
            break
    return cost + W_UNSERVED * max(rest, 0.0)
