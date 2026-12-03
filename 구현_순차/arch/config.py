"""Shared constants: island parameters, dimensions, bounds, parameter ownership."""
import os
import numpy as np

# simulator version (설계/22): "v2" = flexible commitment (default, all earlier results); "S" = day-ahead oil
# commitment, LNG 3h start lead, start-up costs, HVDC ramp + deviation cost, typhoon HVDC trip risk (env TRIP_P)
SIM = os.environ.get("SIM", "v2")

# ---- island system (MW / MWh, hourly). Thermal blocks, costs and reserve rules live in system.py (v2, 설계/13)
from .system import MUST_RUN, W_CURT, W_CO2, LAMBDA_DR, W_UNSERVED, W_DEG, W_RES  # noqa: F401
X_MAX = float(os.environ.get("X_MAX", "100"))            # HVDC reverse-export capacity (calibrated, data/CALIBRATION.md)
IMP_OP = (200.0, 300.0)   # operational import limits of HVDC #1, #2 (rated 300/400 MW) [assumption]
IMP_OP3 = 150.0           # HVDC #3 (VSC, 200 MW rated) operational import from 2024-12 [assumption]
E_CAP = float(os.environ.get("ESS_E", "400"))   # ESS fleet energy [assumption]; env ESS_E for the hardware sweep (설계/32)
P_ESS = float(os.environ.get("ESS_P", E_CAP / 4.0))        # ESS fleet power [assumption] (4 h)
ETA = 0.92                # one-way efficiency
R_MAX = float(os.environ.get("R_MAX", "40"))             # plus-DR max activation [assumption]
G_MAX = 673.0             # sum of dispatchable thermal blocks (system.BLOCKS), for legacy checks
EF_THERMAL = 0.5          # legacy average, info only

# planner-only soft weights (must stay below real costs: M9)
W_TERM = 0.5              # terminal SoC shortfall (< LNG unit cost * eta)
W_SOCB = 0.8              # D soc_floor/soc_cap slack (<= W_CURT)
REWARD_SCALE = float(os.environ.get("REWARD_SCALE", "0.01"))       # re-measured after v2 (target per-step reward std 0.3-1)

H = 30 if SIM == "S" else 24   # MPC horizon (h); S: 18:00 decision must see the whole next day
H_OUT = 72                # outlook horizon shown to RL-1 (F2-b: lead time reaches RL-1)

# ---- RL-1 action -> MPC parameters (RL-1 owns these)
RL1_BOUNDS = {
    "soc_value": (0.0, 2.5),      # v2.1: value of stored energy at horizon end (rel/MWh) = multi-day positioning lever
    "rho": (0.0, 0.5),            # v2: planner reserve multiplier Req_plan = (1+rho) Req
    "kappa": (0.0, 1.0),
    "tau": (0.0, 200.0),
    "hvdc_margin": (0.0, 0.5),
}
RL1_PARAMS = tuple(RL1_BOUNDS)

# ---- D intervention (RL-2 / M owns these). (lo, hi, identity)
D_BOUNDS = {
    "beta_wind": (0.3, 1.2, 1.0),
    "sigma_wind": (1.0, 3.0, 1.0),
    "beta_demand": (0.85, 1.15, 1.0),
    "p_typhoon": (0.0, 0.3, 0.0),
    "soc_floor": (0.0, 0.5, 0.0),     # v2: soc at window start >= floor (ramped in), not before
    "soc_cap": (0.3, 1.0, 1.0),       # v2: ceiling only BEFORE the surplus window [t_dec, ws)
    "w_absorb": (1.0, 3.0, 1.0),
    "res_add": (0.0, 150.0, 0.0),     # v2: extra reserve in the event window (shortage-side lever)
}
D_PARAMS = tuple(D_BOUNDS)
D_IDENTITY = {k: v[2] for k, v in D_BOUNDS.items()}

# ---- semantic signal C: channels x horizons x (value, confidence)
CHANNELS = ("wind", "pv", "demand", "grid")
HORIZONS = ((0, 6), (6, 24), (24, 72))
N_CELLS = len(CHANNELS) * len(HORIZONS)
C_DIM = 2 * N_CELLS
TIER_CONF = {"T1": 0.9, "T2": 0.7, "T3": 0.5, "T4": 0.3}

# channel signs follow the supply-demand balance: grid +1 = surplus/curtailment risk, -1 = shortage/outage risk
# which C channel drives each D parameter, and whether direction comes from C's sign
D_CHANNEL = {
    "beta_wind": ("wind", "signed"),
    "sigma_wind": ("wind", "abs"),
    "beta_demand": ("demand", "signed"),
    "p_typhoon": ("wind", "neg"),      # only for negative-wind (shutdown) signals
    "soc_floor": ("grid", "neg"),      # shortage risk (grid -1) -> keep reserve
    "soc_cap": ("grid", "pos"),        # surplus ahead -> empty storage in advance
    "w_absorb": ("grid", "pos"),       # surplus/curtailment risk (grid +1) -> absorb
    "res_add": ("grid", "neg"),        # shortage/outage risk -> hold more reserve
}

# M's state input x: soc, hour sin/cos, UNCORRECTED 24h forecast surplus p10/p50/p90 (scaled)
X_DIM_M = 6

# promotion slots in RL-1 observation (fixed size; unpromoted = 0)
N_PROMO = len(CHANNELS)


def cell_index(ch: str, hz: int) -> int:
    return CHANNELS.index(ch) * len(HORIZONS) + hz


def clip_d(d: dict) -> dict:
    return {k: float(np.clip(d[k], D_BOUNDS[k][0], D_BOUNDS[k][1])) for k in D_PARAMS}
