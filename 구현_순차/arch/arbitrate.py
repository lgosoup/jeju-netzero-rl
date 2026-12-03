"""Information arbitration (설계/25): the neuro-symbolic frame D = M(x, C) applied to WHICH SOURCE to trust.
Sources: persistence+nowcast (S0) and the NWP-ML forecaster B2' (S1). Human-defined frame (D):
  w_k   in [0,1]       blend weight of B2' for channel k  (median = (1-w) S0 + w S1)
  kap_k in [0, 2]      multiplier of the planning band (Z90 * SD_LEAD * kap); kappa(RL-1) * kap sets how far below/above
                       the median the planner takes each channel (0 = plan on the median, PV diagnosis 설계/27)
M (per channel k):  w = sigmoid(a_k . [x_k, 1] + c_k * n_k),   kap = 2 * sigmoid(b_k . [x_k, 1] + d_k * n_k)
  x_k (state, as-of): source disagreement over the next 24h, recent realized error gap (S0 - S1, last 24 target
      hours at lead 3), hour sin/cos.   n_k (semantic signal C): |news| intensity*conf for the channel's cells.
Variants: "global" (biases only = one trust level per channel, H2 baseline), "state" M(x), "full" M(x, C).
theta = 0 -> w = 0.5, kap = 1."""
import pathlib
import numpy as np
from . import forecast as F
from .config import N_CELLS, CHANNELS, HORIZONS

ROOT = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed"
CH = ("wind", "pv", "demand")
SCALE = {"wind": 40.0, "pv": 80.0, "demand": 30.0}
NX = 4
PER_CH = 2 * (NX + 1) + 2
N_THETA = PER_CH * len(CH)


def persistence_cache(d):
    f = {ch: ROOT / f"pers_{ch}.npy" for ch in CH}
    if all(p.exists() for p in f.values()):
        return {ch: np.load(f[ch]) for ch in CH}
    out = {ch: np.full((d.T, 72), np.nan) for ch in CH}
    b, d.b2p = getattr(d, "b2p", None), None
    for t in range(1, d.T - 1):
        fc = F.base_forecast(d, t, 72)
        for ch in CH:
            out[ch][t] = fc[ch][1]
    d.b2p = b
    for ch in CH:
        np.save(f[ch], out[ch])
    return out


def features(d, pers, b2p, C):
    """X[ch]: [T, NX] state features, N[ch]: [T] news intensity. All as-of t (only data before t)."""
    T = d.T
    X, N = {}, {}
    hod = np.arange(T) % 24
    for ch in CH:
        y = getattr(d, ch)
        s0, s1 = pers[ch], np.where(np.isnan(b2p[ch]), pers[ch], b2p[ch])
        dis = np.nanmean(np.abs(s1[:, :24] - s0[:, :24]), axis=1) / SCALE[ch]
        # realized |error| at lead 3 for target hour u = s+3, known at t if u <= t-1
        e0, e1 = np.full(T, np.nan), np.full(T, np.nan)
        e0[3:] = np.abs(y[3:] - s0[:-3, 3]); e1[3:] = np.abs(y[3:] - s1[:-3, 3])
        gap = np.nan_to_num(e0 - e1)
        cs = np.concatenate([[0], np.cumsum(gap)])
        t = np.arange(T)
        hi, lo = np.clip(t, 0, T), np.clip(t - 24, 0, T)          # target hours [t-24, t-1]
        rec = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1) / SCALE[ch]
        X[ch] = np.stack([np.nan_to_num(dis), rec, np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)], 1)
        cells = [CHANNELS.index(ch) * len(HORIZONS) + h for h in range(len(HORIZONS))]
        if ch in ("wind", "demand"):                              # grid channel is net-load: shared by wind/demand
            cells += [CHANNELS.index("grid") * len(HORIZONS) + h for h in range(len(HORIZONS))]
        N[ch] = np.abs(C[:, cells] * C[:, [N_CELLS + c for c in cells]]).sum(1)
    return X, N


class Arbiter:
    def __init__(self, theta, X, N, variant="full"):
        th = np.asarray(theta, float).reshape(len(CH), PER_CH)
        if variant == "global":                                    # only biases survive
            m = np.zeros(PER_CH); m[NX] = m[2 * NX + 1] = 1
            th = th * m
        if variant in ("global", "state"):
            th[:, -2:] = 0.0
        self.th, self.X, self.N = th, X, N

    def __call__(self, t):
        out = {}
        for i, ch in enumerate(CH):
            th = self.th[i]
            x = np.r_[self.X[ch][t], 1.0]
            n = self.N[ch][t]
            w = 1 / (1 + np.exp(-(th[:NX + 1] @ x + th[-2] * n)))
            kap = 2.0 / (1 + np.exp(-(th[NX + 1:2 * NX + 2] @ x + th[-1] * n)))
            out[ch] = (float(w), float(kap))
        return out


def attach(d, arbiter, pers, b2p):
    d.arb, d.arb_pers, d.arb_b2p = arbiter, pers, b2p


# ---------------- v2: packet-based C (설계/28) ----------------
# per channel k, 7 params:  w = sigmoid(a0 + a1*dis + a2*rec)          (state x only: source trust)
#                           kap = 2*sigmoid(b0 + b1*cs + b2*dis)       (C spread + state: planning band)
#                           beta = g1*cb                                (C bias: median shift in SD units)
# cb = bias*conf, cs = (spread-1)*conf, from the daily 06:00 packet (h0_12 for the first 12 h, h12_42 after).
PER_CH2 = 7
N_THETA2 = PER_CH2 * len(CH)


def packet_C(d, judgments, index):
    """judgments: {id: record}, index: {id: tau}. Returns CB[ch], CS[ch] arrays [T] (0 where no packet)."""
    import pandas as pd
    SP = {"low": 0, "med": 1, "high": 2}
    CB = {ch: np.zeros(d.T) for ch in CH}; CS = {ch: np.zeros(d.T) for ch in CH}
    ix = d.index
    for pid, r in judgments.items():
        t0 = int(np.searchsorted(ix, np.datetime64(pd.Timestamp(index[pid]))))
        for ch in CH:
            for hz, (a, b) in (("h0_12", (0, 12)), ("h12_42", (12, 24))):
                x = r[ch][hz]
                sl = slice(min(t0 + a, d.T), min(t0 + b, d.T))
                CB[ch][sl] = float(x["bias"]) * float(x["conf"])
                CS[ch][sl] = (SP[x["spread"]] - 1) * float(x["conf"])
    return CB, CS


class Arbiter2:
    def __init__(self, theta, X, CB, CS, variant="full"):
        th = np.asarray(theta, float).reshape(len(CH), PER_CH2).copy()
        if variant == "state":                       # x only: no C
            th[:, 4] = 0.0; th[:, 6] = 0.0
        self.th, self.X, self.CB, self.CS = th, X, CB, CS

    def __call__(self, t):
        out = {}
        for i, ch in enumerate(CH):
            a0, a1, a2, b0, b1, b2, g1 = self.th[i]
            dis, rec = self.X[ch][t, 0], self.X[ch][t, 1]
            w = 1 / (1 + np.exp(-(a0 + a1 * dis + a2 * rec)))
            kap = 2.0 / (1 + np.exp(-(b0 + b1 * self.CS[ch][t] + b2 * dis)))
            out[ch] = (float(w), float(kap), float(g1 * self.CB[ch][t]))
        return out
