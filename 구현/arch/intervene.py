"""Intervention layer M(x, C) -> D.

  a_i(x)  input gate per C cell   : WHAT information to use, conditioned on state
  C'      = a(x) * C
  g_j(x)  output gate per D param : WHERE to intervene
  m_j(x)  magnitude per D param   : HOW MUCH
  D_j     = I_j + g_j * m_j * strength_j(C') * (target_j - I_j)
          direction from C' (the LLM's semantic sign), strength = min(1, sum |C'| of the driving channel)
  C == 0 or C' == 0  ->  D == I  (hard mask, continuous as a -> 0)

Gates and magnitudes are logistic in the state x (state-conditioned, H1). theta is a flat vector for CMA-ES.
"""
import numpy as np
from .config import CHANNELS, HORIZONS, N_CELLS, D_PARAMS, D_BOUNDS, D_IDENTITY, D_CHANNEL, X_DIM_M

N_D = len(D_PARAMS)
IN_DIM = X_DIM_M          # gates read the state summary x
N_CH = len(CHANNELS)
S0 = 0.15                 # strength scale: an intensity-1 T3 record (|C| ~ 0.17) can move a knob fully (H3 fix)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


class InterventionModel:
    def __init__(self, theta: np.ndarray | None = None):
        self.theta = np.zeros(self.n_params()) if theta is None else np.asarray(theta, float)

    @staticmethod
    def n_params():
        return (N_CH + 2 * N_D) * (IN_DIM + 1)          # input gates per channel (data-scarce: fewer params)

    def _split(self):
        k = IN_DIM + 1
        th = self.theta
        Wa = th[:N_CH * k].reshape(N_CH, k)
        Wg = th[N_CH * k:(N_CH + N_D) * k].reshape(N_D, k)
        Wm = th[(N_CH + N_D) * k:].reshape(N_D, k)
        return Wa, Wg, Wm

    def __call__(self, x: np.ndarray, C: np.ndarray):
        """Returns D (dict), input gate a (per cell), output gate g (per D param)."""
        if not np.any(C[:N_CELLS]):
            return dict(D_IDENTITY), np.zeros(N_CELLS), np.zeros(N_D)
        Wa, Wg, Wm = self._split()
        z = np.concatenate([x, [1.0]])
        return apply_gates(_sig(Wa @ z), _sig(Wg @ z), _sig(Wm @ z), C)


def apply_gates(a_ch, g, m, C):
    """Shared core (used by the theta-model and by policy-gradient policies that output gates directly):
    a_ch per channel (what), g per knob (where), m per knob (how much); direction from C; hard mask C'=0 -> I."""
    vals = C[:N_CELLS]
    a = np.repeat(np.asarray(a_ch, float), len(HORIZONS)) * (vals != 0)
    v2 = a * vals
    g = np.array(g, float)
    if not np.any(v2):
        return dict(D_IDENTITY), a, np.zeros(N_D)
    D = {}
    for j, k in enumerate(D_PARAMS):
        lo, hi, ident = D_BOUNDS[k]
        ch, mode = D_CHANNEL[k]
        cells = [CHANNELS.index(ch) * len(HORIZONS) + h for h in range(len(HORIZONS))]
        s = float(np.sum(v2[cells]))
        if mode == "signed":
            direction = np.sign(s)
        elif mode == "neg":
            direction = 1.0 if s < 0 else 0.0
        elif mode == "pos":
            direction = 1.0 if s > 0 else 0.0
        else:
            direction = 1.0 if np.any(v2[cells]) else 0.0
        if direction == 0:
            D[k] = ident
            g[j] = 0.0
            continue
        target = hi if direction > 0 else lo
        if mode in ("abs", "neg", "pos"):
            target = hi if ident == lo else lo
        strength = min(1.0, float(np.sum(np.abs(v2[cells]))) / S0)
        D[k] = ident + g[j] * m[j] * strength * (target - ident)
    return D, a, g
