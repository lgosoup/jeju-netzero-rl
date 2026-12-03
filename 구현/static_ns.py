"""Static neuro-symbolic baseline (a) (설계/20): forecast correction fitted by ridge regression of the base-forecast
error on the signal cells, TRAINING years only. Correction for channel ch at lead h:
    e_hat = sum_hz b[ch, hz] * C[t, cell(ch, hz)] * 1[h in hz]     (one coefficient per channel x horizon cell)
Also an 'all-cells' variant (every channel's cells as features for every channel's error).
Offline check: does the corrected forecast beat the base forecast on validation (2023H2) and test (2024)?
usage: SIGNALS=_sonnet python static_ns.py"""
import os, json
import numpy as np
from arch import real, forecast as F, rl2_par as P
from arch.config import CHANNELS, HORIZONS, N_CELLS, cell_index

SUF = os.environ.get("SIGNALS", "")
LEADS = 72


def build(data, C, ts):
    """rows: (t, lead) -> errors per channel and features"""
    E = {ch: [] for ch in ("wind", "pv", "demand")}
    X, L, Tm = [], [], []
    for t in ts:
        fc = F.base_forecast(data, t, LEADS)
        idx = np.minimum(np.arange(t, t + LEADS), data.T - 1)
        for ch in E:
            E[ch].append(getattr(data, ch)[idx] - fc[ch][1])
        X.append(C[t][:N_CELLS]); L.append(np.arange(LEADS)); Tm.append(idx)
    return {ch: np.array(v) for ch, v in E.items()}, np.array(X), np.array(Tm)


def design(X, ch, own_only=True):
    """feature matrix per (sample, lead): cell values of channel ch (own) or all cells, masked to the lead's bucket."""
    n = X.shape[0]
    hz_of = np.array([next(i for i, (a, b) in enumerate(HORIZONS) if a <= h < b) for h in range(LEADS)])
    chans = [ch] if own_only else list(CHANNELS)
    feats = []
    for c in chans:
        for hz in range(len(HORIZONS)):
            col = X[:, cell_index(c, hz)][:, None] * (hz_of[None, :] == hz)
            feats.append(col)
    return np.stack(feats, -1).reshape(n * LEADS, -1)


def ridge(A, y, lam=1.0):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)


if __name__ == "__main__":
    data = real.load()
    C, R, A_ = P.load_signals()
    idx = data.index
    tr = np.arange(200, int(np.searchsorted(idx, np.datetime64("2023-07-01"))) - LEADS, 3)
    va = np.arange(int(np.searchsorted(idx, np.datetime64("2023-07-01"))), int(np.searchsorted(idx, np.datetime64("2024-01-01"))) - LEADS, 3)
    te = np.arange(int(np.searchsorted(idx, np.datetime64("2024-01-01"))), data.T - LEADS - 2, 3)
    sets = {k: build(data, C, ts) for k, ts in (("tr", tr), ("va", va), ("te", te))}
    res, coefs = {}, {}
    for ch in ("wind", "pv", "demand"):
        for own in (True, False):
            Etr, Xtr, _ = sets["tr"]
            A = design(Xtr, ch, own); y = Etr[ch].reshape(-1)
            active = np.abs(A).sum(1) > 0
            b = ridge(A[active], y[active], lam=10.0)
            key = f"{ch}_{'own' if own else 'all'}"
            coefs[key] = np.round(b, 2).tolist()
            for sp in ("tr", "va", "te"):
                E, X, _ = sets[sp]
                Ad = design(X, ch, own); yy = E[ch].reshape(-1)
                act = np.abs(Ad).sum(1) > 0
                pred = Ad @ b
                mae0 = float(np.mean(np.abs(yy[act]))); mae1 = float(np.mean(np.abs(yy[act] - pred[act])))
                res[f"{key}_{sp}"] = dict(n_active=int(act.sum()), mae_base=round(mae0, 2), mae_corr=round(mae1, 2),
                                         gain_pct=round(100 * (mae0 - mae1) / mae0, 2) if mae0 else 0.0)
    out = dict(coefs=coefs, skill=res)
    json.dump(out, open(f"runs/static_ns{SUF}.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:16s} n={v['n_active']:7d}  MAE base {v['mae_base']:7.2f} -> corr {v['mae_corr']:7.2f}  ({v['gain_pct']:+.2f}%)")
    print("coefs:", json.dumps(coefs))
