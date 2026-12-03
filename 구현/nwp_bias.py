"""Online (as-of) bias correction of the B2' forecaster: for issue time t and lead k, subtract the mean error of the
same lead AND same issue hour (so the same target hour of day) over the previous NDAY days of forecasts whose target
is already observed (s + k < t). Lead-only correction mixed hours of day and left a diurnal PV bias (+19 morning,
-12 afternoon). PV is set to 0 where the persistence median is ~0 (night). Uses only past data. Run after
nwp_resid.py (it overwrites in place). Prints MAE/bias val/test."""
import numpy as np
from arch import real

NDAY = 14
d = real.load(); ix = d.index; T = d.T
cut1, cut2 = int(np.searchsorted(ix, np.datetime64("2023-07-01"))), int(np.searchsorted(ix, np.datetime64("2024-01-01")))
P = "data/processed/"
import sys as _s
PREFIX = _s.argv[1] if len(_s.argv) > 1 else "b2p"          # b2p | b2pcf (cross-fitted, 설계/27)
for ch in ("wind", "pv", "demand"):
    med = np.load(P + f"{PREFIX}_{ch}.npy")
    y = np.full((T, 72), np.nan)
    for k in range(72):
        y[:T - k, k] = getattr(d, ch)[k:]
    E = y - med
    corr = np.zeros((T, 72))
    for k in range(72):
        lag = -(-(k + 1) // 24)                       # same-phase forecasts s = t - 24i are observed iff i >= lag
        for ph in range(24):
            e = E[ph::24, k]; n = (~np.isnan(e)).astype(float); e = np.nan_to_num(e)
            ce, cn = np.concatenate([[0], np.cumsum(e)]), np.concatenate([[0], np.cumsum(n)])
            j = np.arange(len(e))
            hi = np.clip(j - lag + 1, 0, len(e)); lo = np.clip(hi - NDAY, 0, len(e))
            cnt = cn[hi] - cn[lo]
            corr[ph::24, k] = np.where(cnt >= 5, (ce[hi] - ce[lo]) / np.maximum(cnt, 1), 0.0)
    if ch == "pv":                                    # night mask from persistence (as-of: yesterday's profile)
        from arch import forecast as F0
        night = np.zeros((T, 72), bool)
        for t in range(200, T - 80):
            night[t] = F0.base_forecast(d, t, 72)["pv"][1] < 1.0
    for name in ("", "_q10", "_q90"):
        arr = np.load(P + f"{PREFIX}_{ch}{name}.npy") + corr
        if ch == "pv":
            arr = np.where(night, 0.0, np.clip(arr, 0, None))
        np.save(P + f"{PREFIX}_{ch}{name}.npy", arr)
    newmed = np.load(P + f"{PREFIX}_{ch}.npy")
    from arch import forecast as F
    for nm, a, b in (("val", cut1, cut2 - 72), ("test", cut2, T - 80)):
        ts = np.arange(a, b, 3)
        eb, en, bn = [], [], []
        for t in ts:
            fc = F.base_forecast(d, t, 72)
            yy = getattr(d, ch)[t:t + 72]
            day = ((np.arange(t, t + 72) % 24 >= 8) & (np.arange(t, t + 72) % 24 <= 16)) if ch == "pv" else np.ones(72, bool)
            eb.append(np.abs(yy - fc[ch][1])[day].mean()); en.append(np.abs(yy - newmed[t])[day].mean()); bn.append((yy - newmed[t])[day].mean())
        print(f"{ch:6s} {nm:4s} MAE base {np.mean(eb):6.1f} -> b2p {np.mean(en):6.1f} ({100*(np.mean(eb)-np.mean(en))/np.mean(eb):+.1f}%)  bias {np.mean(bn):+.1f}")
