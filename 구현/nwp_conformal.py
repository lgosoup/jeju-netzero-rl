"""Conformal widening of the B2' p10/p90 band: per channel, scale (q - median) by c so that 80% coverage holds on the
VALIDATION period (2023H2). Overwrites b2p_{ch}_q10/q90.npy with calibrated versions (raw kept as *_raw.npy)."""
import os, numpy as np
from arch import real
d = real.load(); ix = d.index
cut1, cut2 = int(np.searchsorted(ix, np.datetime64("2023-07-01"))), int(np.searchsorted(ix, np.datetime64("2024-01-01")))
P = "data/processed/"
for ch in ("wind", "pv", "demand"):
    med = np.load(P + f"b2p_{ch}.npy")
    for a in (10, 90):
        f = P + f"b2p_{ch}_q{a}.npy"
        if not os.path.exists(P + f"b2p_{ch}_q{a}_raw.npy"):
            os.replace(f, P + f"b2p_{ch}_q{a}_raw.npy")
    lo_r, hi_r = np.load(P + f"b2p_{ch}_q10_raw.npy"), np.load(P + f"b2p_{ch}_q90_raw.npy")
    T = d.T
    y = np.full((T, 72), np.nan)
    for k in range(72):
        y[:T - k, k] = getattr(d, ch)[k:]
    val = np.zeros(T, bool); val[cut1:cut2 - 72] = True
    def cov(c, mask):
        lo = med - c * (med - lo_r); hi = med + c * (hi_r - med)
        ok = ~np.isnan(lo[mask]) & ~np.isnan(y[mask])
        return np.mean(((y[mask] >= lo[mask]) & (y[mask] <= hi[mask]))[ok])
    cs = np.linspace(1, 3, 41)
    c = next((c for c in cs if cov(c, val) >= 0.80), 3.0)
    test = np.zeros(T, bool); test[cut2:T - 80] = True
    lo = med - c * (med - lo_r); hi = med + c * (hi_r - med)
    if ch == "pv":
        lo = np.clip(lo, 0, None)
    np.save(P + f"b2p_{ch}_q10.npy", lo); np.save(P + f"b2p_{ch}_q90.npy", hi)
    print(ch, "scale", round(float(c), 2), "val cov", round(float(cov(c, val)), 3), "test cov", round(float(cov(c, test)), 3))
