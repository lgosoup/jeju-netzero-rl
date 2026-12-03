"""B2' v3: NWP-ML learns the RESIDUAL of the persistence+nowcast base (target = y - b), squared-error objective
(mean, not median), so level drift between years is carried by persistence (2024 drift: v1 biases wind -14.7,
pv +13.4, demand +15.6). Quantiles = base + residual quantile models, conformally scaled on 2023H2.
Overwrites data/processed/b2p_{ch}.npy, b2p_{ch}_q10/q90.npy, fc_sd_b2p.json; prints MAE/bias on 2023H2 and 2024."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from arch import real
import nwp_offline as N

d = real.load(); ix = d.index
cut1, cut2 = int(np.searchsorted(ix, np.datetime64("2023-07-01"))), int(np.searchsorted(ix, np.datetime64("2024-01-01")))
nwp = pd.read_parquet("data/processed/nwp.parquet").reindex(ix)
tr = N.build(d, nwp, np.arange(200, cut1 - 72, 3))
va = N.build(d, nwp, np.arange(cut1, cut2 - 72, 3))
ts = np.arange(200, d.T - 80)
full = N.build(d, nwp, ts)
feats0 = ["h", "hod", "month", "dow", "hol"]
nwpf = [c for c in tr.columns if any(c.endswith(v) for v in ("wind_speed_10m", "temperature_2m", "cloud_cover", "shortwave_radiation"))]
P = "data/processed/"
sds = {}
for ch in ("wind", "pv", "demand"):
    X = feats0 + [f"b_{ch}", f"o_{ch}"] + nwpf
    r_tr, r_va = tr[f"y_{ch}"] - tr[f"b_{ch}"], va[f"y_{ch}"] - va[f"b_{ch}"]
    kw = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    mean_m = lgb.LGBMRegressor(objective="l2", **kw).fit(tr[X], r_tr, eval_set=[(va[X], r_va)],
                                                            callbacks=[lgb.early_stopping(50, verbose=False)])
    b = full[f"b_{ch}"].values.reshape(len(ts), 72)
    y = full[f"y_{ch}"].values.reshape(len(ts), 72)
    med = b + mean_m.predict(full[X]).reshape(len(ts), 72)
    if ch == "pv":
        med = np.clip(med, 0, None)
    qs = {}
    for a in (0.1, 0.9):
        qm = lgb.LGBMRegressor(objective="quantile", alpha=a, **kw).fit(tr[X], r_tr, eval_set=[(va[X], r_va)],
                                                                         callbacks=[lgb.early_stopping(50, verbose=False)])
        qs[a] = b + qm.predict(full[X]).reshape(len(ts), 72)
    lo_r, hi_r = np.minimum(qs[0.1], med), np.maximum(qs[0.9], med)
    val = (ts >= cut1) & (ts < cut2 - 72); test = ts >= cut2
    def cov(c, m):
        lo = med - c * (med - lo_r); hi = med + c * (hi_r - med)
        return np.mean((y[m] >= lo[m]) & (y[m] <= hi[m]))
    c = next((c for c in np.linspace(1, 3, 41) if cov(c, val) >= 0.80), 3.0)
    lo, hi = med - c * (med - lo_r), med + c * (hi_r - med)
    if ch == "pv":
        lo = np.clip(lo, 0, None)
    for name, arr in (("", med), ("_q10", lo), ("_q90", hi)):
        cache = np.full((d.T, 72), np.nan); cache[ts] = arr; np.save(P + f"b2p_{ch}{name}.npy", cache)
    sds[ch] = np.round(np.maximum.accumulate((y - med)[ts < cut1 - 72].std(0)), 1).tolist()
    for nm, m in (("val", val), ("test", test)):
        day = np.ones_like(y[m], bool)
        if ch == "pv":
            hod = (ts[m][:, None] + np.arange(72)[None, :]) % 24; day = (hod >= 8) & (hod <= 16)
        mb = np.mean(np.abs(y[m] - b[m])[day]); mn = np.mean(np.abs(y[m] - med[m])[day])
        print(f"{ch:6s} {nm:4s} MAE base {mb:6.1f} -> b2p {mn:6.1f} ({100*(mb-mn)/mb:+.1f}%)  bias b2p {np.mean((y[m]-med[m])[day]):+.1f}"
              f"  cov80 {cov(c, m):.2f} (scale {c:.2f})")
json.dump(sds, open(P + "fc_sd_b2p.json", "w"))
