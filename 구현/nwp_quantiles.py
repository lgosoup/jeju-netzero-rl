"""B2' forecaster v2: learned p10/p90 (LightGBM quantile loss) instead of a Gaussian band around the median, because
shortfall costs are asymmetric and tails drive operating cost (eval_b2p: lower MAE alone made operations worse).
Same features / training period as nwp_offline.py. Blending weights as nwp_cache.py (pv: NWP at all leads).
Output: data/processed/b2p_{ch}_q10.npy, _q90.npy  [T, 72]; coverage check on 2023H2 / 2024."""
import numpy as np, pandas as pd, lightgbm as lgb
from arch import real
import nwp_offline as N
from nwp_cache import weights

d = real.load()
nwp = pd.read_parquet("data/processed/nwp.parquet").reindex(d.index)
ix = d.index
cut1, cut2 = int(np.searchsorted(ix, np.datetime64("2023-07-01"))), int(np.searchsorted(ix, np.datetime64("2024-01-01")))
tr = N.build(d, nwp, np.arange(200, cut1 - 72, 3))
va = N.build(d, nwp, np.arange(cut1, cut2 - 72, 3))
ts = np.arange(200, d.T - 80)
full = N.build(d, nwp, ts)
base_feats = ["h", "hod", "month", "dow", "hol"]
nwp_feats = [c for c in tr.columns if any(c.endswith(v) for v in ("wind_speed_10m", "temperature_2m", "cloud_cover", "shortwave_radiation"))]
for ch in ("wind", "pv", "demand"):
    X = base_feats + [f"b_{ch}", f"o_{ch}"] + nwp_feats
    med = np.load(f"data/processed/b2p_{ch}.npy")
    w = weights(ch)
    for a in (0.1, 0.9):
        m = lgb.LGBMRegressor(objective="quantile", alpha=a, n_estimators=600, learning_rate=0.05, num_leaves=63,
                              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        m.fit(tr[X], tr[f"y_{ch}"], eval_set=[(va[X], va[f"y_{ch}"])], callbacks=[lgb.early_stopping(50, verbose=False)])
        q = m.predict(full[X]).reshape(len(ts), 72)
        # short leads (w<1): shift the base-forecast Gaussian band toward the learned quantile by the same weight
        base_q = full[f"b_{ch}"].values.reshape(len(ts), 72) + (-1.2816 if a == 0.1 else 1.2816) * \
            np.array(__import__("json").load(open("data/processed/fc_sd.json"))[ch])[None, :72]
        qq = (1 - w)[None, :] * base_q + w[None, :] * q
        cache = np.full((d.T, 72), np.nan); cache[ts] = qq
        cache = np.minimum(cache, med) if a == 0.1 else np.maximum(cache, med)      # keep ordering q10<=med<=q90
        if ch == "pv":
            cache = np.clip(cache, 0, None)
        np.save(f"data/processed/b2p_{ch}_q{int(a*100)}.npy", cache)
    y = full[f"y_{ch}"].values.reshape(len(ts), 72)
    lo, hi = np.load(f"data/processed/b2p_{ch}_q10.npy")[ts], np.load(f"data/processed/b2p_{ch}_q90.npy")[ts]
    for name, a_, b_ in (("val", cut1, cut2 - 72), ("test", cut2, d.T)):
        k = (ts >= a_) & (ts < b_)
        cov = np.mean((y[k] >= lo[k]) & (y[k] <= hi[k]))
        print(ch, name, "80% band coverage", round(float(cov), 3), "mean width", round(float(np.mean(hi[k] - lo[k])), 1))
