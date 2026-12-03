"""Cross-fitted B2' forecaster for RL-1 training (설계/27 track 2). Problem: nwp_resid.py models were fit on
2022-01..2023-06, so B2' is in-sample (too good) inside RL-1's training years. Here every 6-month block of 2022-23 is
predicted by a model fit on the OTHER 2022-23 blocks; 2024 is predicted by a model fit on all of 2022-23
(2024 never used for fitting). Same model as nwp_resid.py (LightGBM on the persistence residual, mean objective,
quantiles + conformal scale), then the same as-of hour-aware bias correction (nwp_bias.py logic).
Output: data/processed/b2pcf_{ch}.npy, b2pcf_{ch}_q10/_q90.npy"""
import numpy as np, pandas as pd, lightgbm as lgb
from arch import real
import nwp_offline as N

P = "data/processed/"
d = real.load(b2p=False); ix = d.index; T = d.T
nwp = pd.read_parquet(P + "nwp.parquet").reindex(ix)
ts = np.arange(200, T - 80)
full = N.build(d, nwp, ts)
feats0 = ["h", "hod", "month", "dow", "hol"]
nwpf = [c for c in full.columns if any(c.endswith(v) for v in ("wind_speed_10m", "temperature_2m", "cloud_cover", "shortwave_radiation"))]
cuts = [np.datetime64(x) for x in ("2022-07-01", "2023-01-01", "2023-07-01", "2024-01-01")]
cut_i = [int(np.searchsorted(ix, c)) for c in cuts]
block = np.searchsorted(np.array(cut_i), ts, side="right")          # 0..3 = 2022H1..2023H2, 4 = 2024
tt = np.repeat(ts, 72); bb = np.repeat(block, 72)
kw = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
          subsample_freq=1, colsample_bytree=0.8, verbose=-1)
for ch in ("wind", "pv", "demand"):
    X = feats0 + [f"b_{ch}", f"o_{ch}"] + nwpf
    r = (full[f"y_{ch}"] - full[f"b_{ch}"]).values
    med, lo, hi = np.zeros(len(full)), np.zeros(len(full)), np.zeros(len(full))
    for k in range(5):
        tgt = bb == k
        fit = (bb != k) & (bb < 4)
        # leave a 3-day gap around the held-out block (forecast targets overlap 72h)
        if k < 4:
            a, b = ts[block == k].min(), ts[block == k].max()
            fit &= (tt < a - 72) | (tt > b + 72)
        Xf, rf = full.loc[fit, X], r[fit]
        n = len(rf); iv = np.arange(n) >= int(n * 0.85)                  # last 15% of fit rows = early-stopping set
        m = lgb.LGBMRegressor(objective="l2", **kw).fit(Xf[~iv], rf[~iv], eval_set=[(Xf[iv], rf[iv])],
                                                         callbacks=[lgb.early_stopping(50, verbose=False)])
        med[tgt] = m.predict(full.loc[tgt, X])
        for a_, arr in ((0.1, lo), (0.9, hi)):
            q = lgb.LGBMRegressor(objective="quantile", alpha=a_, **kw).fit(Xf[~iv], rf[~iv], eval_set=[(Xf[iv], rf[iv])],
                                                                            callbacks=[lgb.early_stopping(50, verbose=False)])
            arr[tgt] = q.predict(full.loc[tgt, X])
        print(ch, "block", k, "fit rows", int(fit.sum()), flush=True)
    b = full[f"b_{ch}"].values
    M, L, Hh = b + med, b + np.minimum(lo, med), b + np.maximum(hi, med)
    if ch == "pv":
        M, L = np.clip(M, 0, None), np.clip(L, 0, None)
    for name, arr in (("", M), ("_q10", L), ("_q90", Hh)):
        cache = np.full((T, 72), np.nan); cache[ts] = arr.reshape(len(ts), 72); np.save(P + f"b2pcf_{ch}{name}.npy", cache)
    y = full[f"y_{ch}"].values
    for k, nm in enumerate(("22H1", "22H2", "23H1", "23H2", "2024")):
        s = bb == k
        print(f"  {ch} {nm} MAE base {np.mean(np.abs(y[s]-b[s])):.1f} -> cf {np.mean(np.abs(y[s]-M[s])):.1f}", flush=True)
