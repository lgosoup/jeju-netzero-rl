"""Build the B2' forecaster cache (설계/23): for every issue hour t and lead h (1..72), the NWP-ML median forecast
(LightGBM models from nwp_offline.py, trained on 2022-01..2023-06 only), blended with the persistence+nowcast base:
  w(h) = 0 for h <= BLEND_LO, rising linearly to 1 at BLEND_HI (short leads keep the nowcast; 23 1단계 결과).
Also lead-dependent residual SD of the blended forecast, measured on the TRAINING period only.
Output: data/processed/b2p_{wind,pv,demand}.npy  [T, 72]  and  data/processed/fc_sd_b2p.json
Offline check printed: MAE base vs NWP-ML vs blend on 2023H2 / 2024."""
import json
import numpy as np
import lightgbm as lgb
from arch import real, forecast as F
import nwp_offline as N

BLEND_LO, BLEND_HI = 3, 9


def weights(ch="wind"):
    h = np.arange(1, 73)
    if ch == "pv":                      # NWP-ML beats the nowcast for solar at every lead (val and test)
        return np.ones(72)
    return np.clip((h - BLEND_LO) / (BLEND_HI - BLEND_LO), 0, 1)


if __name__ == "__main__":
    import pandas as pd
    d = real.load()
    nwp = pd.read_parquet("data/processed/nwp.parquet").reindex(d.index)
    ts = np.arange(200, d.T - 80)
    df = N.build(d, nwp, ts)
    base_feats = ["h", "hod", "month", "dow", "hol"]
    nwp_feats = [c for c in df.columns if any(c.endswith(v) for v in
                 ("wind_speed_10m", "temperature_2m", "cloud_cover", "shortwave_radiation"))]
    ix = d.index
    cut1, cut2 = int(np.searchsorted(ix, np.datetime64("2023-07-01"))), int(np.searchsorted(ix, np.datetime64("2024-01-01")))
    sds, report = {}, []
    for ch in ("wind", "pv", "demand"):
        m = lgb.Booster(model_file=f"runs/nwp_lgb_{ch}.txt")
        X = base_feats + [f"b_{ch}", f"o_{ch}"] + nwp_feats
        pred = m.predict(df[X].values)
        if ch == "pv":
            pred = np.clip(pred, 0, None)
        w = np.tile(weights(ch), len(ts))
        blend = (1 - w) * df[f"b_{ch}"].values + w * pred
        cache = np.full((d.T, 72), np.nan)
        cache[ts] = blend.reshape(len(ts), 72)
        np.save(f"data/processed/b2p_{ch}.npy", cache)
        err = (df[f"y_{ch}"].values - blend).reshape(len(ts), 72)
        trm = ts < cut1 - 72
        sd = err[trm].std(0)
        sds[ch] = np.round(np.maximum.accumulate(sd), 1).tolist()
        for name, lo, hi in (("val", cut1, cut2 - 72), ("test", cut2, d.T)):
            k = (ts >= lo) & (ts < hi)
            y = df[f"y_{ch}"].values.reshape(len(ts), 72)[k]
            b = df[f"b_{ch}"].values.reshape(len(ts), 72)[k]
            p = pred.reshape(len(ts), 72)[k]; bl = blend.reshape(len(ts), 72)[k]
            for lo_h, hi_h in N.BUCKETS:
                sl = slice(lo_h - 1, hi_h)
                report.append(dict(ch=ch, split=name, lead=f"{lo_h}-{hi_h}",
                                   base=round(float(np.mean(np.abs(y[:, sl] - b[:, sl]))), 1),
                                   nwp=round(float(np.mean(np.abs(y[:, sl] - p[:, sl]))), 1),
                                   blend=round(float(np.mean(np.abs(y[:, sl] - bl[:, sl]))), 1)))
    json.dump(sds, open("data/processed/fc_sd_b2p.json", "w"))
    r = pd.DataFrame(report)
    r.to_csv("runs/b2p_offline.csv", index=False)
    print(r.to_string(index=False))
