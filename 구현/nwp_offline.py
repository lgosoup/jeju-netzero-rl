"""Offline error table (설계/23 step 1): persistence base vs NWP-ML forecaster, by channel and lead bucket.
Issue time t (every 3h), target hour tau = t + h (h = 1..72). NWP feature for tau taken from previous_dayN with the
smallest N such that h <= 24N - 6 (6h release delay, honest lead structure, 23b). Other features: base forecast median
at lead h (persistence+nowcast), last observation (t-1), lead, hour, month, weekday, holiday.
Train t in 2022-01..2023-06, validate 2023H2, test 2024. LightGBM (MAE objective). No simulator integration."""
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import holidays
from arch import real, forecast as F

LEADS = np.arange(1, 73)
BUCKETS = [(1, 6), (7, 18), (19, 42), (43, 72)]


def nwp_day(h):
    return 1 if h <= 18 else 2 if h <= 42 else 3 if h <= 66 else 4


def build(d, nwp, ts):
    kr = holidays.KR(years=[2022, 2023, 2024])
    hol = np.array([ix.date() in kr for ix in d.index])
    cols = {n: [] for n in ("t", "h", "y_wind", "y_pv", "y_demand", "b_wind", "b_pv", "b_demand",
                            "o_wind", "o_pv", "o_demand", "hod", "month", "dow", "hol")}
    feats = {}
    sites = ("jeju_city", "east_wind", "west_wind")
    for t in ts:
        fc = F.base_forecast(d, t, 72)
        tau = t + LEADS - 1
        for k, ch in (("wind", "wind"), ("pv", "pv"), ("demand", "demand")):
            cols[f"y_{k}"].append(getattr(d, ch)[tau]); cols[f"b_{k}"].append(fc[ch][1][LEADS - 1])
            cols[f"o_{k}"].append(np.full(72, getattr(d, ch)[t - 1]))
        cols["t"].append(np.full(72, t)); cols["h"].append(LEADS)
        cols["hod"].append(tau % 24); cols["month"].append(d.index.month.values[tau])
        cols["dow"].append(d.index.dayofweek.values[tau]); cols["hol"].append(hol[tau].astype(int))
        days = np.array([nwp_day(h) for h in LEADS])
        for s in sites:
            for v, mdl, maxd in (("wind_speed_10m", "jma_gsm", 4), ("temperature_2m", "jma_gsm", 4),
                                 ("cloud_cover", "jma_gsm", 4), ("shortwave_radiation", "jma_msm", 2)):
                vals = np.full(72, np.nan)
                for N in range(1, maxd + 1):
                    m = days == N
                    col = f"{mdl}_{s}_{v}_previous_day{N}"
                    if col in nwp and m.any():
                        vals[m] = nwp[col].values[tau[m]]
                if v == "shortwave_radiation":           # MSM only to day 2 -> beyond that unknown
                    vals[days > 2] = np.nan
                feats.setdefault(f"{s}_{v}", []).append(vals)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out.update({k: np.concatenate(v) for k, v in feats.items()})
    return pd.DataFrame(out)


if __name__ == "__main__":
    d = real.load()
    nwp = pd.read_parquet("data/processed/nwp.parquet").reindex(d.index)
    ix = d.index
    cut1, cut2 = int(np.searchsorted(ix, np.datetime64("2023-07-01"))), int(np.searchsorted(ix, np.datetime64("2024-01-01")))
    tr = build(d, nwp, np.arange(200, cut1 - 72, 3))
    va = build(d, nwp, np.arange(cut1, cut2 - 72, 3))
    te = build(d, nwp, np.arange(cut2, d.T - 80, 3))
    base_feats = ["h", "hod", "month", "dow", "hol"]
    nwp_feats = [c for c in tr.columns if any(c.endswith(v) for v in
                 ("wind_speed_10m", "temperature_2m", "cloud_cover", "shortwave_radiation"))]
    rows, models = [], {}
    for ch in ("wind", "pv", "demand"):
        X = base_feats + [f"b_{ch}", f"o_{ch}"] + nwp_feats
        m = lgb.LGBMRegressor(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63,
                              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        m.fit(tr[X], tr[f"y_{ch}"], eval_set=[(va[X], va[f"y_{ch}"])], eval_metric="l1",
              callbacks=[lgb.early_stopping(50, verbose=False)])
        models[ch] = m
        m.booster_.save_model(f"runs/nwp_lgb_{ch}.txt")
        for sp, df in (("val", va), ("test", te)):
            p = m.predict(df[X])
            for lo, hi in BUCKETS:
                k = (df["h"] >= lo) & (df["h"] <= hi)
                if ch == "pv":
                    k &= (df["hod"] >= 7) & (df["hod"] <= 18)
                mb = float(np.mean(np.abs(df.loc[k, f"y_{ch}"] - df.loc[k, f"b_{ch}"])))
                mn = float(np.mean(np.abs(df.loc[k, f"y_{ch}"] - p[k.values])))
                rows.append(dict(ch=ch, split=sp, lead=f"{lo}-{hi}", mae_base=round(mb, 1), mae_nwp=round(mn, 1),
                                 gain_pct=round(100 * (mb - mn) / mb, 1)))
    res = pd.DataFrame(rows)
    res.to_csv("runs/nwp_offline.csv", index=False)
    print(res.to_string(index=False))
    imp = {ch: sorted(zip(models[ch].booster_.feature_name(), models[ch].booster_.feature_importance("gain")),
                      key=lambda z: -z[1])[:6] for ch in models}
    json.dump({ch: [(a, round(float(b))) for a, b in v] for ch, v in imp.items()}, open("runs/nwp_importance.json", "w"), indent=1)
