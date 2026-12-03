"""G4 with a stronger raw-feature baseline (fair comparison): disagreement, recent error, NWP mean & max wind over
the horizon, NWP mean cloud, mean radiation, temperature, number of active warnings. Does LLM spread add info?"""
import json, numpy as np, pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("runs/pilot_rows.csv")
idx = json.load(open("data/packets/index.json", encoding="utf-8"))
nwp = pd.read_parquet("data/processed/nwp.parquet")
SITES = ("jeju_city", "east_wind", "west_wind")
def nw(var, model, tau, a, b):
    vals = []
    for h in range(max(a, 1), b + 1):
        N = 1 if h <= 18 else 2
        t = tau + pd.Timedelta(hours=h)
        vals.append(np.nanmean([nwp.at[t, f"{model}_{s}_{var}_previous_day{N}"] for s in SITES]))
    return np.nanmean(vals), np.nanmax(vals)
rows = []
for r in df.itertuples():
    tau = pd.Timestamp(idx[r.id]); a, b = (0, 12) if r.hz == "h0_12" else (12, 42)
    wm, wx = nw("wind_speed_10m", "jma_gsm", tau, a, b)
    cm, _ = nw("cloud_cover", "jma_gsm", tau, a, b)
    sm, _ = nw("shortwave_radiation", "jma_msm", tau, a, b)
    tm, _ = nw("temperature_2m", "jma_gsm", tau, a, b)
    txt = open(f"data/packets/p_{r.id}.txt", encoding="utf-8").read()
    nwarn = 0 if "현황(제주, 이 시점 기준)]\n  없음" in txt else txt.split("특보 현황(제주, 이 시점 기준)]")[1].split("\n")[1].count(",") + 1
    rows.append(dict(wm=wm, wx=wx, cm=cm, sm=sm, tm=tm, nwarn=nwarn))
df = pd.concat([df, pd.DataFrame(rows)], axis=1)
out = {}
for (c, h), g in df.groupby(["ch", "hz"]):
    y = (g.mae >= g.mae.quantile(2 / 3)).astype(int).values
    base = StandardScaler().fit_transform(g[["x_dis", "x_abs_rec", "wm", "wx", "cm", "sm", "tm", "nwarn"]].fillna(0).values)
    full = np.c_[base, g.spread.values, g.conf.values]
    def ll(Z):
        p = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y).predict_proba(Z)[:, 1]
        return float(np.sum(np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-9, 1))))
    lr = 2 * (ll(full) - ll(base))
    # out-of-sample AUC via 5-fold CV (base vs base+LLM)
    from sklearn.model_selection import cross_val_predict
    pb = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), base, y, cv=5, method="predict_proba")[:, 1]
    pf = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), full, y, cv=5, method="predict_proba")[:, 1]
    out[f"{c}.{h}"] = dict(auc_llm_alone=round(roc_auc_score(y, g.spread), 3), cv_auc_raw=round(roc_auc_score(y, pb), 3),
                           cv_auc_raw_plus_llm=round(roc_auc_score(y, pf), 3), LR_p=round(float(chi2.sf(max(lr, 0), 2)), 4))
json.dump(out, open("runs/pilot_g4_strict.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
