"""Non-LLM C with the SAME schema as the LLM packets (설계/28 비교군 ③): from raw numeric features only
(source disagreement, recent error, NWP mean/max wind, cloud, radiation, temperature, temperature change vs last
24h obs, weekday/holiday, active warnings), ridge models predict each (channel, horizon) realized mean error of
the operational forecaster (cross-fitted B2') and its |error|; cross-fitted by half-year blocks (no in-sample
advantage); discretized to bias -2..2 / spread low-med-high with thresholds from the training years.
Output data/packets_out/rawC.jsonl (one line per packet id, same format as the LLM output)."""
import json, numpy as np, pandas as pd, holidays
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from arch import real, arbitrate as A

idx = json.load(open("data/packets/index.json", encoding="utf-8"))
d = real.load(b2p=False); ix = d.index
B = {c: np.load(f"data/processed/b2pcf_{c}.npy") for c in A.CH}
pers = A.persistence_cache(d)
X, _ = A.features(d, pers, B, np.load("data/processed/C_sonnet.npy"))
nwp = pd.read_parquet("data/processed/nwp.parquet"); asos = pd.read_parquet("data/processed/asos.parquet")
wrn = pd.read_parquet("data/processed/warnings.parquet")
kr = holidays.KR(years=[2022, 2023, 2024]); S = ("jeju_city", "east_wind", "west_wind")
HZ = {"h0_12": (0, 12), "h12_42": (12, 42)}


def nw(var, model, tau, a, b):
    v = []
    for h in range(max(a, 1), b + 1):
        N = 1 if h <= 18 else 2
        t = tau + pd.Timedelta(hours=h)
        v.append(np.nanmean([nwp.at[t, f"{model}_{s}_{var}_previous_day{N}"] for s in S]))
    v = np.array(v, float)
    return (np.nanmean(v) if np.isfinite(v).any() else 0.0), (np.nanmax(v) if np.isfinite(v).any() else 0.0)


rows = []
for pid, ts in idx.items():
    tau = pd.Timestamp(ts); t = int(np.searchsorted(ix, np.datetime64(tau)))
    to = asos.loc[tau - pd.Timedelta(hours=24):tau - pd.Timedelta(hours=1), "184_TA"].mean()
    nwarn = int(((wrn.TM_FC <= tau) & (wrn.TM_FC > tau - pd.Timedelta(hours=48)) & (wrn.CMD != "3")).sum())
    for c in A.CH:
        for hz, (a, b) in HZ.items():
            wm, wx = nw("wind_speed_10m", "jma_gsm", tau, a, b); cm, _ = nw("cloud_cover", "jma_gsm", tau, a, b)
            sm, _ = nw("shortwave_radiation", "jma_msm", tau, a, b); tm, _ = nw("temperature_2m", "jma_gsm", tau, a, b)
            day = tau + pd.Timedelta(hours=(a + b) // 2)
            k = np.arange(a, b); y, f = getattr(d, c)[t + k], B[c][t, k]
            if c == "pv":
                m = ((t + k) % 24 >= 8) & ((t + k) % 24 <= 16); y, f = (y[m], f[m]) if m.any() else (y, f)
            e = y - f
            rows.append(dict(id=pid, tau=tau, ch=c, hz=hz, me=float(np.nanmean(e)), mae=float(np.nanmean(np.abs(e))),
                             f=[X[c][t, 0], X[c][t, 1], wm, wx, cm, sm, tm, tm - (to if np.isfinite(to) else tm),
                                abs(tm - 18), float(day.day_of_week >= 5), float(day.date() in kr), nwarn]))
df = pd.DataFrame(rows)
df["blk"] = (df.tau.dt.year - 2022) * 2 + (df.tau.dt.month > 6)
out = {}
for (c, hz), g in df.groupby(["ch", "hz"]):
    F = np.nan_to_num(np.array(g.f.tolist(), float))
    pb, pa = np.zeros(len(g)), np.zeros(len(g))
    for k in g.blk.unique():
        tr = (g.blk != k).values & (g.blk < 4).values & np.isfinite(g.me.values) & np.isfinite(g.mae.values)  # never fit on 2024
        sc = StandardScaler().fit(F[tr])
        mb = Ridge(alpha=10).fit(sc.transform(F[tr]), g.me.values[tr]); ma = Ridge(alpha=10).fit(sc.transform(F[tr]), g.mae.values[tr])
        te = (g.blk == k).values
        pb[te] = mb.predict(sc.transform(F[te])); pa[te] = ma.predict(sc.transform(F[te]))
    trm = (g.blk < 4).values
    s = np.std(pb[trm]) + 1e-9
    q1, q2 = np.quantile(pa[trm], [1 / 3, 2 / 3])
    for pid, b_, a_ in zip(g.id, pb, pa):
        bias = int(np.clip(np.round(b_ / s), -2, 2))
        spread = "low" if a_ < q1 else "med" if a_ < q2 else "high"
        out.setdefault(pid, {"id": pid})[c] = out.get(pid, {}).get(c, {})
        out[pid][c][hz] = dict(bias=bias, spread=spread, conf=0.6, reason="raw")
with open("data/packets_out/rawC.jsonl", "w", encoding="utf-8") as fo:
    for pid, r in out.items():
        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
print("rawC packets", len(out))
