"""Track 3: per-episode severity s in {0,1,2} from (a) the LLM event judgment and (b) a numeric rule with the same
3 levels (설계/29 v2, fair comparator): tertiles (cut on 2022-23 episodes of the class) of an as-of intensity score,
raised to 2 when a 경보(LVL 3) of the class is active at the start.
intensity: wind/typhoon = max NWP 10 m wind next 24 h; heat = max NWP temperature; snowcold = -min NWP temperature;
rain = mean NWP cloud cover next 24 h; holiday = holiday length (days).
usage: python track3_severity.py -> runs/track3/severity.json {episode index: {llm_s, num_s, llm: {...}}}"""
import json, glob, numpy as np, pandas as pd

eps = json.load(open("runs/track3/episodes.json"))
idx = json.load(open("data/event_packets/index.json", encoding="utf-8"))
J = {}
for f in glob.glob("data/event_packets_out/evt_b*.jsonl"):
    for l in open(f, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); J[r["id"]] = r
by_start = {(v["cls"], v["start"]): k for k, v in idx.items()}
nwp = pd.read_parquet("data/processed/nwp.parquet")
w = pd.read_parquet("data/processed/warnings.parquet"); w["known"] = w[["TM_FC", "TM_IN"]].max(axis=1)
CODES = {"wind": ("W", "T"), "typhoon": ("W", "T"), "heat": ("H",), "snowcold": ("S", "C"), "rain": ("R",)}
S = ("jeju_city", "east_wind", "west_wind")


def nwp_series(var, tau):
    v = []
    for h in range(1, 25):
        N = 1 if h <= 18 else 2
        t = tau + pd.Timedelta(hours=h)
        if t in nwp.index:
            v.append(np.nanmean([nwp.at[t, f"jma_gsm_{s}_{var}_previous_day{N}"] for s in S]))
    return np.array(v, float)


rows = []
for i, e in enumerate(eps):
    k = by_start.get((e["cls"], e["start"]))
    if k is None:
        continue
    tau = pd.Timestamp(idx[k]["tau"]); c = e["cls"]
    if c in ("wind", "typhoon"):
        x = np.nanmax(nwp_series("wind_speed_10m", tau))
    elif c == "heat":
        x = np.nanmax(nwp_series("temperature_2m", tau))
    elif c == "snowcold":
        x = -np.nanmin(nwp_series("temperature_2m", tau))
    elif c == "rain":
        x = np.nanmean(nwp_series("cloud_cover", tau))
    else:
        x = (pd.Timestamp(e["end"]) - pd.Timestamp(e["win_start"])).total_seconds() / 86400
    warn2 = False
    if c in CODES:
        s_ = w[w.WRN.isin(CODES[c]) & (w.known <= tau) & (w.known > tau - pd.Timedelta(hours=48)) & ~w.CMD.isin(["3", "7"])]
        warn2 = bool((s_.LVL.astype(str) == "3").any())          # 3 = 경보
    rows.append(dict(ep=i, cls=c, yr=tau.year, x=x, warn2=warn2, llm_s=J[k]["severity"], llm=J[k]))
df = pd.DataFrame(rows)
out = {}
for c, g in df.groupby("cls"):
    tr = g[g.yr < 2024].x.dropna()
    q1, q2 = (np.quantile(tr, [1 / 3, 2 / 3]) if len(tr) >= 3 else (np.inf, np.inf))
    for r in g.itertuples():
        if c == "holiday":                      # lengths are mostly 1 day (tertiles tie): 1 day / 2 days / 3+ days
            s = 0 if r.x < 1.5 else 1 if r.x < 2.5 else 2
        else:
            s = 0 if not np.isfinite(r.x) else (0 if r.x < q1 else 1 if r.x < q2 else 2)
        out[int(r.ep)] = dict(cls=c, llm_s=int(r.llm_s), num_s=int(2 if r.warn2 else s), llm=r.llm)
json.dump(out, open("runs/track3/severity.json", "w", encoding="utf-8"), ensure_ascii=False)
d = pd.DataFrame(out).T
print(pd.crosstab([d.cls, d.llm_s], d.num_s))
