"""H1 (설계/24): do forward-looking news windows coincide with LARGER errors of the B2' forecaster?
(news as uncertainty/risk level, not as a forecast shift). Offline, no RL, no simulator.
Records: Sonnet extraction, onset - avail >= 6h (no after-the-fact reports), channels wind/pv/demand
(grid -> net-load error |e_wind + e_pv - e_demand|). Window = [onset, min(end, onset+48)] limited to lead <= 72 from
the issue hour avail_h. Error e = y - forecast issued at avail_h (as-of).
Placebos: P1 shift 7-21 days (24h multiples, 10 draws); P2 NWP-matched (same lead, hour, month, decile of the
GSM forecast variable, no active news); P3 same window, another channel. Episode = same channel, onsets within 48h.
Pre-registered success: pooled r = |e|news / |e|placebo >= 1.15 with 95% episode-bootstrap CI lower bound > 1,
2024 alone same direction; sign test (episodes news > placebo) one-sided p < 0.05."""
import json, sys, collections
import numpy as np, pandas as pd
from scipy.stats import binomtest
from arch import real

BASE = sys.argv[1] if len(sys.argv) > 1 else "b2p"          # b2p | persistence
d = real.load(b2p=False); T = d.T; ix = d.index
P = "data/processed/"
if BASE == "b2p":
    FC = {ch: np.load(P + f"b2p_{ch}.npy") for ch in ("wind", "pv", "demand")}
else:
    from arch import forecast as F
    FC = {ch: np.full((T, 72), np.nan) for ch in ("wind", "pv", "demand")}
    for t in range(200, T - 80):
        fc = F.base_forecast(d, t, 72)
        for ch in FC: FC[ch][t] = fc[ch][1]
Y = {ch: getattr(d, ch) for ch in FC}
nwp = pd.read_parquet(P + "nwp.parquet").reindex(ix)
NV = {"wind": nwp["jma_gsm_east_wind_wind_speed_10m_previous_day1"].values,
      "demand": nwp["jma_gsm_jeju_city_temperature_2m_previous_day1"].values,
      "pv": nwp["jma_gsm_jeju_city_cloud_cover_previous_day1"].values}
NV["grid"] = NV["wind"]
recs = json.load(open(P + "signals_sonnet.json", encoding="utf-8"))["records"]


def err(ch, s, tau):
    """|error| of the forecast issued at s for target hours tau (array), nan if unavailable."""
    k = tau - s
    ok = (k >= 0) & (k < 72) & (tau < T) & (s >= 200) & (s < T - 80)
    out = np.full(len(tau), np.nan)
    if not ok.any():
        return out
    tt, kk = tau[ok], k[ok]
    if ch == "grid":
        e = sum(sg * (Y[c][tt] - FC[c][s, kk]) for c, sg in (("wind", 1), ("pv", 1), ("demand", -1)))
    else:
        e = Y[ch][tt] - FC[ch][s, kk]
    out[ok] = np.abs(e)
    return out


active = np.zeros((4, T), bool)
CH = ("wind", "pv", "demand", "grid")
for r in recs:
    a, b = max(r["onset_abs"], 0), min(r["end_abs"], T - 1)
    if b >= a: active[CH.index(r["channel"]), a:b + 1] = True
rng = np.random.default_rng(0)
dec = {ch: pd.qcut(pd.Series(v), 10, labels=False, duplicates="drop").values for ch, v in NV.items()}
rows = []
for i, r in enumerate(recs):
    s, on, en, ch = r["avail_h"], r["onset_abs"], r["end_abs"], r["channel"]
    if on - s < 6 or s < 200 or s >= T - 80:
        continue
    tau = np.arange(on, min(en, on + 48, s + 71) + 1)
    if len(tau) == 0:
        continue
    e_news = np.nanmean(err(ch, s, tau))
    if np.isnan(e_news):
        continue
    p1 = []
    for _ in range(10):
        sh = 24 * int(rng.integers(7, 22)) * (1 if rng.random() < 0.5 else -1)
        v = np.nanmean(err(ch, s + sh, tau + sh)) if 200 <= s + sh < T - 80 else np.nan
        if not np.isnan(v): p1.append(v)
    p2 = []
    lead = tau - s
    for _ in range(10):                       # matched issue hour s2: same hour-of-day, month, NWP decile at onset
        cand = rng.integers(200, T - 80, 400)
        cand = cand[(cand % 24 == s % 24) & (ix.month.values[np.minimum(cand + lead[0], T - 1)] == ix.month[on])
                    & (dec[ch][np.minimum(cand + lead[0], T - 1)] == dec[ch][on])
                    & ~active[CH.index(ch)][np.minimum(cand + lead[0], T - 1)]]
        if len(cand):
            v = np.nanmean(err(ch, int(cand[0]), int(cand[0]) + lead))
            if not np.isnan(v): p2.append(v)
    others = [c for c in CH if c != ch]
    p3 = [np.nanmean(err(c, s, tau)) for c in others]
    # P3 compares on a common scale: ratio to each channel's own typical error at the same leads/hours
    typ = lambda c: np.nanmean([np.nanmean(err(c, s + 24 * k, tau + 24 * k)) for k in (-28, -21, -14, 14, 21, 28)])
    rows.append(dict(i=i, ch=ch, dir=r["direction"], on=on, year=int(ix[on].year), lead=int(on - s),
                     news=e_news, p1=np.mean(p1) if p1 else np.nan, p2=np.mean(p2) if p2 else np.nan,
                     own_typ=typ(ch), p3_norm=np.nanmean([v / max(typ(c), 1e-9) for c, v in zip(others, p3)])))
df = pd.DataFrame(rows)
df = df.sort_values(["ch", "on"])
df["ep"] = (df.groupby("ch")["on"].diff().fillna(1e9) > 48).cumsum()
ep = df.groupby(["ch", "ep"]).agg(year=("year", "first"), news=("news", "mean"), p1=("p1", "mean"),
                                   p2=("p2", "mean"), own=("own_typ", "mean"), p3=("p3_norm", "mean")).reset_index()
ep["n3"] = ep["news"] / ep["own"]


def summary(e, col, label):
    e = e.dropna(subset=[col])
    if len(e) < 3:
        return f"{label:28s} n={len(e)}"
    num, den = (e["n3"], e[col]) if col == "p3" else (e["news"], e[col])
    r = num.sum() / den.sum()
    bs = []
    for _ in range(2000):
        k = rng.integers(0, len(e), len(e)); bs.append(num.values[k].sum() / den.values[k].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    wins = int((num.values > den.values).sum())
    p = binomtest(wins, len(e), 0.5, alternative="greater").pvalue
    return f"{label:28s} r={r:5.2f} CI[{lo:4.2f},{hi:4.2f}] win {wins}/{len(e)} p={p:.3f}"


out = [f"H1 base={BASE}  records={len(df)}  episodes={len(ep)}"]
for col, nm in (("p1", "P1 shift"), ("p2", "P2 NWP-matched"), ("p3", "P3 other-channel(norm)")):
    out.append(summary(ep, col, f"ALL {nm}"))
    out.append(summary(ep[ep.year == 2024], col, f"2024 {nm}"))
    for ch in CH:
        out.append("   " + summary(ep[ep.ch == ch], col, f"{ch} {nm}"))
txt = "\n".join(out)
open(f"runs/h1_uncertainty_{BASE}.txt", "w", encoding="utf-8").write(txt + "\n")
df.to_csv(f"runs/h1_records_{BASE}.csv", index=False)
print(txt)
