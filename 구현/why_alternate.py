"""Is the day-to-day LLM-vs-raw swing (2024 daily reward, 5-seed mean) systematic or noise?
1) persistence of the swing (autocorrelation, month effect vs 7-day block permutation)
2) can as-of day features (weather regime, C disagreement, LLM confidence, warnings) predict which side wins?"""
import json, numpy as np, pandas as pd
from arb2_exp import load_judgments
from arch import real, arbitrate as A

R = {**json.load(open("runs/arb2/result.json")), **json.load(open("runs/arb2_s234/result.json"))}
avg = lambda a: np.mean([R[f"{a}_s{s}"]["test_daily"] for s in range(5)], 0)
diff = avg("llm") - avg("raw")
days = pd.date_range("2024-01-02", periods=len(diff))
s = pd.Series(diff, index=days)

print("autocorr lag1..7:", [round(s.autocorr(k), 2) for k in range(1, 8)])
rng = np.random.default_rng(0)
def month_F(x):
    g = pd.Series(x, index=days).groupby(days.month)
    return np.sum(g.size() * (g.mean() - x.mean()) ** 2)
obs = month_F(diff); nb = len(diff) // 7
perm = []
for _ in range(4000):
    blk = rng.permutation(nb); idx = (blk[:, None] * 7 + np.arange(7)).ravel()
    perm.append(month_F(np.r_[diff[idx], diff[nb * 7:]]))
print(f"month effect: p(block perm) = {np.mean(np.array(perm) >= obs):.3f}")

# as-of features at 06:00 of each day
idx = json.load(open("data/packets/index.json", encoding="utf-8"))
L = load_judgments("data/packets_out/full_b*.jsonl"); Rw = load_judgments("data/packets_out/rawC.jsonl")
d = real.load(b2p=False); ix = d.index
wrn = pd.read_parquet("data/processed/warnings.parquet")
bydate = {pd.Timestamp(v).normalize(): k for k, v in idx.items()}
rows = []
for day in days:
    pid = bydate.get(day)
    if pid is None or pid not in L or pid not in Rw:
        rows.append({}); continue
    t = int(np.searchsorted(ix, np.datetime64(day + pd.Timedelta(hours=6))))
    f = {}
    for c in A.CH:
        for hz in ("h0_12", "h12_42"):
            l, r = L[pid][c][hz], Rw[pid][c][hz]
            f[f"dis_b_{c}_{hz}"] = abs(l["bias"] - r["bias"])
            f[f"llm_b_{c}_{hz}"] = l["bias"]
        f[f"y24_{c}"] = float(np.nanmean(getattr(d, c)[max(0, t - 24):t]))
    f["llm_conf"] = np.mean([L[pid][c][h]["conf"] for c in A.CH for h in ("h0_12", "h12_42")])
    tau = day + pd.Timedelta(hours=6)
    f["nwarn"] = int(((wrn.TM_FC <= tau) & (wrn.TM_FC > tau - pd.Timedelta(hours=48)) & (wrn.CMD != "3")).sum())
    rows.append(f)
F = pd.DataFrame(rows, index=days)
ok = F.notna().all(1)
F, y = F[ok], s[ok]
print(f"\n{len(y)} days. Spearman corr of daily (LLM-raw) with each as-of feature (|r|>=0.12 shown):")
from scipy.stats import spearmanr
res = []
for k in F.columns:
    r, p = spearmanr(F[k], y); res.append((k, r, p))
for k, r, p in sorted(res, key=lambda z: -abs(z[1])):
    if abs(r) >= 0.12:
        print(f"  {k:22s} r={r:+.2f} p={p:.3f}")
print(f"  (expected max |r| by chance over {len(res)} features ~ {np.sqrt(2*np.log(len(res))/len(y)):.2f})")

# out-of-sample predictability: ridge with 7-day-block CV, sign accuracy on decisive days
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
X = F.values.astype(float); Y = y.values; blk = np.arange(len(Y)) // 28
pred = np.zeros(len(Y))
for b in np.unique(blk):
    tr, te = blk != b, blk == b
    sc = StandardScaler().fit(X[tr]); m = Ridge(alpha=30).fit(sc.transform(X[tr]), Y[tr])
    pred[te] = m.predict(sc.transform(X[te]))
dec = np.abs(Y) > 0.5
print(f"\nCV (28-day blocks): corr(pred, actual) = {np.corrcoef(pred, Y)[0, 1]:+.2f}; "
      f"sign hit on decisive days = {np.mean(np.sign(pred[dec]) == np.sign(Y[dec])):.2f} (n={dec.sum()})")
print(f"oracle-switch gain if we always picked the better side: +{np.sum(np.abs(Y)):.1f}; "
      f"CV-switch gain: {np.sum(np.where(pred > 0, Y, 0)) - 0:+.1f} vs always-raw 0 / always-LLM {Y.sum():+.1f}")
