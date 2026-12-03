"""Why do LLM C and raw C give the same operating result (설계/28 최종)? Signal-level diagnosis, no simulation.
Per (channel, horizon): agreement between the two C, each one's correlation with the realized mean error of the
operational forecaster (cross-fitted B2'), LLM's partial correlation given raw, and how big the applied median
shift (g1 * cb) actually is under the learned thetas. Splits: 2022-23 (train years) and 2024."""
import json, numpy as np, pandas as pd
from arb2_exp import load_judgments
from arch import real, arbitrate as A

idx = json.load(open("data/packets/index.json", encoding="utf-8"))
d = real.load(b2p=False); ix = d.index
B = {c: np.load(f"data/processed/b2pcf_{c}.npy") for c in A.CH}
L = load_judgments("data/packets_out/full_b*.jsonl"); R = load_judgments("data/packets_out/rawC.jsonl")
SP = {"low": -1, "med": 0, "high": 1}
HZ = {"h0_12": (0, 12), "h12_42": (12, 42)}
rows = []
for pid, ts in idx.items():
    if pid not in L or pid not in R:
        continue
    tau = pd.Timestamp(ts); t = int(np.searchsorted(ix, np.datetime64(tau)))
    for c in A.CH:
        for hz, (a, b) in HZ.items():
            k = np.arange(a, b); k = k[t + k < d.T]
            y, f = getattr(d, c)[t + k], B[c][t, k]
            if c == "pv":
                m = ((t + k) % 24 >= 8) & ((t + k) % 24 <= 16); y, f = y[m], f[m]
            e = y - f
            l, r = L[pid][c][hz], R[pid][c][hz]
            rows.append(dict(yr=tau.year, ch=c, hz=hz, me=np.nanmean(e), mae=np.nanmean(np.abs(e)),
                             lb=l["bias"] * l["conf"], rb=r["bias"] * r["conf"], ls=SP[l["spread"]] * l["conf"],
                             rs=SP[r["spread"]] * r["conf"], lconf=l["conf"]))
df = pd.DataFrame(rows).dropna()


def pcor(x, y, z):
    Z = np.c_[np.ones(len(z)), z]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]


print("bias: corr(LLM,raw) | sign agree | %nonzero L/R | r(me): LLM raw | LLM|raw partial | R2 raw -> raw+LLM")
for (c, hz), g0 in df.groupby(["ch", "hz"]):
    for per, g in (("22-23", g0[g0.yr < 2024]), ("2024", g0[g0.yr == 2024])):
        lb, rb, me = g.lb.values, g.rb.values, g.me.values
        r2 = lambda X: 1 - np.var(me - X @ np.linalg.lstsq(X, me, rcond=None)[0]) / np.var(me)
        one = np.ones(len(g))
        print(f"{c:6s} {hz:6s} {per}  {np.corrcoef(lb, rb)[0, 1]:+.2f} | {np.mean(np.sign(lb) == np.sign(rb)):.2f} | "
              f"{np.mean(lb != 0):.2f}/{np.mean(rb != 0):.2f} | {np.corrcoef(lb, me)[0, 1]:+.2f} {np.corrcoef(rb, me)[0, 1]:+.2f} | "
              f"{pcor(lb, me, rb):+.2f} | {r2(np.c_[one, rb]):.3f} -> {r2(np.c_[one, rb, lb]):.3f}")
print("\nspread: corr(LLM,raw) | r(mae): LLM raw | LLM|raw partial")
for (c, hz), g0 in df.groupby(["ch", "hz"]):
    for per, g in (("22-23", g0[g0.yr < 2024]), ("2024", g0[g0.yr == 2024])):
        print(f"{c:6s} {hz:6s} {per}  {np.corrcoef(g.ls, g.rs)[0, 1]:+.2f} | {np.corrcoef(g.ls, g.mae)[0, 1]:+.2f} "
              f"{np.corrcoef(g.rs, g.mae)[0, 1]:+.2f} | {pcor(g.ls.values, g.mae.values, g.rs.values):+.2f}")

# size of the applied median shift under learned thetas: beta = g1*cb (SD units), and error scale
th = {}
for f in ("runs/arb2/train.json", "runs/arb2_s234/train.json"):
    th.update(json.load(open(f))["arms"])
print("\napplied |beta| (SD units, mean over packets x seeds) vs |me|/SD of forecast error, 2024")
for i, c in enumerate(A.CH):
    g = df[(df.ch == c) & (df.yr == 2024) & (df.hz == "h0_12")]
    sd = np.std(g.me)
    for arm, col in (("llm", "lb"), ("raw", "rb")):
        g1 = np.array([np.array(th[f"{arm}_s{s}"]["theta"]).reshape(3, 7)[i, 6] for s in range(5)])
        print(f"{c:6s} {arm}: g1 {np.round(g1, 2)}  mean|beta| {np.mean(np.abs(g1[:, None] * g[col].values[None])):.3f}"
              f"   typical |me| {np.mean(np.abs(g.me)):.1f} MW, sd(me) {sd:.1f}")

# seed noise vs effect: MDE for 5 vs 5 seeds
res = {**json.load(open("runs/arb2/result.json")), **json.load(open("runs/arb2_s234/result.json"))}
for arm in ("llm", "raw"):
    v = [res[f"{arm}_s{s}"]["test"] for s in range(5)]
    print(arm, "test per seed", v)
sd = np.mean([np.std([res[f"{a}_s{s}"]["test"] for s in range(5)], ddof=1) for a in ("llm", "raw")])
print(f"seed SD ~{sd:.1f} -> 80%-power MDE for 5v5 seeds ~{2.8 * sd * np.sqrt(2 / 5):.0f}")
