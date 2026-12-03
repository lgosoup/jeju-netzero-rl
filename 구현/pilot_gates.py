"""Pilot gates for the track-2 LLM context packets (설계/28). Reads data/packets_out/pilot2_b*.jsonl.
G1 schema pass >= 98% | G2 rerun/anchor agreement (weighted kappa >= 0.6) | G3 per-field mode share <= 70% |
G4 spread=high predicts top-third realized error of the operational forecaster (cross-fitted B2') over the
   horizon, AUC >= 0.6, and adds information over raw features (likelihood-ratio p < 0.1); bias sign accuracy.
Output runs/pilot_gates.json"""
import json, glob, collections
import numpy as np, pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score, cohen_kappa_score
from sklearn.linear_model import LogisticRegression
from arch import real, arbitrate as A

CH, HZ = ("wind", "pv", "demand"), ("h0_12", "h12_42")
SP = {"low": 0, "med": 1, "high": 2}
recs, bad, n = collections.defaultdict(list), 0, 0
for f in sorted(glob.glob("data/packets_out/pilot2_b*.jsonl")):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        n += 1
        try:
            r = json.loads(line)
            for c in CH:
                for h in HZ:
                    x = r[c][h]
                    assert int(x["bias"]) in (-2, -1, 0, 1, 2) and x["spread"] in SP and 0 <= float(x["conf"]) <= 1
            recs[r["id"]].append(r)
        except Exception:
            bad += 1
out = {"G1_schema_pass": round(1 - bad / max(n, 1), 3), "n_lines": n, "n_ids": len(recs)}
plan = json.load(open("data/packets_out/pilot_plan_v2.json"))
# G2: agreement on ids judged more than once (reruns + anchors)
a_b, b_b, a_s, b_s = [], [], [], []
for pid, rs in recs.items():
    if len(rs) < 2:
        continue
    for i in range(1, len(rs)):
        for c in CH:
            for h in HZ:
                a_b.append(rs[0][c][h]["bias"]); b_b.append(rs[i][c][h]["bias"])
                a_s.append(SP[rs[0][c][h]["spread"]]); b_s.append(SP[rs[i][c][h]["spread"]])
if a_b:
    out["G2_kappa_bias"] = round(cohen_kappa_score(a_b, b_b, weights="linear"), 3)
    out["G2_kappa_spread"] = round(cohen_kappa_score(a_s, b_s, weights="linear"), 3)
    out["G2_pairs"] = len(a_b) // 6
# first judgement per id from here on
one = {pid: rs[0] for pid, rs in recs.items()}
mode = {}
for c in CH:
    for h in HZ:
        for fld in ("bias", "spread"):
            v = [r[c][h][fld] for r in one.values()]
            mode[f"{c}.{h}.{fld}"] = round(collections.Counter(v).most_common(1)[0][1] / len(v), 2)
out["G3_mode_share"] = mode
out["G3_max_mode"] = max(mode.values())
# G4: realized error of the operational forecaster over each horizon
idx = json.load(open("data/packets/index.json", encoding="utf-8"))
d = real.load(b2p=False); ix = d.index
B = {c: np.load(f"data/processed/b2pcf_{c}.npy") for c in CH}
pers = A.persistence_cache(d)
Cn = np.load("data/processed/C_sonnet.npy")
X, _ = A.features(d, pers, B, Cn)
rows = []
for pid, r in one.items():
    t = int(np.searchsorted(ix, np.datetime64(idx[pid])))
    for c in CH:
        for h, (a, b) in zip(HZ, ((0, 12), (12, 42))):
            k = np.arange(a, b)
            y, f = getattr(d, c)[t + k], B[c][t, k]
            if c == "pv":
                m = ((t + k) % 24 >= 8) & ((t + k) % 24 <= 16)
                if not m.any():
                    continue
                y, f = y[m], f[m]
            e = y - f
            rows.append(dict(id=pid, ch=c, hz=h, mae=float(np.mean(np.abs(e))), me=float(np.mean(e)),
                             spread=SP[r[c][h]["spread"]], bias=int(r[c][h]["bias"]), conf=float(r[c][h]["conf"]),
                             x_dis=X[c][t, 0], x_rec=X[c][t, 1], x_abs_rec=abs(X[c][t, 1])))
df = pd.DataFrame(rows)
g4 = {}
for (c, h), g in df.groupby(["ch", "hz"]):
    top = (g.mae >= g.mae.quantile(2 / 3)).astype(int)
    res = dict(n=len(g))
    if top.nunique() == 2 and g.spread.nunique() > 1:
        res["auc_spread"] = round(roc_auc_score(top, g.spread), 3)
        base = g[["x_dis", "x_abs_rec"]].values
        full = np.c_[base, g.spread.values]
        def ll(Z):
            p_ = LogisticRegression(C=1e4, max_iter=1000).fit(Z, top).predict_proba(Z)[:, 1]
            return float(np.sum(np.log(np.clip(np.where(top == 1, p_, 1 - p_), 1e-9, 1))))
        lr = 2 * (ll(full) - ll(base))
        res["LR_p_over_raw"] = round(float(chi2.sf(max(lr, 0), 1)), 3)
    nz = g[g.bias != 0]
    if len(nz) >= 5:
        res["bias_sign_acc"] = round(float(np.mean(np.sign(nz.bias) == np.sign(nz.me))), 3); res["n_bias_nonzero"] = len(nz)
    g4[f"{c}.{h}"] = res
out["G4"] = g4
json.dump(out, open("runs/pilot_gates.json", "w"), indent=1, ensure_ascii=False)
df.to_csv("runs/pilot_rows.csv", index=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
