"""Track 3 analysis of the 2022-23 counterfactual grid (설계/29 v2 criteria, set before looking at results).
Per class: for each candidate, sum/mean dJ, win/lose share (|dJ| > THR), sign-test p. Adoption: sum > 0, win >= 60%,
lose <= 25%, and the selection-inclusive bootstrap (re-pick the best candidate in every resample, week blocks)
gives a 5% lower bound > 0 for the picked rule's sum. Descriptive-only classes are reported, never adopted.
Then, if event judgments exist: dose-response by LLM severity vs numeric severity.
usage: python track3_analyze.py  -> runs/track3/rules.json"""
import json, numpy as np, pandas as pd
from scipy.stats import binomtest

THR, DESCRIPTIVE = 0.05, {"heat", "typhoon"}
df = pd.DataFrame(json.load(open("runs/track3/cf.json")))
df["combo_s"] = df.combo.astype(str)
df["week"] = pd.to_datetime(df.start).dt.to_period("W").astype(str)
rng = np.random.default_rng(0)


def table(g):
    t = g.groupby("combo_s").agg(n=("dJ", "size"), sum_dJ=("dJ", "sum"), mean_dJ=("dJ", "mean"),
                                 win=("dJ", lambda x: np.mean(x > THR)), lose=("dJ", lambda x: np.mean(x < -THR)),
                                 dres=("dres", "sum"), dcurt=("dcurt", "sum"), dsoc=("dsoc_end", "mean"))
    t["p_sign"] = [binomtest(int((g[g.combo_s == c].dJ > THR).sum()),
                             max(1, int((g[g.combo_s == c].dJ.abs() > THR).sum()))).pvalue for c in t.index]
    return t.sort_values("sum_dJ", ascending=False)


def eligible(t):
    return t[(t.sum_dJ > 0) & (t.win >= 0.6) & (t.lose <= 0.25)]


def sel_boot(g, B=2000):
    """selection-inclusive: resample week blocks, re-pick best eligible-by-sum candidate, record its sum."""
    weeks = g.week.unique(); piv = g.pivot_table(index="ep", columns="combo_s", values="dJ")
    wk = g.drop_duplicates("ep").set_index("ep").week
    out = []
    for _ in range(B):
        w = rng.choice(weeks, len(weeks))
        eps = np.concatenate([wk.index[wk == x].values for x in w])
        s = piv.loc[eps].sum()
        out.append(s.max())
    return np.percentile(out, 5)


rules = {}
for cls, g in df.groupby("cls"):
    t = table(g)
    print(f"\n== {cls} ({g.ep.nunique()} episodes{', descriptive only' if cls in DESCRIPTIVE else ''})")
    print(t.head(6).round(3).to_string())
    ident = [c for c in t.index if all(v in (0, 1) for v in eval(c).values())]   # identity candidate (dJ = 0)
    e = eligible(t.drop(index=ident))
    if cls in DESCRIPTIVE or e.empty:
        rules[cls] = None
        print("  -> no rule (", "descriptive" if cls in DESCRIPTIVE else "no candidate meets criteria", ")")
        continue
    best = e.index[0]
    lb = sel_boot(g)
    # year cross-check: pick on one year, score the picked rule on the other (both must be > 0)
    yr = pd.to_datetime(g.start).dt.year
    cv = []
    for a, b in ((2022, 2023), (2023, 2022)):
        ta = table(g[yr == a]).drop(index=ident, errors="ignore")
        pick = ta.index[0] if len(ta) and ta.sum_dJ.iloc[0] > 0 else None
        cv.append(float(g[(yr == b) & (g.combo_s == pick)].dJ.sum()) if pick else 0.0)
    print(f"  year cross-check (pick 2022->score 2023, pick 2023->score 2022): {np.round(cv, 2)}")
    ok = lb > 0 and min(cv) > 0
    rules[cls] = eval(best) if ok else None
    print(f"  -> candidate {best}: sum {e.sum_dJ.iloc[0]:.2f}, win {e.win.iloc[0]:.2f}, lose {e.lose.iloc[0]:.2f}, "
          f"selection-inclusive 5% LB {lb:.2f} -> {'ADOPT' if ok else 'reject'}")
json.dump(rules, open("runs/track3/rules.json", "w"), indent=1)
print("\nrules:", rules)
