"""Track 3 step 3 (설계/29): severity-gated rules. Same candidates and same adoption criteria as track3_analyze.py,
the rule is applied only to episodes whose severity passes a gate (s == 2, or s >= 1); severity from the LLM event
judgment or from the numeric 3-level rule (track3_severity.py). Win/lose shares are over the episodes it is applied to.
Also: dose-response = mean dJ of each class's best ungated candidate by severity level.
usage: python track3_gate.py -> runs/track3/rules_gated.json"""
import json, numpy as np, pandas as pd

THR, DESCRIPTIVE = 0.05, {"heat", "typhoon"}
df = pd.DataFrame(json.load(open("runs/track3/cf.json")))
sev = json.load(open("runs/track3/severity.json", encoding="utf-8"))
df["combo_s"] = df.combo.astype(str)
df["llm_s"] = df.ep.map(lambda i: sev.get(str(i), {}).get("llm_s", np.nan))
df["num_s"] = df.ep.map(lambda i: sev.get(str(i), {}).get("num_s", np.nan))
df["yr"] = pd.to_datetime(df.start).dt.year
df["week"] = pd.to_datetime(df.start).dt.to_period("W").astype(str)
rng = np.random.default_rng(0)
GATES = {"s2": lambda s: s >= 2, "s1": lambda s: s >= 1}
ident = lambda c: all(v in (0, 1) for v in eval(c).values())


def score(g):
    a = g[g.applied]
    return dict(sum=float(g.dJg.sum()), n_app=int(len(a)), win=float(np.mean(a.dJ > THR)) if len(a) else 0.0,
                lose=float(np.mean(a.dJ < -THR)) if len(a) else 0.0)


print("dose-response: mean dJ of the best ungated candidate, by severity (LLM | numeric)")
out = {}
for cls, g0 in df.groupby("cls"):
    best = g0[~g0.combo_s.map(ident)].groupby("combo_s").dJ.sum().idxmax()
    b = g0[g0.combo_s == best]
    dr = {src: b.groupby(src).dJ.agg(["size", "mean"]).round(3).to_dict("index") for src in ("llm_s", "num_s")}
    print(f"  {cls:9s} {best}\n      LLM {dr['llm_s']}\n      num {dr['num_s']}")
    if cls in DESCRIPTIVE:
        continue
    for src in ("llm_s", "num_s"):
        rows = []
        for c, gc in g0[~g0.combo_s.map(ident)].groupby("combo_s"):
            for gn, gf in GATES.items():
                x = gc.assign(applied=gf(gc[src]))
                x["dJg"] = np.where(x.applied, x.dJ, 0.0)
                s = score(x)
                cv = []
                for a, bb in ((2022, 2023), (2023, 2022)):
                    cv.append((float(x[x.yr == a].dJg.sum()), float(x[x.yr == bb].dJg.sum())))
                rows.append(dict(combo=c, gate=gn, **s, cv=cv))
        r = pd.DataFrame(rows).sort_values("sum", ascending=False)
        ok = r[(r["sum"] > 0) & (r.win >= 0.6) & (r.lose <= 0.25)]
        top = r.iloc[0]
        print(f"    [{cls} | {src}] top: {top.combo} gate {top.gate}: sum {top['sum']:.2f}, applied {top.n_app}, "
              f"win {top.win:.2f}, lose {top.lose:.2f}  | eligible {len(ok)}")
        rule = None
        if len(ok):
            e = ok.iloc[0]
            # year cross-check: pick the best (combo, gate) on one year, score it on the other
            cvv = []
            for a, bb in ((2022, 2023), (2023, 2022)):
                ra = []
                for (c, gn) in r[["combo", "gate"]].itertuples(index=False):
                    x = g0[g0.combo_s == c]; m = GATES[gn](x[src])
                    ra.append((float(x[(x.yr == a) & m].dJ.sum()), float(x[(x.yr == bb) & m].dJ.sum())))
                k = int(np.argmax([u for u, _ in ra])); cvv.append(ra[k][1] if ra[k][0] > 0 else 0.0)
            # selection-inclusive bootstrap over week blocks (re-pick best combo x gate each resample)
            weeks = g0.week.unique(); wk = g0.drop_duplicates("ep").set_index("ep").week
            piv = {}
            for (c, gn) in r[["combo", "gate"]].itertuples(index=False):
                x = g0[g0.combo_s == c].set_index("ep")
                piv[(c, gn)] = np.where(GATES[gn](x[src]), x.dJ, 0.0)
                epi = x.index.values
            P = pd.DataFrame(piv, index=epi)
            bs = []
            for _ in range(2000):
                w = rng.choice(weeks, len(weeks))
                eps = np.concatenate([wk.index[wk == z].values for z in w])
                bs.append(P.loc[eps].sum().max())
            lb = float(np.percentile(bs, 5))
            adopt = lb > 0 and min(cvv) > 0
            print(f"      eligible best {e.combo} gate {e.gate}: sum {e['sum']:.2f}; year-CV {np.round(cvv, 2)}; "
                  f"sel-boot 5% LB {lb:.2f} -> {'ADOPT' if adopt else 'reject'}")
            if adopt:
                rule = dict(combo=eval(e.combo), gate=e.gate)
        out[f"{cls}|{src}"] = rule
json.dump(out, open("runs/track3/rules_gated.json", "w"), indent=1)
print("\nrules:", out)
