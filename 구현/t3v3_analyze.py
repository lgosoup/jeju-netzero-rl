"""Track 3 v3 analysis (설계/31). tune: choose one M grid point per kind by total ΔJ over the WHOLE tune set (false
alarms and irrelevant texts included, since a grid point acts on everything the LLM labels as that kind) -> frozen.json.
Both sets: per arm and truth kind, ΔJ / blackout avoided / curtailment, achievement vs ceiling, C-extraction accuracy.
usage: python t3v3_analyze.py tune|test"""
import os, sys, json
import numpy as np, pandas as pd
from t3v3_run import load_jsonl

S = sys.argv[1]
sc = {x["id"]: x for x in json.load(open(f"runs/t3v3/scenarios_{S}.json", encoding="utf-8"))}
df = pd.DataFrame(json.load(open(f"runs/t3v3/sim_{S}{os.environ.get('T3_TAG', '')}.json")))
base = df[df.src == "base"].set_index("sid")
tsb = df[df.src == "tshift_base"].set_index(["sid", "p"])
df = df[~df.src.isin(["base", "tshift_base"])].copy()


def delta(r):
    b = tsb.loc[(r.sid, r.p)] if r.src == "tshift" else base.loc[r.sid]
    return pd.Series(dict(dJ=r.J - b.J, d_uns=b.unserved - r.unserved, d_curt=b.curt - r.curt, d_co2=b.co2 - r.co2))


df = pd.concat([df, df.apply(delta, axis=1)], axis=1)
df["truth"] = df.sid.map(lambda i: sc[i]["kind"])
df["lead"] = df.sid.map(lambda i: sc[i]["lead"])
llm = load_jsonl(os.environ.get("T3_JUDGE", "runs/t3v3/judge") + f"/judge_{S}_*.jsonl")
df["ckind"] = [llm.get(i, {}).get("kind", "none") if s in ("llm", "tshift") else None for i, s in zip(df.sid, df.src)]


def arm_total(src, choice):
    """sum over all scenarios of ΔJ for the arm using choice[kind] (missing rows = no action = 0)."""
    tot = {}
    for sid in sc:
        r = df[(df.sid == sid) & (df.src == src)]
        v = 0.0; u = 0.0; c = 0.0
        for _, x in r.iterrows():
            kind = json.loads(x.p) if x.p else None
            if x.p in choice.values():
                v, u, c = x.dJ, x.d_uns, x.d_curt
        tot[sid] = (v, u, c)
    return tot


if S == "tune":
    frozen = {}
    for kind in ("imp_loss", "exp_loss", "demand_up"):
        g = df[(df.src == "llm") & (df.ckind == kind)]
        if g.empty:
            continue
        s = g.groupby("p").dJ.sum().sort_values(ascending=False)
        print(f"[{kind}] LLM-labelled rows {g.sid.nunique()}  grid sums:", s.round(2).to_dict())
        frozen[kind] = json.loads(s.index[0]) if s.iloc[0] > 0 else None
    frozen = {k: v for k, v in frozen.items() if v is not None}
    json.dump(frozen, open("runs/t3v3/frozen.json", "w"), indent=1)
    print("FROZEN:", frozen)
    choice = {k: json.dumps(v, sort_keys=True) for k, v in frozen.items()}
else:
    choice = {k: json.dumps(v, sort_keys=True) for k, v in json.load(open("runs/t3v3/frozen.json")).items()}

# per-arm results with the frozen choice (oracle 'true' uses its best grid point per scenario = ceiling a)
rows = []
for sid, s in sc.items():
    r = df[df.sid == sid]
    row = dict(sid=sid, truth=s["kind"], lead=s["lead"])
    for src in ("llm", "kw", "shuf", "tshift"):
        x = r[(r.src == src) & (r.p.isin(choice.values()))]
        row[src] = float(x.dJ.iloc[0]) if len(x) else 0.0
        row[src + "_uns"] = float(x.d_uns.iloc[0]) if len(x) else 0.0
        row[src + "_curt"] = float(x.d_curt.iloc[0]) if len(x) else 0.0
    x = r[r.src == "true"]
    row["ceil"] = max(0.0, float(x.dJ.max())) if len(x) else 0.0
    x = r[r.src == "perfect"]
    row["perfect"] = float(x.dJ.iloc[0]) if len(x) else np.nan
    row["base_uns"] = float(base.loc[sid].unserved)
    rows.append(row)
R = pd.DataFrame(rows)
R.to_csv(f"runs/t3v3/result_{S}{os.environ.get('T3_TAG', '')}.csv", index=False)
rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v); bs = [rng.choice(v, len(v)).sum() for _ in range(4000)]
    return round(float(v.sum()), 2), np.round(np.percentile(bs, [2.5, 97.5]), 2).tolist()


print(f"\n== {S}: sums by truth kind (ΔJ; + = better than no response)")
agg = R.groupby("truth")[["llm", "kw", "shuf", "tshift", "ceil", "perfect", "llm_uns", "kw_uns", "base_uns", "llm_curt", "kw_curt"]].sum().round(2)
agg["achieve_llm"] = (agg.llm / agg.ceil.replace(0, np.nan)).round(2)
print(agg.to_string())
print("\nby lead (imp_loss): ", R[R.truth == "imp_loss"].groupby("lead")[["llm", "kw", "ceil", "llm_uns", "base_uns"]].sum().round(2).to_dict("index"))
print("\nTOTAL ΔJ  llm", ci(R.llm), " kw", ci(R.kw), " shuf", ci(R.shuf), " tshift", ci(R.tshift), " ceil", round(R.ceil.sum(), 2))
print("paired llm-kw", ci(R.llm - R.kw), " llm-shuf", ci(R.llm - R.shuf), " llm-tshift", ci(R.llm - R.tshift))
fa = R[R.truth.str.startswith("false") | (R.truth == "irrelevant")]
print("false alarms + irrelevant: llm", round(fa.llm.sum(), 2), " kw", round(fa.kw.sum(), 2))
# C extraction accuracy
acc = pd.DataFrame([dict(truth=s["kind"], ck=llm.get(i, {}).get("kind", "none"), rel=llm.get(i, {}).get("relevant", False),
                         on=llm.get(i, {}).get("onset_h", np.nan), lead=s["lead"]) for i, s in sc.items()])
print("\nC kind confusion (rows truth, cols LLM kind):\n", pd.crosstab(acc.truth, acc.ck))
real = acc[acc.truth.isin(["imp_loss", "exp_loss", "demand_up"])]
print("onset |error| median (h):", float(np.nanmedian(np.abs(real.on - real.lead))))
