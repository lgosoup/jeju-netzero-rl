"""Track 3 final evaluation on 2024, once (설계/29 결과 2): rain episodes only (the only adopted rule).
Arms: rule (numeric s == 2 -> beta_pv 0.8) | always (all rain episodes) | llm_s2 (same correction, LLM s == 2 gate) |
placebo (the rule's applied episodes shifted to random non-overlapping dates of the same length, same month +-1, 30 draws).
Isolated counterfactual per episode vs no correction, same start SOC (track-2 world as deployed).
usage: python track3_eval.py [workers] -> runs/track3/eval2024.json"""
import sys, json, multiprocessing as mp
import numpy as np, pandas as pd
import track3_cf as T
from arch.config import D_IDENTITY

RULE = dict(beta_pv=0.8, res_add=0)
N_PLACEBO = 30

if __name__ == "__main__":
    from arch import real
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    eps = json.load(open("runs/track3/episodes.json"))
    sev = json.load(open("runs/track3/severity.json", encoding="utf-8"))
    d = real.load(b2p=False); ix = d.index; ref = T.soc_ref(d)
    D = dict(D_IDENTITY); D.update(RULE)
    rain = [(i, e) for i, e in enumerate(eps) if e["cls"] == "rain" and pd.Timestamp(e["start"]).year == 2024
            and pd.Timestamp(e["end"]) < pd.Timestamp("2024-12-20")]
    busy = [(pd.Timestamp(e["start"]), pd.Timestamp(e["end"])) for e in eps if e["cls"] in ("rain", "snowcold", "typhoon")]
    rng = np.random.default_rng(2024)
    jobs, keys = [], []

    def add(tag, i, ep):
        t0, t1, dec = T.decisions(ep, D, ix)
        L = int(min(t1 - t0 + T.TAIL, T.MAX_SEG, d.T - 300 - t0))
        jobs.append((t0, L, float(ref[t0]), [])); keys.append((tag, i, "base"))
        jobs.append((t0, L, float(ref[t0]), dec)); keys.append((tag, i, "adj"))

    for i, e in rain:
        add("real", i, e)
    applied = [i for i, e in rain if sev[str(i)]["num_s"] == 2]
    for k in range(N_PLACEBO):
        for i in applied:
            e = eps[i]; a, b = pd.Timestamp(e["start"]), pd.Timestamp(e["end"])
            for _ in range(200):
                s = a + pd.Timedelta(days=int(rng.integers(-40, 41)), hours=int(rng.integers(0, 24)))
                f = s + (b - a)
                if abs((s - a).days) >= 3 and s.year == 2024 and f < pd.Timestamp("2024-12-20") and \
                        not any(s < y and f > x for x, y in busy):
                    add(f"pl{k}", i, dict(cls="rain", start=str(s), end=str(f)))
                    break
    print(len(rain), "rain episodes 2024;", len(applied), "with numeric s=2;", len(jobs), "segments", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=T._init) as pool:
        res = pool.map(T._seg, jobs, chunksize=4)
    R = {}
    for (tag, i, kind), r in zip(keys, res):
        R.setdefault((tag, i), {})[kind] = r
    dJ = {k: v["adj"][0] - v["base"][0] for k, v in R.items()}
    real_ = {i: dJ[("real", i)] for i, _ in rain}
    arms = {"always": list(real_),
            "rule_num_s2": applied,
            "llm_s2": [i for i, _ in rain if sev[str(i)]["llm_s"] == 2]}
    out = {}
    for name, ids in arms.items():
        v = np.array([real_[i] for i in ids])
        out[name] = dict(n=len(v), sum=round(float(v.sum()), 3), win=round(float(np.mean(v > 0.05)), 3),
                         lose=round(float(np.mean(v < -0.05)), 3))
    pl = [sum(dJ[(f"pl{k}", i)] for i in applied if (f"pl{k}", i) in dJ) for k in range(N_PLACEBO)]
    out["placebo_rule"] = dict(draws=len(pl), mean=round(float(np.mean(pl)), 3), sd=round(float(np.std(pl)), 3),
                               p_ge_rule=round(float(np.mean(np.array(pl) >= out["rule_num_s2"]["sum"])), 3))
    v = np.array([real_[i] for i in applied]); bs = [rng.choice(v, len(v)).sum() for _ in range(4000)]
    out["rule_num_s2"]["ci95"] = np.round(np.percentile(bs, [2.5, 97.5]), 2).tolist()
    out["per_episode"] = {str(i): dict(start=eps[i]["start"], dJ=round(real_[i], 3), num_s=sev[str(i)]["num_s"],
                                       llm_s=sev[str(i)]["llm_s"]) for i in real_}
    json.dump(out, open("runs/track3/eval2024.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_episode"}, indent=1))
