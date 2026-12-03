"""Track 3 v3 runner (설계/31). For one scenario set: simulate baseline (no response) and the responses produced by
M (t3v3_M) from: LLM C (judge output), keyword C (no LLM), true C (oracle within M's grid), and two placebos
(time-shifted schedule; C taken from another scenario's text). Perfect-info ceiling for imp_loss = imp_derate 1 on the
true window. Tune: every grid point. Test: only the frozen grid point per kind (runs/t3v3/frozen.json).
usage: python t3v3_run.py tune|test [workers] -> runs/t3v3/sim_{set}.json"""
import os, sys, json, re, glob, multiprocessing as mp
import numpy as np
import t3v3, t3v3_M as M

WHEN = [("방금", 0), ("지금", 0), ("오늘 저녁", 6), ("오늘", 6), ("내일", 24), ("모레", 48), ("사흘", 72)]


def keyword_C(text):
    k = None
    if re.search(r"역송|제주에서 육지로|육지로 보내", text):
        k = "exp_loss"
    elif re.search(r"연계선|송전|변환소|변환설비|케이블|HVDC|계통", text):
        k = "imp_loss"
    elif re.search(r"행사|공연|엑스포|입항|대회|캠프|축제", text):
        k = "demand_up"
    on = next((h for w, h in WHEN if w in text), 12)
    return dict(relevant=k is not None, kind=k or "none", urgency=2, conf=1.0, onset_h=on, duration_h=12, magnitude=1)


def true_C(sc):
    if sc["truth"] == "none":
        return dict(relevant=False, kind="none")
    return dict(relevant=True, kind=sc["truth"], urgency=2, conf=1.0, onset_h=sc["lead"], duration_h=sc["dur"],
                magnitude={30: 0, 50: 1, 80: 2}.get(int(sc["mw"]), 1))


def load_jsonl(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f, encoding="utf-8"):
            if l.strip():
                try:
                    r = json.loads(l); out[r["id"]] = r
                except Exception:
                    pass
    return out


if __name__ == "__main__":
    S = sys.argv[1]; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    scs = json.load(open(f"runs/t3v3/scenarios_{S}.json", encoding="utf-8"))
    texts = load_jsonl(f"runs/t3v3/texts/texts_{S}_*.jsonl")
    llm = load_jsonl(os.environ.get("T3_JUDGE", "runs/t3v3/judge") + f"/judge_{S}_*.jsonl")
    print(f"{S}: {len(scs)} scenarios, texts {len(texts)}, judgments {len(llm)}", flush=True)
    frozen = json.load(open("runs/t3v3/frozen.json")) if S == "test" else None
    rng = np.random.default_rng(7)
    ids = [s["id"] for s in scs]
    shuffle = {i: ids[(k + 1 + int(rng.integers(0, len(ids) - 1))) % len(ids)] for k, i in enumerate(ids)}
    jobs, keys, seen = [], [], {}

    def add(tag, sc, D, plan):
        key = (sc["id"], json.dumps(D, sort_keys=True) if D else None, plan)
        if key not in seen:
            seen[key] = len(jobs); jobs.append((sc, D, plan))
        keys.append((tag, seen[key]))

    for sc in scs:
        t_now = sc["t_text"]
        add((sc["id"], "base", None), sc, None, (None, None, None))
        srcs = {"llm": llm.get(sc["id"], {"relevant": False}), "kw": keyword_C(texts.get(sc["id"], {}).get("text", "")),
                "true": true_C(sc), "shuf": llm.get(shuffle[sc["id"]], {"relevant": False})}
        for src, C in srcs.items():
            kind = C.get("kind")
            grid = M.GRID.get(kind, [])
            if frozen is not None and kind in frozen:
                grid = [frozen[kind]]
            for gi, p in enumerate(grid):
                D, plan = M.D_from_C(C, p, t_now)
                if D is None:
                    continue
                add((sc["id"], src, json.dumps(p, sort_keys=True)), sc, D, plan)
                if src == "llm":                       # time-shift placebo: same response 3-10 days away (no event
                    sh = int(rng.choice([-1, 1]) * rng.integers(72, 241))   # there; the real event is missed -> 0)
                    ps = dict(sc, id=sc["id"] + "_ts", truth="none", t_on=sc["t_on"] + sh, t_text=sc["t_text"] + sh)
                    add((sc["id"], "tshift_base", json.dumps(p, sort_keys=True)), ps, None, (None, None, None))
                    add((sc["id"], "tshift", json.dumps(p, sort_keys=True)), ps, D, tuple(x + sh for x in plan))
        if sc["truth"] == "imp_loss":
            from arch.config import D_IDENTITY
            D = dict(D_IDENTITY); D["imp_derate"] = 1.0
            add((sc["id"], "perfect", None), sc, D, (t_now, sc["t_on"], sc["t_on"] + sc["dur"]))
    print(len(jobs), "unique segments", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=t3v3._init) as pool:
        res = pool.map(t3v3._run, jobs, chunksize=2)
    out = [dict(sid=t[0], src=t[1], p=t[2], **res[j]) for t, j in keys]
    json.dump(out, open(f"runs/t3v3/sim_{S}{os.environ.get('T3_TAG', '')}.json", "w"), indent=0)
    print("saved", len(out))
