"""U2-c: validate LLM-extracted records (gate) and build the as-of signal tensor C_t for every hour 2022-2024.
A record becomes available at the publication time of its latest evidence article (+1h, hour-beginning grid),
and stays in C until its impact window ends. Output: data/processed/C.npy, data/processed/signals.json, gate report."""
import json, glob, pathlib, datetime as dt, sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from arch.config import CHANNELS, HORIZONS, C_DIM, N_CELLS, TIER_CONF, cell_index

ROOT = pathlib.Path(__file__).resolve().parent
IDX = pd.date_range("2022-01-01", "2024-12-31 23:00", freq="h")
T0 = IDX[0]


SRC = sys.argv[1] if len(sys.argv) > 1 else "extracted"          # extracted (Haiku) | extracted_sonnet
GATE2 = "--gate2" in sys.argv                                       # 설계/18 P2 evidence-type gate
FORWARD = "--forward" in sys.argv                                   # 설계/21 M2: forward-looking only
SUFFIX = ("" if SRC == "extracted" else "_" + SRC.replace("extracted_", "")) + ("_g2" if GATE2 else "")     + ("_fw" if FORWARD else "")
import re
POLICY = re.compile(r"허가|조례|사업|추진|착공|준공|조성|특구|공약|입찰|의혹|논란|반대|보상|인사|협약|MOU|계획|예산|지원|선정|공모|토론|정책|위조")
WEATHER = re.compile(r"태풍|강풍|풍랑|호우|폭우|대설|폭설|한파|폭염|열대야|비|눈|바람|파도|정전|결항|특보|주의보|경보|예보|북상|상륙|기온|미세먼지|황사|안개|낙뢰|침수|고립|출력제어")
WARN = re.compile(r"특보|주의보|경보|예보|북상|상륙|전망|예상|내일|모레")


def evidence_kind(titles):
    """policy (drop), caption (I=1, T4), forecast (T2), observation/other (T3)"""
    joined = " ".join(titles)
    if POLICY.search(joined) and not WEATHER.search(joined):
        return "policy"
    if any(len(t) <= 14 and not re.search(r"\d", t) for t in titles) and not WARN.search(joined):
        return "caption"
    if WARN.search(joined):
        return "forecast"
    return "other"


def load_records():
    index = json.loads((ROOT / "rag" / "doc_index.json").read_text(encoding="utf-8"))
    titles = {}
    for f in glob.glob(str(ROOT / "rag" / "digests" / "*.json")):
        for d in json.load(open(f, encoding="utf-8"))["days"]:
            for it in d["items"]:
                titles[it["id"]] = it["title"]
    batch_ids = {}
    for f in glob.glob(str(ROOT / "rag" / "digests" / "*.json")):
        b = json.load(open(f, encoding="utf-8"))
        batch_ids[b["meta"]["batch"]] = {it["id"] for d in b["days"] for it in d["items"]}
    ok, rej = [], {}
    def reject(why):
        rej[why] = rej.get(why, 0) + 1
    for f in sorted(glob.glob(str(ROOT / "rag" / SRC / "batch_*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                reject("json"); continue
            if r.get("empty"):
                continue
            b = int(r.get("batch", -1))
            ids = r.get("doc_ids") or []
            if not ids or not set(ids) <= batch_ids.get(b, set()):
                reject("evidence_not_in_batch"); continue
            if r.get("channel") not in CHANNELS:
                reject("channel"); continue
            if r.get("direction") not in (1, -1):
                reject("direction"); continue
            if not (1 <= int(r.get("intensity", 0)) <= 3):
                reject("intensity"); continue
            on, du = int(r.get("onset_h", 0)), int(r.get("duration_h", 0))
            if not (-24 <= on <= 72 and 1 <= du <= 72):
                reject("onset_duration"); continue
            if FORWARD and on < 0:
                reject("already_started"); continue
            tier, inten = "T3", int(r["intensity"])
            if GATE2:
                kind = evidence_kind([titles.get(i, "") for i in ids])
                if kind == "policy":
                    reject("policy_evidence"); continue
                if kind == "caption":
                    tier, inten = "T4", 1
                elif kind == "forecast":
                    tier = "T2"
            avail = max(dt.datetime.strptime(index[i], "%Y-%m-%d %H:%M") for i in ids)
            avail_h = int((pd.Timestamp(avail).ceil("h") - T0) / pd.Timedelta("1h")) + 1   # usable from next hour
            ok.append(dict(batch=b, doc_ids=ids, summary=r.get("summary", ""), channel=r["channel"],
                           direction=r["direction"], intensity=inten, avail_h=avail_h,
                           onset_abs=avail_h + on, end_abs=avail_h + on + du, tier=tier,
                           judge=not (GATE2 and r["channel"] in ("pv", "wind") and on < 0 and du <= 12)))
    # mechanical dedupe only (no importance judgment): same evidence set + channel + direction -> keep strongest
    best = {}
    for r in ok:
        key = (tuple(sorted(r["doc_ids"])), r["channel"], r["direction"])
        if key not in best or r["intensity"] > best[key]["intensity"]:
            best[key] = r
    if len(best) < len(ok):
        rej["duplicate_merged"] = len(ok) - len(best)
    return list(best.values()), rej


def build_C(records):
    T = len(IDX)
    C = np.zeros((T, C_DIM), np.float32)
    active = [[] for _ in range(T)]
    for k, r in enumerate(records):
        conf = TIER_CONF[r.get("tier", "T3")]
        for t in range(max(0, r["avail_h"]), min(T, r["end_abs"])):
            active[t].append(k)
            for hz, (a, b) in enumerate(HORIZONS):
                if FORWARD and hz == 0:
                    continue                                 # 0-6h is nowcast territory, not forecast information
                if r["end_abs"] - t > a and r["onset_abs"] - t < b:
                    i = cell_index(r["channel"], hz)
                    C[t, i] = np.clip(C[t, i] + r["direction"] * r["intensity"] / 3 * conf, -1, 1)
                    C[t, N_CELLS + i] = max(C[t, N_CELLS + i], conf)
    return C, active


if __name__ == "__main__":
    recs, rej = load_records()
    C, active = build_C(recs)
    out = ROOT / "processed"
    np.save(out / f"C{SUFFIX}.npy", C)
    json.dump(dict(records=recs, active=active), open(out / f"signals{SUFFIX}.json", "w", encoding="utf-8"),
              ensure_ascii=False)
    by_ch = pd.Series([r["channel"] + ("+" if r["direction"] > 0 else "-") for r in recs]).value_counts()
    print("accepted", len(recs), "rejected", rej)
    print(by_ch.to_string())
    print("hours with any signal: %.1f%%" % (100 * np.mean(np.any(C[:, :N_CELLS] != 0, axis=1))))
