"""Information layer: as-of retrieval, masking, extraction (LLM stand-in), validation gate, C aggregation.

The extractor here is a rule-based stand-in with the same output schema the LLM (Haiku/Sonnet subagents)
will produce. The LLM reads broadly and reports; it does not decide importance (RL-2 does).
"""
import re
import numpy as np
from .config import CHANNELS, HORIZONS, C_DIM, N_CELLS, TIER_CONF, cell_index

TYPHOON_NAMES = ["카눈", "힌남노", "난마돌", "송다", "카이탁"]


def as_of(corpus: list, t: int, window: int = 72) -> list:
    """Documents published at or before t (and not older than `window` hours)."""
    return [d for d in corpus if t - window <= d["published_at"] <= t]


def mask(text: str) -> str:
    text = re.sub(r"(19|20)\d{2}\s*년?", "[연도]", text)
    for n in TYPHOON_NAMES:
        text = text.replace(n, "[이름]")
    return text


def extract(doc: dict, t: int) -> list:
    """LLM stand-in. Returns event records: summary, channels, direction, intensity, onset_h, duration_h, evidence."""
    txt = doc["text"]
    m = re.search(r"(\d+)시간 뒤", txt)
    lead = int(m.group(1)) - (t - doc["published_at"]) if m else 0
    recs = []

    def rec(ch, direction, intensity, dur):
        recs.append({"summary": txt[:40], "channels": ch, "direction": direction, "intensity": intensity,
                     "onset_h": lead, "duration_h": dur, "evidence": txt[:20], "doc_id": doc["id"],
                     "tier": doc["tier"]})

    if "태풍" in txt or "풍력발전기 가동 중단" in txt:
        rec(["wind"], {"wind": -1}, 3, 20)
    if "입도객" in txt or "관광 수요" in txt:
        rec(["demand"], {"demand": +1}, 2, 72)
    if "출력제어" in txt:
        rec(["grid"], {"grid": +1}, 2, 6)
    if "정전" in txt:
        rec(["grid"], {"grid": -1}, 2, 12)
    return recs


def gate(recs: list, docs: list) -> list:
    """Validation: schema, evidence must exist in a retrieved doc, onset in range. Confidence from source tier."""
    texts = {d["id"]: d["text"] for d in docs}
    ok = []
    for r in recs:
        if not set(r["channels"]) <= set(CHANNELS):
            continue
        if r["doc_id"] not in texts or r["evidence"] not in texts[r["doc_id"]]:
            continue
        if not (-24 <= r["onset_h"] <= 72) or not (0 <= r["intensity"] <= 3):
            continue
        r = dict(r, confidence=TIER_CONF[r["tier"]])
        ok.append(r)
    return ok


def to_C(records: list, conf_override: dict | None = None) -> np.ndarray:
    """Aggregate variable-length records into fixed C (values then confidences, per channel x horizon cell)."""
    C = np.zeros(C_DIM)
    for r in records:
        conf = r["confidence"] if conf_override is None else conf_override.get((r["tier"], r["channels"][0]),
                                                                              r["confidence"])
        for ch in r["channels"]:
            for hz, (a, b) in enumerate(HORIZONS):
                if r["onset_h"] + r["duration_h"] > a and r["onset_h"] < b:
                    i = cell_index(ch, hz)
                    C[i] = np.clip(C[i] + r["direction"][ch] * r["intensity"] / 3 * conf, -1, 1)
                    C[N_CELLS + i] = max(C[N_CELLS + i], conf)
    return C


def signals_at(corpus: list, t: int, conf_override=None):
    docs = [dict(d, text=mask(d["text"])) for d in as_of(corpus, t)]
    recs = gate([r for d in docs for r in extract(d, t)], docs)
    return to_C(recs, conf_override), recs
