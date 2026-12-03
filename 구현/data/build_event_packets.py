"""Track-3 LLM event packets (설계/29 v2): one packet at the start of every event episode (runs/track3/episodes.json),
same as-of/masking rules as the track-2 packets plus an event header (class, and holiday length for holidays).
usage: python data/build_event_packets.py  -> data/event_packets/e_{id}.txt + index.json (id -> tau, cls; hidden from LLM)"""
import json, hashlib, pathlib, sys
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_packets as B

OUT = pathlib.Path(__file__).resolve().parent / "event_packets"; OUT.mkdir(exist_ok=True)
CLS_KO = {"wind": "육상 강풍 특보 발표", "typhoon": "태풍 관련 특보 발표", "heat": "폭염 특보 발표",
          "snowcold": "대설·한파 특보 발표", "rain": "호우 특보 발표", "holiday": "공휴일(연휴) 시작 전날"}

if __name__ == "__main__":
    eps = json.load(open(B.D.parent / "runs" / "track3" / "episodes.json"))
    index = {}
    for e in eps:
        tau = pd.Timestamp(e["start"]).floor("h")
        if tau < pd.Timestamp("2022-01-03"):
            continue
        pid = hashlib.sha1(f"evt-{e['cls']}-{tau}".encode()).hexdigest()[:8]
        body = B.packet(tau).replace("06시. 이 시점까지", f"{tau.hour:02d}시. 이 시점까지", 1)
        head = [f"[이벤트] {CLS_KO[e['cls']]}"]
        if e["cls"] == "holiday":
            n = int((pd.Timestamp(e["end"]) - pd.Timestamp(e["win_start"])).total_seconds() // 86400)
            head.append(f"  다음 날 0시부터 공휴일 {n}일 (주말 포함 여부는 요일로 판단)")
        (OUT / f"e_{pid}.txt").write_text("\n".join(head) + "\n\n" + body, encoding="utf-8")
        index[pid] = dict(tau=str(tau), cls=e["cls"], start=e["start"])
    json.dump(index, open(OUT / "index.json", "w", encoding="utf-8"), indent=0)
    print("event packets", len(index))
