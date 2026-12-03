"""U2-b: masked daily digests for LLM extraction.
Masking: years, typhoon names, absolute dates -> relative to the article's publication day (D+n).
Output: data/rag/digests/batch_XXX.json (30 days each) + data/rag/doc_index.json (doc_id -> published_at)."""
import re, json, pathlib, datetime as dt

ROOT = pathlib.Path(__file__).resolve().parent
NEWS, OUT = ROOT / "raw" / "news", ROOT / "rag"
(OUT / "digests").mkdir(parents=True, exist_ok=True)
BATCH_DAYS = 30


TYPHOON_NAMES = ["힌남노", "난마돌", "카눈", "카논", "송다", "트라세", "무이파", "므르복", "메아리", "독수리", "산산",
                 "종다리", "끄라톤", "풀라산", "콩레이", "짜미", "카이탁", "에어리", "말라카스", "마와르", "구촐",
                 "탈림", "하이쿠이", "볼라벤", "프라피룬", "야기", "버빙카", "란"]


def mask(title: str, pub: dt.datetime) -> str:
    for n in TYPHOON_NAMES[:-1]:                      # standalone names (except 1-syllable '란', too ambiguous)
        title = title.replace(n, "[이름]")
    t = re.sub(r"(태풍)\s*[‘'\"“]([가-힣]{2,5})[’'\"”]", r"\1 [이름]", title)   # quoted names only
    t = re.sub(r"(19|20)\d{2}\s*년?", "[연도]", t)

    def rel(m):
        mo, d = int(m.group(1)), int(m.group(2))
        try:
            target = dt.date(pub.year, mo, d)
        except ValueError:
            return "[날짜]"
        n = (target - pub.date()).days
        if n > 180:
            n -= 365
        if n < -180:
            n += 365
        return f"D{n:+d}"
    t = re.sub(r"(\d{1,2})월\s*(\d{1,2})일", rel, t)
    return t


if __name__ == "__main__":
    days, index = [], {}
    for f in sorted(NEWS.glob("jejunews_*.jsonl")):
        for line in f.open(encoding="utf-8"):
            rec = json.loads(line)
            items = []
            for r in rec["rows"]:
                if not r.get("published_at") or not r.get("title"):
                    continue
                pub = dt.datetime.strptime(r["published_at"], "%Y-%m-%d %H:%M")
                index[r["id"]] = r["published_at"]
                items.append(dict(id=r["id"], time=pub.strftime("%H:%M"), section=r["section"],
                                  title=mask(r["title"], pub)))
            days.append(dict(day=rec["day"], items=sorted(items, key=lambda x: x["time"])))
    days.sort(key=lambda d: d["day"])
    for b in range(0, len(days), BATCH_DAYS):
        chunk = days[b:b + BATCH_DAYS]
        # the extractor sees relative day numbers only (day 0..29 within the batch), never the calendar date
        payload = [dict(day_no=i, weekday=dt.date.fromisoformat(d["day"]).strftime("%a"), items=d["items"])
                   for i, d in enumerate(chunk)]
        meta = dict(batch=b // BATCH_DAYS, first_day=chunk[0]["day"], n_days=len(chunk))
        (OUT / "digests" / f"batch_{b // BATCH_DAYS:03d}.json").write_text(
            json.dumps(dict(meta=meta, days=payload), ensure_ascii=False, indent=0), encoding="utf-8")
    (OUT / "doc_index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(len(days), "days,", len(index), "docs,", (len(days) + BATCH_DAYS - 1) // BATCH_DAYS, "batches")
