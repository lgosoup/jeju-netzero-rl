"""U2-a: crawl 제주일보 (jejunews.com, robots.txt allows /news/) article titles for every day 2022-2024.
Non-targeted: every article listed that day (title, section, published datetime, url). Resumable, ~1 req/s.
usage: python data/crawl_news.py [start YYYY-MM-DD] [end YYYY-MM-DD]"""
import sys, re, json, time, html, pathlib, datetime as dt
import urllib.request

OUT = pathlib.Path(__file__).resolve().parent / "raw" / "news"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://www.jejunews.com/news/articleList.html?page={p}&sc_sdate={d}&sc_edate={d}&view_type=sm"  # page must come first
ROW = re.compile(r'<div class="table-row">(.*?)</div>\s*</div>', re.S)


def fetch(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (student research crawler)"})
            return urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
        except Exception:
            time.sleep(3 * (i + 1))
    return ""


def parse(page):
    out = []
    for r in ROW.findall(page):
        m = re.search(r'articleView\.html\?idxno=(\d+)', r)
        if not m:
            continue
        parts = [re.sub(r"\s+", " ", html.unescape(p)).strip() for p in re.split(r"<[^>]+>", r)]
        parts = [p for p in parts if p]
        ts = next((m.group(0) for p in parts for m in [re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", p)] if m), None)
        sec = next((p.strip("[]") for p in parts if p.startswith("[") and p.endswith("]")), "")
        cands = [p for p in parts if not (p.startswith("[") and p.endswith("]"))
                 and not re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", p)]
        title = max(cands, key=len) if cands else ""
        out.append(dict(id=f"jj{m.group(1)}", published_at=ts, section=sec, title=title))
    return out


def crawl_day(d):
    rows, seen = [], set()
    # the site serves only the newest 20 titles per date query (page/section params are ignored for
    # non-browser clients), so we take exactly those: same rule every day, never event-targeted.
    for p in range(1, 2):
        got = parse(fetch(BASE.format(d=d, p=p)))
        time.sleep(0.8)
        new = [g for g in got if g["id"] not in seen]
        for g in new:
            seen.add(g["id"])
        rows += new
        if len(got) < 20 or not new:
            break
    return rows


if __name__ == "__main__":
    start = dt.date.fromisoformat(sys.argv[1] if len(sys.argv) > 1 else "2022-01-01")
    end = dt.date.fromisoformat(sys.argv[2] if len(sys.argv) > 2 else "2024-12-31")
    d = start
    while d <= end:
        f = OUT / f"jejunews_{d.year}.jsonl"
        done = set()
        if f.exists():
            done = {json.loads(l)["day"] for l in f.open(encoding="utf-8")}
        if d.isoformat() not in done:
            rows = crawl_day(d.isoformat())
            with f.open("a", encoding="utf-8") as w:
                w.write(json.dumps(dict(day=d.isoformat(), n=len(rows), rows=rows), ensure_ascii=False) + "\n")
            print(d, len(rows), flush=True)
        d += dt.timedelta(days=1)
