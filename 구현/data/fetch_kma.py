"""Fetch KMA API hub data for Jeju 2022-2024 (key from .env KMA_AUTH_KEY; never printed).
- ASOS hourly (kma_sfctm3): stations 184 Jeju, 185 Gosan, 188 Seongsan, 189 Seogwipo  -> raw text per month
- Weather warnings (wrn_met_data, all types): rows issued by STN 184 (Jeju regional office) are Jeju warnings
- Forecaster weather commentary (wthr_cmt_rpt, stn 184): text for the track-2 LLM context provider
Output: data/raw/kma/{asos_STN,wrn,cmt}_YYYYMM.txt|json"""
import os, time, pathlib, urllib.request
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "raw" / "kma"
KEY = next(l.split("=", 1)[1].strip() for l in open(ROOT.parent / ".env", encoding="utf-8") if l.startswith("KMA_AUTH_KEY="))
B = "https://apihub.kma.go.kr/api/typ01/url/"


def get(url, f):
    if f.exists() and f.stat().st_size > 200:
        return
    for i in range(4):
        try:
            data = urllib.request.urlopen(url + f"&authKey={KEY}", timeout=120).read()
            if b'"status" : 403' in data[:200]:
                raise RuntimeError("403 not applied")
            f.write_bytes(data); return
        except Exception as e:
            print("retry", f.name, str(e)[:80]); time.sleep(3 * (i + 1))


if __name__ == "__main__":
    months = pd.date_range("2022-01-01", "2024-12-01", freq="MS")
    for m in months:
        e = m + pd.offsets.MonthEnd(0)
        s1, e1 = m.strftime("%Y%m%d0000"), e.strftime("%Y%m%d2300")
        ym = m.strftime("%Y%m")
        for stn in (184, 185, 188, 189):
            get(B + f"kma_sfctm3.php?tm1={s1}&tm2={e1}&stn={stn}&help=0", OUT / f"asos_{stn}_{ym}.txt")
        get(B + f"wrn_met_data.php?wrn=&reg=&tmfc1={s1}&tmfc2={e.strftime('%Y%m%d2359')}&disp=1&help=0", OUT / f"wrn_{ym}.txt")
        get(B + f"wthr_cmt_rpt.php?tmfc1={s1}&tmfc2={e.strftime('%Y%m%d2359')}&stn=184&subcd=0&disp=1&help=0", OUT / f"cmt_{ym}.json")
        print(ym, flush=True)
    print("files", len(list(OUT.iterdir())))
