"""U0: build Jeju hourly dataset 2022-2024 from KPX (wind/PV), KEPCO (Jeju HQ usage), Open-Meteo (weather).
Timestamps are hour-beginning, Asia/Seoul. Run from 구현/: python data/build_hourly.py"""
import io, json, pathlib, urllib.request
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
RAW, OUT = ROOT / "raw", ROOT / "processed"
OUT.mkdir(exist_ok=True)
START, END = "2022-01-01", "2024-12-31"


def read_cp949(p):
    return pd.read_csv(io.StringIO(p.read_bytes().decode("cp949", errors="ignore")), dtype=str)


def kpx():
    frames = []
    for p in sorted((RAW / "kpx").glob("renew_*")):
        df = read_cp949(p)
        df.columns = [c.strip() for c in df.columns]
        cols = df.columns
        if "연료원" in cols and ("발전량(MWh)" in cols or "전력거래량(MWh)" in cols):     # long format
            val = "발전량(MWh)" if "발전량(MWh)" in cols else "전력거래량(MWh)"
            date = "거래일자" if "거래일자" in cols else "거래일"
            reg = "지역"
            d = df[df[reg].isin(["제주", "제주도"])].copy()
            d["fuel"] = d["연료원"].str.strip().map({"태양광": "pv", "풍력": "wind"})
            d = d.pivot_table(index=[date, "거래시간"], columns="fuel", values=val,
                              aggfunc=lambda s: pd.to_numeric(s, errors="coerce").sum()).reset_index()
            d = d.rename(columns={date: "date", "거래시간": "hour"})
        elif any("풍력" in c for c in cols):                                              # wide format
            reg = "지역" if "지역" in cols else "지역명"
            pvc = next(c for c in cols if "태양광" in c)
            wc = next(c for c in cols if "풍력" in c)
            d = df[df[reg].str.strip() == "제주도"].rename(columns={"거래일자": "date", "거래시간": "hour",
                                                                  pvc: "pv", wc: "wind"})[["date", "hour", "pv", "wind"]]
        else:
            continue
        for c in ("pv", "wind"):
            if c in d:
                d[c] = pd.to_numeric(d[c].astype(str).str.strip(), errors="coerce")
        d["ts"] = pd.to_datetime(d["date"].str.strip()) + pd.to_timedelta(d["hour"].astype(int) - 1, "h")
        frames.append(d[["ts"] + [c for c in ("pv", "wind") if c in d]])
    out = pd.concat(frames).groupby("ts").max().sort_index()
    return out.loc[START:f"{END} 23:00"]


def kepco():
    df = pd.read_csv(RAW / "kepco" / "use_2024.csv", encoding="utf-8-sig", dtype=str)
    d = df[df["본부명"] == "제주본부"].copy()
    d["ts"] = pd.to_datetime(d["기준일자"]) + pd.to_timedelta(d["기준시"].astype(int) - 1, "h")
    d["usage_metered"] = pd.to_numeric(d["전력사용량"], errors="coerce")
    d["customers"] = pd.to_numeric(d["고객호수"], errors="coerce")
    return d.set_index("ts")[["usage_metered", "customers"]].sort_index().loc[START:f"{END} 23:00"]


def weather():
    cache = RAW / "openmeteo.json"
    if not cache.exists():
        sites = {"jeju_city": (33.51, 126.52), "east_wind": (33.55, 126.83), "west_wind": (33.35, 126.18)}
        res = {}
        for name, (lat, lon) in sites.items():
            url = ("https://archive-api.open-meteo.com/v1/archive?latitude=%s&longitude=%s&start_date=%s&end_date=%s"
                   "&hourly=temperature_2m,wind_speed_10m,wind_speed_100m,wind_gusts_10m,shortwave_radiation,"
                   "cloud_cover,precipitation&wind_speed_unit=ms&timezone=Asia%%2FSeoul") % (lat, lon, START, END)
            res[name] = json.load(urllib.request.urlopen(url, timeout=120))["hourly"]
        cache.write_text(json.dumps(res))
    res = json.loads(cache.read_text())
    frames = []
    for name, h in res.items():
        f = pd.DataFrame(h).rename(columns={"time": "ts"})
        f["ts"] = pd.to_datetime(f["ts"])
        frames.append(f.set_index("ts").add_prefix(name + "_"))
    return pd.concat(frames, axis=1)


if __name__ == "__main__":
    k, u, w = kpx(), kepco(), weather()
    idx = pd.date_range(START, f"{END} 23:00", freq="h")
    df = pd.DataFrame(index=idx).join(k).join(u).join(w)
    df.index.name = "ts"
    df.to_parquet(OUT / "hourly.parquet")
    print(df.shape)
    print(df[["wind", "pv", "usage_metered"]].describe().round(2))
    print("missing per column:\n", df.isna().sum()[df.isna().sum() > 0])
    yearly = df[["wind", "pv", "usage_metered"]].resample("YE").sum() / 1000
    print("yearly GWh:\n", yearly.round(1))
