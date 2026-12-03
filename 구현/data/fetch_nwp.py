"""Fetch archived JMA forecasts "as issued" (Open-Meteo previous-runs API, previous_dayN) for Jeju 2022-2024.
설계/23b: only JMA GSM covers 2022+ (wind 10m, direction, temperature, cloud; day1-5), JMA MSM adds radiation from
2022-07 (day1-2). Never use historical-forecast-api or best_match (leakage / model mixing).
Output: data/raw/nwp_{model}_{site}.json, then data/processed/nwp.parquet (hourly, columns var_dayN)."""
import json, time, pathlib, urllib.request
import pandas as pd

RAW = pathlib.Path(__file__).resolve().parent / "raw"
OUT = pathlib.Path(__file__).resolve().parent / "processed"
SITES = {"jeju_city": (33.51, 126.52), "east_wind": (33.55, 126.83), "west_wind": (33.35, 126.18)}
SPEC = {"jma_gsm": (["wind_speed_10m", "temperature_2m", "cloud_cover"], [1, 2, 3, 4]),
        "jma_msm": (["shortwave_radiation", "wind_speed_10m", "temperature_2m"], [1, 2])}
URL = ("https://previous-runs-api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
       "&start_date={s}&end_date={e}&hourly={h}&models={m}&wind_speed_unit=ms&timezone=Asia%2FSeoul")


def fetch(model, site, lat, lon):
    f = RAW / f"nwp_{model}_{site}.json"
    if f.exists():
        return json.loads(f.read_text())
    vars_, days = SPEC[model]
    hourly = ",".join(f"{v}_previous_day{d}" for v in vars_ for d in days)
    parts = []
    for s, e in (("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31")):
        for i in range(3):
            try:
                r = json.load(urllib.request.urlopen(URL.format(lat=lat, lon=lon, s=s, e=e, h=hourly, m=model), timeout=120))
                parts.append(r["hourly"]); break
            except Exception as ex:
                print("retry", model, site, s, ex); time.sleep(5)
        time.sleep(1)
    merged = {k: sum((p[k] for p in parts), []) for k in parts[0]}
    f.write_text(json.dumps(merged))
    return merged


if __name__ == "__main__":
    frames = []
    for model in SPEC:
        for site, (lat, lon) in SITES.items():
            h = fetch(model, site, lat, lon)
            df = pd.DataFrame(h).rename(columns={"time": "ts"})
            df["ts"] = pd.to_datetime(df["ts"])
            frames.append(df.set_index("ts").add_prefix(f"{model}_{site}_"))
            print(model, site, df.shape, "non-null:", int(df.drop(columns="ts").notna().all(axis=1).sum()), flush=True)
    out = pd.concat(frames, axis=1)
    out.to_parquet(OUT / "nwp.parquet")
    print(out.shape)
    print(out.notna().mean().round(2).sort_values().head(12))
