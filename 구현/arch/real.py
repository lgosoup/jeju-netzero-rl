"""Real Jeju data (U0 output) as IslandData, plus v2 exogenous series (설계/13 §6):
- imp_cap: HVDC import capacity per hour = operational limits of #1/#2 (+ #3 from 2024-12) minus maintenance derates.
  Maintenance dates are a SYNTHETIC seeded calendar (one 7-day outage per line per year, Apr or Oct) until real
  notices are found; planner learns them via the Fact path (official schedule) -> same values in plan and truth.
- x_cap: reverse export capacity (calibrated 100 MW) with the same derates.
- gust: 1 if the max 10 m gust over the three sites exceeds G_CUT (typhoon/strong-wind reserve stress), from measured
  weather only (no LLM information enters the truth).
Calibration (data/CALIBRATION.md): PV x PV_SCALE (KPX covers market-traded PV only), wind = metered (post-curtailment)."""
import pathlib
import numpy as np
import pandas as pd
from .synth import IslandData
from .config import IMP_OP, IMP_OP3, X_MAX
from . import system as S

PROCESSED = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed" / "hourly.parquet"
PV_SCALE = 2.0
HVDC3_START = pd.Timestamp("2024-12-01")


def hvdc_calendar(index, seed=7):
    rng = np.random.default_rng(seed)
    T = len(index)
    imp = np.full(T, float(sum(IMP_OP)))
    imp[index >= HVDC3_START] += IMP_OP3
    xcap = np.full(T, X_MAX)
    outages = []
    for year in sorted(set(index.year)):
        months = rng.permutation([4, 10])                 # never both lines out at the same time
        for line, cap in enumerate(IMP_OP):
            month = int(months[line % 2])
            start = pd.Timestamp(year=year, month=month, day=int(rng.integers(1, 22)))
            m = (index >= start) & (index < start + pd.Timedelta(days=7))
            imp[m] -= cap
            xcap[m] *= 0.5
            outages.append((f"HVDC#{line + 1}", start.date().isoformat(), 7))
    return imp, xcap, outages


def load(pv_scale=PV_SCALE, b2p=None):
    """b2p: use the NWP-ML blended forecaster (설계/23 B2'). Default from env FORECASTER=b2p (off otherwise)."""
    import os
    b2p = (os.environ.get("FORECASTER", "") == "b2p") if b2p is None else b2p
    df = pd.read_parquet(PROCESSED)
    wind = df["wind"].interpolate().bfill().to_numpy()
    pv = (df["pv"].fillna(0) * pv_scale).to_numpy()
    dem = df["usage_metered"].interpolate().to_numpy()
    d = IslandData(wind=wind, pv=pv, demand=dem, events=[])
    d.index = df.index
    d.weather = df
    d.wind_clim = float(np.mean(wind))
    d.imp_cap, d.x_cap, d.hvdc_outages = hvdc_calendar(df.index)
    gust_cols = [c for c in df.columns if c.endswith("wind_gusts_10m")]
    d.gust = (df[gust_cols].max(axis=1).fillna(0).to_numpy() > S.G_CUT).astype(float)
    from .config import SIM
    if SIM == "S":   # typhoon HVDC trip (설계/22): per gust episode, nested across TRIP_P levels via fixed draws
        d.imp_cap_true = d.imp_cap.copy()
        p = float(os.environ.get("TRIP_P", "0"))
        rng = np.random.default_rng(11)
        g = d.gust > 0
        starts = np.where(g & ~np.r_[False, g[:-1]])[0]
        ends = np.where(g & ~np.r_[g[1:], False])[0]
        d.trips = []
        for a, b in zip(starts, ends):
            if rng.random() < p:
                d.imp_cap_true[a:b + 1 + S.TRIP_HOLD] = np.maximum(d.imp_cap_true[a:b + 1 + S.TRIP_HOLD] - S.TRIP_LINE, 0)
                d.trips.append((str(d.index[a]), int(b - a + 1)))
        d.n_gust_episodes = len(starts)
    if b2p:
        proc = PROCESSED.parent
        d.b2p = {ch: np.load(proc / f"b2p_{ch}.npy") for ch in ("wind", "pv", "demand")}
        d.b2p_sd = {k: np.array(v) for k, v in __import__("json").load(open(proc / "fc_sd_b2p.json")).items()}
        if (proc / "b2p_wind_q10.npy").exists():
            d.b2p_q = {ch: (np.load(proc / f"b2p_{ch}_q10.npy"), np.load(proc / f"b2p_{ch}_q90.npy"))
                       for ch in ("wind", "pv", "demand")}
    return d


def split_hours(d, train_years=(2022, 2023), test_years=(2024,)):
    y = d.index.year
    tr = np.where(np.isin(y, train_years))[0]
    te = np.where(np.isin(y, test_years))[0]
    return (int(tr[0]), int(tr[-1])), (int(te[0]), int(te[-1]))
