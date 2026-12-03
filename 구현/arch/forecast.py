"""Symbolic forecast + scenario modules f(x; D). The base forecaster is deliberately information-poor
(persistence/climatology): it cannot see typhoons, holidays or grid notices. Text-borne information enters only via D."""
import numpy as np
from .config import H, H_OUT

import json, pathlib
Z90 = 1.2816
SD = {"wind": 60.0, "pv": 80.0, "demand": 30.0}          # legacy scalars (synthetic data / realized_real scale)
_SD_FILE = pathlib.Path(__file__).resolve().parents[1] / "data" / "processed" / "fc_sd.json"
# lead-dependent error SD measured on the TRAINING period (2022-2023H1) for real data (설계/21 M1)
SD_LEAD = {k: np.array(v) for k, v in json.load(open(_SD_FILE)).items()} if _SD_FILE.exists() else None


def base_forecast(data, t: int, hours: int = H):
    """Uncorrected quantile forecast for hours t..t+hours-1: dict of (p10, p50, p90) arrays for wind, pv, demand."""
    T = data.T
    idx = np.minimum(np.arange(t, t + hours), T - 1)
    # persistence sources strictly before t (no peeking): same hour, k days / weeks back
    day_src = np.maximum(idx - 24 * ((idx - t) // 24 + 1), 0)
    week_src = np.maximum(idx - 168 * ((idx - t) // 168 + 1), 0)
    wind_clim = getattr(data, "wind_clim", 90.0)
    wind50 = 0.5 * data.wind[day_src] + 0.5 * wind_clim
    pv50 = data.pv[day_src]
    if hasattr(data, "index"):                                          # real data: same hour last week
        dem50 = data.demand[week_src]
    else:                                                               # synthetic: typical profile
        hod = idx % 24
        dem50 = 650 + 150 * np.sin((hod - 8) / 24 * 2 * np.pi)
    # nowcast: near-term hours lean on the last observed hour (t-1), decaying over ~6h. PV keeps its daily
    # shape, so it is anchored by the ratio last-observed / persistence-at-that-hour instead of a level blend.
    if t > 0:
        k = np.arange(hours)
        wgt = np.exp(-k / 6.0)
        wind50 = wgt * data.wind[t - 1] + (1 - wgt) * wind50
        dem_ratio = data.demand[t - 1] / max(dem50[0], 1.0) if hasattr(data, "index") else 1.0
        dem50 = dem50 * (1 + wgt * (dem_ratio - 1))
        prev = data.pv[max(t - 25, 0)]
        if data.pv[t - 1] > 5 and prev > 5:
            pv50 = pv50 * (1 + wgt * (np.clip(data.pv[t - 1] / prev, 0.3, 2.0) - 1))
    arb = getattr(data, "arb", None)
    if arb is not None and hours <= 72:               # information arbitration (설계/25): D = M(x, C) picks the source mix
        kk, tt = np.arange(hours), min(t, data.T - 1)
        wk = arb(tt)
        out = {}
        for name, med0 in (("wind", wind50), ("pv", pv50), ("demand", dem50)):
            row = data.arb_b2p[name][tt][kk]
            w, kap = wk[name][:2]
            shift = wk[name][2] if len(wk[name]) > 2 else 0.0      # v2: C-bias median shift (SD units)
            med = med0 if np.isnan(row).any() else (1 - w) * med0 + w * row
            sd0 = SD_LEAD[name][np.minimum(kk, len(SD_LEAD[name]) - 1)]
            med = med + shift * sd0 * (kk < 24)
            if name == "pv":
                med = np.clip(med, 0, None) * (med0 > 0.5)          # no PV at night
            sd = sd0 * kap
            out[name] = (med - Z90 * sd, med, med + Z90 * sd)
        return out
    b2p = getattr(data, "b2p", None)
    if b2p is not None:                               # B2' forecaster: NWP-ML blend (issued at t, as-of only)
        k = np.arange(hours)
        kk = np.minimum(k, 71)
        import os
        for name in os.environ.get("B2P_CH", "wind,demand").split(","):
            row = b2p[name][min(t, data.T - 1)]
            if not np.isnan(row).any():
                v = row[kk].copy()
                keep = int(os.environ.get("B2P_KEEP", "0"))      # first `keep` leads stay on the nowcast
                if keep:
                    v[:keep] = (wind50 if name == "wind" else pv50 if name == "pv" else dem50)[:keep]
                if name == "wind": wind50 = v
                elif name == "pv": pv50 = np.clip(v, 0, None)
                else: dem50 = v
    out = {}
    for name, med in (("wind", wind50), ("pv", pv50), ("demand", dem50)):
        q = getattr(data, "b2p_q", None)
        if q is not None and __import__("os").environ.get("B2P_BAND", "q") == "q" and name in __import__("os").environ.get("B2P_CH", "wind,demand").split(",") and not np.isnan(q[name][0][min(t, data.T - 1)]).any():
            kk = np.minimum(np.arange(hours), 71)
            lo_, hi_ = q[name][0][min(t, data.T - 1)][kk], q[name][1][min(t, data.T - 1)][kk]
            lo_, hi_ = np.minimum(lo_, med), np.maximum(hi_, med)
            out[name] = (lo_, med, hi_)                       # learned + conformally calibrated p10/p90
            continue
        if b2p is not None and __import__("os").environ.get("B2P_BAND", "q") != "pers" and                 name in __import__("os").environ.get("B2P_CH", "wind,demand").split(","):
            sd = data.b2p_sd[name][np.minimum(np.arange(hours), 71)]
        elif SD_LEAD is not None and hasattr(data, "index"):
            sd = SD_LEAD[name][np.minimum(np.arange(hours), len(SD_LEAD[name]) - 1)]
        else:
            sd = SD[name] * (1 + 0.5 * (np.arange(hours) // 24))      # uncertainty grows with lead time
        out[name] = (med - Z90 * sd, med, med + Z90 * sd)
    return out


def apply_D(fc: dict, D: dict, window: np.ndarray):
    """Apply D-fc inside the event window mask (bool array over horizon). Outside: identity."""
    w10, w50, w90 = (np.array(a, float) for a in fc["wind"])
    d10, d50, d90 = (np.array(a, float) for a in fc["demand"])
    bw = np.where(window, D["beta_wind"], 1.0)
    sw = np.where(window, D["sigma_wind"], 1.0)
    bd = np.where(window, D["beta_demand"], 1.0)
    w50n = w50 * bw
    out = dict(fc)
    out["wind"] = (w50n - (w50 - w10) * sw, w50n, w50n + (w90 - w50) * sw)
    out["demand"] = (d10 * bd, d50 * bd, d90 * bd)
    if D.get("beta_pv", 1.0) != 1.0:                 # track 3 (설계/29): PV derate in rain/snow events
        bp = np.where(window, D["beta_pv"], 1.0)
        out["pv"] = tuple(np.array(a, float) * bp for a in fc["pv"])
    return out


def planning_series(fc: dict, kappa: float, p_typhoon: float, window: np.ndarray):
    """Risk-adjusted planning values for MPC. kappa (RL-1) leans toward adverse quantiles;
    p_typhoon (D) mixes in a shutdown scenario (wind=0) inside the window."""
    w10, w50, _ = fc["wind"]
    p10, p50, _ = fc["pv"]
    _, d50, d90 = fc["demand"]
    wind = np.clip(w50 - kappa * (w50 - w10), 0, None)
    wind = np.where(window, (1 - p_typhoon) * wind, wind)
    pv = np.clip(p50 - kappa * (p50 - p10), 0, None)
    dem = d50 + kappa * (d90 - d50)
    return wind[:H], pv[:H], dem[:H]


def surplus_summary(fc: dict, a=0, b=H):
    """Scaled surplus quantile summary over hours [a, b) of the forecast."""
    s = []
    for q in range(3):
        s.append(float(np.mean(fc["wind"][q][a:b] + fc["pv"][q][a:b] - fc["demand"][2 - q][a:b])) / 500.0)
    return np.array(s)


def outlook(fc: dict):
    """F2-b: D-reflected 24-48h and 48-72h median surplus, so RL-1 (1-3 day positioning) sees lead-time info."""
    return np.array([surplus_summary(fc, 24, 48)[1], surplus_summary(fc, 48, H_OUT)[1]])
