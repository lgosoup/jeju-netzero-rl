"""Feedback loop: intervention logs -> K1 (reliability), K2 (learned importance), K4 (RL-1 weak areas)
-> promotion of validated information types into RL-1's fixed observation slots.
All statistics are as-of: only logs whose outcome window closed >= `lag` hours before t are used."""
import numpy as np
from .config import CHANNELS, HORIZONS, N_CELLS, N_PROMO


def make_logs(points, diag, dJ, recs_t, events):
    logs = []
    for (t, ws, we), d, dj in zip(points, diag, dJ):
        chans = sorted({c for r in recs_t[t] for c in r["channels"]})
        tiers = sorted({r["tier"] for r in recs_t[t]})
        realized = any(ev.realized and ev.start <= we and ev.start + ev.duration >= ws for ev in events)
        logs.append(dict(t=t, closed=we, channels=chans, tiers=tiers, a=d["a"], g=d["g"], dJ=float(dj),
                         realized=realized))
    return logs


def realized_real(data, rec, t_dec, ws, we):
    """Did the signal come true on REAL data, beyond what the as-of base forecast (made at t_dec) already expected?
    (설계/18 P1) wind+/demand±: mean deviation (actual - base median) has the signal's sign and |dev| > 0.25 SD.
    pv±: same test on DAYTIME hours (08-16) only. wind-: share of hours below the base p10 >= 25% (cut-out lasts hours).
    grid+: a surplus-risk hour occurred that the base median forecast did NOT foresee.
    grid-: reserve stress the base did not foresee (gust hour, HVDC outage start, demand above p90)."""
    from . import forecast as F, system as S
    if not rec.get("judge", True):           # e.g. short past-onset observation captions (설계/18 P2)
        return None
    a, b = max(ws, rec["onset_abs"]), min(we, rec["end_abs"])
    if b <= a or b >= data.T:
        return None
    fc = F.base_forecast(data, t_dec, min(72, b - t_dec))
    lo, hi = a - t_dec, b - t_dec
    if lo < 0 or hi > len(fc["wind"][1]):
        return None
    idx = np.arange(a, b)
    ch, sgn = rec["channel"], rec["direction"]
    if ch == "pv":
        day = (idx % 24 >= 8) & (idx % 24 <= 16)
        if not day.any():
            return None
        dev = float(np.mean(data.pv[idx][day] - fc["pv"][1][lo:hi][day]))
        return bool(np.sign(dev) == sgn and abs(dev) > 0.25 * F.SD["pv"])
    if ch == "wind" and sgn < 0:
        return bool(np.mean(data.wind[idx] < fc["wind"][0][lo:hi]) >= 0.25)
    if ch in ("wind", "demand"):
        dev = float(np.mean(getattr(data, ch)[idx] - fc[ch][1][lo:hi]))
        return bool(np.sign(dev) == sgn and abs(dev) > 0.25 * F.SD[ch])
    xcap = getattr(data, "x_cap", np.full(data.T, 100.0))
    if sgn > 0:
        actual = data.wind[idx] + data.pv[idx] + S.MUST_RUN - data.demand[idx] - xcap[idx] > 0
        foreseen = fc["wind"][1][lo:hi] + fc["pv"][1][lo:hi] + S.MUST_RUN - fc["demand"][1][lo:hi] - xcap[idx] > 0
        return bool(np.any(actual & ~foreseen))
    gust = getattr(data, "gust", np.zeros(data.T))
    imp = getattr(data, "imp_cap", None)
    outage = bool(np.any(np.diff(imp[a - 1:b]) < 0)) if imp is not None and a > 0 else False
    return bool(np.any(gust[idx] > 0) or outage or np.any(data.demand[idx] > fc["demand"][2][lo:hi]))


def shifted(rec, sh):
    return dict(rec, onset_abs=rec["onset_abs"] + sh, end_abs=rec["end_abs"] + sh)


def chance_shift(rng, t, t_max, t_min=500):
    """random shift that preserves the hour of day (multiple of 24h): fair chance baseline (설계/18 P1)."""
    s = int(rng.integers(t_min, t_max))
    return ((s - t) // 24) * 24


def make_logs_real(points, diag, dJ, records, active, data):
    """Per decision: which channels were signalled, per-channel realized share (as-of), gates, counterfactual gain."""
    logs = []
    for (t, ws, we), d, dj in zip(points, diag, dJ):
        per = {}
        for k in active[t]:
            r = records[k]
            ok = realized_real(data, r, t, ws, we)
            if ok is not None:
                per.setdefault(r["channel"], []).append(ok)
        logs.append(dict(t=t, closed=we, channels=sorted(per), tiers=["T3"], a=d["a"], g=d["g"], dJ=float(dj),
                         realized={ch: float(np.mean(v)) for ch, v in per.items()}))
    return logs


def knowledge(logs, t, lag=24):
    usable = [l for l in logs if l["closed"] + lag <= t]
    K1, K2, n = {}, np.zeros(N_CELLS), {}
    for ch in CHANNELS:
        ls = [l for l in usable if ch in l["channels"]]
        n[ch] = len(ls)
        vals = [l["realized"][ch] if isinstance(l["realized"], dict) else l["realized"] for l in ls]
        K1[ch] = float(np.mean(vals)) if ls else 0.0
    if usable:
        A = np.array([l["a"] for l in usable])
        dj = np.array([l["dJ"] for l in usable])
        K2 = (A * dj[:, None]).mean(0)          # learned importance: how much used info co-moves with gain
    K4 = sorted(usable, key=lambda l: -l["dJ"])[:3]
    return dict(K1=K1, K2=K2, n=n, K4=K4)


def promoted(K, n_min=2, r_min=0.6, imp_min=0.0, chance=None, lift_min=1.15):
    """Channels whose reliability and learned importance cross thresholds with enough samples.
    With `chance` (per-channel hit rate of shape-matched records at random times, from PAST data only), reliability
    is judged as lift = K1 / chance >= lift_min instead of a raw hit rate (real-data runs: n_min=20)."""
    out = []
    for i, ch in enumerate(CHANNELS):
        cells = slice(i * len(HORIZONS), (i + 1) * len(HORIZONS))
        rel_ok = (K["K1"][ch] / max(chance.get(ch, 1.0), 1e-9) >= lift_min) if chance else K["K1"][ch] >= r_min
        if K["n"][ch] >= n_min and rel_ok and float(np.sum(K["K2"][cells])) > imp_min:
            out.append(ch)
    return out


def promo_provider(C_t, logs, **promo_kw):
    """Slot value = reliability-calibrated signal of promoted channels at t; 0 otherwise."""
    def f(t):
        K = knowledge(logs, t)
        slots = np.zeros(N_PROMO)
        for ch in promoted(K, **promo_kw):
            i = CHANNELS.index(ch)
            slots[i] = K["K1"][ch] * float(np.sum(C_t[t][i * len(HORIZONS):(i + 1) * len(HORIZONS)]))
        return slots
    return f
