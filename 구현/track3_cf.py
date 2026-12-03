"""Track 3 (설계/29): event-time correction of the RL-1 plan by a general neuro-symbolic rule, weights set by analysis.
Step 1 (this script): as-of event episodes from KMA warnings + holidays, then the counterfactual grid on 2022-23:
for every episode and every candidate adjustment D_evt, isolated ΔJ = J(with D_evt during the episode) - J(none).
World = track 2 as deployed (raw C, Arbiter2 theta0, old RL-1). 2024 episodes are built but not simulated here.
usage: python track3_cf.py [workers]  -> runs/track3/episodes.json, cf.json"""
import sys, json, itertools, pathlib, multiprocessing as mp
import numpy as np, pandas as pd

OUT = pathlib.Path("runs/track3"); OUT.mkdir(parents=True, exist_ok=True)
RENEW, PLAN, EXPIRE, TAIL, MAX_SEG = 6, 24, 48, 72, 240
ONSET_ONLY = {"heat": 48, "snowcold": 48}         # demand events: persistence catches up after ~2 days
CLASSES = {"wind": ("W", "T"), "heat": ("H",), "snowcold": ("S", "C"), "rain": ("R",)}
# candidate adjustments per class (domain-motivated, small grid; identity always included)
GRID = {
    # v2 after 3-lens review: strong wind is mostly a SURPLUS event (winter NW monsoon) -> both directions + shutdown mix
    "wind": dict(beta_wind=[1.0, 0.85, 1.15], p_typhoon=[0.0, 0.15], res_add=[0, 50, 100]),
    "typhoon": dict(beta_wind=[1.0, 0.85, 1.15], p_typhoon=[0.0, 0.15], res_add=[0, 50, 100]),
    "heat": dict(beta_demand=[1.0, 1.05, 1.1], res_add=[0, 50]),
    "snowcold": dict(beta_demand=[1.0, 1.05, 1.1], beta_pv=[1.0, 0.7], res_add=[0, 50]),
    "rain": dict(beta_pv=[1.0, 0.8, 0.6], res_add=[0, 50]),
    "holiday": dict(beta_demand=[1.0, 0.95, 0.9], w_absorb=[1.0, 2.0]),
}
_W = {}


def episodes():
    """As-of: a warning is known at max(TM_FC, TM_IN); it is released when a CMD 3/7 for the same (region, type) is
    known, or expires 48 h after its last command. Episode = union of active keys of one class (land regions; typhoon
    any region). Decisions: at onset and every 6 h while active (each plans D over the next 24 h), identity at end."""
    w = pd.read_parquet("data/processed/warnings.parquet")
    w["known"] = w[["TM_FC", "TM_IN"]].max(axis=1)
    out = []
    for cls, codes in CLASSES.items():
        s = w[w.WRN.isin(codes) & (w.REG_ID.str.startswith("L") | (w.WRN == "T"))].sort_values("known")
        iv = []
        for _, g in s.groupby(["REG_ID", "WRN"]):
            on = None; last = None
            for r in g.itertuples():
                if r.CMD in ("3", "7"):
                    if on is not None:
                        iv.append((on, r.known)); on = None
                else:
                    if on is not None and r.known - last > pd.Timedelta(hours=EXPIRE):
                        iv.append((on, last + pd.Timedelta(hours=EXPIRE))); on = None
                    on = r.known if on is None else on; last = r.known
            if on is not None:
                iv.append((on, last + pd.Timedelta(hours=EXPIRE)))
        iv.sort()
        merged = []
        for a, b in iv:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        tk = w[w.WRN == "T"].known
        for a, b in merged:
            if b > a:
                c = "typhoon" if cls == "wind" and ((tk >= a - pd.Timedelta(hours=24)) & (tk <= b)).any() else cls
                out.append(dict(cls=c, start=str(a.ceil("h")), end=str(b.ceil("h"))))
    import holidays
    kr = sorted(d for d in holidays.KR(years=[2022, 2023, 2024]))
    runs = []
    for d in kr:
        d = pd.Timestamp(d)
        if runs and d - runs[-1][1] <= pd.Timedelta(days=1):
            runs[-1][1] = d
        else:
            runs.append([d, d])
    for a, b in runs:   # decided the day before at 06:00; applies 00-24 of each holiday
        out.append(dict(cls="holiday", start=str(a - pd.Timedelta(hours=18)), end=str(b + pd.Timedelta(hours=24)),
                        win_start=str(a)))
    return out


def decisions(ep, D, ix):
    t0 = int(np.searchsorted(ix, np.datetime64(pd.Timestamp(ep["start"]))))
    t1 = int(np.searchsorted(ix, np.datetime64(pd.Timestamp(ep["end"]))))
    ws0 = int(np.searchsorted(ix, np.datetime64(pd.Timestamp(ep.get("win_start", ep["start"])))))
    from arch.config import D_IDENTITY
    t_stop = min(t1, t0 + ONSET_ONLY[ep["cls"]]) if ep["cls"] in ONSET_ONLY else t1
    dec = [(t, D, max(t, ws0), t + PLAN) for t in range(t0, t_stop, RENEW)]
    t1 = t_stop
    dec.append((t1, dict(D_IDENTITY), t1, t1 + 1))
    return t0, t1, dec


def _init():
    import cotrain as C
    from arch import rl2_par as P
    from arch.env import IslandEnv, rl1_to_action
    d, _ = C.world(C.theta0()[0])
    env = IslandEnv(d, mode="mpc", base_action=rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0)),
                    res_scale=0.4)
    _W.update(d=d, env=env, pol=P.NumpyPolicy("runs/u5v2/rl1_residual.npz"))


def _seg(job):
    from arch.env import Schedule, rollout
    t, L, soc0, dec = job
    env = _W["env"]; env.schedule = Schedule(dec)
    J, inf, socs = rollout(env, _W["pol"], t, L, soc0)
    return J, float(sum(i["reserve_short"] for i in inf)), float(sum(i["curtail"] for i in inf)), float(socs[-1])


def soc_ref(d):
    f = OUT / "soc_ref.npy"
    if f.exists():
        return np.load(f)
    _init()
    from arch.env import rollout
    _, _, socs = rollout(_W["env"], _W["pol"], 1, d.T - 200, 0.5 * 400.0)
    ref = np.full(d.T + 1, 200.0); ref[1:1 + len(socs)] = socs
    np.save(f, ref)
    return ref


def combos(cls):
    g = GRID[cls]; keys = list(g)
    return [dict(zip(keys, v)) for v in itertools.product(*g.values())]


if __name__ == "__main__":
    from arch import real
    from arch.config import D_IDENTITY
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 11
    eps = episodes()
    json.dump(eps, open(OUT / "episodes.json", "w"), indent=0)
    d = real.load(b2p=False); ix = d.index
    yr = lambda e: pd.Timestamp(e["start"]).year
    print({c: (sum(1 for e in eps if e["cls"] == c and yr(e) < 2024), sum(1 for e in eps if e["cls"] == c and yr(e) == 2024))
           for c in GRID}, "episodes (2022-23, 2024)", flush=True)
    ref = soc_ref(d)
    jobs, keys = [], []
    for i, e in enumerate(eps):
        if yr(e) >= 2024 or pd.Timestamp(e["end"]) >= pd.Timestamp("2024-01-01") or pd.Timestamp(e["start"]) < pd.Timestamp("2022-01-03"):
            continue
        for k, cmb in enumerate(combos(e["cls"])):
            D = dict(D_IDENTITY); D.update(cmb)
            t0, t1, dec = decisions(e, D, ix)
            L = int(min(t1 - t0 + TAIL, MAX_SEG, d.T - 300 - t0))
            jobs.append((t0, L, float(ref[t0]), dec if k else [])); keys.append((i, k))
            if k == 0 and i % 5 == 0:                 # check: identity D through the schedule must give dJ == 0
                jobs.append((t0, L, float(ref[t0]), decisions(e, dict(D_IDENTITY), ix)[2])); keys.append((i, -1))
    print(len(jobs), "segments", flush=True)
    with mp.get_context("spawn").Pool(workers, initializer=_init) as pool:
        res = pool.map(_seg, jobs, chunksize=4)
    base = {i: r for (i, k), r in zip(keys, res) if k == 0}
    chk = [r[0] - base[i][0] for (i, k), r in zip(keys, res) if k == -1]
    print(f"identity check: max |dJ| = {max(map(abs, chk)):.2e} over {len(chk)} episodes", flush=True)
    cf = [dict(ep=i, cls=eps[i]["cls"], start=eps[i]["start"], combo=combos(eps[i]["cls"])[k], dJ=r[0] - base[i][0],
               dres=r[1] - base[i][1], dcurt=r[2] - base[i][2], dsoc_end=r[3] - base[i][3], J0=base[i][0],
               trunc=(pd.Timestamp(eps[i]["end"]) - pd.Timestamp(eps[i]["start"])).total_seconds() / 3600 + TAIL > MAX_SEG)
          for (i, k), r in zip(keys, res) if k >= 0]
    json.dump(cf, open(OUT / "cf.json", "w"))
    df = pd.DataFrame(cf); df["combo"] = df.combo.astype(str)
    for cls, g in df.groupby("cls"):
        t = g.groupby("combo").agg(n=("dJ", "size"), sum_dJ=("dJ", "sum"), mean_dJ=("dJ", "mean"),
                                   win=("dJ", lambda x: np.mean(x > 1e-6)), lose=("dJ", lambda x: np.mean(x < -1e-6)))
        print(f"\n== {cls}\n" + t.sort_values("sum_dJ", ascending=False).round(3).head(8).to_string(), flush=True)
