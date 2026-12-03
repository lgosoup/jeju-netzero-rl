"""Track-2 PV diagnosis: where (hour of day, day type, forecast error sign) does the B2' PV forecast lose money?
Fixed MPC (R1*-like action), spring+summer 2024 120 days, persistence vs B2' PV-only. Per-hour cost components."""
import os, numpy as np, multiprocessing as mp, pandas as pd
def run(fc):
    os.environ["FORECASTER"] = fc; os.environ["B2P_CH"] = "pv"
    from arch import real, forecast as F
    from arch.env import IslandEnv, rollout, rl1_to_action
    d = real.load(); (_, _), (te0, _) = real.split_hours(d)
    t0, L = te0 + 24 * 60, 24 * 120
    act = rl1_to_action(dict(soc_value=0.0, rho=0.2, kappa=float(os.environ.get("KAPPA", "0.5")), tau=0.0, hvdc_margin=0.0))
    orig = F.base_forecast
    _, inf, _ = rollout(IslandEnv(d, mode="mpc"), lambda o: act, t0, L, 200.0)
    rows = []
    for i, x in enumerate(inf):
        t = t0 + i
        f = orig(d, t, 7)["pv"][1]
        rows.append(dict(t=t, hod=t % 24, day=(t - t0) // 24, cost=x["cost"], res=x["reserve_short"], curt=x["curtail"],
                         th=x["thermal"], imp=x["imp"], oncap=x["on_cap"], nl=x["noload"], ch=x["c"], dis=x["dis"], soc=x["soc"], dr=x["dr"], x=x["export"], pv=d.pv[t], f0=f[0], f3=f[3], f6=f[6] if len(f) > 6 else np.nan))
    return fc or "pers", pd.DataFrame(rows)
if __name__ == "__main__":
    with mp.get_context("spawn").Pool(2) as p:
        out = dict(p.map(run, ["", "b2p"]))
    a, b = out["pers"], out["b2p"]
    df = a[["t", "hod", "day", "pv"]].copy()
    for k in ("cost", "res", "curt", "th", "imp", "f0", "f3", "oncap", "nl", "ch", "dis", "soc", "dr", "x"):
        df[k + "_p"], df[k + "_b"] = a[k].values, b[k].values
    df["dcost"] = df["cost_b"] - df["cost_p"]
    df.to_csv("runs/diag_pv_days.csv", index=False)
    print("total dcost", round(df.dcost.sum()), " (+ = B2' worse)")
    print("\nby hour of day (sum dcost, dres, dcurt, dthermal, dimp):")
    g = df.groupby("hod").agg(dcost=("dcost", "sum"), dres=("res_b", "sum"), rp=("res_p", "sum"),
                              dcurt=("curt_b", "sum"), cp=("curt_p", "sum"), thb=("th_b", "sum"), thp=("th_p", "sum"))
    g["dres"] -= g.pop("rp"); g["dcurt"] -= g.pop("cp"); g["dth"] = g.pop("thb") - g.pop("thp")
    print(g.round(0).to_string())
    day = df.groupby("day").agg(dcost=("dcost", "sum"), pv=("pv", "sum"),
                                e3p=("f3_p", lambda s: 0), ).reset_index()
    dd = df[(df.hod >= 9) & (df.hod <= 16)].groupby("day").apply(
        lambda x: pd.Series(dict(err3_b=(x.pv - x.f3_b).mean(), err3_p=(x.pv - x.f3_p).mean(), pv=x.pv.mean())))
    day = day.merge(dd, on="day")
    day["bin"] = pd.cut(day.err3_b, [-400, -60, -20, 20, 60, 400])
    h = df[(df.hod >= 3) & (df.hod <= 8)]
    print("\nhours 3-8 sums (b2p - pers):", {k: round(float((h[k + "_b"] - h[k + "_p"]).sum()), 1)
                                           for k in ("cost", "th", "imp", "oncap", "nl", "ch", "dis", "dr", "x")})
    print("mean soc at 8h  pers", round(df[df.hod == 8].soc_p.mean()), " b2p", round(df[df.hod == 8].soc_b.mean()))
    print("\nby day-level B2' midday error at lead 3 (actual - forecast):")
    print(day.groupby("bin").agg(n=("day", "size"), dcost=("dcost", "sum"), mean_err_p=("err3_p", "mean")).round(1).to_string())
