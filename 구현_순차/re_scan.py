"""설계/32 v2: renewable-expansion path on 2024. lambda in [0,1]: wind x (1+6*lambda), PV x (1+lambda) on top of the
calibration; truth, cached forecasts, forecast error bands, wind climatology and arbiter feature scales all scaled per
channel (demand untouched). Configs: base = no forecast + fixed MPC, final = track 2 (raw C, theta0) + RL-1.
ESS size from env ESS_E (run separate processes per size).
usage: ESS_E=400 python re_scan.py base|final [policy.npz] -> runs/re_scan/{cfg}_ess{E}.json"""
import os, sys, json, pathlib, multiprocessing as mp
import numpy as np

OUT = pathlib.Path("runs/re_scan_check"); OUT.mkdir(parents=True, exist_ok=True)
LAMBDAS = [round(0.1 * k, 1) for k in range(11)]


def world(lam, cfg):
    import cotrain as C
    from arb2_exp import const_theta
    from arch import real, arbitrate as A, forecast as F
    sw, sp = 1 + 6 * lam, 1 + lam
    if os.environ.get("RE_MODE") == "cfi":           # CFI 2030 split (wind ~2.35 GW, PV ~1.41 GW); lam 1 = plan
        sw, sp = float(os.environ.get("CFI_SW", 7.8)) + 6 * (lam - 1), float(os.environ.get("CFI_SP", 1.8)) + (lam - 1)
    d = real.load(b2p=False)
    d.wind = d.wind * sw; d.pv = d.pv * sp; d.wind_clim = d.wind_clim * sw
    pers = A.persistence_cache(d)
    pers = {"wind": pers["wind"] * sw, "pv": pers["pv"] * sp, "demand": pers["demand"]}
    b2p = {ch: np.load(f"data/processed/b2pcf_{ch}.npy") for ch in A.CH}
    b2p = {"wind": b2p["wind"] * sw, "pv": b2p["pv"] * sp, "demand": b2p["demand"]}
    if "_SD0" not in globals():                        # pristine copies: world() may run several times per process
        globals()["_SD0"] = {k: v.copy() for k, v in F.SD_LEAD.items()}; globals()["_SC0"] = dict(A.SCALE)
    F.SD_LEAD["wind"] = _SD0["wind"] * sw; F.SD_LEAD["pv"] = _SD0["pv"] * sp
    A.SCALE["wind"] = _SC0["wind"] * sw; A.SCALE["pv"] = _SC0["pv"] * sp
    X, _ = A.features(d, pers, b2p, np.load("data/processed/C_sonnet.npy"))
    idx = json.load(open("data/packets/index.json", encoding="utf-8"))
    from arb2_exp import load_judgments
    CB, CS = A.packet_C(d, load_judgments("data/packets_out/rawC.jsonl"), idx)
    t2 = cfg in ("final", "t2mpc")                     # track-2 arbiter on; base / rl1 = persistence only
    th = C.theta0()[0] if t2 else const_theta([0, 0, 0])
    A.attach(d, A.Arbiter2(th, X, CB, CS, "full" if t2 else "state"), pers, b2p)
    if os.environ.get("SEQ_OBS_CF") == "1":          # 설계/33 check: wind/PV obs per installed capacity (capacity factor)
        d.obs_sw, d.obs_sp = sw, sp
    return d, sw, sp


def run(args):
    lam, cfg, pol_path = args
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from arch.config import E_CAP
    d, sw, sp = world(lam, cfg)
    best = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc", base_action=best, res_scale=0.4)
    pol = (lambda o: np.zeros(5, np.float32)) if cfg in ("base", "t2mpc") else P.NumpyPolicy(pol_path)
    (_, _), (te0, te1) = real.split_hours(d)
    s, L = te0 + 24, te1 - te0 - 24 * 4
    tot, inf, _ = rollout(env, pol, s, L, 0.5 * E_CAP)
    S = lambda k: float(np.sum([i[k] for i in inf]))
    avail = float(np.sum(d.wind[s:s + L] + d.pv[s:s + L])); dem = float(np.sum(d.demand[s:s + L]))
    return dict(lam=lam, s_wind=sw, s_pv=sp, score=round(tot, 2), curtail=round(S("curtail")), avail_re=round(avail),
                curtail_rate=round(S("curtail") / avail, 4), re_share=round((avail - S("curtail")) / dem, 4),
                co2=round(S("co2")), reserve_short=round(S("reserve_short"), 1), unserved=round(S("unserved"), 2),
                thermal=round(S("thermal")), imp=round(S("imp")), export=round(S("export")))


if __name__ == "__main__":
    cfg = sys.argv[1]; pol = sys.argv[2] if len(sys.argv) > 2 else "runs/u5v2/rl1_residual.npz"
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    E = int(float(os.environ.get("ESS_E", "400")))
    with mp.get_context("spawn").Pool(int(os.environ.get("RE_WORKERS", "11"))) as p:
        res = p.map(run, [(l, cfg, pol) for l in LAMBDAS])
    json.dump(res, open(OUT / f"{cfg}{tag}_ess{E}.json", "w"), indent=1)
    for r in res:
        print({k: r[k] for k in ("lam", "score", "curtail_rate", "re_share", "co2", "reserve_short", "unserved")}, flush=True)
