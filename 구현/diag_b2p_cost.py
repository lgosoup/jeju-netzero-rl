import os, sys, json, numpy as np, multiprocessing as mp
def run(arg):
    fc, ch = arg[:2]
    os.environ["FORECASTER"] = fc; os.environ["B2P_CH"] = ch
    os.environ["B2P_BAND"] = arg[2] if len(arg) > 2 else "q"; os.environ["B2P_KEEP"] = arg[3] if len(arg) > 3 else "0"
    from arch import real, system as S
    from arch.env import IslandEnv, rollout, rl1_to_action
    d = real.load(); (_, _), (te0, te1) = real.split_hours(d)
    act = rl1_to_action(dict(soc_value=0.0, rho=0.2, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc")
    t0 = te0 + 24 * 90
    _, inf, _ = rollout(env, lambda o: act, t0, 24 * 60, 200.0)
    s = lambda k: round(float(np.sum([i[k] for i in inf])), 1)
    return dict(fc=(fc or "persistence") + ":" + ch + ":" + "/".join(arg[2:]), cost=s("cost"), cost0=s("cost0"), curtail=s("curtail"), thermal=s("thermal"),
                imp=s("imp"), reserve_short=s("reserve_short"), unserved=s("unserved"), dr=s("dr"), export=s("export"),
                co2=s("co2"))
if __name__ == "__main__":
    jobs = [("", "wind,pv,demand"), ("b2p", "pv"), ("b2p", "pv", "pers"), ("b2p", "wind,demand"), ("b2p", "wind,pv,demand")]
    with mp.get_context("spawn").Pool(5) as p:
        for r in p.map(run, jobs): print(r)
