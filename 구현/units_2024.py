"""Convert 2024 scores to physical units (curtailment MWh, CO2 t, thermal MWh, reserve shortage MWh) for the main
configurations (설계/30): no forecast / hand-fixed forecast / track 2 (raw C + RL-2), each with fixed MPC and RL-1."""
import json, numpy as np, multiprocessing as mp
import cotrain as C

def run(args):
    name, th, pol = args
    C._init()
    C._G["pols"]["zero"] = lambda o: np.zeros(5, np.float32)
    from arch import arbitrate as A
    from arch.env import IslandEnv, rollout
    g = C._G; d = g["d"]
    A.attach(d, A.Arbiter2(np.array(th), g["X"], g["CB"], g["CS"], "full"), g["pers"], g["b2p"])
    env = IslandEnv(d, mode="mpc", base_action=g["BEST"], res_scale=0.4)
    _, _, te = C.splits(); s, L = te[0]
    tot, inf, _ = rollout(env, g["pols"][pol], s, L, 200.0)
    S = lambda k: float(np.sum([i[k] for i in inf]))
    return name, dict(score=round(tot, 1), curtail_MWh=round(S("curtail")), co2_t=round(S("co2")), thermal_MWh=round(S("thermal")),
                      import_MWh=round(S("imp")), reserve_short_MWh=round(S("reserve_short"), 1), unserved_MWh=round(S("unserved"), 2))

if __name__ == "__main__":
    from arb2_exp import const_theta
    th0, _ = C.theta0()
    cfg = [("no_fc+MPC", const_theta([0, 0, 0]), "zero"), ("no_fc+RL1", const_theta([0, 0, 0]), "old"),
           ("hand_fc+RL1", const_theta([1, 0, 1]), "old"), ("track2+MPC", th0, "zero"), ("track2+RL1", th0, "old")]
    with mp.get_context("spawn").Pool(5) as p:
        out = dict(p.map(run, [(n, t.tolist(), q) for n, t, q in cfg]))
    json.dump(out, open("runs/units_2024.json", "w"), indent=1)
    for k, v in out.items():
        print(f"{k:12s} {v}")
