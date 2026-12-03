"""설계/35: cost-vs-CO2 curve with the operating AI itself. For representative carbon weights W_CO2, fine-tune RL-1 40k steps
on 2022-23 in the track-2 world (current Jeju) with that goal, 3 seeds, then evaluate on 2024. REWARD_SCALE is scaled by the
LNG unit cost so the reward size stays comparable across weights. One subprocess per (weight, seed); W_CO2 is read at import.
usage: python pareto_ai.py -> runs/pareto/ai_sweep.jsonl"""
import os, sys, json, time, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
os.chdir(pathlib.Path(__file__).resolve().parent)
OUT = pathlib.Path("runs/pareto")
WS = [0.1, 0.5, 1.25, 1.4, 8.0]
STEPS, WARM = 40_000, 2_000
ZIP0 = "runs/u1v2/sac_residual.zip"


def job(w, seed):
    import numpy as np, torch
    torch.set_num_threads(1)
    from arch import config as K, system as S
    assert abs(S.W_CO2 - w) < 1e-12, "W_CO2 env"
    import re_scan as R
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from stable_baselines3 import SAC
    d, _, _ = R.world(0.0, "final")
    (tr0, tr1), (te0, te1) = real.split_hours(d)
    a = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc", episode_len=168, t_range=(tr0, tr1), seed=seed, base_action=a, res_scale=0.4)
    m = SAC.load(ZIP0, env=env, device="cuda")
    m.set_random_seed(seed)
    m.learning_starts = m.num_timesteps + WARM
    m.learn(total_timesteps=STEPS, reset_num_timesteps=False)
    dst = OUT / f"ai_w{w}_s{seed}"
    m.save(f"{dst}.zip"); P.export_sac(f"{dst}.zip", f"{dst}.npz")
    ev = IslandEnv(d, mode="mpc", base_action=a, res_scale=0.4)
    s, L = te0 + 24, te1 - te0 - 24 * 4
    tot, inf, _ = rollout(ev, P.NumpyPolicy(f"{dst}.npz"), s, L, 0.5 * K.E_CAP)
    Sm = lambda k: float(np.sum([i[k] for i in inf]))
    return dict(w=w, seed=seed, rs=K.REWARD_SCALE, op_cost=round(Sm("fuel") + Sm("startup")), co2_cons=round(Sm("co2")),
                co2_island=round(Sm("co2") - S.EF_IMP * Sm("imp")), imp=round(Sm("imp")), thermal=round(Sm("thermal")),
                curtail=round(Sm("curtail")), reserve_short=round(Sm("reserve_short"), 1), unserved=round(Sm("unserved"), 2))


def launch(args):
    w, seed = args
    rs = 0.01 * 1.2 / (1.0 + 0.4 * w)
    env = dict(os.environ, W_CO2=str(w), REWARD_SCALE=str(rs), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    o = subprocess.run([sys.executable, __file__, "one", str(w), str(seed)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    L = [l for l in o.stdout.splitlines() if l.startswith("{")]
    rec = json.loads(L[-1]) if L else dict(w=w, seed=seed, error=o.stderr[-600:])
    rec["time"] = time.strftime("%H:%M:%S")
    with open(OUT / "ai_sweep.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "one":
        print(json.dumps(job(float(sys.argv[2]), int(sys.argv[3]))), flush=True); sys.exit()
    with ThreadPoolExecutor(12) as p:
        list(p.map(launch, [(w, s) for w in WS for s in (0, 1, 2)]))
