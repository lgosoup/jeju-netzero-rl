"""설계/34 stage 2: does operational AI gain more room once storage is added? lambda = 1.0, configs 'none' (ESS 400) vs
'ess+1600' (ESS 2000 MWh / 500 MW). RL-1 residual on the per-config tuned fixed MPC (base world, same as stage 1),
fine-tuned 40k steps from the sequential stage-5 model of the same seed (trained at lambda 1, ESS 400). One subprocess
per (config, seed) so hardware env vars are read fresh. AI gain = AI - tuned baseline, in CO2 t and score.
usage: python ai_hw.py -> runs/budget/ai_hw.jsonl"""
import os, sys, json, time, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor
os.chdir(pathlib.Path(__file__).resolve().parent)
OUT = pathlib.Path(os.environ.get("BUDGET_OUT", "runs/budget"))
STEPS, WARM = 40_000, 2_000
SUF = os.environ.get("AIHW_SUF", "")      # e.g. _wc4 for the stronger curtailment goal (env W_CURT)


def job(c, seed):
    import numpy as np, torch
    torch.set_num_threads(1)
    from arch import config as K
    assert (K.E_CAP, K.P_ESS) == (c["E"], c["P"]), "hardware env"
    import re_scan as R
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from stable_baselines3 import SAC
    d, _, _ = R.world(c["lam"], "base")
    (tr0, tr1), (te0, te1) = real.split_hours(d)
    a = rl1_to_action(dict(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0), **c["base_param"]))
    env = IslandEnv(d, mode="mpc", episode_len=168, t_range=(tr0, tr1), seed=seed, base_action=a, res_scale=0.4)
    m = SAC.load(f"runs/seq/seq_s{seed}_stage{c['stage']}.zip", env=env, device="cuda")
    m.set_random_seed(seed)
    m.learning_starts = m.num_timesteps + WARM
    m.learn(total_timesteps=STEPS, reset_num_timesteps=False)
    dst = OUT / f"ai{SUF}_l{c['lam']}_{c['tag']}_s{seed}"
    m.save(f"{dst}.zip"); P.export_sac(f"{dst}.zip", f"{dst}.npz")
    ev = IslandEnv(d, mode="mpc", base_action=a, res_scale=0.4)
    s, L = te0 + 24, te1 - te0 - 24 * 4
    tot, inf, _ = rollout(ev, P.NumpyPolicy(f"{dst}.npz"), s, L, 0.5 * K.E_CAP)
    Sm = lambda k: float(np.sum([i[k] for i in inf]))
    avail = float(np.sum(d.wind[s:s + L] + d.pv[s:s + L]))
    return dict(lam=c["lam"], tag=c["tag"], seed=seed, wc=__import__("arch.system").system.W_CURT, rs=K.REWARD_SCALE, score=round(tot, 2), co2=round(Sm("co2")), curtail_rate=round(Sm("curtail") / avail, 4),
                reserve_short=round(Sm("reserve_short"), 1), unserved=round(Sm("unserved"), 2), thermal=round(Sm("thermal")),
                imp=round(Sm("imp")), op_cost=round(Sm("fuel") + Sm("startup")), export=round(Sm("export")))


def launch(args):
    c, seed = args
    env = dict(os.environ, ESS_E=str(c["E"]), ESS_P=str(c["P"]), X_MAX=str(c["X"]), R_MAX=str(c["R"]),
               MUST_RUN=str(c["MR"]), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    o = subprocess.run([sys.executable, __file__, "one", json.dumps(c), str(seed)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [l for l in o.stdout.splitlines() if l.startswith("{")]
    rec = json.loads(lines[-1]) if lines else dict(tag=c["tag"], seed=seed, error=o.stderr[-800:])
    rec["time"] = time.strftime("%H:%M:%S")
    with open(OUT / f"ai_hw{SUF}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "one":
        print(json.dumps(job(json.loads(sys.argv[2]), int(sys.argv[3]))), flush=True)
        sys.exit()
    fr = [json.loads(l) for l in open(OUT / "frontier.jsonl", encoding="utf-8")]
    lam0 = float(os.environ.get("AIHW_LAM", "1.0")); stage = {1.0: 5, 0.7: 4}[lam0]   # start from nearest seq stage (0.7 -> 0.8)
    cfgs = [dict(r, stage=stage) for r in fr if r["lam0"] == lam0 and r["tag"] in os.environ.get("AIHW_TAGS", "none,ess+1600").split(",")]
    with ThreadPoolExecutor(6) as p:
        list(p.map(launch, [(c, s) for c in cfgs for s in (0, 1, 2)]))
