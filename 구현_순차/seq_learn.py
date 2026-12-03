"""설계/33: sequential RL-1 learning along the renewable transition path (assumption-based scale-up of the same
weather; stages are 'transition stages', not calendar years). Track 2 M fixed at theta0, track 3 excluded.
Chain (one process per seed): start = original RL-1 (100k steps at lambda 0). For stage lambda in STAGES:
  pre-eval (2024 @ lambda, deployment view) -> fine-tune 20k steps on 2022-23 @ lambda (replay buffer carried,
  2k-step warm-up) -> post-eval (2024 @ lambda) + forgetting re-eval on earlier stages. Every result appended to
  runs/seq/log.jsonl. Control chain 'lam0': same steps, world stays at lambda 0 (step effect without world change).
usage: python seq_learn.py chain SEED [lam0]   |   python seq_learn.py evalonly NPZ TAG   (all stages)"""
import os, sys, json, time, pathlib, multiprocessing as mp
os.chdir(pathlib.Path(__file__).resolve().parent)
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np

OUT = pathlib.Path("runs/seq"); OUT.mkdir(parents=True, exist_ok=True)
STAGES = [0.2, 0.4, 0.6, 0.8, 1.0]
ALL = [0.0] + STAGES
STEPS, WARM = 20_000, 2_000


def log(rec):
    rec["time"] = time.strftime("%H:%M:%S")
    with open(OUT / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


def _eval(args):
    lam, npz = args
    import torch; torch.set_num_threads(1)
    import re_scan as R
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rollout, rl1_to_action
    from arch.config import E_CAP
    d, _, _ = R.world(lam, "final")
    best = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc", base_action=best, res_scale=0.4)
    (_, _), (te0, te1) = real.split_hours(d)
    s, L = te0 + 24, te1 - te0 - 24 * 4
    pol = P.NumpyPolicy(npz)
    tot, inf, _ = rollout(env, pol, s, L, 0.5 * E_CAP)
    S = lambda k: float(np.sum([i[k] for i in inf]))
    r = np.array([(i["cost0"] - i["cost"]) * 0.01 for i in inf]); daily = r[: len(r) // 24 * 24].reshape(-1, 24).sum(1)
    avail = float(np.sum(d.wind[s:s + L] + d.pv[s:s + L])); dem = float(np.sum(d.demand[s:s + L]))
    return dict(lam=lam, score=round(tot, 2), reserve_short=round(S("reserve_short"), 1), unserved=round(S("unserved"), 2),
                curtail_rate=round(S("curtail") / avail, 4), re_share=round((avail - S("curtail")) / dem, 4),
                co2=round(S("co2")), daily=[round(float(x), 4) for x in daily])


def finetune(lam, src_zip, dst, seed, buf_in):
    import torch; torch.set_num_threads(1)
    import re_scan as R
    from stable_baselines3 import SAC
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rl1_to_action
    d, _, _ = R.world(lam, "final")
    (tr0, tr1), _ = real.split_hours(d)
    best = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc", episode_len=168, t_range=(tr0, tr1), seed=seed, base_action=best, res_scale=0.4)
    m = SAC.load(src_zip, env=env, device="cuda")
    m.set_random_seed(seed)
    if buf_in and pathlib.Path(buf_in).exists():
        m.load_replay_buffer(buf_in)
    m.learning_starts = m.num_timesteps + WARM        # refill with the loaded policy before updating (empty buffer)
    t = time.time(); m.learn(total_timesteps=STEPS, reset_num_timesteps=False)
    m.save(f"{dst}.zip"); m.save_replay_buffer(f"{dst}_buf.pkl"); P.export_sac(f"{dst}.zip", f"{dst}.npz")
    return round(time.time() - t)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "evalonly":
        npz, tag = sys.argv[2], sys.argv[3]
        with mp.get_context("spawn").Pool(int(os.environ.get("SEQ_EVAL_WORKERS", "6"))) as p:
            for r in p.map(_eval, [(l, npz) for l in ALL]):
                log(dict(arm=tag, phase="eval", **r))
        sys.exit()
    seed = int(sys.argv[2]); ctrl = len(sys.argv) > 3 and sys.argv[3] == "lam0"
    arm = f"{'lam0' if ctrl else 'seq'}_s{seed}"
    src, buf = "runs/u1v2/sac_residual.zip", None
    npz = "runs/u5v2/rl1_residual.npz"
    with mp.get_context("spawn").Pool(2) as pool:
        for k, lam in enumerate(STAGES):
            wl = 0.0 if ctrl else lam
            if not ctrl:
                log(dict(arm=arm, stage=k + 1, phase="pre", **pool.apply(_eval, ((lam, npz),))))
            dst = str(OUT / f"{arm}_stage{k + 1}")
            sec = finetune(wl, src, dst, seed, buf)
            src, buf, npz = f"{dst}.zip", f"{dst}_buf.pkl", f"{dst}.npz"
            log(dict(arm=arm, stage=k + 1, phase="train", lam_train=wl, steps=STEPS, sec=sec))
            evals = [lam] + ([] if ctrl else STAGES[:k][::-1][:2] + [0.0])
            for r in pool.map(_eval, [(l, npz) for l in evals]):
                log(dict(arm=arm, stage=k + 1, phase="post" if r["lam"] == lam else "forget", **r))
    if ctrl:   # final control model evaluated on every stage
        with mp.get_context("spawn").Pool(2) as p:
            for r in p.map(_eval, [(l, npz) for l in ALL]):
                log(dict(arm=arm, stage=5, phase="final_all", **r))
