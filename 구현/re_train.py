"""설계/32 v2 retrain control: RL-1 residual SAC retrained inside the lambda = 1 (CFI-2030-like) final world, same
settings as cotrain.train (100k steps, seed 0) -> runs/re_scan/rl1_lam1.npz. Difference vs the frozen RL-1 at lambda = 1
= out-of-distribution generalisation cost.  usage: python re_train.py [steps]"""
import sys, time
import re_scan as R

if __name__ == "__main__":
    from stable_baselines3 import SAC
    from arch import real, rl2_par as P
    from arch.env import IslandEnv, rl1_to_action
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
    d, _, _ = R.world(1.0, "final")
    (tr0, tr1), _ = real.split_hours(d)
    best = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
    env = IslandEnv(d, mode="mpc", episode_len=168, t_range=(tr0, tr1), seed=0, base_action=best, res_scale=0.4)
    m = SAC("MlpPolicy", env, learning_starts=2000, batch_size=256, buffer_size=200_000, gamma=0.98, ent_coef=0.02,
            verbose=0, seed=0, device="cuda")
    t = time.time(); m.learn(total_timesteps=steps)
    m.save(R.OUT / "sac_lam1.zip"); P.export_sac(R.OUT / "sac_lam1.zip", R.OUT / "rl1_lam1.npz")
    print(f"trained in {time.time() - t:.0f}s", flush=True)
