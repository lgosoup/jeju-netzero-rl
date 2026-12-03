"""RL-2 algorithm benchmark (TODO 'RL-2 재설계 + 알고리즘 벤치마크').
Same signals (env SIGNALS), same splits (train 2022+2023H1 / val 2023H2 / test 2024), same trained residual RL-1,
same rollout budget, same validation-based selection and safety valve, same closed-gate start.
Redesign vs U5v2: candidates are chosen on a FIXED validation set (not on noisy minibatches); minibatches are drawn with
probability ~ information content of the decision's channels (lift from TRAINING years only); input gates start closed.

usage:
  python u5c_bench.py prep [workers]                      # cache baselines/lift for the current SIGNALS
  python u5c_bench.py run <cma|oes|rs|ppo> <seed> [workers] [budget]
"""
import os, sys, json, time, pathlib, collections
import numpy as np
from arch import real, rl2_par as P, feedback as FB
from arch.config import CHANNELS, N_CELLS
from arch.env import rl1_to_action, Schedule, rollout
from arch.intervene import InterventionModel, IN_DIM, N_CH, N_D, apply_gates
from arch.rl2 import m_state

SUF = os.environ.get("SIGNALS", "")
OUT = pathlib.Path(f"runs/bench{SUF}"); OUT.mkdir(parents=True, exist_ok=True)
BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
SPEC = ("npz", "runs/u5v2/rl1_residual.npz", BEST.tolist(), 0.4)
SOC_REF = "runs/u5v2/soc_ref.npy"
GATE0 = -3.0                       # closed input gates at start: sigmoid(-3) ~ 0.05
POP, BATCH = 16, 48
VAL_EVERY = int(os.environ.get("VAL_EVERY", 1500))


def setup():
    data = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(data)
    C, R, A = P.load_signals()
    allp = P.decision_points(C, R, A, (tr0, tr1 - 200))
    cut = int(np.searchsorted(data.index, np.datetime64("2023-07-01")))
    tr = [p for p in allp if p[0] < cut]
    va = [p for p in allp if p[0] >= cut]
    te = P.decision_points(C, R, A, (te0, te1 - 200))
    return data, C, R, A, tr, va, te


def train_lift(data, R, A, pts, seed=0, nshift=10, n_min=20, cap=2.0):
    """lift per channel from TRAINING decisions only (hour-preserving shifts, several per record, capped;
    channels with < n_min judged records get lift 1 = neutral)."""
    rng = np.random.default_rng(seed)
    hit, base = collections.defaultdict(list), collections.defaultdict(list)
    for (t, ws, we) in pts:
        for k in A[t]:
            r = R[k]
            ok = FB.realized_real(data, r, t, ws, we)
            if ok is None:
                continue
            ch = r["channel"] + ("+" if r["direction"] > 0 else "-")
            hit[ch].append(ok)
            for _ in range(nshift):
                sh = FB.chance_shift(rng, t, pts[-1][0])
                o2 = FB.realized_real(data, FB.shifted(r, sh), t + sh, ws + sh, we + sh)
                if o2 is not None:
                    base[ch].append(o2)
    out = {}
    for k in hit:
        if len(hit[k]) < n_min or not base[k]:
            out[k] = 1.0
        else:
            out[k] = float(min(cap, np.mean(hit[k]) / max(np.mean(base[k]), 0.05)))
    return out


def prep(workers):
    data, C, R, A, tr, va, te = setup()
    soc_ref = np.load(SOC_REF)
    old = OUT / "prep.json"
    if old.exists() and json.load(open(old))["n"] == dict(tr=len(tr), va=len(va), te=len(te)):
        J0 = json.load(open(old))["J0"]                      # baselines depend only on signals/decisions: reuse
    else:
        pool = P.Pool(SPEC, workers)
        J0 = {k: P.baseline_J(pool, data, pts, soc_ref).tolist() for k, pts in (("tr", tr), ("va", va), ("te", te))}
        pool.close()
    lift = train_lift(data, R, A, tr)
    w = []
    for (t, _, _) in tr:
        ls = [lift.get(R[k]["channel"] + ("+" if R[k]["direction"] > 0 else "-"), 1.0) for k in A[t]]
        w.append(max(0.1, max(ls) - 1.0))
    w = np.array(w) / np.sum(w)
    json.dump(dict(J0=J0, lift=lift, weights=w.tolist(), n=dict(tr=len(tr), va=len(va), te=len(te))),
              open(OUT / "prep.json", "w"), indent=1)
    print("prep done", {k: round(v, 2) for k, v in lift.items()}, dict(tr=len(tr), va=len(va), te=len(te)))


class Evaluator:
    def __init__(self, workers):
        self.data, self.C, self.R, self.A, self.tr, self.va, self.te = setup()
        pr = json.load(open(OUT / "prep.json"))
        self.J0 = {k: np.array(v) for k, v in pr["J0"].items()}
        self.w = np.array(pr["weights"])
        self.soc_ref = np.load(SOC_REF)
        self.pool = P.Pool(SPEC, workers)
        self.used = 0

    def decs(self, theta, pts):
        return P.decisions_for(InterventionModel(theta), self.data, self.C, pts, self.soc_ref)

    def mean_dJ_many(self, thetas, idx):
        pts = [self.tr[i] for i in idx]
        jobs = []
        for th in thetas:
            d, _ = self.decs(th, pts)
            jobs += [(t, P.seg_len(t, we, self.data.T), float(self.soc_ref[t]), [(t, D, ws, we)]) for (t, D, ws, we) in d]
        Js = np.array([r[0] for r in self.pool.run(jobs)]).reshape(len(thetas), len(pts))
        self.used += len(jobs)
        return (Js - self.J0["tr"][idx]).mean(1)

    def split_dJ(self, theta, split, C=None):
        pts = getattr(self, split)
        Cs = self.C if C is None else C
        d, diag = P.decisions_for(InterventionModel(theta), self.data, Cs, pts, self.soc_ref)
        dJ, _ = P.isolated_dJ(self.pool, self.data, d, self.soc_ref, self.J0[split])
        if split != "te":
            self.used += len(d)
        return dJ, diag

    def batch(self, rng):
        return rng.choice(len(self.tr), size=BATCH, replace=False, p=self.w)


def theta0():
    th = np.zeros(InterventionModel.n_params())
    k = IN_DIM + 1
    th[:N_CH * k].reshape(N_CH, k)[:, -1] = GATE0
    return th


def theta_off():
    th = theta0()
    k = IN_DIM + 1
    th[:N_CH * k].reshape(N_CH, k)[:, -1] = -50.0
    return th


def run_es(ev, method, seed, budget):
    import cma
    rng = np.random.default_rng(seed)
    n = InterventionModel.n_params()
    best_val, best_th, curve = 0.0, theta_off(), []
    if method == "cma":
        es = cma.CMAEvolutionStrategy(theta0(), 0.5, {"popsize": POP, "seed": seed + 1, "verbose": -9, "CMA_diagonal": True})
    mu, m_a, v_a, step = theta0(), np.zeros(n), np.zeros(n), 0
    next_val = VAL_EVERY
    while ev.used < budget:
        idx = ev.batch(rng)
        if method == "cma":
            cands = es.ask()
            f = ev.mean_dJ_many(cands, idx)
            es.tell(cands, (-f).tolist())
            cur = es.mean
        elif method == "oes":                                   # OpenAI-ES: mirrored, rank fitness, Adam
            eps = rng.standard_normal((POP // 2, n))
            cands = np.concatenate([mu + 0.3 * eps, mu - 0.3 * eps])
            f = ev.mean_dJ_many(cands, idx)
            ranks = np.argsort(np.argsort(f)) / (len(f) - 1) - 0.5
            g = (ranks[:POP // 2] - ranks[POP // 2:]) @ eps / (POP * 0.3)
            step += 1
            m_a = 0.9 * m_a + 0.1 * g; v_a = 0.999 * v_a + 0.001 * g * g
            mu = mu + 0.05 * (m_a / (1 - 0.9 ** step)) / (np.sqrt(v_a / (1 - 0.999 ** step)) + 1e-8)
            cur = mu
        else:                                                    # random search around the closed start
            cands = theta0() + rng.standard_normal((POP, n))
            f = ev.mean_dJ_many(cands, idx)
            cur = cands[int(np.argmax(f))]
        if ev.used >= next_val or ev.used >= budget:
            v = float(ev.split_dJ(cur, "va")[0].sum())
            curve.append(dict(used=ev.used, val=round(v, 3)))
            print(method, seed, curve[-1], flush=True)
            if v > best_val:
                best_val, best_th = v, np.array(cur)
            next_val += VAL_EVERY
    return best_th, best_val, curve


def run_ppo(ev, seed, budget, workers):
    """Pure RL form: one decision = one step (contextual bandit). Policy outputs gates directly
    (input gate = sigmoid(2a-3): closed at start; g, m = (a+1)/2). Reward = counterfactual dJ."""
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    rng = np.random.default_rng(seed)
    obs_dim = 6 + N_CELLS

    def to_gates(a):
        a = np.clip(a, -1, 1)
        return 1 / (1 + np.exp(-(2 * a[:N_CH] - 3))), (a[N_CH:N_CH + N_D] + 1) / 2, (a[N_CH + N_D:] + 1) / 2

    class Bandit(gym.Env):
        def __init__(self):
            self.observation_space = spaces.Box(-10, 10, (obs_dim,), np.float32)
            self.action_space = spaces.Box(-1, 1, (N_CH + 2 * N_D,), np.float32)
            self.i = 0

        def _obs(self, i):
            t, _, _ = ev.tr[i]
            return np.concatenate([m_state(ev.data, t, ev.soc_ref[t]), ev.C[t][:N_CELLS]]).astype(np.float32)

        def reset(self, seed=None, options=None):
            self.i = int(rng.choice(len(ev.tr), p=ev.w))
            return self._obs(self.i), {}

        def step(self, a):
            t, ws, we = ev.tr[self.i]
            D, _, _ = apply_gates(*to_gates(a), ev.C[t])
            J = ev.pool.run([(t, P.seg_len(t, we, ev.data.T), float(ev.soc_ref[t]), [(t, D, ws, we)])])[0][0]
            ev.used += 1
            return self._obs(self.i), float(J - ev.J0["tr"][self.i]), True, False, {}

    env = Bandit()
    model = PPO("MlpPolicy", env, n_steps=64, batch_size=64, n_epochs=5, learning_rate=3e-4, ent_coef=0.0, gamma=0.0,
                seed=seed, verbose=0, device="cpu", policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0))

    def policy_dJ(split):
        pts = getattr(ev, split)
        decs = []
        for (t, ws, we) in pts:
            o = np.concatenate([m_state(ev.data, t, ev.soc_ref[t]), ev.C[t][:N_CELLS]]).astype(np.float32)
            a, _ = model.predict(o, deterministic=True)
            D, _, _ = apply_gates(*to_gates(a), ev.C[t])
            decs.append((t, D, ws, we))
        dJ, _ = P.isolated_dJ(ev.pool, ev.data, decs, ev.soc_ref, ev.J0[split])
        if split != "te":
            ev.used += len(decs)
        return dJ

    best_val, curve, best_path = 0.0, [], OUT / f"ppo_s{seed}_best"
    while ev.used < budget:
        model.learn(total_timesteps=min(VAL_EVERY // 2, budget - ev.used), reset_num_timesteps=False)
        v = float(policy_dJ("va").sum())
        curve.append(dict(used=ev.used, val=round(v, 3)))
        print("ppo", seed, curve[-1], flush=True)
        if v > best_val:
            best_val = v
            model.save(best_path)
    return (best_path if best_val > 0 else None), best_val, curve, policy_dJ, model


def summarize(dJ):
    return dict(sum=round(float(np.sum(dJ)), 2), mean=round(float(np.mean(dJ)), 4),
                pos=round(float(np.mean(dJ > 1e-6)), 3), neg=round(float(np.mean(dJ < -1e-6)), 3))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(int(sys.argv[2]) if len(sys.argv) > 2 else 9)
        sys.exit()
    method, seed = sys.argv[2], int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    budget = int(sys.argv[5]) if len(sys.argv) > 5 else 6000
    t0 = time.time()
    ev = Evaluator(workers)
    res = dict(method=method, seed=seed, budget=budget, signals=SUF or "haiku")
    if method == "ppo":
        from stable_baselines3 import PPO
        best_path, best_val, curve, policy_dJ, model = run_ppo(ev, seed, budget, workers)
        res.update(val_best=round(best_val, 3), curve=curve, chosen="learned" if best_path else "off")
        if best_path:
            model.set_parameters(str(best_path) + ".zip")
            res["test"] = summarize(policy_dJ("te"))
        else:
            res["test"] = summarize(np.zeros(len(ev.te)))
    else:
        th, best_val, curve = run_es(ev, method, seed, budget)
        res.update(val_best=round(best_val, 3), curve=curve, chosen="learned" if best_val > 0 else "off")
        dJ, diag = ev.split_dJ(th, "te")
        res["test"] = summarize(dJ)
        gates = np.array([d["a"] for d in diag])
        res["test_gate_by_channel"] = {ch: round(float(gates[:, i * 3:(i + 1) * 3].max(1).mean()), 3)
                                       for i, ch in enumerate(CHANNELS)}
        if best_val > 0:                                    # placebo: shuffled C on test
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(ev.te)); Cp = ev.C.copy()
            for (t, _, _), j in zip(ev.te, perm):
                Cp[t] = ev.C[ev.te[j][0]]
            res["placebo"] = summarize(ev.split_dJ(th, "te", Cp)[0])
        np.save(OUT / f"theta_{method}_s{seed}.npy", th)
    res.update(rollouts=ev.used, sec=round(time.time() - t0))
    ev.pool.close()
    json.dump(res, open(OUT / f"res_{method}_s{seed}.json", "w"), indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("method", "seed", "val_best", "chosen", "test", "rollouts", "sec")}))
