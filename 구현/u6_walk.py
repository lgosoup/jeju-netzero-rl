"""U6: continual walk-forward over 2024 (설계/05 §9.5, TODO U6). Each month, using only data available by then:
  1) operate the month: sequential rollout of RL-1 (+promotion slots) with the RL-2 schedule (info path ON)
     vs the same RL-1 with no information (info path OFF); isolated counterfactual dJ per decision
  2) log decisions whose window closed (as-of realization vs base forecast)
  3) K1 reliability lift vs chance (chance from 2022-23), K2 learned importance -> promotion (n>=20, lift>=1.15, K2>0)
  4) RL-2: a few CMA-ES iterations on all decisions so far (warm start from current theta)
  5) RL-1: short SAC fine-tune with promotion slots on data up to month end
usage: python u6_walk.py [cma_iters_per_month] [rl1_steps_per_month] [workers]"""
import sys, json, time, pathlib, collections
import numpy as np
import pandas as pd
import cma
from stable_baselines3 import SAC
from arch import real, rl2_par as P, feedback as FB
from arch.config import CHANNELS, E_CAP
from arch.env import IslandEnv, Schedule, rollout, rl1_to_action
from arch.intervene import InterventionModel

CMA_IT = int(sys.argv[1]) if len(sys.argv) > 1 else 4
RL1_STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 9
POP, BATCH, LAM = 16, 48, 0.0005
OUT = pathlib.Path("runs/u6"); OUT.mkdir(parents=True, exist_ok=True)
BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
RES = 0.4
PROMO_KW = dict(n_min=20, imp_min=0.0, lift_min=1.15)


def chance_rates(data, records, active, pts, seed=0):
    rng = np.random.default_rng(seed)
    base = collections.defaultdict(list)
    for (t, ws, we) in pts:
        for k in active[t]:
            r = records[k]
            s = int(rng.integers(500, pts[-1][0]))                 # random time within the PAST period only
            sh = s - t
            ok = FB.realized_real(data, dict(r, onset_abs=r["onset_abs"] + sh, end_abs=r["end_abs"] + sh),
                                  t + sh, ws + sh, we + sh)
            if ok is not None:
                base[r["channel"]].append(ok)
    return {ch: float(np.mean(v)) for ch, v in base.items()}


def ops_month(data, policy, t0, t1, soc0, sched, promo):
    env = IslandEnv(data, mode="mpc", schedule=sched, promo=promo, base_action=BEST, res_scale=RES)
    total, infos, socs = rollout(env, policy, t0, t1 - t0, soc0)
    s = lambda k: float(np.sum([i[k] for i in infos]))
    return dict(gain=round(total, 3), cost=round(s("cost"), 1), curtail=round(s("curtail"), 1), co2=round(s("co2"), 1),
                reserve_short=round(s("reserve_short"), 1), unserved=round(s("unserved"), 2)), socs[-1]


if __name__ == "__main__":
    t_start = time.time()
    data = real.load()
    (tr0, tr1), (te0, te1) = real.split_hours(data)
    C, records, active = P.load_signals()
    theta = np.load("runs/u5v2/theta.npy")
    sac = SAC.load("runs/u1v2/sac_residual.zip", device="cuda")
    pol_path = OUT / "rl1_cur.npz"
    P.export_sac("runs/u1v2/sac_residual.zip", pol_path)
    spec = ("npz", str(pol_path), BEST.tolist(), RES)

    past_pts = P.decision_points(C, records, active, (tr0, tr1 - 200))
    chance = chance_rates(data, records, active, past_pts)
    print("chance rates (2022-23):", {k: round(v, 2) for k, v in chance.items()}, flush=True)
    soc_ref = P.soc_reference(data, spec, (0, data.T - 200), OUT / "soc_ref.npy")
    pool = P.Pool(spec, WORKERS)

    # initial logs from 2022-23 with the U5 theta
    J0_past = P.baseline_J(pool, data, past_pts, soc_ref)
    decs, diag = P.decisions_for(InterventionModel(theta), data, C, past_pts, soc_ref)
    dJ_past, _ = P.isolated_dJ(pool, data, decs, soc_ref, J0_past)
    logs = FB.make_logs_real(past_pts, diag, dJ_past, records, active, data)
    all_pts, all_J0 = list(past_pts), list(J0_past)
    print(f"initial logs {len(logs)} ({time.time() - t_start:.0f}s)", flush=True)

    months = pd.date_range("2024-01-01", "2025-01-01", freq="MS")
    soc_on = soc_off = 0.5 * E_CAP
    rng = np.random.default_rng(0)
    rows = []
    for m0, m1 in zip(months[:-1], months[1:]):
        t0 = int(np.searchsorted(data.index, m0)); t1 = min(int(np.searchsorted(data.index, m1)), te1 - 200)
        if t1 <= t0:
            break
        pol = P.NumpyPolicy(pol_path)
        polf = lambda o: pol(o)
        # ---- 1) operate the month (as-of: schedule from decisions inside the month, logs only from the past)
        pts = P.decision_points(C, records, active, (t0, t1))
        decs, diag = P.decisions_for(InterventionModel(theta), data, C, pts, soc_ref)
        promo = FB.promo_provider(C, logs, chance=chance, **PROMO_KW)
        on, soc_on = ops_month(data, polf, t0, t1, soc_on, Schedule(decs), promo)
        off, soc_off = ops_month(data, polf, t0, t1, soc_off, Schedule([]), None)
        J0 = P.baseline_J(pool, data, pts, soc_ref)
        dJ, _ = P.isolated_dJ(pool, data, decs, soc_ref, J0)
        # ---- 2) log closed decisions, 3) knowledge & promotion (as-of month end)
        logs += FB.make_logs_real(pts, diag, dJ, records, active, data)
        all_pts += pts; all_J0 += list(J0)
        K = FB.knowledge(logs, t1)
        prom = FB.promoted(K, chance=chance, **PROMO_KW)
        lift = {ch: round(K["K1"][ch] / max(chance.get(ch, 1), 1e-9), 2) for ch in CHANNELS}
        imp = {ch: round(float(np.sum(K["K2"][i * 3:(i + 1) * 3])), 4) for i, ch in enumerate(CHANNELS)}
        gates = np.array([d["a"] for d in diag]) if diag else np.zeros((1, 12))
        # ---- 4) RL-2 continue (warm start), decisions available so far
        es = cma.CMAEvolutionStrategy(theta, 0.2, {"popsize": POP, "seed": len(rows) + 1, "verbose": -9,
                                                   "CMA_diagonal": True})
        J0_all = np.array(all_J0)
        for _ in range(CMA_IT):
            idx = rng.choice(len(all_pts), size=min(BATCH, len(all_pts)), replace=False)
            sub = [all_pts[i] for i in idx]
            cands = es.ask()
            jobs, sl = [], []
            for th in cands:
                dd, dg = P.decisions_for(InterventionModel(th), data, C, sub, soc_ref)
                sl.append((len(jobs), float(np.mean([x["g"].sum() for x in dg]))))
                jobs += [(t, P.seg_len(t, we, data.T), float(soc_ref[t]), [(t, D, ws, we)]) for (t, D, ws, we) in dd]
            Js = np.array([r[0] for r in pool.run(jobs)])
            es.tell(cands, [-(float(np.mean(Js[s:s + len(sub)] - J0_all[idx])) - LAM * gm) for (s, gm) in sl])
        theta = es.mean
        # ---- 5) RL-1 fine-tune with promotion slots (data up to month end only)
        env = IslandEnv(data, mode="mpc", promo=promo, base_action=BEST, res_scale=RES, episode_len=168,
                        t_range=(0, t1), seed=len(rows))
        sac.set_env(env)
        sac.learn(total_timesteps=RL1_STEPS, reset_num_timesteps=False)
        sac.save(OUT / "rl1_cur"); P.export_sac(OUT / "rl1_cur.zip", pol_path)
        pool.close(); pool = P.Pool(spec, WORKERS)                     # workers reload the updated RL-1
        row = dict(month=m0.strftime("%Y-%m"), n_dec=len(pts), info_on=on, info_off=off,
                   gain_diff=round(on["gain"] - off["gain"], 3), dJ_sum=round(float(np.sum(dJ)), 3),
                   promoted=prom, lift=lift, importance=imp,
                   gate_mean={ch: round(float(gates[:, i * 3:(i + 1) * 3].max(1).mean()), 3)
                              for i, ch in enumerate(CHANNELS)}, sec=round(time.time() - t_start))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        json.dump(rows, open(OUT / "months.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pool.close()
    tot_on = sum(r["info_on"]["gain"] for r in rows); tot_off = sum(r["info_off"]["gain"] for r in rows)
    summary = dict(gain_on=round(tot_on, 2), gain_off=round(tot_off, 2), diff=round(tot_on - tot_off, 2),
                   curtail_on=round(sum(r["info_on"]["curtail"] for r in rows), 1),
                   curtail_off=round(sum(r["info_off"]["curtail"] for r in rows), 1),
                   co2_on=round(sum(r["info_on"]["co2"] for r in rows), 1),
                   co2_off=round(sum(r["info_off"]["co2"] for r in rows), 1),
                   reserve_short_on=round(sum(r["info_on"]["reserve_short"] for r in rows), 1),
                   reserve_short_off=round(sum(r["info_off"]["reserve_short"] for r in rows), 1))
    json.dump(dict(months=rows, summary=summary), open(OUT / "walk.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
