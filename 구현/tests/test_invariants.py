"""검증 3: structural invariants of the architecture, checked on the actual code."""
import numpy as np
import pytest
from arch import synth, rag, rl2, feedback as FB, forecast as F, mpc, system as S
from arch.config import (D_IDENTITY, D_BOUNDS, D_PARAMS, RL1_PARAMS, RL1_BOUNDS, C_DIM, N_CELLS, X_DIM_M,
                         E_CAP, MUST_RUN, P_ESS, X_MAX, R_MAX, G_MAX, H, CHANNELS)
from arch.env import IslandEnv, Schedule, rollout, action_to_rl1
from arch.intervene import InterventionModel, IN_DIM, N_CH

RNG = np.random.default_rng(0)
DATA = synth.make_island(days=30, seed=3)
CORPUS = synth.make_corpus(DATA, lead=36, seed=3)


def rand_C(sparse=0.5):
    C = np.zeros(C_DIM)
    on = RNG.random(N_CELLS) < sparse
    C[:N_CELLS] = np.where(on, RNG.uniform(-1, 1, N_CELLS), 0)
    C[N_CELLS:] = np.where(on, RNG.uniform(0.3, 0.9, N_CELLS), 0)
    return C


def rand_theta(scale=2.0):
    return RNG.normal(0, scale, InterventionModel.n_params())


# I1. no information -> identity intervention (hard mask), for any theta and state
def test_no_signal_identity():
    for _ in range(200):
        D, a, g = InterventionModel(rand_theta())(RNG.normal(size=X_DIM_M), np.zeros(C_DIM))
        assert D == D_IDENTITY and not a.any() and not g.any()


# I1b. ... and the whole system then behaves exactly like B0 (same rollout)
def test_no_signal_equals_B0_rollout():
    pol = lambda o: np.tanh(o[:5])
    env = IslandEnv(DATA)
    j0, i0, _ = rollout(env, pol, 50, 48, 200.0)
    env.schedule = Schedule([(50, dict(D_IDENTITY), 50, 120)])
    j1, i1, _ = rollout(env, pol, 50, 48, 200.0)
    assert j0 == pytest.approx(j1, abs=1e-9)


# I2. input gate fully closed -> identity (RL-2 can choose "don't use this information")
def test_input_gate_closed_identity():
    m = InterventionModel(np.zeros(InterventionModel.n_params()))
    k = IN_DIM + 1
    m.theta[:N_CH * k].reshape(N_CH, k)[:, -1] = -50.0   # bias -> a ~ 0
    D, a, _ = m(RNG.normal(size=X_DIM_M), rand_C(1.0))
    assert np.all(a < 1e-10)
    assert all(abs(D[p] - D_IDENTITY[p]) < 1e-6 for p in D_PARAMS)


# I3. D always within bounds (fuzz)
def test_D_bounds():
    for _ in range(500):
        D, a, g = InterventionModel(rand_theta(5.0))(RNG.normal(size=X_DIM_M) * 3, rand_C())
        for k, (lo, hi, _) in D_BOUNDS.items():
            assert lo - 1e-9 <= D[k] <= hi + 1e-9, (k, D[k])
        assert np.all((0 <= a) & (a <= 1)) and np.all((0 <= g) & (g <= 1))


# I4. direction comes from C: negative wind signal can only lower beta_wind
def test_direction_from_C():
    for _ in range(200):
        C = np.zeros(C_DIM)
        C[0:3] = -RNG.uniform(0.1, 1, 3)
        C[N_CELLS:N_CELLS + 3] = 0.9
        D, _, _ = InterventionModel(rand_theta(5.0))(RNG.normal(size=X_DIM_M), C)
        assert D["beta_wind"] <= 1.0 + 1e-12


def ctx_for(mask, pre=None):
    z = np.zeros(H)
    return dict(win=mask, pre=np.zeros(H, bool) if pre is None else pre, floor_w=mask.astype(float),
                imp_cap=np.full(H, 500.0), x_cap=np.full(H, X_MAX), gust=z)


# I5. ownership: RL-1 and D parameter sets are disjoint; MPC rejects mixed ownership
def test_ownership_disjoint():
    assert not set(RL1_PARAMS) & set(D_PARAMS)
    fc = F.base_forecast(DATA, 10)
    pw, pp, pd = F.planning_series(fc, 0.5, 0.0, np.zeros(H, bool))
    rl1 = action_to_rl1(np.zeros(5))
    with pytest.raises(AssertionError):
        mpc.solve(pw, pp, pd, 200, np.zeros(S.B), dict(rl1, soc_floor=0.2), dict(D_IDENTITY),
                  ctx_for(np.zeros(H, bool)))


# I6. safety: any RL-1 action x any D -> MPC solves and physical bounds hold; balance holds in the plan
def test_mpc_feasible_and_bounded():
    for _ in range(60):
        t = int(RNG.integers(0, DATA.T - H - 1))
        D = {k: RNG.uniform(lo, hi) for k, (lo, hi, _) in D_BOUNDS.items()}
        rl1 = action_to_rl1(RNG.uniform(-1, 1, 5))
        mask = RNG.random(H) < 0.5
        fc = F.apply_D(F.base_forecast(DATA, t), D, mask)
        pw, pp, pd = F.planning_series(fc, rl1["kappa"], D["p_typhoon"], mask)
        g_prev = RNG.uniform(0, 1, S.B) * S.P_VEC * 0.5
        s = mpc.solve(pw, pp, pd, RNG.uniform(0, E_CAP), g_prev, rl1, D, ctx_for(mask, RNG.random(H) < 0.3))
        tol = 1e-4
        assert np.all(s["c"] <= P_ESS + tol) and np.all(s["d"] <= P_ESS + tol)
        assert np.all(s["x"] <= X_MAX + tol) and np.all(s["imp"] <= 500 * (1 - rl1["hvdc_margin"]) + tol)
        assert np.all(s["r"] <= R_MAX + tol) and np.all(s["g"] <= S.P_VEC[:, None] + tol)
        assert np.all(s["soc"] >= -tol) and np.all(s["soc"] <= E_CAP + tol)
        bal = (pw + pp - s["k"] + MUST_RUN + s["g"].sum(0) + s["imp"] + s["d"] + s["u"]
               - (pd + s["c"] + s["x"] + s["r"]))
        assert np.max(np.abs(bal)) < 1e-3


# V2-a. planner/truth consistency: perfect forecast, no events, plan executed -> env hour cost == LP hour-0 cost
def test_planner_truth_consistency(monkeypatch):
    truth = lambda data, tt, hours=H: {n: (getattr(data, n)[np.minimum(np.arange(tt, tt + hours), data.T - 1)],) * 3
                                       for n in ("wind", "pv", "demand")}
    monkeypatch.setattr(F, "base_forecast", truth)
    captured = {}
    orig = mpc.solve
    def spy(*a, **kw):
        captured["s"] = orig(*a, **kw)
        return captured["s"]
    monkeypatch.setattr(mpc, "solve", spy)
    from arch import env as E
    monkeypatch.setattr(E.mpc, "solve", spy)
    env = IslandEnv(DATA)
    env.reset(start=200, soc=200.0)
    a = action_to_rl1(np.zeros(5))
    act = np.array([2 * (0.3 - 0) / 0.9 - 1, -1, -1, -1, -1], np.float32)   # soc_target .3, rho 0, kappa 0, tau 0, h 0
    _, _, _, _, info = env.step(act)
    s = captured["s"]
    lp = S.hour_cost(s["k"][0], s["g"][:, 0], s["on"][:, 0], s["imp"][0], s["r"][0], s["u"][0], s["s_res"][0],
                     s["c"][0], s["d"][0])
    assert info["cost"] == pytest.approx(lp, rel=1e-4, abs=1e-3)


# V2-b. cost convexity: the no-flexibility cost increment is non-decreasing in net deficit
def test_cost0_convex():
    nets = np.linspace(0, 1100, 56)
    c0 = np.array([S.static_cost0(0.0, n + MUST_RUN, 500.0) for n in nets])
    inc = np.diff(c0)
    assert np.all(np.diff(inc) >= -1e-6)


# V2-c. reserve: more import raises the requirement; an empty ESS with no thermal headroom creates a shortfall
def test_reserve_behaviour():
    assert S.reserve_req(400.0, 0) > S.reserve_req(100.0, 0)
    g = S.P_VEC.copy(); on = np.ones(S.B)
    full = S.reserve_avail(g, on, 0.0, 0.0, 400.0, P_ESS, 0.92)
    empty = S.reserve_avail(g, on, 0.0, 0.0, 0.0, P_ESS, 0.92)
    assert full > empty and max(0, S.reserve_req(400.0, 0) - empty) > 0


# V2-d. D never enters the truth: same action sequence (direct mode), different D -> identical costs
def test_D_not_in_truth():
    acts = RNG.uniform(-1, 1, (48, 3))
    pol_i = iter(acts)
    e1 = IslandEnv(DATA, mode="direct")
    _, inf1, _ = rollout(e1, lambda o: next(pol_i), 300, 48, 200.0)
    pol_j = iter(acts)
    D = {k: hi for k, (lo, hi, _) in D_BOUNDS.items()}
    e2 = IslandEnv(DATA, mode="direct", schedule=Schedule([(300, D, 310, 340)]))
    _, inf2, _ = rollout(e2, lambda o: next(pol_j), 300, 48, 200.0)
    assert [i["cost"] for i in inf1] == pytest.approx([i["cost"] for i in inf2])


# I7. M uses the UNCORRECTED forecast: changing the active D schedule does not change M's input x
def test_no_D_x_D_loop():
    x1 = rl2.m_state(DATA, 100, 200.0)
    env = IslandEnv(DATA, schedule=Schedule([(90, dict(D_IDENTITY, beta_wind=0.3), 90, 200)]))
    env.reset(start=100)
    x2 = rl2.m_state(DATA, 100, 200.0)
    assert np.array_equal(x1, x2)


# I8. counterfactual reward is zero when the decision equals the previous active D
def test_counterfactual_zero_for_same_D():
    pol = lambda o: np.zeros(5)
    # v2: a decision = D values + window geometry; re-issuing the same D for the same window must change nothing
    pts = [(100, 100, 140), (120, 100, 140)]
    D = dict(D_IDENTITY, beta_wind=0.5)
    sched = Schedule([(100, D, 100, 140), (120, dict(D), 100, 140)])
    soc_ref = np.full(DATA.T + 50, 200.0)
    dJ = rl2.counterfactual(DATA, pol, sched, pts, soc_ref)
    assert dJ[1] == pytest.approx(0.0, abs=1e-9)


# I9. as-of retrieval never returns future documents
def test_as_of_no_future_docs():
    for t in RNG.integers(0, DATA.T, 100):
        assert all(d["published_at"] <= t for d in rag.as_of(CORPUS, int(t)))


# I10. masking removes years and typhoon names
def test_masking():
    for d in CORPUS:
        m = rag.mask(d["text"])
        assert not any(n in m for n in rag.TYPHOON_NAMES)
        assert not any(y in m for y in ("2022", "2023", "2024"))


# I11. validation gate drops records whose evidence is not in a retrieved document
def test_gate_requires_evidence():
    doc = {"id": "x", "text": "태풍 북상 36시간 뒤", "tier": "T1", "published_at": 0}
    good = rag.extract(doc, 0)
    bad = [dict(r, evidence="존재하지 않는 인용") for r in good]
    assert len(rag.gate(good, [doc])) == len(good) > 0
    assert rag.gate(bad, [doc]) == []


# I12. feedback statistics are as-of: logs whose outcome is not yet closed do not affect K at t
def test_knowledge_as_of():
    logs = [dict(t=10, closed=40, channels=["wind"], tiers=["T1"], a=np.ones(N_CELLS), g=np.ones(6), dJ=1.0,
                 realized=True)]
    future = dict(logs[0], t=500, closed=600, realized=False, dJ=-5.0)
    k1 = FB.knowledge(logs, 100)
    k2 = FB.knowledge(logs + [future], 100)
    assert k1["K1"] == k2["K1"] and np.array_equal(k1["K2"], k2["K2"])


# I13. promotion only above thresholds; unpromoted channels leave RL-1 slots at zero; obs size fixed
def test_promotion_threshold_and_slots():
    log = lambda ch, real, dj, c: dict(t=0, closed=c, channels=[ch], tiers=["T1"], a=np.ones(N_CELLS),
                                       g=np.ones(6), dJ=dj, realized=real)
    logs = [log("wind", True, 1.0, 10), log("wind", True, 1.0, 20), log("demand", False, 1.0, 30)]
    K = FB.knowledge(logs, 1000)
    assert FB.promoted(K) == ["wind"]
    C_t = np.tile(rand_C(1.0), (2000, 1))
    slots = FB.promo_provider(C_t, logs)(1000)
    assert slots[CHANNELS.index("demand")] == 0 and slots[CHANNELS.index("grid")] == 0
    e1, e2 = IslandEnv(DATA), IslandEnv(DATA, promo=FB.promo_provider(C_t, logs))
    assert e1.reset(start=100)[0].shape == e2.reset(start=100)[0].shape


# V2-e. promotion by lift vs chance: a channel that is right no more often than chance is never promoted
def test_promotion_requires_lift():
    log = lambda ch, real, dj, c: dict(t=0, closed=c, channels=[ch], tiers=["T3"], a=np.ones(N_CELLS),
                                       g=np.ones(8), dJ=dj, realized={ch: real})
    logs = [log("wind", 0.6, 1.0, i) for i in range(25)] + [log("demand", 0.4, 1.0, i) for i in range(25)]
    K = FB.knowledge(logs, 1000)
    chance = {"wind": 0.4, "demand": 0.4}
    assert FB.promoted(K, n_min=20, chance=chance, lift_min=1.15) == ["wind"]
