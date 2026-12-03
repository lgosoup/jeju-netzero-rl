"""MPC/LP dispatch v2 (설계/13 §2-3). Same cost terms as the truth via system.py; planner-only additions are
forecast inputs, D, slack variables and a tiny time discount for LP ties.
Each parameter is read from exactly one owner: RL-1 action dict, D dict, or the exogenous context (caps, gusts)."""
import numpy as np
import cvxpy as cp
from . import system as S
from .config import (H, E_CAP, P_ESS, ETA, R_MAX, RL1_PARAMS, D_PARAMS, W_SOCB, SIM)

_cache = {}
DISC = 1.0 + 1e-4 * np.arange(H)          # tie-breaker: prefer earlier cheap actions deterministically


def _problem():
    if "p" in _cache:
        return _cache["p"]
    B = S.B
    P = dict(wind=cp.Parameter(H), pv=cp.Parameter(H), dem=cp.Parameter(H),
             curt_w=cp.Parameter(H, nonneg=True), dr_on=cp.Parameter(H, nonneg=True),
             soc0=cp.Parameter(nonneg=True), soc_val=cp.Parameter(nonneg=True),
             soc_lo=cp.Parameter(H, nonneg=True), soc_hi=cp.Parameter(H, nonneg=True),
             imp_cap=cp.Parameter(H, nonneg=True), x_cap=cp.Parameter(H, nonneg=True),
             req_fix=cp.Parameter(H, nonneg=True),          # (1+rho)(R_GUST*gust + res_add)
             share=cp.Parameter(nonneg=True),               # (1+rho) SHARE_BIG
             rbase=cp.Parameter(nonneg=True),               # (1+rho) R_BASE
             g_prev=cp.Parameter(B, nonneg=True))
    if SIM == "S":   # commitment structure (설계/22): fixed hours as parameters, undecided oil days as scalars
        P.update(oil_fix=cp.Parameter(H, nonneg=True), oil_m1=cp.Parameter(H, nonneg=True),
                 oil_m2=cp.Parameter(H, nonneg=True), lng_mask=cp.Parameter(H, nonneg=True),
                 lng_val=cp.Parameter(H, nonneg=True), on_prev=cp.Parameter(B, nonneg=True),
                 imp_prev=cp.Parameter(nonneg=True))
    V = dict(c=cp.Variable(H, nonneg=True), d=cp.Variable(H, nonneg=True), x=cp.Variable(H, nonneg=True),
             r=cp.Variable(H, nonneg=True), k=cp.Variable(H, nonneg=True), u=cp.Variable(H, nonneg=True),
             imp=cp.Variable(H, nonneg=True), g=cp.Variable((B, H), nonneg=True), on=cp.Variable((B, H), nonneg=True),
             soc=cp.Variable(H + 1), res_th=cp.Variable((B, H), nonneg=True), res_e=cp.Variable(H),
             req=cp.Variable(H, nonneg=True), s_res=cp.Variable(H, nonneg=True),
             s_lo=cp.Variable(H, nonneg=True), s_hi=cp.Variable(H, nonneg=True))
    Pv, Mv, Rv = S.P_VEC[:, None], S.M_VEC[:, None], S.RAMP_VEC[:, None]
    g, on = V["g"], V["on"]
    cons = [V["soc"][0] == P["soc0"],
            V["soc"][1:] == V["soc"][:-1] + ETA * V["c"] - V["d"] / ETA,
            V["soc"] >= 0, V["soc"] <= E_CAP,
            V["soc"][1:] >= P["soc_lo"] - V["s_lo"], V["soc"][1:] <= P["soc_hi"] + V["s_hi"],
            V["c"] <= P_ESS, V["d"] <= P_ESS, V["x"] <= P["x_cap"], V["imp"] <= P["imp_cap"],
            V["r"] <= R_MAX * P["dr_on"],
            on <= 1, g >= cp.multiply(Mv * Pv, on), g <= cp.multiply(Pv, on),
            cp.abs(g[:, 0] - P["g_prev"]) <= S.RAMP_VEC,
            cp.abs(g[:, 1:] - g[:, :-1]) <= np.repeat(Rv, H - 1, axis=1),
            P["wind"] + P["pv"] - V["k"] + S.MUST_RUN + cp.sum(g, axis=0) + V["imp"] + V["d"] + V["u"]
            == P["dem"] + V["c"] + V["x"] + V["r"],
            V["k"] <= P["wind"] + P["pv"],
            # reserve: req >= max(share*imp, base) + fixed; available = thermal headroom (ramp-limited) + ESS
            V["req"] >= P["share"] * V["imp"] + P["req_fix"], V["req"] >= P["rbase"] + P["req_fix"],
            V["res_th"] <= cp.multiply(Pv, on) - g, V["res_th"] <= np.repeat(Rv, H, axis=1),
            V["res_e"] <= P_ESS - V["d"] + V["c"], V["res_e"] <= ETA * V["soc"][:-1],
            cp.sum(V["res_th"], axis=0) + V["res_e"] + V["s_res"] >= V["req"]]
    extra = 0
    if SIM == "S":
        V.update(z1=cp.Variable(nonneg=True), z2=cp.Variable(nonneg=True), su=cp.Variable((B, H), nonneg=True))
        cons += [V["z1"] <= 1, V["z2"] <= 1,
                 on[1, :] == P["oil_fix"] + P["oil_m1"] * V["z1"] + P["oil_m2"] * V["z2"],
                 cp.multiply(P["lng_mask"], on[0, :]) == P["lng_val"],
                 V["su"][:, 0] >= on[:, 0] - P["on_prev"], V["su"][:, 1:] >= on[:, 1:] - on[:, :-1],
                 cp.abs(V["imp"][0] - P["imp_prev"]) <= S.IMP_RAMP, cp.abs(cp.diff(V["imp"])) <= S.IMP_RAMP]
        extra = cp.sum(S.SU_VEC @ V["su"])
    hour = (S.W_CURT * cp.multiply(P["curt_w"], V["k"]) + S.UC_VEC @ g + (S.C0_VEC * S.P_VEC) @ on
            + S.UC_IMP * V["imp"] + S.LAMBDA_DR * V["r"] + S.W_UNSERVED * V["u"] + S.W_RES * V["s_res"]
            + S.W_DEG * (V["c"] + V["d"]))
    # terminal value of stored energy (RL-1): high -> fill ahead of shortage, low -> empty ahead of surplus
    obj = DISC @ hour + extra - P["soc_val"] * V["soc"][H] + W_SOCB * cp.sum(V["s_lo"] + V["s_hi"])
    prob = cp.Problem(cp.Minimize(obj), cons)
    _cache["p"] = (prob, P, V)
    return _cache["p"]


def solve(plan_wind, plan_pv, plan_dem, soc0_mwh, g_prev, rl1: dict, D: dict, ctx: dict):
    """ctx (exogenous / window geometry, H-arrays): win (event window mask), pre (hours in [t_dec, ws)),
    floor_w (0..1 ramp-in weight of soc_floor), imp_cap, x_cap, gust (0/1)."""
    assert set(rl1) == set(RL1_PARAMS), "MPC must receive exactly the RL-1-owned parameters"
    assert set(D) - {"beta_pv"} == set(D_PARAMS), "MPC must receive exactly the D-owned parameters"  # beta_pv: forecast-only (track 3)
    prob, P, V = _problem()
    win = ctx["win"]
    P["wind"].value, P["pv"].value, P["dem"].value = plan_wind, plan_pv, plan_dem
    surplus = plan_wind + plan_pv + S.MUST_RUN - plan_dem
    P["curt_w"].value = np.where(win, D["w_absorb"], 1.0)                                  # D
    P["dr_on"].value = (surplus > rl1["tau"]).astype(float)                                # RL-1
    P["soc0"].value = float(np.clip(soc0_mwh, 0, E_CAP))
    P["soc_val"].value = rl1["soc_value"]                                                  # RL-1
    P["soc_lo"].value = D["soc_floor"] * E_CAP * ctx["floor_w"]                            # D (ramped in)
    P["soc_hi"].value = np.where(ctx["pre"], D["soc_cap"], 1.0) * E_CAP                   # D (before window)
    k1 = 1.0 + rl1["rho"]                                                                  # RL-1
    P["imp_cap"].value = ctx["imp_cap"] * (1.0 - rl1["hvdc_margin"])                       # RL-1
    P["x_cap"].value = ctx["x_cap"]
    P["req_fix"].value = k1 * (S.R_GUST * ctx["gust"] + np.where(win, D["res_add"], 0.0))  # D res_add
    P["share"].value, P["rbase"].value = k1 * S.SHARE_BIG, k1 * S.R_BASE
    P["g_prev"].value = np.asarray(g_prev, float)
    if SIM == "S":
        for k in ("oil_fix", "oil_m1", "oil_m2", "lng_mask", "lng_val", "on_prev"):
            P[k].value = np.asarray(ctx[k], float)
        P["imp_prev"].value = float(ctx["imp_prev"])
    prob.solve(solver=cp.HIGHS)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"MPC status {prob.status}")
    return {k: np.asarray(v.value).copy() for k, v in V.items()}
