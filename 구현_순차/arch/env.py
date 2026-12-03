"""RL-1 environment v2 (설계/13): island operation with merit-order thermal blocks, HVDC import/export, ESS, plus-DR,
curtailment and a reserve requirement. Costs come from system.py (shared with the planner).
RL-1 sees the D-reflected world (corrected 24h summary, 24-72h outlook, active D values) and promoted slots, never raw C.
Observations use the last OBSERVED hour (t-1), not the current hour's actuals.

mode="mpc"    : RL-1 action -> MPC parameters (R3; R1 = fixed action)
mode="direct" : action -> ESS power / export / DR directly; thermal commitment by a merit-order rule (R0, R2)"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from . import forecast as F, mpc, system as S
from .config import (H, H_OUT, E_CAP, P_ESS, X_MAX, R_MAX, ETA, REWARD_SCALE, RL1_BOUNDS, RL1_PARAMS, D_IDENTITY,
                     D_BOUNDS, D_PARAMS, N_PROMO, IMP_OP, SIM)

OBS_DIM = 7 + 3 + 2 + 4 + 4 + N_PROMO


def action_to_rl1(a):
    a = np.clip(np.asarray(a, float), -1, 1)
    return {k: lo + (v + 1) / 2 * (hi - lo) for (k, (lo, hi)), v in zip(RL1_BOUNDS.items(), a)}


def rl1_to_action(p: dict):
    return np.array([2 * (p[k] - lo) / (hi - lo) - 1 for k, (lo, hi) in RL1_BOUNDS.items()], np.float32)


class Schedule:
    """Active D decisions: list of (t_dec, D, win_start, win_end). Latest decision covering t wins."""

    def __init__(self, decisions=None):
        self.decisions = sorted(decisions or [], key=lambda d: d[0])

    def at(self, t):
        D, td, ws, we = dict(D_IDENTITY), None, None, None
        for d_t, d, s, e in self.decisions:
            if d_t <= t <= e:
                D, td, ws, we = d, d_t, s, e
        return D, td, ws, we

    def geometry(self, t, hours=H):
        """D plus H-arrays: win (event window), pre ([t_dec, ws): soc_cap), floor_w (soc_floor ramp-in weight)."""
        D, td, ws, we = self.at(t)
        hrs = np.arange(t, t + hours)
        if ws is None:
            z = np.zeros(hours, bool)
            return D, z, z.copy(), np.zeros(hours)
        win = (hrs >= ws) & (hrs <= we)
        pre = (hrs >= td) & (hrs < ws)
        nxt = hrs + 1                                     # soc index i+1 is the state after hour t+i
        floor_w = np.where((nxt >= ws) & (nxt <= we), 1.0,
                           np.where((nxt >= td) & (nxt < ws), (nxt - td) / max(ws - td, 1), 0.0))
        return D, win, pre, floor_w

    def window_mask(self, t, hours=H):                   # legacy helper
        D, win, _, _ = self.geometry(t, hours)
        return D, win


def _caps(data, t, hours):
    idx = np.minimum(np.arange(t, t + hours), data.T - 1)
    imp = getattr(data, "imp_cap", None)
    xc = getattr(data, "x_cap", None)
    return (np.full(hours, float(sum(IMP_OP))) if imp is None else imp[idx],
            np.full(hours, X_MAX) if xc is None else xc[idx])


def _gust(data, t):
    g = getattr(data, "gust", None)
    return 0.0 if g is None else float(g[min(t, data.T - 1)])


class IslandEnv(gym.Env):
    def __init__(self, data, schedule=None, promo=None, episode_len=72, randomize_D=False, seed=0,
                 t_range=None, mode="mpc", base_action=None, res_scale=1.0):
        self.data, self.schedule = data, schedule or Schedule()
        # residual RL-1 (설계/12 B): params = base_action + res_scale * action  (in normalized [-1,1] space)
        self.base_action = None if base_action is None else np.asarray(base_action, np.float32)
        self.res_scale = res_scale
        self.promo = promo or (lambda t: np.zeros(N_PROMO))
        self.episode_len, self.randomize_D, self.mode = episode_len, randomize_D, mode
        self.t_range = t_range or (0, data.T - 1)
        sur = (data.wind + data.pv + S.MUST_RUN - data.demand - X_MAX) > 0
        self._hot = np.where(np.convolve(sur, np.ones(168), "same") > 0)[0]
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1, 1, (len(RL1_PARAMS) if mode == "mpc" else 3,), np.float32)
        self.observation_space = spaces.Box(-10, 10, (OBS_DIM,), np.float32)
        self.start, self.t, self.soc = 0, 0, 0.5 * E_CAP
        self.g_prev = np.zeros(S.B)
        self._rand = None

    # ---------------- episode ----------------
    def reset(self, seed=None, options=None, start=None, soc=None):
        super().reset(seed=seed)
        lo, hi = self.t_range[0], min(self.t_range[1], self.data.T - H_OUT - 2) - self.episode_len
        if start is None:
            hot = self._hot[(self._hot >= lo) & (self._hot < hi)]
            start = int(self.rng.choice(hot)) if len(hot) and self.rng.random() < 0.7 else int(self.rng.integers(lo, hi))
        self.start = self.t = int(start)
        self.soc = float(self.rng.uniform(0.2, 0.8) * E_CAP) if soc is None else float(soc)
        g0, on0, imp0 = self._merit_fill(self._net_prev())
        self.g_prev = g0
        self._rand = None
        if SIM == "S":   # commitment state (설계/22)
            self.oil_today = float(on0[1])
            self.oil_next = self.oil_today if self.t % 24 > S.OIL_DECIDE_HOUR else None
            self.lng_q = [float(on0[0])] * S.LNG_LEAD
            self.on_prev, self.imp_prev, self._sol = on0.copy(), float(imp0), None
        if self.randomize_D and self.rng.random() < 0.5:
            self._rand = {k: self.rng.uniform(lo_, hi_) for k, (lo_, hi_, _) in D_BOUNDS.items()}
            self._rand_win = (self.start + int(self.rng.integers(0, 48)), int(self.rng.integers(6, 48)))
        return self._obs(), {}

    def _net_prev(self):
        d, t = self.data, max(self.t - 1, 0)
        return d.demand[t] - d.wind[t] - d.pv[t] - S.MUST_RUN

    def _merit_fill(self, need, imp_cap=None):
        """rule commitment for direct mode / initial state: import first (cheapest), then blocks in merit order."""
        imp_cap = float(sum(IMP_OP)) if imp_cap is None else imp_cap
        imp = min(max(need, 0.0), imp_cap)
        rest = max(need, 0.0) - imp + S.R_BASE                 # keep base reserve as committed headroom
        g, on = np.zeros(S.B), np.zeros(S.B)
        for b in np.argsort(S.UC_VEC):
            if rest <= 0:
                break
            on[b] = min(1.0, rest / S.P_VEC[b])
            rest -= on[b] * S.P_VEC[b]
        return g, on, imp

    def _geom(self, t, hours=H):
        D, win, pre, floor_w = self.schedule.geometry(t, hours)
        if self._rand is not None and not win.any():
            s, L = self._rand_win
            hrs = np.arange(t, t + hours)
            m = (hrs >= s) & (hrs <= s + L)
            if t <= s + L:
                D, win, pre = self._rand, m, (hrs >= t) & (hrs < s)
                floor_w = m.astype(float)
        return D, win, pre, floor_w

    def _world(self, t):
        D, win, pre, floor_w = self._geom(t, H_OUT)
        fc = F.apply_D(F.base_forecast(self.data, t, H_OUT), D, win)
        return D, win, pre, floor_w, fc

    def _obs(self):
        t, d = self.t, self.data
        tp = max(t - 1, 0)
        D, win, pre, floor_w, fc = self._world(t)
        imp_cap, _ = _caps(d, t, 1)
        hod = t % 24
        o = [np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24), (t // 24 % 7) / 7, self.soc / E_CAP,
             d.wind[tp] / (300 * getattr(d, "obs_sw", 1.0)), d.pv[tp] / (600 * getattr(d, "obs_sp", 1.0)), d.demand[tp] / 1000]
        o += list(F.surplus_summary(fc, 0, H))
        o += list(F.outlook(fc))
        o += [float(np.sum(self.g_prev)) / 673.0, imp_cap[0] / 700.0, _gust(d, tp),
              self.oil_today if SIM == "S" else 0.0]
        o += [D["soc_floor"], D["soc_cap"], D["w_absorb"] - 1.0, D["res_add"] / 150.0]
        o += list(self.promo(t))
        return np.asarray(o, np.float32)

    # ---------------- planning ----------------
    def _dispatch(self, action, t):
        imp_cap, x_cap = _caps(self.data, t, H)
        if self.mode == "direct":
            a = np.clip(np.asarray(action, float), -1, 1)
            p = a[0] * P_ESS
            c = min(max(p, 0.0), (E_CAP - self.soc) / ETA)
            dis = min(max(-p, 0.0), self.soc * ETA)
            g, on, imp = self._merit_fill(self._net_prev(), imp_cap[0])
            g = np.minimum(S.M_VEC * S.P_VEC * on, self.g_prev + S.RAMP_VEC)
            return c, dis, (a[1] + 1) / 2 * x_cap[0], imp, (a[2] + 1) / 2 * R_MAX, g, on
        a = np.asarray(action, np.float32)
        if self.base_action is not None:
            a = np.clip(self.base_action + self.res_scale * a, -1, 1)
        rl1 = action_to_rl1(a)
        D, win, pre, floor_w, fc = self._world(t)
        pw, pp, pd = F.planning_series(fc, rl1["kappa"], D["p_typhoon"], win)
        gust = np.zeros(H)
        gust[0] = _gust(self.data, max(t - 1, 0))           # planner only knows the last observed gust
        ctx = dict(win=win[:H], pre=pre[:H], floor_w=floor_w[:H], imp_cap=imp_cap, x_cap=x_cap, gust=gust)
        tru = getattr(self.data, "imp_cap_true", None)
        if tru is not None and tru[max(t - 1, 0)] < self.data.imp_cap[max(t - 1, 0)]:   # observed trip persists
            if SIM == "S":
                idx = np.minimum(np.arange(t, t + H), self.data.T - 1)
                ctx["imp_cap"] = np.minimum(imp_cap, tru[idx])
            else:                                          # 설계/31: recovery time unknown -> assume out for the horizon
                ctx["imp_cap"] = np.minimum(imp_cap, tru[max(t - 1, 0)])
        trx = getattr(self.data, "x_cap_true", None)     # export-side trip (track-3 scenario), same rule
        if trx is not None and trx[max(t - 1, 0)] < self.data.x_cap[max(t - 1, 0)]:
            ctx["x_cap"] = np.minimum(x_cap, trx[max(t - 1, 0)])
        if D.get("imp_derate", 0.0) > 0:                 # track 3 (설계/31): plan with less import inside the window
            ctx["imp_cap"] = ctx["imp_cap"] * (1.0 - D["imp_derate"] * win[:H])
        if SIM == "S":
            dd = (t + np.arange(H)) // 24 - t // 24
            nxt = self.oil_next
            ctx["oil_fix"] = np.where(dd == 0, self.oil_today, np.where((dd == 1) & (nxt is not None), nxt or 0.0, 0.0))
            ctx["oil_m1"] = ((dd == 1) & (nxt is None)).astype(float)
            ctx["oil_m2"] = (dd >= 2).astype(float)
            ctx["lng_mask"] = (np.arange(H) < S.LNG_LEAD).astype(float)
            ctx["lng_val"] = np.concatenate([self.lng_q, np.zeros(H - S.LNG_LEAD)])
            ctx["on_prev"] = self.on_prev
            ctx["imp_prev"] = min(self.imp_prev, float(ctx["imp_cap"][0]) + S.IMP_RAMP)   # a trip drops import instantly
        sol = mpc.solve(pw, pp, pd, self.soc, self.g_prev, rl1, {k: D[k] for k in D_PARAMS}, ctx)
        self._sol = sol
        return (float(sol["c"][0]), float(sol["d"][0]), float(sol["x"][0]), float(sol["imp"][0]),
                float(sol["r"][0]), np.maximum(sol["g"][:, 0], 0), np.clip(sol["on"][:, 0], 0, 1))

    # ---------------- truth ----------------
    def step(self, action):
        t, dt = self.t, self.data
        c, dis, x, imp, r, g, on = self._dispatch(action, t)
        imp_cap, x_cap = _caps(dt, t, 1)
        imp_cap, x_cap = float(imp_cap[0]), float(x_cap[0])
        imp_lo = 0.0
        tru = getattr(dt, "imp_cap_true", None)
        if tru is not None and self.mode == "mpc":       # HVDC trip in truth (S, or v2 + track-3 scenario injection)
            imp_cap = float(tru[t])
        trx = getattr(dt, "x_cap_true", None)
        if trx is not None and self.mode == "mpc":
            x_cap = float(trx[t])
        if SIM == "S" and self.mode == "mpc":
            on = np.array([self.lng_q[0], self.oil_today, 1.0])           # committed; diesel starts instantly
            imp_lo = max(self.imp_prev - S.IMP_RAMP, 0.0)
            imp_cap = min(imp_cap, self.imp_prev + S.IMP_RAMP)
            imp = max(imp, min(imp_lo, imp_cap))
        imp_plan = imp
        soc0 = self.soc
        # physical limits: commitment fixed from plan, min output, ramp, caps, storage
        g_lo = np.maximum(S.M_VEC * S.P_VEC * on, self.g_prev - S.RAMP_VEC)
        g_hi = np.minimum(S.P_VEC * on, self.g_prev + S.RAMP_VEC)
        g_lo = np.minimum(g_lo, g_hi)
        g = np.clip(g, g_lo, g_hi)
        imp, x, r = min(imp, imp_cap), min(x, x_cap), min(r, R_MAX)
        c = min(c, P_ESS, (E_CAP - soc0) / ETA)
        dis = min(dis, P_ESS, soc0 * ETA)
        A, L = dt.wind[t] + dt.pv[t], dt.demand[t]
        net = A + S.MUST_RUN + g.sum() + imp + dis - L - c - x - r
        k = u = 0.0
        if net > 0:   # surplus: cheapest-first (negative cost = savings)
            rooms = [(-S.UC_VEC[b], ("g", b)) for b in range(S.B)] + [(-S.UC_IMP, ("imp",)), (-S.W_DEG, ("dis",)),
                     (0.0, ("x",)), (S.W_DEG, ("c",)), (S.LAMBDA_DR, ("r",))]
            for _, rm in sorted(rooms, key=lambda z: z[0]):
                if net <= 1e-9:
                    break
                if rm[0] == "g":
                    q = min(net, g[rm[1]] - g_lo[rm[1]]); g[rm[1]] -= q
                elif rm[0] == "imp":
                    q = min(net, max(imp - imp_lo, 0.0)); imp -= q
                elif rm[0] == "dis":
                    q = min(net, dis); dis -= q
                elif rm[0] == "x":
                    q = min(net, x_cap - x); x += q
                elif rm[0] == "c":
                    q = min(net, P_ESS - c, (E_CAP - soc0) / ETA - c); c += q
                else:
                    q = min(net, R_MAX - r); r += q
                net -= max(q, 0.0)
            k = min(max(net, 0.0), A)
        elif net < 0:  # deficit: cancel export/DR/charge, then import, LNG, discharge, oil, diesel, unserved
            need = -net
            rooms = [(-1.0, ("x",)), (-S.LAMBDA_DR, ("r",)), (-S.W_DEG, ("c",)), (S.UC_IMP, ("imp",))]
            rooms += [(S.UC_VEC[b], ("g", b)) for b in range(S.B)]
            rooms += [(S.UC_VEC[0] + 1e-3, ("dis",))]         # after LNG: preserve the plan's SoC when cheap
            for _, rm in sorted(rooms, key=lambda z: z[0]):
                if need <= 1e-9:
                    break
                if rm[0] == "x":
                    q = min(need, x); x -= q
                elif rm[0] == "r":
                    q = min(need, r); r -= q
                elif rm[0] == "c":
                    q = min(need, c); c -= q
                elif rm[0] == "imp":
                    q = min(need, imp_cap - imp); imp += q
                elif rm[0] == "g":
                    q = min(need, g_hi[rm[1]] - g[rm[1]]); g[rm[1]] += q
                else:
                    q = min(need, P_ESS - dis, soc0 * ETA - dis); dis += q
                need -= max(q, 0.0)
            u = max(need, 0.0)
        gust = _gust(dt, t)
        v = max(0.0, float(S.reserve_req(imp, gust)) - S.reserve_avail(g, on, c, dis, soc0, P_ESS, ETA))
        cost = S.hour_cost(k, g, on, imp, r, u, v, c, dis)
        su = dev = 0.0
        if SIM == "S" and self.mode == "mpc":
            su = float(np.dot(S.SU_VEC, np.maximum(on - self.on_prev, 0.0)))
            dev = S.DEV_COST * abs(imp - imp_plan)
            cost += su + dev
            self.on_prev, self.imp_prev = on.copy(), float(imp)
            self.lng_q = self.lng_q[1:] + [float(np.clip(self._sol["on"][0, S.LNG_LEAD], 0, 1))]
            if t % 24 == S.OIL_DECIDE_HOUR and self.oil_next is None:
                self.oil_next = float(np.clip(self._sol["z1"], 0, 1))
            if (t + 1) % 24 == 0:
                self.oil_today = self.oil_today if self.oil_next is None else self.oil_next
                self.oil_next = None
        cost0 = S.static_cost0(A, L, imp_cap)
        self.soc = float(np.clip(soc0 + ETA * c - dis / ETA, 0, E_CAP))
        self.g_prev = g.copy()
        D, _, _, _ = self._geom(t, 1)
        co2 = float(np.dot(S.EF_VEC, g) + S.EF_IMP * imp + S.EF_MR)
        fuel = float(sum(b.c * gi for b, gi in zip(S.BLOCKS, g)) + S.C_IMP * imp + np.dot(S.C0_VEC * S.P_VEC, on) + S.LAMBDA_DR * r)
        info = dict(fuel=fuel, curtail=k, thermal=float(g.sum()), imp=imp, unserved=u, reserve_short=v, dr=r, export=x,
                    co2=co2, soc=self.soc, cost=cost, cost0=cost0, startup=su, dev=dev,
                    on_cap=float(np.dot(S.P_VEC, on)), noload=float(np.dot(S.C0_VEC * S.P_VEC, on)), c=c, dis=dis,
                    soc_floor_ok=self.soc >= D["soc_floor"] * E_CAP - 1e-6 or D["soc_floor"] == 0)
        self.t += 1
        truncated = self.t - self.start >= self.episode_len
        return self._obs(), (cost0 - cost) * REWARD_SCALE, False, truncated, info


def rollout(env, policy, start, length, soc0):
    """Deterministic segment rollout; returns total reward, per-step infos, soc trajectory."""
    env.episode_len = length
    obs, _ = env.reset(start=start, soc=soc0)
    total, infos, socs = 0.0, [], [env.soc]
    for _ in range(length):
        obs, rew, term, trunc, info = env.step(policy(obs))
        total += rew
        infos.append(info)
        socs.append(env.soc)
        if term or trunc:
            break
    return total, infos, socs
