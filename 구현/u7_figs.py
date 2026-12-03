"""U7: figures for poster/report from U1v2 / U5v2 / U6 results.
fig1 typhoon case (2024 Jongdari window): SoC + thermal/import + reserve shortfall, info OFF vs ON
fig2 H1: same signal, different state -> different D (from 2024 test decisions)
fig3 signal reliability lift vs chance (2022-24)
fig4 walk-forward 2024: monthly gain difference, promotions, input-gate means
table: annual 2024 operations (R1*, RL-1, RL-1 + info)"""
import json, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arch import real, rl2_par as P
from arch.config import CHANNELS, E_CAP, D_IDENTITY
from arch.env import IslandEnv, Schedule, rollout, rl1_to_action
from arch.intervene import InterventionModel
from arch.rl2 import m_state

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
OUT = pathlib.Path("runs/figs"); OUT.mkdir(parents=True, exist_ok=True)
BEST = rl1_to_action(dict(soc_value=0.0, rho=0.0, kappa=0.5, tau=0.0, hvdc_margin=0.0))
RES = 0.4
COL = {"off": "#8a8f98", "on": "#1f7a5c"}


def policy():
    p = pathlib.Path("runs/u6/rl1_cur.npz")
    return P.NumpyPolicy(p if p.exists() else "runs/u5v2/rl1_residual.npz")


def fig_typhoon(data, C, records, active, theta, pol):
    t0 = int(np.searchsorted(data.index, pd.Timestamp("2024-08-17")))
    t1 = int(np.searchsorted(data.index, pd.Timestamp("2024-08-23")))
    pts = P.decision_points(C, records, active, (t0, t1))
    soc_ref = np.load("runs/u5v2/soc_ref.npy")
    decs, _ = P.decisions_for(InterventionModel(theta), data, C, pts, soc_ref)
    res = {}
    for k, sch in (("off", Schedule([])), ("on", Schedule(decs))):
        env = IslandEnv(data, mode="mpc", schedule=sch, base_action=BEST, res_scale=RES)
        _, inf, socs = rollout(env, lambda o: pol(o), t0, t1 - t0, float(soc_ref[t0]))
        res[k] = (inf, socs)
    idx = data.index[t0:t1]
    fig, ax = plt.subplots(3, 1, figsize=(8, 6.5), sharex=True)
    for k in ("off", "on"):
        inf, socs = res[k]
        lab = "정보 없음 (RL-1만)" if k == "off" else "정보 사용 (RL-1 + LLM·RL-2)"
        ax[0].plot(idx, np.array(socs[:-1]) / E_CAP * 100, color=COL[k], label=lab)
        ax[1].plot(idx, [i["thermal"] + i["imp"] for i in inf], color=COL[k])
        ax[2].plot(idx, np.cumsum([i["reserve_short"] for i in inf]), color=COL[k])
    for (t, ws, we) in pts:
        ax[0].axvline(data.index[t], color="#c9a227", lw=0.8, alpha=0.6)
    gust = data.gust[t0:t1]
    for a in ax:
        a.fill_between(idx, 0, 1, where=gust > 0, color="#d9534f", alpha=0.12, transform=a.get_xaxis_transform())
    ax[0].set_ylabel("ESS 충전율 (%)"); ax[1].set_ylabel("화력+수입 (MW)"); ax[2].set_ylabel("누적 예비력 부족 (MWh)")
    ax[0].legend(loc="upper left", fontsize=8)
    ax[0].set_title("2024.8 태풍 종다리 전후: 뉴스 신호(노란 선) → 사전 대비 (빨강 = 강풍 시간)")
    fig.tight_layout(); fig.savefig(OUT / "fig1_typhoon.png", dpi=200); plt.close(fig)
    summ = {k: dict(cost=round(sum(i["cost"] for i in res[k][0]), 1),
                    reserve_short=round(sum(i["reserve_short"] for i in res[k][0]), 1),
                    co2=round(sum(i["co2"] for i in res[k][0]), 1)) for k in res}
    return summ


def fig_h1(data, C, theta):
    """same channel signal, different states -> different D (state-conditioned gates)"""
    soc_ref = np.load("runs/u5v2/soc_ref.npy")
    model = InterventionModel(theta)
    Cg = np.zeros_like(C[0]); Cg[9:12] = -0.17; Cg[21:24] = 0.5          # grid- signal (shortage risk), intensity 1
    rows = []
    for soc in (0.1, 0.5, 0.9):
        for t in (int(np.searchsorted(data.index, pd.Timestamp("2024-08-20 06:00"))),
                  int(np.searchsorted(data.index, pd.Timestamp("2024-04-14 12:00")))):
            D, a, g = model(m_state(data, t, soc * E_CAP), Cg)
            rows.append(dict(soc=soc, season="여름 저녁 수요기" if data.index[t].month == 8 else "봄 낮 잉여기",
                             **{k: round(v, 3) for k, v in D.items() if abs(v - D_IDENTITY[k]) > 1e-3}))
    df = pd.DataFrame(rows).fillna(0)
    knobs = [c for c in df.columns if c not in ("soc", "season")]
    fig, ax = plt.subplots(1, max(1, len(knobs)), figsize=(3 * max(1, len(knobs)), 3))
    ax = np.atleast_1d(ax)
    for a, k in zip(ax, knobs):
        for s, sub in df.groupby("season"):
            a.plot(sub["soc"] * 100, sub[k], marker="o", label=s)
        a.set_title(k); a.set_xlabel("ESS 충전율 (%)")
    ax[0].legend(fontsize=7)
    fig.suptitle("같은 '공급부족 위험' 신호, 다른 상태 → 다른 개입 (H1)")
    fig.tight_layout(); fig.savefig(OUT / "fig2_h1.png", dpi=200); plt.close(fig)
    return df.to_dict("records")


def fig_reliability():
    rows = []
    for line in open("runs/signal_reliability.txt", encoding="utf-8"):
        p = line.split()
        if len(p) >= 7:
            rows.append((p[0], float(p[2]), float(p[4]), float(p[6])))
    rows.sort(key=lambda r: -r[3])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = [r[0] for r in rows]; lift = [r[3] for r in rows]
    ax.bar(names, lift, color=["#1f7a5c" if v >= 1.15 else ("#8a8f98" if v >= 0.9 else "#d9534f") for v in lift])
    ax.axhline(1.0, color="k", lw=0.8); ax.set_ylabel("우연 대비 적중 배율 (lift)")
    ax.set_title("LLM 신호는 실제로 맞았나? (2022–24, 실측 대비)")
    fig.tight_layout(); fig.savefig(OUT / "fig3_reliability.png", dpi=200); plt.close(fig)
    return rows


def fig_walk():
    p = pathlib.Path("runs/u6/walk.json")
    if not p.exists():
        return None
    w = json.load(open(p, encoding="utf-8"))
    m = pd.DataFrame(w["months"])
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].bar(m["month"], m["gain_diff"], color=["#1f7a5c" if v >= 0 else "#d9534f" for v in m["gain_diff"]])
    ax[0].set_ylabel("정보 사용 이득 (월)"); ax[0].axhline(0, color="k", lw=0.6)
    for ch in CHANNELS:
        ax[1].plot(m["month"], [g[ch] for g in m["gate_mean"]], marker="o", label=ch)
    for i, pr in enumerate(m["promoted"]):
        if pr:
            ax[1].annotate("승격: " + ",".join(pr), (i, 0.95), fontsize=7, rotation=90, va="top")
    ax[1].set_ylabel("입력 게이트 평균"); ax[1].legend(fontsize=7, ncol=4); ax[1].set_ylim(0, 1)
    plt.setp(ax[1].get_xticklabels(), rotation=45)
    fig.suptitle("2024 월별 지속 학습: 무엇을 얼마나 쓰는지가 바뀐다")
    fig.tight_layout(); fig.savefig(OUT / "fig4_walk.png", dpi=200); plt.close(fig)
    return w["summary"]


if __name__ == "__main__":
    data = real.load()
    C, records, active = P.load_signals()
    theta = np.load("runs/u5v2/theta.npy")
    pol = policy()
    out = dict(typhoon=fig_typhoon(data, C, records, active, theta, pol), h1=fig_h1(data, C, theta),
               reliability=fig_reliability(), walk=fig_walk())
    json.dump(out, open(OUT / "figs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str)[:3000])
