"""설계/35 figure: operating cost vs consumption CO2 (incl. import) over the carbon-weight sweep, current Jeju 2024.
usage: python pareto_report.py -> runs/pareto/fig_pareto.png, runs/pareto/table.md"""
import os, json, pathlib
os.chdir(pathlib.Path(__file__).resolve().parent)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("runs/pareto")
R = [json.loads(l) for l in open(OUT / "sweep.jsonl", encoding="utf-8")]
mpc = sorted({r["w"]: r for r in R if not r["ai"] and "error" not in r}.values(), key=lambda r: r["w"])
byw = {r["w"]: r for r in mpc}
ai = [r for r in R if r["ai"]][0]
ref = mpc[0]                                        # w = 0: pure cost
pc = lambda r: 100 * (r["op_cost"] / ref["op_cost"] - 1)
pe = lambda r: 100 * (r["co2_cons"] / ref["co2_cons"] - 1)

rows = ["| W_CO2 | 운영비 변화 | CO₂(수입 포함) 변화 | CO₂ t/년 | 섬 내 CO₂ t/년 | 수입 MWh | 예비력 부족 MWh |", "|---|---|---|---|---|---|---|"]
for r in mpc + [ai]:
    rows.append(f"| {r['w']}{' + AI' if r['ai'] else ''} | {pc(r):+.2f}% | {pe(r):+.2f}% | {r['co2_cons']:,} | {r['co2_island']:,} | {r['imp']:,} | {r['reserve_short']:,.0f} |")
(OUT / "table.md").write_text("# 탄소 가중치 스윕 (현재 제주 2024, 트랙 2 세계, 고정 MPC + RL-1 한 점)\n\n" + chr(10).join(rows) + "\n", encoding="utf-8")

C = dict(mpc="#2a78d6", ai="#eb6834", base="#52514e", surf="#fcfcfb", txt="#0b0b0b", grid="#e6e5e1", mute="#8a8984")
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
S = float(os.environ.get("FIG_SCALE", "1"))   # <1 = larger relative text (poster)
fig, ax = plt.subplots(figsize=(7.2 * S, 4.4 * S), facecolor=C["surf"])
ax.set_facecolor(C["surf"]); ax.grid(color=C["grid"], lw=0.8); ax.spines[["top", "right"]].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(C["grid"])
ax.tick_params(colors=C["base"])
x = [pc(r) for r in mpc]; y = [pe(r) for r in mpc]
ax.plot(x, y, "-", color=C["mpc"], lw=2, alpha=0.5)
ax.plot(x, y, "o", color=C["mpc"], ms=7, mec=C["surf"], mew=1.2, label=f"고정 운영기 (탄소 가중치 0 ~ 8, {len(mpc)}개 값)")
ax.plot(pc(ai), pe(ai), "D", color=C["ai"], ms=9, mec=C["surf"], mew=1.5, label="우리 모델 (운영 AI, 가중치 0.5)")
lab = [(byw[0.0], "비용 최소 (가중치 0 ~ 0.19)", (8, 4)),
       (byw[0.5], "우리 설정 구간 (가중치 0.2 ~ 1.0)\n비용 +0.2%, CO₂ -1.0%", (14, 2)),
       (byw[8.0], "CO₂ 최소 (가중치 1.45 ~ 8)\n비용 +6.0%, CO₂ -4.0%", (-150, 10))]
for r, t, off in lab:
    ax.annotate(t, (pc(r), pe(r)), xytext=off, textcoords="offset points", color=C["txt"], fontsize=9)
ax.set_xlabel("운영비 변화 (%, 비용 최소 대비)  → 비쌈", color=C["txt"])
ax.set_ylabel("CO₂ 변화 (%, 수입 전력 포함)  ↓ 좋음", color=C["txt"])
ax.set_title("운영 목표의 탄소 가중치에 따른 비용–CO₂ 맞바꿈 (현재 제주, 2024)", loc="left", color=C["txt"], fontsize=11)
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_xlim(-0.6, 7.2)
fig.tight_layout(); fig.savefig(os.environ.get("FIG_OUT", str(OUT / "fig_pareto.png")), dpi=220)
print(chr(10).join(rows))
