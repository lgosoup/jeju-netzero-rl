"""설계/34 figure: CO2 reduction from storage alone vs extra from operational AI, at RE 46% and 52% (3 seeds).
usage: python ai_hw_report.py -> runs/budget/fig_ai_storage.png"""
import os, json, pathlib
os.chdir(pathlib.Path(__file__).resolve().parent)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("runs/budget")
fr = {(r["lam0"], r["tag"]): r for r in map(json.loads, open(OUT / "frontier.jsonl", encoding="utf-8"))}
ai = [json.loads(l) for l in open(OUT / "ai_hw.jsonl", encoding="utf-8")]
lamof = lambda r: r.get("lam", 1.0)
C = dict(hw="#8a8984", ai="#2a78d6", surf="#fcfcfb", txt="#0b0b0b", grid="#e6e5e1", base="#52514e")
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
S = float(os.environ.get("FIG_SCALE", "1"))   # <1 = larger relative text (poster)
fig, ax = plt.subplots(figsize=(7 * S, 3.8 * S), facecolor=C["surf"]); ax.set_facecolor(C["surf"])
ax.grid(axis="y", color=C["grid"], lw=0.8); ax.spines[["top", "right"]].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(C["grid"])
ax.tick_params(colors=C["base"])
groups = [(0.7, "재생 46%"), (1.0, "재생 52% (2030 수준)")]
xs = np.arange(len(groups)); w = 0.32
for i, (lam, name) in enumerate(groups):
    b0, b1 = fr[(lam, "none")]["co2"], fr[(lam, "ess+1600")]["co2"]
    a0 = [b0 - r["co2"] for r in ai if lamof(r) == lam and r["tag"] == "none"]
    a1 = [b1 - r["co2"] for r in ai if lamof(r) == lam and r["tag"] == "ess+1600"]
    hw = (b0 - b1) / 1e3
    ax.bar(i - w / 2 - 0.02, np.mean(a0) / 1e3, w, color=C["ai"], alpha=0.45, edgecolor=C["surf"], lw=2)
    ax.bar(i + w / 2 + 0.02, hw, w, color=C["hw"], edgecolor=C["surf"], lw=2)
    ax.bar(i + w / 2 + 0.02, np.mean(a1) / 1e3, w, bottom=hw, color=C["ai"], edgecolor=C["surf"], lw=2)
    ax.errorbar(i + w / 2 + 0.02, hw + np.mean(a1) / 1e3, yerr=np.std(a1) / 1e3, color=C["txt"], capsize=3, lw=1)
    ax.text(i - w / 2 - 0.02, np.mean(a0) / 1e3 + 0.6, f"AI만\n{np.mean(a0) / 1e3:.1f}k", ha="center", fontsize=8, color=C["txt"])
    ax.text(i + w / 2 + 0.02, hw + np.mean(a1) / 1e3 + 2.4, f"저장 {hw:.1f}k\n+ AI {np.mean(a1) / 1e3:.1f}k", ha="center", fontsize=8, color=C["txt"])
ax.set_xticks(xs, [g[1] for g in groups])
ax.set_ylabel("CO₂ 감축 (천 t/년)", color=C["txt"])
ax.set_title("저장장치 +1.6 GWh가 운영 AI의 자리를 만든다 (시드 3 평균)", loc="left", color=C["txt"], fontsize=11)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C["hw"], label="저장장치 자체 효과"), Patch(color=C["ai"], label="운영 AI 추가 효과"),
                   Patch(color=C["ai"], alpha=0.45, label="AI (저장장치 없음)")], frameon=False, fontsize=8, loc="upper left")
ax.set_ylim(0, 38)
fig.tight_layout(); fig.savefig(os.environ.get("FIG_OUT", str(OUT / "fig_ai_storage.png")), dpi=220)
print("saved")
