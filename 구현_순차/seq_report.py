"""설계/33 report: per-stage table (markdown) + 2 figures from runs/seq/log.jsonl and the base path.
Fig A: AI contribution (score - base) per transition stage: frozen / sequential (pre-update, 3 seeds) / lambda-0 same-steps
control / lambda-1 scratch reference. Fig B: reserve shortfall (base vs sequential) and curtailment rate (two panels).
usage: python seq_report.py -> runs/seq/table.md, runs/seq/figA.png, runs/seq/figB.png"""
import os, json, pathlib
os.chdir(pathlib.Path(__file__).resolve().parent)
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = pathlib.Path("runs/seq")
rows = []
for l in open(OUT / "log.jsonl", encoding="utf-8"):
    try:
        rows.append(json.loads(l))
    except Exception:
        pass
L = pd.DataFrame(rows)
base = pd.DataFrame(json.load(open("runs/re_scan_check/base_ess400.json"))).set_index("lam")
LAMS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
re_share = {l: base.loc[l, "re_share"] for l in LAMS}
ev = L[L.phase.isin(["eval", "pre", "post", "final_all"])]


def get(arm_prefix, phase, lam, col="score"):
    x = ev[ev.arm.str.startswith(arm_prefix) & (ev.phase == phase) & (np.isclose(ev.lam, lam))]
    return x[col].values


rng = np.random.default_rng(0)
tab = []
for lam in LAMS:
    b = base.loc[lam, "score"]
    fro = get("frozen", "eval", lam); scr = get("scratch_lam1", "eval", lam); ctl = get("lam0", "final_all", lam)
    pre = get("seq", "pre", lam) if lam > 0 else fro
    post = get("seq", "post", lam) if lam > 0 else fro
    # paired day-bootstrap CI: sequential pre-update (seed mean) - frozen
    ci = ""
    if lam > 0 and len(pre):
        dp = np.mean([np.array(x) for x in ev[ev.arm.str.startswith("seq") & (ev.phase == "pre") & np.isclose(ev.lam, lam)].daily], 0)
        df_ = np.array(ev[(ev.arm == "frozen") & np.isclose(ev.lam, lam)].daily.iloc[0])
        dd = dp - df_; n = len(dd)
        bs = [dd[s:s + 7].sum() for s in []]  # placeholder (block bootstrap below)
        B = [dd[(rng.integers(0, n - 7, n // 7)[:, None] + np.arange(7)).ravel()].sum() * n / (n // 7 * 7) for _ in range(2000)]
        ci = f"{dd.sum():+.0f} [{np.percentile(B, 2.5):+.0f}, {np.percentile(B, 97.5):+.0f}]"
    rsq = get("seq", "post", lam, "reserve_short") if lam > 0 else get("frozen", "eval", lam, "reserve_short")
    tab.append(dict(stage=LAMS.index(lam), lam=lam, re_share=f"{100 * re_share[lam]:.0f}%",
                    curtail=f"{100 * base.loc[lam, 'curtail_rate']:.1f}%", base=round(b),
                    frozen=f"{fro[0] - b:+.0f}" if len(fro) else "", seq_pre=f"{np.mean(pre) - b:+.0f} (±{np.std(pre):.0f})" if len(pre) else "",
                    seq_post=f"{np.mean(post) - b:+.0f} (±{np.std(post):.0f})" if len(post) else "",
                    seq_pre_minus_frozen=ci, lam0_ctrl=f"{np.mean(ctl) - b:+.0f} (±{np.std(ctl):.0f})" if len(ctl) else "",
                    scratch_lam1=f"{scr[0] - b:+.0f}" if len(scr) else "",
                    reserve_base=round(base.loc[lam, "reserve_short"]), reserve_seq=round(np.mean(rsq)) if len(rsq) else ""))
T = pd.DataFrame(tab)


def md(df):
    cols = list(df.columns)
    return chr(10).join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])
forget = L[L.phase == "forget"][["arm", "stage", "lam", "score"]]
with open(OUT / "table.md", "w", encoding="utf-8") as f:
    f.write("# 순차 학습 단계별 결과 (가정 기반 규모 확대, 2024 평가)\n\n점수는 기준선(AI 없음) 대비 차이. ± = 시드 3개 SD.\n\n")
    f.write(md(T) + "\n\n## 망각 재평가 (사후 모델을 이전 단계에서)\n\n")
    f.write(md(forget) + "\n")
print(T.to_string())

# ---- figures (palette validated: blue/orange/aqua + neutral gray; direct labels because of contrast WARN)
C = {"seq": "#2a78d6", "scr": "#eb6834", "ctl": "#1baf7a", "fro": "#8a8984", "base": "#52514e", "surf": "#fcfcfb", "txt": "#0b0b0b", "grid": "#e6e5e1"}
x = [100 * re_share[l] for l in LAMS]


def style(ax):
    ax.set_facecolor(C["surf"]); ax.grid(axis="y", color=C["grid"], lw=0.8); ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["grid"])
    ax.tick_params(colors=C["base"])


plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=C["surf"]); style(ax)
ax.axhline(0, color=C["base"], lw=1)


def series(vals, key, label, ls="-"):
    v = [np.mean(a) - base.loc[l, "score"] if len(a) else np.nan for a, l in zip(vals, LAMS)]
    ax.plot(x, v, ls, color=C[key], lw=2, marker="o", ms=6, mec=C["surf"], mew=1.5, label=label)
    j = max(i for i, t in enumerate(v) if np.isfinite(t))
    ax.annotate(label, (x[j], v[j]), xytext=(6, 0), textcoords="offset points", va="center", color=C["txt"], fontsize=9)
    return v


series([get("frozen", "eval", l) for l in LAMS], "fro", "고정 RL-1")
pre = [get("seq", "pre", l) if l > 0 else get("frozen", "eval", l) for l in LAMS]
series(pre, "seq", "순차 학습(새 단계 첫 평가)")
lo = [np.min(a) - base.loc[l, "score"] if len(a) else np.nan for a, l in zip(pre, LAMS)]
hi = [np.max(a) - base.loc[l, "score"] if len(a) else np.nan for a, l in zip(pre, LAMS)]
ax.fill_between(x, lo, hi, color=C["seq"], alpha=0.15, lw=0)
series([get("scratch_lam1", "eval", l) for l in LAMS], "scr", "참조: 2030 규모로 처음부터 학습", "--")
series([get("lam0", "final_all", l) for l in LAMS], "ctl", "대조: 현재 규모에서 같은 양 더 학습(시드 3)", ":")
ax.set_xlabel("전환 단계: 수요 대비 재생에너지 공급 비중 (%)", color=C["txt"])
ax.set_ylabel("AI 기여 (기준선 대비 점수)", color=C["txt"])
ax.set_title("재생에너지가 늘어나는 전환 단계별 RL-1 기여 (가정 기반 규모 확대)", color=C["txt"], fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_xlim(x[0] - 2, x[-1] + 14)
fig.tight_layout(); fig.savefig(OUT / "figA.png", dpi=180)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.8), facecolor=C["surf"])
for a in (a1, a2):
    style(a)
w = 1.6
rs_b = [base.loc[l, "reserve_short"] for l in LAMS]
rs_s = [np.mean(get("seq", "post", l, "reserve_short")) if l > 0 else get("frozen", "eval", l, "reserve_short")[0] for l in LAMS]
a1.bar(np.array(x) - w / 2 - 0.1, rs_b, w, color=C["fro"], label="AI 없음", edgecolor=C["surf"], lw=2)
a1.bar(np.array(x) + w / 2 + 0.1, rs_s, w, color=C["seq"], label="순차 학습 AI", edgecolor=C["surf"], lw=2)
a1.set_title("예비력 부족 (MWh/년)", loc="left", color=C["txt"], fontsize=10); a1.legend(frameon=False, fontsize=8)
a1.set_xlabel("재생에너지 비중 (%)", color=C["txt"])
a2.plot(x, [100 * base.loc[l, "curtail_rate"] for l in LAMS], "-", color=C["fro"], lw=2, marker="o", ms=6, label="AI 없음")
cs = [100 * np.mean(get("seq", "post", l, "curtail_rate")) if l > 0 else 100 * get("frozen", "eval", l, "curtail_rate")[0] for l in LAMS]
a2.plot(x, cs, "--", color=C["seq"], lw=2, marker="o", ms=6, label="순차 학습 AI")
a2.set_title("출력제한률 (%) — 운영과 무관하게 증가: 설비 병목", loc="left", color=C["txt"], fontsize=10)
a2.set_xlabel("재생에너지 비중 (%)", color=C["txt"]); a2.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "figB.png", dpi=180)
print("saved figures")
