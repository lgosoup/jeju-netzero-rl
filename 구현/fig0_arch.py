"""Architecture diagram for the poster (fig0)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Malgun Gothic"
C_INFO, C_NS, C_OPS, C_FB, C_SYS = "#e8f1fb", "#fff4dc", "#e6f4ee", "#f3e8f7", "#f5f5f5"
PURPLE = "#7b4c8f"


def box(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h - 0.3, title, ha="center", va="top", fontsize=11, weight="bold")
    ax.text(x + w / 2, y + h - 0.8, body, ha="center", va="top", fontsize=8.2, linespacing=1.35)


def arrow(ax, a, b, color="#333", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}"))


fig, ax = plt.subplots(figsize=(8, 7.4))
ax.set_xlim(0, 10); ax.set_ylim(0, 9.6); ax.axis("off")
box(ax, 0.3, 7.5, 9.4, 1.95, "① 정보층 — LLM·RAG (보고자)",
    "제주 지역신문 제목 16,077건 (2022–24, 사건 비표적 수집)\n"
    "연도·태풍명 마스킹 → LLM이 방향·강도·시점만 보고 → 검증 게이트\n"
    "→ 의미 신호 C  (풍력·태양광·수요·계통 × 0–6 / 6–24 / 24–72 h)", C_INFO)
box(ax, 0.3, 4.3, 5.6, 2.7, "② 뉴로심볼릭 개입 + RL-2",
    "사람 = 틀 (신호 형식·다이얼 8개·범위)\n"
    "D = M(x, C): 무엇을(입력 게이트)\n"
    "어디에·얼마나(출력 게이트·크기)\n"
    "신호 없으면 D = 항등 (평시 안전)\n"
    "RL-2: 반사실 보상 + CMA-ES로 M 학습", C_NS)
box(ax, 6.3, 4.3, 3.4, 2.7, "③ 운영층 RL-1",
    "잔차 SAC → MPC 파라미터\n(저장 가치·위험가중·\n예비력 여유 …)\nMPC/LP 24h 디스패치", C_OPS)
box(ax, 0.3, 0.3, 5.6, 3.2, "제주 계통 (시뮬레이터 v2)",
    "2022–24 실데이터 · KPX 2024 실적 보정\n"
    "화력 3단 단가 (LNG → 중유 → 내연) · 기동\n"
    "예비력 (최대 회선 사고 + 돌풍)\n"
    "HVDC 수입·역송·점검 · ESS · 플러스DR\n"
    "→ 출력제한 · 화력 · CO₂ · 예비력 부족", C_SYS)
box(ax, 6.3, 0.3, 3.4, 3.2, "④ 피드백·승격",
    "개입 로그 →\n실측 적중률 (우연 대비)\n· 학습된 중요도\n→ 임계 통과 정보만\nRL-1 입력으로 승격", C_FB)
arrow(ax, (3.1, 7.5), (3.1, 7.0)); ax.text(3.22, 7.22, "C", fontsize=9, weight="bold")
arrow(ax, (5.9, 5.65), (6.3, 5.65)); ax.text(6.0, 5.8, "D", fontsize=9, weight="bold")
arrow(ax, (7.0, 4.3), (5.0, 3.5)); ax.text(5.75, 4.0, "운영", fontsize=8)
arrow(ax, (5.9, 1.9), (6.3, 1.9))
arrow(ax, (9.0, 3.5), (9.0, 4.3), color=PURPLE); ax.text(9.08, 3.85, "승격", fontsize=8, color=PURPLE)
arrow(ax, (6.6, 3.5), (2.2, 4.3), color=PURPLE, rad=0.25); ax.text(3.4, 3.62, "RL-2 재학습", fontsize=8, color=PURPLE)
fig.tight_layout(); fig.savefig("runs/figs/fig0_arch.png", dpi=220); print("ok")
