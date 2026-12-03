"""설계/34 stage 1 report: annualized cost of each increment vs its CO2 reduction (island boundary, must-run counted),
relative to 'none' at the same base lambda. Costs are assumptions with low/mid/high ranges (see 설계/34 단가 표).
usage: python budget_report.py -> runs/budget/table.md, runs/budget/fig_mac.png"""
import os, json, pathlib
os.chdir(pathlib.Path(__file__).resolve().parent)
import numpy as np, pandas as pd

OUT = pathlib.Path("runs/budget")
FX = 1380.0                     # KRW/USD (2024 average, assumption)
R = 0.045                       # social discount rate (KDI 예타)
crf = lambda n: R / (1 - (1 + R) ** -n)
W0, P0 = 300.0, 850.0           # sim installed-equivalent MW at lambda 0 (2024 max output 282 / 770 MW)
# capex in 억원 per unit (MW or MWh), (low, mid, high); lifetime y; fixed O&M share of capex per year
# wind: sim profile is observed onshore (CF ~14% after curtailment). Offshore priced per energy-equivalent MW:
# 2,852 USD/kW x (0.14/0.32); high = Korean offshore ~4,000 USD/kW x 0.44 (assumption)
U = lambda usd_per_kw: usd_per_kw * 1000 * FX / 1e8          # USD/kW -> 억원/MW
COST = {
    "wind": ((U(1041), U(2852 * 0.14 / 0.32), U(4000 * 0.44)), 25, 0.03),
    "pv": ((U(691) * 0.8, U(691), U(691) * 1.3), 25, 0.015),
    "ess": ((U(125), U(200), U(300)), 15, 0.025),             # per MWh (USD/kWh == 1000 USD/MWh, same U)
    "hvdc": ((23.5 * 0.7, 23.5, 23.5 * 1.3), 40, 0.01),      # 제주 #3: 4,700억/200 MW
    "elz": ((U(1500), U(2000), U(2500)), 20, 0.03),           # electrolyzer as flexible demand
    "syncon": ((U(100), U(200), U(300)), 30, 0.015),          # must-run replacement (syncon/grid-forming), wide
}


def ann(kind, qty, i):
    (lo_mid_hi, n, om) = COST[kind]
    return qty * lo_mid_hi[i] * (crf(n) + om)                  # 억원/yr


def cost(r, i):
    t = r["tag"]
    if t.startswith("re+"):
        dl = r["lam"] - r["lam0"]
        return ann("wind", 6 * dl * W0, i) + ann("pv", dl * P0, i)
    if t.startswith("ess"):
        return ann("ess", r["E"] - 400, i)
    if t.startswith("x+"):
        return ann("hvdc", r["X"] - 100, i)
    if t.startswith("dr+"):
        return ann("elz", r["R"] - 40, i)
    if t.startswith("mr-"):
        return ann("syncon", 250 - r["MR"], i)
    return 0.0


rows = [json.loads(l) for l in open(OUT / "frontier.jsonl", encoding="utf-8")]
F = pd.DataFrame([r for r in rows if "error" not in r])
tab = []
for lam0, g in F.groupby("lam0"):
    n = g[g.tag == "none"].iloc[0]
    for _, r in g.iterrows():
        if r.tag == "none":
            continue
        dco2 = n.co2 - r.co2                                   # island t/yr reduction
        dnat = dco2 + 0.45 * (r.export - n.export)             # + export credit (sensitivity)
        dh2 = dco2 + 0.18 * (r.dr - n.dr)                      # + grey-H2 displacement credit (sensitivity)
        c = [cost(r, i) for i in range(3)]
        per = lambda d, cc: d / cc * 100 if cc > 0 else np.nan  # t CO2 per 100억원/yr
        tab.append(dict(lam0=lam0, tag=r.tag, dCO2_t=round(dco2), cost_mid=round(c[1], 1),
                        t_per_100eok=round(per(dco2, c[1])), lo_hi=f"{per(dco2, c[2]):.0f}–{per(dco2, c[0]):.0f}",
                        nat_credit=round(per(dnat, c[1])), h2_credit=round(per(dh2, c[1])),
                        curtail=f"{100 * n.curtail_rate:.1f}→{100 * r.curtail_rate:.1f}%",
                        reserve=f"{n.reserve_short:.0f}→{r.reserve_short:.0f}", unserved=r.unserved))
T = pd.DataFrame(tab)


def md(df):
    cols = list(df.columns)
    return chr(10).join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                        ["| " + " | ".join(str(v) for v in x) + " |" for x in df.itertuples(index=False)])


with open(OUT / "table.md", "w", encoding="utf-8") as f:
    f.write("# 설비 증분별 CO2 감축 효율 (AI 없음, 2024, 섬 경계 + 필수운전 포함)\n\n"
            "t_per_100eok = 연간화 비용 100억원/년당 CO2 감축 t/년 (중간 단가). lo_hi = 단가 고~저. "
            "nat_credit = 역송 0.45 t/MWh 크레딧 포함, h2_credit = 흡수 전력 0.18 t/MWh 크레딧 포함.\n\n")
    f.write(md(T) + "\n")
print(T.to_string())
