"""Track-2 LLM context packets (설계/28 확정본). One packet per day at tau = 06:00 KST, as-of only, masked.
usage: python data/build_packets.py 2023-07-01 2023-12-31   -> data/packets/p_{id}.txt + data/packets/index.json
Packet ids are random (date hidden); index.json maps id -> tau (never shown to the LLM)."""
import sys, re, json, hashlib, pathlib
import numpy as np, pandas as pd

D = pathlib.Path(__file__).resolve().parent
P = D / "processed"; OUT = D / "packets"; OUT.mkdir(exist_ok=True)
hourly = pd.read_parquet(P / "hourly.parquet")
nwp = pd.read_parquet(P / "nwp.parquet")
asos = pd.read_parquet(P / "asos.parquet")
wrn = pd.read_parquet(P / "warnings.parquet")
cmt = pd.read_parquet(P / "commentary.parquet")
cmt["TM_IN"] = pd.to_datetime(cmt["TM_IN"], format="%Y%m%d%H%M", errors="coerce")
cmt["avail"] = cmt[["TM_FC", "TM_IN"]].max(axis=1)
SITES = ("jeju_city", "east_wind", "west_wind")
WRN_KO = dict(W="강풍", R="호우", C="한파", D="건조", O="폭풍해일", V="풍랑", T="태풍", S="대설", Y="황사", H="폭염", F="안개", K="열대야")
LVL_KO = {"1": "예비특보", "2": "주의보", "3": "경보"}   # KMA LVL: 1 예비(≈26 h lead), 2 주의보, 3 경보 (fixed 11/2)
SEASON = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄", 6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}
TYPHOON = re.compile(r"(제\s*\d+\s*호\s*)?태풍\s*[‘'\"“(]?\s*[가-힣A-Za-z]{2,12}\s*[’'\"”)]?(?=\s|\(|,|은|는|이|가|의|에|로|$)")


def mask(text, tau):
    t = text
    t = re.sub(r"제\s*\d+\s*호", "", t)
    t = TYPHOON.sub("태풍A ", t)
    t = re.sub(r"\(?[A-Z]{4,}\)?", "", t)                                   # romanized names (HINNAMNOR ...)
    t = re.sub(r"(19|20)\d\d\s*[.\-/]\s*\d{1,2}\s*[.\-/]\s*\d{1,2}\.?", "과거 어느 날", t)
    t = re.sub(r"20\d\d\s*년", "", t)
    def day_rel(m):
        dd = int(m.group(1))
        for k in range(-3, 8):
            if (tau + pd.Timedelta(days=k)).day == dd:
                return {0: "오늘", 1: "내일", 2: "모레", -1: "어제"}.get(k, f"D{k:+d}")
        return "다른 날"
    t = re.sub(r"(\d{1,2})\s*~\s*(\d{1,2})\s*일", lambda m: day_rel(m) + "~" + day_rel(type("m", (), {"group": lambda s_, i: m.group(2)})()), t)
    t = re.sub(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일", lambda m: day_rel(type("m", (), {"group": lambda s, i: m.group(2)})()), t)
    t = re.sub(r"(\d{1,2})\s*일\s*\(([월화수목금토일])\)", lambda m: day_rel(m), t)
    t = re.sub(r"\((\d{1,2})일\)", lambda m: "(" + day_rel(m) + ")", t)
    t = re.sub(r"\((\d{1,2})일\s*,", lambda m: "(" + day_rel(m) + ",", t)
    t = re.sub(r"(?<![0-9~])(\d{1,2})일(?=\s*[,)(]|\s*(아침|낮|저녁|밤|새벽|오전|오후))", lambda m: day_rel(m), t)
    t = re.sub(r"(\d{1,2})일(?=\s*(오전|오후|새벽|아침|낮|밤|저녁|까지|부터|에는|은|에))", lambda m: day_rel(m), t)
    # catch-all: any remaining day-of-month number (keeps "(3일 전망)"-style durations and "N일간")
    t = re.sub(r"(?<!\d)(\d{1,2})\s*일(?!\s*(전망|간|째|동안|이상|이내|정도))", "그날", t)
    t = re.sub(r"\d{1,2}\s*/\s*\d{1,2}", "그날", t)
    return t


KEEP = ("특보 현황", "예비특보", "중점 사항", "하늘상태", "강수", "유의 사항", "기압계")


def condense(text, limit=1400):
    """Keep only operation-relevant sections of the forecaster commentary (warnings, key points, sky/precip,
    cautions, pressure pattern); drop health/traffic advice. Long packets were read only partly by the LLM."""
    parts = re.split(r"(?=<\s*[^<>]{2,20}\s*>)", text)
    keep = [p_.strip() for p_ in parts if any(k in p_[:25] for k in KEEP)]
    out = []
    for p_ in keep:
        lines = [l for l in p_.splitlines() if l.strip() and not re.search(r"(건강|교통|운전|야외활동|노약자|등반|면역)", l)]
        out.append(chr(10).join(lines)[:450])
    return chr(10).join(out)[:limit]


def nwp_at(var, model, h, tau):
    N = 1 if h <= 18 else 2 if h <= 42 else 3
    if model == "jma_msm" and N > 2:
        return np.nan
    ts = tau + pd.Timedelta(hours=h)
    vals = [nwp.at[ts, f"{model}_{s}_{var}_previous_day{N}"] for s in SITES
            if f"{model}_{s}_{var}_previous_day{N}" in nwp.columns and ts in nwp.index]
    return float(np.nanmean(vals)) if vals else np.nan


def warnings_state(tau):
    """Replay commands known by tau per (region, type); release (CMD 3) removes it; any entry whose last command
    is older than 48h expires (missing releases otherwise leave stale warnings, pilot v1 bug)."""
    known = wrn[(wrn.TM_FC <= tau) & (wrn.TM_IN.fillna(wrn.TM_FC) <= tau) & (wrn.TM_FC >= tau - pd.Timedelta(days=5))]
    state = {}
    for r in known.sort_values("TM_FC").itertuples():
        key = (r.REG_ID, r.WRN)
        if r.CMD in ("3", "7"):                              # 3 해제, 7 (태풍 등) 해제·변경해제
            state.pop(key, None)
        else:
            state[key] = (r.LVL, r.TM_EF, r.TM_FC)
    out = set()
    for (reg, w), (lvl, ef, fc) in state.items():
        if fc < tau - pd.Timedelta(hours=48) or ef > tau + pd.Timedelta(hours=72):
            continue
        name = f"{'육상' if reg.startswith('L') else '해상'} {WRN_KO.get(w, w)}{LVL_KO.get(lvl, '')}"
        out.add(name + (f" (발효 예정 +{int((ef - tau).total_seconds() // 3600)}h)" if ef > tau else " (발효 중)"))
    return sorted(out)


def packet(tau):
    lines = [f"[시점] {SEASON[tau.month]}, {['월','화','수','목','금','토','일'][tau.day_of_week]}요일 06시. 이 시점까지의 자료만 주어짐."]
    c = cmt[cmt.avail <= tau].tail(1)
    asof = [c.avail.iloc[0] if len(c) else tau]
    if len(c):
        lines += ["", "[예보관 날씨해설(가장 최근 발표분)]", mask(str(c.SUB_TITLE_NAME.iloc[0]), tau), condense(mask(str(c.CAL.iloc[0]), tau))]
    lines += ["", "[수치예보 요약: 제주 3지점 평균, 3시간 간격, +h = 지금부터 h시간 뒤]",
              "  +h | 풍속10m(m/s) | 운량(%) | 일사(W/m2) | 기온(℃)"]
    for h in range(3, 43, 3):
        sw = nwp_at('shortwave_radiation', 'jma_msm', h, tau)
        sw_s = "  -  " if np.isnan(sw) else f"{sw:5.0f}"
        lines.append(f"  +{h:2d} | {nwp_at('wind_speed_10m','jma_gsm',h,tau):5.1f} | {nwp_at('cloud_cover','jma_gsm',h,tau):5.0f} | "
                     f"{sw_s} | {nwp_at('temperature_2m','jma_gsm',h,tau):5.1f}")
    past = pd.date_range(tau - pd.Timedelta(hours=24), tau - pd.Timedelta(hours=1), freq="h")
    obs = asos.reindex(past)
    ws_o = obs[[f"{s}_WS" for s in (184, 185, 188, 189)]].mean(axis=1)
    si_o = obs[["184_SI", "185_SI"]].mean(axis=1).fillna(0) * 277.8      # MJ/m2/h -> W/m2
    ws_f = pd.Series([np.nanmean([nwp.at[t, f"jma_gsm_{s}_wind_speed_10m_previous_day1"] for s in SITES]) for t in past], index=past)
    si_f = pd.Series([np.nanmean([nwp.at[t, f"jma_msm_{s}_shortwave_radiation_previous_day1"] for s in SITES]) for t in past], index=past)
    asof.append(past[-1])
    day = (past.hour >= 8) & (past.hour <= 17)
    lines += ["", "[최근 24시간 실측 vs 전날 발표 예보]",
              f"  풍속 실측 평균 {ws_o.mean():.1f} m/s, 예보 {ws_f.mean():.1f} m/s (평균오차 {np.nanmean(ws_o - ws_f):+.1f}, 최대 실측 {ws_o.max():.1f})",
              (f"  주간 일사 실측 평균 {si_o[day].mean():.0f} W/m2, 예보 {np.nanmean(si_f[day]):.0f} W/m2 (오차 {np.nanmean(si_o[day] - si_f[day]):+.0f})"
               if np.isfinite(np.nanmean(si_f[day])) else f"  주간 일사 실측 평균 {si_o[day].mean():.0f} W/m2 (예보 비교 없음)"),
              f"  기온 실측 {obs['184_TA'].mean():.1f}℃ (최저 {obs['184_TA'].min():.1f}, 최고 {obs['184_TA'].max():.1f})"]
    ws = warnings_state(tau)
    lines += ["", "[특보 현황(제주, 이 시점 기준)]", "  " + (", ".join(ws) if ws else "없음")]
    h = hourly.reindex(past); m30 = hourly.loc[tau - pd.Timedelta(days=30):tau - pd.Timedelta(hours=1)]
    pct = lambda col: 100 * h[col].mean() / max(m30[col].mean(), 1e-9)
    lines += ["", "[계통 최근 24시간 (최근 30일 평균 대비 %)]",
              f"  풍력 {pct('wind'):.0f}%, 태양광 {pct('pv'):.0f}%, 수요 {pct('usage_metered'):.0f}%"]
    assert max(asof) <= tau, "as-of violation"
    return "\n".join(lines)


if __name__ == "__main__":
    a, b = pd.Timestamp(sys.argv[1]), pd.Timestamp(sys.argv[2])
    idx_f = OUT / "index.json"
    index = json.load(open(idx_f, encoding="utf-8")) if idx_f.exists() else {}
    for day in pd.date_range(a, b, freq="D"):
        tau = day + pd.Timedelta(hours=6)
        pid = hashlib.sha1(f"jeju-{tau}".encode()).hexdigest()[:8]
        (OUT / f"p_{pid}.txt").write_text(packet(tau), encoding="utf-8")
        index[pid] = str(tau)
    json.dump(index, open(idx_f, "w", encoding="utf-8"), indent=0)
    print("packets", len(index))
