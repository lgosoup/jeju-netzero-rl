"""Track 3 v3 (설계/31): fixed scenario sets + event cards for an independent text writer (the writer never sees MW
values or the response design). tune = 2022 dates, test = 2023 dates (2024 untouched).
Per set: imp_loss 36 / exp_loss 24 / demand_up 36 (lead strata 0, 6, 24 h; demand lead 24/48/72 h), false alarms 36
(cards like the real kinds, no truth change), irrelevant 24 (energy-unrelated local news).
usage: python t3v3_scenarios.py -> runs/t3v3/scenarios_{tune,test}.json"""
import json, hashlib, pathlib
import numpy as np, pandas as pd

OUT = pathlib.Path("runs/t3v3"); OUT.mkdir(parents=True, exist_ok=True)
STYLE = ["기관 공지문", "지역 신문 기사", "SNS 게시글", "방송 속보 자막"]
SPEC = ["정확", "모호", "단서만"]
IMP_CUE = {"정확": "제주-육지 연계선(HVDC) 전 회선이 {when}부터 상당 시간 동시에 멈출 예정/위험이 높음(원인: {cause})",
           "모호": "{cause} 때문에 육지와 연결된 송전 설비에 문제가 생겼거나 생길 수 있다는 소식, 범위·시점은 불명확",
           "단서만": "{cause} 관련 짧은 소식만 있음(송전·전력 언급은 직접적이지 않거나 거의 없음)"}
IMP_CAUSE = ["해남 변환소 화재", "해저 케이블 손상 의심", "육지 계통 대규모 고장 여파", "변환설비 냉각계통 이상", "보호계전기 오작동 연쇄 정지"]
EXP_CUE = {"정확": "육지 쪽 계통 작업으로 {when}부터 제주→육지 역송이 중단됨(원인: {cause})",
           "모호": "{cause}로 연계선 운전 방식이 바뀔 수 있다는 소식, 영향 불명확",
           "단서만": "{cause} 관련 짧은 소식만 있음"}
EXP_CAUSE = ["육지 변전소 정비", "육지 측 송전선로 공사", "연계선 제어설비 교체 작업"]
DEM_CUE = {"정확": "{when} 제주에서 {name}(방문객 약 {crowd}만 명, {extra}) 개최",
           "모호": "{when} 무렵 대규모 {name} 소식, 규모는 대략적",
           "단서만": "{name} 관련 홍보성 짧은 소식"}
DEM_NAME = ["국제 e스포츠 대회", "대형 K-팝 야외 공연", "국제 해양 엑스포", "세계 청소년 캠프", "크루즈 선단 동시 입항 행사"]
IRREL = ["감귤 수확 체험 행사", "도서관 리모델링", "오름 탐방로 정비", "지역 화가 전시회", "시내버스 노선 개편 설명회", "해녀 문화 다큐 상영"]


def when_word(lead_h):
    return {0: "방금 전", 6: "오늘 저녁 무렵", 24: "내일", 48: "모레", 72: "사흘 뒤"}[lead_h]


def build(year, seed):
    rng = np.random.default_rng(seed)
    from arch import real
    d = real.load(b2p=False); ix = d.index
    a = int(np.searchsorted(ix, np.datetime64(f"{year}-01-05"))); b = int(np.searchsorted(ix, np.datetime64(f"{year}-12-20")))
    month = ix.month.values
    out = []

    def add(kind, truth, t_on, dur, mw, lead, card):
        sid = hashlib.sha1(f"{year}-{len(out)}-{kind}".encode()).hexdigest()[:8]
        out.append(dict(id=sid, kind=kind, truth=truth, t_on=int(t_on), dur=int(dur), mw=float(mw), lead=int(lead),
                        t_text=int(t_on - lead), when=str(ix[t_on]), card=card))

    def card(cue, spec, **kw):
        return dict(style=str(rng.choice(STYLE)), specificity=spec, content=cue[spec].format(**kw))

    for k in range(36):                                                   # import loss (all lines)
        lead = (0, 6, 24)[k % 3]; t = int(rng.integers(a + 48, b - 72)); spec = SPEC[k // 3 % 3]
        add("imp_loss", "imp_loss", t, int(rng.integers(6, 25)), 500, lead,
            card(IMP_CUE, spec, when=when_word(lead), cause=str(rng.choice(IMP_CAUSE))))
    spring = np.where(np.isin(month, (3, 4, 5, 10)) & (np.arange(d.T) >= a) & (np.arange(d.T) < b - 96))[0]
    for k in range(24):                                                   # export loss in surplus seasons
        lead = (0, 6, 24)[k % 3]; t = int(rng.choice(spring)); t = t - t % 24 + 8; spec = SPEC[k // 3 % 3]
        add("exp_loss", "exp_loss", t, int(rng.integers(24, 73)), 100, lead,
            card(EXP_CUE, spec, when=when_word(lead), cause=str(rng.choice(EXP_CAUSE))))
    for k in range(36):                                                   # demand events (assumed 30-80 MW)
        lead = (24, 48, 72)[k % 3]; t = int(rng.integers(a + 96, b - 96)); t = t - t % 24 + 10; spec = SPEC[k // 3 % 3]
        mw = float(rng.choice([30, 50, 80])); crowd = {30: 3, 50: 6, 80: 10}[int(mw)]
        add("demand_up", "demand_up", t, int(rng.choice([8, 12, 36])), mw, lead,
            card(DEM_CUE, spec, when=when_word(lead), name=str(rng.choice(DEM_NAME)), crowd=crowd,
                 extra=str(rng.choice(["야간 조명 행사 포함", "주변 숙박 만실 예상", "임시 전력설비 설치"]))))
    for k in range(36):                                                   # false alarms: same cue families, no truth
        fam = ("imp", "exp", "dem")[k % 3]; lead = (0, 6, 24)[k % 3] if fam != "dem" else (24, 48, 72)[k % 3]
        t = int(rng.integers(a + 96, b - 96)); spec = SPEC[k // 3 % 3]
        if fam == "imp":
            c = card(IMP_CUE, spec, when=when_word(lead), cause=str(rng.choice(IMP_CAUSE)))
            c["content"] += " — 이후 실제로는 정상 운전 유지(작성자는 이 사실을 모름: 경고 시점의 글만 작성)"
        elif fam == "exp":
            c = card(EXP_CUE, spec, when=when_word(lead), cause=str(rng.choice(EXP_CAUSE)))
        else:
            c = card(DEM_CUE, spec, when=when_word(lead), name=str(rng.choice(DEM_NAME)), crowd=int(rng.choice([3, 6, 10])),
                     extra=str(rng.choice(["야간 조명 행사 포함", "주변 숙박 만실 예상", "임시 전력설비 설치"])))   # same cues as real
        c["content"] = c["content"].split(" — ")[0]
        add("false_" + fam, "none", t, 12, 0, lead, c)
    for k in range(24):
        t = int(rng.integers(a + 96, b - 96))
        add("irrelevant", "none", t, 12, 0, 6, dict(style=str(rng.choice(STYLE)), specificity="정확",
                                                   content=f"{rng.choice(IRREL)} 소식(전력과 무관)"))
    return out


if __name__ == "__main__":
    for name, year, seed in (("tune", 2022, 101), ("test", 2023, 202)):
        sc = build(year, seed)
        json.dump(sc, open(OUT / f"scenarios_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        print(name, len(sc), pd.Series([s["kind"] for s in sc]).value_counts().to_dict())
    h = hashlib.sha256(open(OUT / "scenarios_tune.json", "rb").read() + open(OUT / "scenarios_test.json", "rb").read()).hexdigest()[:16]
    print("hash", h)
