"""Synthetic island data + synthetic daily news corpus for the walking skeleton.

Real data (KPX/KEPCO/Open-Meteo, as-of news) replaces this later; the interfaces stay the same.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Event:
    kind: str          # typhoon | holiday | grid_notice | rumor (rumor = false info, never realized)
    start: int         # hour index
    duration: int
    realized: bool = True


@dataclass
class IslandData:
    wind: np.ndarray
    pv: np.ndarray
    demand: np.ndarray
    events: list = field(default_factory=list)

    @property
    def T(self):
        return len(self.demand)


def make_island(days=60, seed=0) -> IslandData:
    rng = np.random.default_rng(seed)
    T = days * 24
    h = np.arange(T)
    hod = h % 24
    # demand: daily cycle + noise
    demand = 650 + 150 * np.sin((hod - 8) / 24 * 2 * np.pi) + rng.normal(0, 15, T)
    # pv: clear-sky shape x cloud factor (daily)
    shape = np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None)
    cloud = np.repeat(rng.uniform(0.3, 1.0, days), 24)
    pv = 600 * shape * cloud
    # wind: AR(1) capacity factor
    cf = np.zeros(T)
    cf[0] = 0.3
    for t in range(1, T):
        cf[t] = np.clip(0.95 * cf[t - 1] + 0.05 * 0.3 + rng.normal(0, 0.05), 0, 1)
    wind = 300 * cf

    events = []
    # typhoons: strong wind ramp then cut-out shutdown, demand dip
    for d0 in rng.choice(np.arange(5, days - 5), size=max(1, days // 20), replace=False):
        s = int(d0 * 24 + 6)
        wind[s:s + 8] = 290
        wind[s + 8:s + 20] = 0.0
        demand[s:s + 20] *= 0.9
        events.append(Event("typhoon", s, 20))
    # holidays: demand +10% for 3 days
    for d0 in rng.choice(np.arange(3, days - 3), size=max(1, days // 30), replace=False):
        s = int(d0 * 24)
        demand[s:s + 72] *= 1.10
        events.append(Event("holiday", s, 72))
    # announced curtailment-risk window (grid notice) on sunny low-demand days
    for d0 in rng.choice(np.arange(2, days - 2), size=max(1, days // 15), replace=False):
        s = int(d0 * 24 + 10)
        pv[s:s + 6] = np.maximum(pv[s:s + 6], 550)
        demand[s:s + 6] *= 0.85
        events.append(Event("grid_notice", s, 6))
    # false rumors (no physical change)
    for d0 in rng.choice(np.arange(2, days - 2), size=max(1, days // 30), replace=False):
        events.append(Event("rumor", int(d0 * 24 + 12), 12, realized=False))
    return IslandData(wind=wind, pv=pv, demand=demand, events=sorted(events, key=lambda e: e.start))


_NORMAL = [
    "도내 감귤 출하 시작, 농가 일손 부족",
    "제주시 도심 공영주차장 확충 계획 발표",
    "도의회 정례회 개회, 예산안 심사",
    "주말 오름 탐방객 증가",
    "지역 학교 급식 단가 조정 논의",
]
_EVENT_TEXT = {
    "typhoon": ("T1", "태풍 카눈 2023년 북상, {lead}시간 뒤 제주 영향권. 강풍으로 풍력발전기 가동 중단 예상"),
    "holiday": ("T2", "연휴 기간 입도객 급증 전망, {lead}시간 뒤부터 사흘간 관광 수요 증가"),
    "grid_notice": ("T1", "전력거래소 제주본부, {lead}시간 뒤 재생에너지 출력제어 가능성 예고"),
    "rumor": ("T4", "SNS: {lead}시간 뒤 대규모 정전 온다는 소문 확산"),
}


def make_corpus(data: IslandData, lead=36, seed=0, docs_per_day=3) -> list:
    """Daily broad news (non-targeted) + event documents published `lead` hours before onset."""
    rng = np.random.default_rng(seed)
    docs = []
    for day in range(data.T // 24):
        for j in range(docs_per_day):
            docs.append({"id": f"n{day}_{j}", "published_at": day * 24 + int(rng.integers(6, 20)),
                         "tier": "T3", "text": str(rng.choice(_NORMAL))})
    for i, ev in enumerate(data.events):
        tier, tmpl = _EVENT_TEXT[ev.kind]
        pub = max(0, ev.start - lead)
        docs.append({"id": f"e{i}", "published_at": pub, "tier": tier,
                     "text": tmpl.format(lead=ev.start - pub), "_event": i})
    return sorted(docs, key=lambda d: d["published_at"])
