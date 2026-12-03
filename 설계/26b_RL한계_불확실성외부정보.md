# 26b. RL의 한계: 불확실성·외부정보 관점 (문헌 조사)

> 조사일 2026-10-31. 웹 검색으로 존재를 확인한 문헌만 실었다. 대부분 초록이나 요약만 확인했고 본문 전체는 읽지 않았다. Falezza(2026)는 동료심사를 거치지 않은 arXiv 프리프린트다.

| # | 한계 | 내용 | 근거 | 우리 구조로 메울 수 있나 |
|---|---|---|---|---|
| 1 | 예측 정확도와 결정 가치가 다름 | 통계 오차(MAE 등)를 줄인 예측이 운영 비용을 늘릴 수 있다. 오차의 크기보다 결정을 바꾸는 오차가 중요하다. | Li et al. 2024, "Decision-Oriented Learning for Future Power System Decision-Making under Uncertainty", https://arxiv.org/abs/2401.03680 / Falezza 2026 (프리프린트), "When Forecast Accuracy Fails…", https://arxiv.org/abs/2604.12082 | **부분.** RL-2가 보상만으로 소스별 신뢰도를 정하므로, 소스 선택 단계에서는 결정 기준을 따른다. 그러나 예측기 자체는 여전히 MSE로 학습한다. 그래서 NWP-ML 오차가 41% 줄었는데 운영은 나빠진 문제의 원인을 고치지 못하고, 그 소스를 끄거나 줄이는 데 그친다. 예측기를 결정 손실로 학습하는 DFL과는 다르다. |
| 2 | 예측을 상태에 넣어도 효과가 불안정 | 단일 예측을 넣으면 효과가 작다. 여러 시간 지평의 예측을 묶었을 때 DQN 누적 보상이 60% 올랐다(불완전한 예측들의 "다수결" 효과). | Sage, Campbell, Zhao 2024, "Enhancing Battery Storage Energy Arbitrage with Deep RL and Time-Series Forecasting", https://arxiv.org/abs/2410.20005 | **부분.** 여러 소스를 채널별 가중치로 묶는 방식은 같은 방향이다. 다만 시간 지평별 가중치는 없다. 우리 데이터로 가중 결합이 최선의 단일 소스를 이긴다는 증거도 아직 없다. |
| 3 | 연도 간 분포 이동 | 외생 변수의 분포가 바뀌면 기성 RL은 성능이 크게 떨어진다. | Yeh et al. 2023, "SustainGym: RL Environments for Sustainable Energy Systems", https://papers.neurips.cc/paper_files/paper/2023/hash/ba74855789913e5ed36f87288af79e5b-Abstract-Datasets_and_Benchmarks.html / Dulac-Arnold et al. 2021, "Challenges of real-world RL", https://arxiv.org/abs/2003.11881 | **부분.** MPC LP라는 골격과 잔차 구조 덕분에 외삽 피해는 줄어든다. 그러나 RL-2 v2가 검증 연도에서 일반화에 실패해 안전 밸브로 꺼 두었다. 우리 구조 자체가 이 한계의 실례다. |
| 4 | 희귀 사건(태풍·한파) | 데이터가 희소해서 보상 기반 학습으로는 대응을 배우기 어렵다. 오프라인 데이터와 실제 환경 사이의 분포 이동도 지적된다. | Su et al. 2024, "Safe RL for Power System Control: A Review", https://arxiv.org/abs/2407.00681 | **부분(약함).** LLM 뉴스 신호가 태풍 예고를 잡을 수는 있다. 그러나 연간 사건 수가 몇 건뿐이라 CMA-ES가 보상만으로 적절한 대응을 학습할 수 없다. 사람이 정한 규칙에 따른 대역 확대(오버라이드)가 필요하다. |
| 5 | 외생 요인의 부분관측 | 에이전트는 대개 과거 측정값만 본다. 관측되지 않은 외생 요인 때문에 MDP 가정이 깨진다. | Dulac-Arnold et al. 2021 (위) | **부분.** 외부정보 주입은 관측을 넓히는 장치로서 우리 구조의 핵심 동기다. 하지만 HVDC 정비 일정, 급전 지시 같은 운영 정보는 여전히 관측되지 않는다. |
| 6 | 안전·제약 보장 부재 | RL은 이론적으로 안전을 보장하지 못하므로 실계통에 바로 배치할 수 없다. | Chen, Qu, Tang, Low, Li 2022, "RL for Selective Key Applications in Power Systems: Recent Advances and Future Challenges", IEEE TSG, https://arxiv.org/abs/2102.01168 / Su et al. 2024 (위) | **직접.** RL은 LP의 파라미터만 조정하고, 수급 균형·용량 제약은 LP가 강제한다. |
| 7 | 배터리 열화·온도 | 열화를 무시한 RL은 수익을 과대평가한다. 정확한 열화 모델을 넣으면 결과가 달라진다. | Cao et al. 2020, "DRL-Based Energy Storage Arbitrage With Accurate Lithium-ion Battery Degradation Model", IEEE TSG 11(5), https://eprints.whiterose.ac.uk/159354/ | **무관에 가까움.** LP에 열화 비용을 선형항으로 넣을 수는 있다. 그러나 온도 의존성이나 비선형 열화는 없고, 외부정보 구조와도 관계가 없다. 한계로 명시해야 한다. |
| 8 | 텍스트·LLM 같은 이질적 정보의 통합 | LLM과 RL의 결합은 초기 단계다. 주로 LLM이 보상이나 패널티 함수를 생성하거나 인터페이스 역할을 하고, LLM 출력의 신뢰성 검증은 미흡하다. | Madani et al. 2025, "LLM integration in Smart Grids", https://arxiv.org/abs/2504.09059 / "RL2: Reinforce LLM to Assist Safe RL for Energy Management of ADNs" 2024, https://arxiv.org/abs/2412.01303 | **직접(설계상)/미검증(실증).** D=M(x,C)는 LLM 신호를 입력 채널로 두고 그 신뢰도를 보상으로 학습한다. 이는 기존 연구(LLM이 보상을 생성)와 다른 지점이다. 다만 뉴스 신호의 기여가 lift로 입증되지 않았고, 환각과 지연 위험도 남아 있다. |
| 9 | 보상만으로 학습할 때의 표본 효율·신용할당 | 보상이 노이즈가 크고 지연되면 과적합하거나 수렴하지 않는다. | Dulac-Arnold et al. 2021 (위) | **부분.** RL-2는 저차원(소스별 가중치와 대역폭)이고 CMA-ES를 쓰므로 탐색 공간이 작다. 그래도 #3의 일반화 실패는 노이즈에 대한 과적합으로 볼 수 있다. 검증 연도 분리, 시드 반복, 신뢰구간 측정이 필수다. |

## 비판적 요약
- 우리 구조가 **직접 해결**하는 것은 안전(#6)뿐이고, 이것도 MPC 덕분이지 RL-2 덕분이 아니다.
- 핵심 논지인 "정확도≠결정가치"(#1)에 대해서도 우리 구조는 **어떤 소스를 쓸지 고르는 수준**의 대응이다. 예측기를 결정 손실로 학습하는 DFL(Donti et al. 2017 계열)과 비교하는 실험이 없으면 심사에서 "왜 DFL이 아니냐"는 질문에 답하기 어렵다.
- 희귀 사건(#4)과 분포 이동(#3)은 보상만으로 학습하는 구조의 본질적 약점이다. 현재 RL-2가 실패한 것도 이 문헌들의 예측과 맞는다. 규칙 기반 오버라이드나 강건 최적화를 함께 써야 한다.
- 배터리 열화·온도(#7)는 범위 밖이라고 명시한다.
