# 26a. 계통운영 RL의 알려진 한계와 우리 구조의 대응 (문헌 조사)

조사 범위: 2020–2025 서베이와 많이 인용된 연구. 웹 검색으로 존재를 확인한 문헌만 적었다. 대부분 초록과 요약만 확인했고, 본문 세부 주장은 확인하지 못했다.
우리 구조: RL-1(MPC LP 파라미터를 정하는 residual SAC) + 외부정보(NWP 풍속·기온·운량·일사, LLM이 뽑은 뉴스) → RL-2가 보상만으로 학습하는 개입 D=M(x,C). 사람은 허용 knob과 범위만 정한다.

| 한계 | 내용 | 근거 | 우리 구조로 메울 수 있나 |
|---|---|---|---|
| 1. 제약 만족·안전 | 시행착오 탐색과 페널티 보상으로는 위험 상태·행동을 막지 못한다. 학습 중과 배치 후 모두 문제가 된다. | Su, Wu, Zhao, Scaglione, Xie (2024/Proc. IEEE 2025) "A Review of Safe RL Methods for Modern Power Systems" https://arxiv.org/abs/2407.00304 ; Yu et al. (2024/RSER 2025) "Safe RL for Power System Control: A Review" https://arxiv.org/abs/2407.00681 | **직접 해결(LP 안의 제약에 한해서).** 최종 출력은 LP가 내므로 출력 범위, ESS SoC, 수급균형이 강제된다. 하지만 LP에 없는 관성·주파수·HVDC 동특성은 보장하지 못한다. |
| 2. 표본 비효율 | 실계통에서 탐색할 수 없어서 대량의 시뮬레이션이 필요하다. | Chen, Qu, Tang, Low, Li (IEEE TSG 2022) "RL for Selective Key Applications in Power Systems" https://arxiv.org/abs/2102.01168 (데이터 문제를 핵심 과제로 꼽음) | **부분.** RL-1은 MPC 위의 residual이라 처음부터 배우지 않는다. 반면 RL-2는 보상만 쓰고 정보 공간이 넓어서 오히려 표본을 더 많이 먹는다. v2의 일반화 실패가 그 증상이다. |
| 3. 시뮬레이터 의존·sim-to-real | 학습한 정책이 실제 시스템에서 성능이 떨어진다. 시뮬레이터가 담은 범위가 곧 정책의 한계다. | Marot et al. (PMLR 133, 2021) "Learning to run a Power Network Challenge: a Retrospective Analysis" https://arxiv.org/abs/2103.03104 (Grid2Op 시뮬레이터 기반 벤치마크) | **무관.** 우리도 자체 시뮬레이터 v2 안에서만 검증한다. 실운영 데이터로 닫힌 루프를 검증할 방법이 없다. |
| 4. 비정상성(설비·수요 변화) | 계통 동특성이 점진적으로도, 갑자기도 바뀌어 고정 정책이 낡는다. | Totaro, Boukas, Jonsson, Cornélusse (2020) "Lifelong Control of Off-grid Microgrid with Model Based RL" https://arxiv.org/abs/2005.08006 | **부분.** 외부정보 C가 변화의 신호(이상기상, 설비·정책 뉴스)가 될 수 있다. 다만 RL-2가 처음 보는 조건으로 일반화하는지는 아직 입증하지 못했다. |
| 5. 예측 불확실성·외생변수 | 재생에너지와 수요의 불확실성이 성능과 안전을 좌우한다. | Su et al. 2024(위, 불확실성 하 강건성을 핵심 과제로 꼽음); Cao, Hu, Zhao 외 (JMPSCE 2020) "RL and Its Applications in Modern Power and Energy Systems: A Review" https://doi.org/10.35833/MPCE.2020.000552 | **직접 해결(설계 목표).** 예측과 MPC에 개입하는 것이 우리 구조의 핵심이다. 단, 효과(lift)가 오라클 상한 대비 유의하게 나와야 주장할 수 있다. |
| 6. 부분관측 | 상태가 계측값만으로는 다 드러나지 않는다(기상 전선, 이벤트 등). | Chen et al. 2022(위) | **부분.** NWP와 뉴스가 관측을 넓힌다. 그러나 뉴스는 잡음이 크고 시점이 어긋나며, 관측을 넓혀도 학습 난이도가 함께 올라간다. |
| 7. 해석성·운영자 신뢰 | 블랙박스 정책이라 운영자가 받아들이기 어렵다. 에너지 RL은 설명 방법이 부족하다. | Butt & Schäfer (2024) "Why RL in Energy Systems Needs Explanations" https://arxiv.org/abs/2405.18823 ; Su et al. 2024(위, 운영자 관점이 간과된다고 지적) | **부분.** 개입 D가 "풍력 예측 −x%, 예비력 +y" 같은 사람이 정의한 knob이라 로그를 읽을 수 있다. 하지만 SAC와 M(x,C)가 왜 그 값을 골랐는지는 여전히 불투명하다. |
| 8. 보상 설계 | 페널티 가중치를 손으로 정하므로 결과가 이에 민감하다. | Su et al. 2024(위, hand-designed penalty 문제) | **무관(오히려 악화).** RL-2는 정답 라벨 없이 보상만 쓴다. 보상이 잡음 섞이고 지연되면 신용할당이 더 어려워진다. 보상 가중치는 여전히 사람이 정한다. |
| 9. 최적화·MPC 대비 우위 불분명 | 모델이 정확하면 MPC가 대체로 비슷하거나 더 낫다. 모델프리 방법은 계산은 빠르지만 비용과 제약 위반이 더 크다는 보고가 있다. | Ginzburg, Segev, Levron, Keren (2025) "Comparing Traditional and RL Methods for Energy Storage Control" https://arxiv.org/abs/2506.00459 ; L2RPN 1차 대회의 연속 조류 최적화 최적성 격차 https://arxiv.org/abs/1912.04211 | **부분.** residual 구조라 MPC를 바닥선으로 깔고 시작한다. 그래도 "MPC + 좋은 예측"이나 오라클보다 낫다는 것을 보여야 하고, 아니면 RL을 쓸 이유가 약해진다. |
| 10. 확장성 | 대규모 계통에서는 상태·행동 차원이 폭증한다. | Su et al. 2024; Chen et al. 2022(위) | **무관.** 제주는 단일 섬 집약 모델이라 확장성 문제를 피했을 뿐, 해결한 것은 아니다. |

## 비판적 요약
- 우리 구조가 확실히 강한 곳은 **1(LP가 하드 제약을 담당)**과 **5(외생정보 주입)** 두 가지다. 이것이 선행 RL 계통운영 연구와의 차별점이다.
- **3(sim-to-real), 8(보상 설계), 10(확장성)은 그대로 남는다.** 특히 RL-2는 2와 8을 악화시킨다. 보상만으로 넓은 정보 공간을 학습하는 데 드는 표본 비용이 현재 RL-2 v2 일반화 실패의 원인 후보다.
- 9번 때문에 평가 기준은 "RL 대 규칙"이 아니라 "**MPC+예측 대 MPC+예측+개입**, 그리고 오라클 상한"이어야 한다.
- 미확인: Glavic의 RL 리뷰와 Zhang, Zhang, Qiu (CSEE JPES 2020, https://doi.org/10.17775/CSEEJPES.2019.00920)는 서지만 확인했고 본문은 보지 못해 근거로 쓰지 않았다.
