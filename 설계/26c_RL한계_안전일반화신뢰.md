# 26c. 심층 RL의 실배치 한계 — 안전·일반화·신뢰 (문헌 검토)

> 범위: 실제 에너지·넷제로 운영에 RL을 배치할 때 문제되는 알려진 한계와, 우리 구조(RL-1 = 고정 MPC 위 residual SAC, LP가 물리 제약 강제 / D=M(x,C), C=0이면 항등 + 검증 기반 안전 밸브 / RL-2 = CMA-ES, 보상만 사용 / walk-forward 예정 / 테스트 1년 2024)가 그 한계를 메우는지 판단. 인용은 웹 검색으로 실재를 확인한 것만 넣음.

| 한계 | 내용 | 근거 | 우리 구조로 메울 수 있나 |
|---|---|---|---|
| 1. 안전·하드 제약 | 보상 페널티만으로는 제약 위반을 막지 못하고, 학습 중 탐색 자체가 위험하다. | Su et al., "A Review of Safe RL Methods for Modern Power Systems", Proc. IEEE (arXiv 2407.00304) / Yu et al., "Safe RL for Power System Control: A Review", RSER 2025 (arXiv 2407.00681) | **직접 해결(시뮬 한정)**: RL은 MPC 파라미터만 조정하고 LP가 물리 제약을 강제한다. 다만 MPC 모델이 틀리면(예측 오차, 모델링 안 된 제약) 안전 보장도 같이 무너진다. |
| 2. Sim-to-real 차이 | 시뮬레이터에서 학습한 정책이 실계통의 동역학·노이즈·지연을 만나면 성능이 떨어진다. | Dulac-Arnold et al., "Challenges of Real-World RL" (arXiv 1904.12901; 확장판 2003.11881) | **부분**: residual 구조라 최악의 경우에도 MPC 수준으로 떨어진다는 하한은 있다. 하지만 제주 시뮬레이터 v2 자체의 오차는 검증하지 않았다. |
| 3. 데이터 한계·오프라인 RL | 실계통에서는 탐색이 불가하고, 고정 로그에서 학습하면 분포 이동으로 가치를 과대추정한다. | Levine et al., "Offline RL: Tutorial, Review, and Perspectives", 2020 (arXiv 2005.01643) | **부분**: 우리는 시뮬레이터에서 온라인으로 학습하므로 오프라인 RL 문제를 피해 간다. 대신 연도별 실데이터가 몇 년치뿐이어서 표본 수 자체가 작다. |
| 4. 일반화·학습연도 과적합 | 학습 환경 밖(다른 해, 다른 기상)에서는 성능이 급락한다. 건물 RL 사례 중 실건물 적용은 약 11%에 그친다. | Kirk et al., "A Survey of Zero-shot Generalisation in Deep RL", JAIR 2023 (arXiv 2111.09794) / Wang & Hong, "RL for building controls: opportunities and challenges", Applied Energy 2020 (doi 10.1016/j.apenergy.2020.115036) | **부분, 실패 이력 있음**: RL-2 v2가 검증에서 일반화에 실패했다. 안전 밸브가 C=0으로 되돌려 손해는 막았지만, 이것은 "해결"이 아니라 "기능 끄기"다. |
| 5. 재현성·시드 분산 | 시드, 구현 세부, 하이퍼파라미터만 바꿔도 결과가 뒤집힌다. 시드 몇 개의 평균은 신뢰할 수 없다. | Henderson et al., "Deep RL that Matters", AAAI 2018 (arXiv 1709.06560) / Agarwal et al., "Deep RL at the Edge of the Statistical Precipice", NeurIPS 2021 (arXiv 2108.13264) | **무관**: 구조로는 해결되지 않는다. 시드 다수, IQM, 부트스트랩 신뢰구간을 보고해야만 해결된다. |
| 6. 보상 해킹·오지정 | 대리 보상을 최적화하다 보면 진짜 목표(출력제한 저감 + 안정성)를 해칠 수 있다. | Skalse et al., "Defining and Characterizing Reward Hacking", NeurIPS 2022 (arXiv 2209.13085) | **부분**: 행동 공간이 제한되어 있어(유계 개입, LP) 해킹할 여지가 작다. 그러나 RL-2는 보상만 보고 CMA-ES로 최적화하므로 시뮬레이터의 허점을 이용할 위험이 그대로 남는다. 보상 외 지표(제약 여유, 예비력)도 함께 보고해야 한다. |
| 7. 해석성·운영자 신뢰 | 블랙박스 정책은 계통 운영자가 승인하고 책임지기 어렵다. | Milani et al., "Explainable RL: A Survey and Comparative Review", ACM CSUR 2024 (arXiv 2211.06665) / Chen et al., "RL for Selective Key Applications in Power Systems", IEEE TSG 2022 (arXiv 2102.01168) | **부분~직접**: 출력은 "MPC 파라미터 Δ"와 "어떤 정보 C가 얼마나 반영됐는가"라서 사람이 읽을 수 있다. 다만 SAC와 M(x,C) 내부의 판단 이유는 여전히 불투명하다. |
| 8. 비정상성·지속 학습 | 설비·수요·제도가 변하면 정책이 낡고, 재학습하면 이전에 배운 것을 잊는다. | Khetarpal et al., "Towards Continual RL: A Review and Perspectives" (arXiv 2012.13490) / Nweye et al., "Real-world challenges for MARL in grid-interactive buildings", Energy & AI 2022 (arXiv 2112.06127) | **계획 단계(미해결)**: walk-forward는 아직 구현 전이다. 재학습 주기, 망각, 롤백 기준이 정해지지 않았다. |
| 9. 평가 함정 | 약한 베이스라인을 쓰거나, 테스트셋을 반복 사용하거나, 하이퍼파라미터 탐색 비용을 숨기는 일이 흔하다. Nweye 등은 MPC와 RL 비교가 드물고 편향되어 있다고 지적한다. | Patterson et al., "Empirical Design in RL", JMLR 25, 2024 (arXiv 2304.01315) / Nweye et al. 2022 (위) | **부분**: 베이스라인이 강한 MPC라는 점은 장점이다. 하지만 테스트가 2024년 한 해뿐이고, 개발 중 결과를 보며 설계를 고쳐 왔으므로 2024는 사실상 오염된 테스트셋이다. |

## 비판적 정리
- 우리 구조가 실제로 강한 지점은 **1(하드 제약)과 "최악이어도 MPC" 하한**뿐이다. 이 하한도 MPC와 시뮬레이터가 맞다는 가정 위에 서 있다.
- 안전 밸브는 일반화 실패를 **감지해서 끄는** 장치이지 일반화를 만들어 주지 않는다. 밸브를 판정하는 검증 구간을 RL-2 선택에도 썼다면 그 검증 구간 역시 오염된다.
- 4·5·8·9는 구조가 아니라 **실험 프로토콜**로만 메울 수 있다.

## 반드시 정직하게 보고할 것
1. 시드 수(최소 5~10개), 시드별 분산, IQM과 부트스트랩 95% CI (Agarwal 2021 방식).
2. 테스트 연도가 2024 하나뿐이라는 점, 그리고 개발 과정에서 2024 결과를 몇 번 열람했는지. 가능하면 2023/2022로 leave-one-year-out 결과를 추가한다.
3. RL-2 v2 일반화 실패와 안전 밸브 발동 사실, 발동 비율.
4. 결과는 시뮬레이터 기준이며 실계통 검증이 없다는 점. 시뮬레이터 v2의 오차 범위.
5. 베이스라인별 튜닝 예산이 같았는지(MPC 단독, 규칙 기반, RL 단독).
6. 보상 외 지표: 제약 여유, 예비력, 개입 크기 분포.
7. walk-forward는 계획일 뿐 아직 결과가 없다는 점.

## 참고 URL (검색으로 실재 확인)
- https://arxiv.org/abs/2407.00304 · https://arxiv.org/abs/2407.00681
- https://arxiv.org/abs/1904.12901 · https://arxiv.org/abs/2003.11881
- https://arxiv.org/abs/2005.01643 · https://arxiv.org/abs/2111.09794
- https://eta-publications.lbl.gov/publications/reinforcement-learning-building
- https://arxiv.org/abs/1709.06560 · https://arxiv.org/abs/2108.13264
- https://arxiv.org/abs/2209.13085 · https://arxiv.org/abs/2211.06665
- https://arxiv.org/abs/2102.01168 · https://arxiv.org/abs/2012.13490
- https://arxiv.org/abs/2112.06127 · https://jmlr.org/papers/v25/23-0183.html

※ 검색에서 학회지 게재처를 직접 확인하지 못한 것(Dulac-Arnold 2021 Machine Learning지, Khetarpal JAIR)은 arXiv 번호로만 인용했다. Henderson, Agarwal, Levine, Kirk, Milani는 널리 알려진 arXiv ID로 인용했으며, 이번 세션에서 개별 검색하지는 않았다.
