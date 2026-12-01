# B. 가상데이터 검증법·생성법·관련 연구 (위밋 콜드아이, 2026-11-27)

> **범위**: 가상데이터 v1.1 진단(`C_가상데이터_진단_2026-11-27.md`: 판별 AUC 0.91, 배경 자체 0.83, 배경 521개·최대 15회 재사용, '알림 필요' 45%가 범위 안, 겹침 19.5%)을 고치기 위한 (1) 검증 배터리, (2) 생성 방식, (3) 라벨 타당성, (4) 문제별 관련 연구.
> **중복 회피**: 이미 정리된 내용은 다시 쓰지 않고 위치만 적는다.
> - `위밋 과제 의도와 가상데이터 설계\synthetic_methods.md`: Wu & Keogh, TSB-UAD/TSB-AD, GutenTAG, CutAddPaste, TimeGAN 판별·예측 점수, TSGBench, PA 비판(Kim et al.), Tatbul, affiliation, VUS-PR, NAB, MetroPT 리드타임, 반사실 손실 레시피, 3단 보고 구조
> - `reefer_physics.md`: 원인별 물리 서명·파라미터(문 열림, 제상, 정지, 예냉, 과냉, 센서 아티팩트, 조작 기록계)
> - `위밋 콜드아이 과제 통합 심층 조사\academic_alert_loss.md`: Gillespie et al. 2023, ISA-18.2/EEMUA 경보 수치, 제품온도·shelf-life 파라미터, 경보 기대가치 식
>
> **표기**: 〔원문 확인〕 본문을 직접 읽음 · 〔초록만〕 초록·서지 페이지만 · 〔검색요약〕 검색 결과 요약에만 의존(원문 대조 필요) · 〔추론〕 출처를 바탕으로 한 필자의 설계·해석. **통과 기준 숫자는 모두 팀 제안값(문헌이 준 값이 아님)**이다.
> **P1~P9 정의(이 문서 기준)**: 의뢰 문맥의 원인·과제 목록에 맞춰 필자가 붙였다. P1 문 열림 오경보, P2 제상 오경보, P3 정차 중 냉동기 꺼짐, P4 고장·성능 저하 조기 탐지, P5 예냉 부족, P6 하한 이탈(냉장 과냉) 놓침, P7 설정 문제 4종, P8 평탄·조작 값과 데이터 공백, P9 운행 단위 판정·회피 가능 손실. 경보 피로는 공통 주제로 4.0절에 둔다. 팀 번호와 다르면 이름 기준으로 맞춰 읽으면 된다.

---

## 0. 바로 반영할 것

| # | 항목 | 무엇을 바꾸나 | 근거 | 난이도 |
|---|---|---|---|---|
| 1 | 판별 시험을 **배경 ID 묶음 분할**로 다시 잰다 | 5겹 CV를 `GroupKFold(groups=배경 운행 ID)`로. 같은 배경에서 나온 가상 운행이 학습·시험 양쪽에 들어가면 분류기가 배경을 외워 AUC가 부풀 수 있다. 실-실 기준선(0.52)도 운행 묶음 분할로 다시 잰다 | C2ST의 귀무분포는 시험 샘플의 독립 Bernoulli를 가정함(Lopez-Paz & Oquab 2017); 학습·시험 비독립은 누수의 한 유형(Kapoor & Narayanan) | 하 |
| 2 | 판별 시험을 **세 갈래**로 쪼갠다 | (a) 배경만(가상 깨끗한 운행 대 실 깨끗한 운행), (b) 사건 창만(사건 ±60분 대 실데이터에서 캐낸 비슷한 후보 창), (c) 전체. 어느 층이 0.91을 만드는지 위치를 찾는다. 각 층에서 permutation importance 상위 5개 특징을 '단서 목록'으로 보고서에 싣는다 | C2ST는 분류기 확률과 특징 중요도로 "어디서 다른지"를 해석할 수 있다(Lopez-Paz & Oquab 3.3절) | 하 |
| 3 | **출발 온도**를 실데이터 '경과 0' 분포에서 뽑는다 | 채널 유형(냉장·냉동)별 경험분포에서 출발 온도를 뽑는다. 예냉 부족 사건은 그 분포의 위쪽 꼬리와 겹치게 한다. 시간을 0초부터 시작하게 한다 | 진단 원인 4(판별 모델이 가장 많이 쓴 단서). Lorenc et al. 2021: '덜 식은 상태로 출발'이 실제 교란 상태의 하나(4.5절) | 하 |
| 4 | **운행별 이질성**을 계층적으로 뽑는다 | 운행마다 (설정 대비 offset, 사이클 진폭, 사이클 주기, 측정 잡음 σ, 큰 변화 꼬리 척도)를 실데이터 '운행별 값'의 경험 결합분포에서 통째로 뽑는다(평균값 하나를 고정하지 않는다) | 진단 원인 5(표준편차·IQR·d_p99 퍼짐이 좁음). GRATIS처럼 '특징 공간을 덮는가'를 생성 목표로 삼는 접근(Kang, Hyndman, Li) | 중 |
| 5 | 배경을 **기준선 + 사이클 + 잔차**로 나누고, 냉동기 정지 구간에서는 사이클만 지운다 | 정지·고장·제상·냉각 안 됨 구간에서는 사이클 성분을 지우고 물리 모델 값으로 바꾼다. **측정 잡음과 1분 큰 변화 꼬리(잔차)는 남긴다**. 그래야 lag-1 자기상관과 꼬리가 유지된다 | 진단 원인 2. STL 분해 + 나머지 블록 부트스트랩(Bergmeir, Hyndman, Benítez 2016) | 중 |
| 6 | 배경 풀을 **구간 단위**로 넓히고 재사용을 3회 이하로 묶는다 | 깨끗한 '운행' 대신 사건 없는 '구간'을 쓴다. 부족분은 잔차를 stationary block bootstrap으로 다시 뽑아 새 배경을 만든다. 블록 길이는 `arch.bootstrap.optimal_block_length`(Politis & White 2004)로 정한다 | 진단 원인 1. arch 문서 | 중 |
| 7 | 배경 선택에 **실데이터 쪽 가중**을 준다 | 배경 후보 운행마다 판별 분류기의 p(실|x)를 구해 w = p/(1−p)로 뽑힘 확률을 준다. '안정적인 운행만 배경'이 되는 편향(배경 자체 AUC 0.83)을 줄인다 | 〔추론〕 C2ST 분류기 확률을 밀도비로 쓰는 방식 | 중 |
| 8 | **라벨 3층 분리**: cause / should_alert / detectable | should_alert는 '개입하지 않으면 범위 이탈 또는 제품 노출 기준 초과가 일어나는가'라는 반사실로 정한다(생성기는 알 수 있음). detectable은 '배경 대비 관측 차이 ≥ kσ가 m분 이상 또는 범위 이탈'로 정한다. 채점은 should_alert ∧ detectable만 하고, 나머지는 '센서 한계' 표로 따로 낸다 | 3절. Exathlon의 원인 구간·확장 영향 구간 이중 라벨, Kuznar et al.의 '범위 안 제상 스파이크는 이상 아님' | 중 |
| 9 | **겹침**을 생성·채점 양쪽에서 다룬다 | 생성: 같은 채널 겹침률을 실데이터 후보 사건 밀도에 맞춰 제한한다. 채점: 겹친 사건은 '복합 에피소드' 층으로 분리하고, 알림은 겹친 사건 중 어느 하나에 맞으면 탐지로 인정한다. 원인 분류 점수에서는 빼거나 다중 라벨로 채점한다 | Wu & Keogh의 비현실적 밀도 비판(synthetic_methods.md Q1), Tatbul의 범위 겹침 정의 | 하 |
| 10 | **엔진 순위 일치 검사**를 넣는다 | 엔진 변형 5~10개(현행, 지연 5/10/20분, 최종 엔진 등)를 실데이터의 **관측 가능한 지표**(알림 수/10시간, 이탈 포착률, 리드타임)와 가상데이터의 같은 지표로 각각 순위를 매긴다. Kendall τ가 높아야 가상 결과를 원인 문제로 확장해 해석할 수 있다 | 〔추론〕 TSTR/TRTS(Esteban et al.)의 '방향 바꿔 평가' 아이디어를 엔진 비교에 옮긴 것 | 중 |
| 11 | **사소함(triviality) 기준선**을 사건 유형별로 돌린다 | Wu–Keogh one-liner, 현행 규칙, 무작위 점수로 유형별 탐지율을 낸다. one-liner가 ~100%인 유형은 '너무 쉬움' 표시 | synthetic_methods.md Q1·Q6에 이미 있음(반복 생략) | 하 |
| 12 | 보고를 **신호등 표 + 데이터시트**로 | 각 검증 항목마다 실-실 기준값, 가상 값, 판정(녹·황·적)을 함께 싣고 생성기 버전 해시를 적는다. 가정 목록은 Datasheets for Datasets 형식(동기·구성·수집·권장 용도)으로 붙인다 | Gebru et al. (CACM 2021) | 하 |

---

## 1. 검증 배터리 제안 (지표 · 통과 기준 · 보고 방식)

### 1.1 문헌 근거

**C2ST (classifier two-sample test)** — Lopez-Paz & Oquab, ICLR 2017 〔원문 확인〕 [arXiv 1610.06545](https://arxiv.org/abs/1610.06545)
- 절차: 두 표본에 0/1 라벨을 붙여 섞고 학습·시험으로 나눈 뒤, 시험 정확도 t̂를 통계량으로 쓴다. 귀무가설(P=Q)에서는 n_te·t̂ ~ Binomial(n_te, 1/2)이고, n_te가 크면 **N(1/2, 1/(4·n_te))**로 근사한다.
- 해석 방법 세 가지: (1) 분류기 확률 f(z)로 어떤 표본이 가장 확실히 구별되는지 본다, (2) 분류기의 특징 중요도(랜덤포레스트 중요도, 선형모형 가중치)로 어떤 특징이 구별을 만드는지 본다, (3) t̂ 자체가 '구별 가능한 표본 비율'이라는 해석 가능한 단위다.
- 이 과제에 주는 시사점 〔추론〕
  - 귀무분포가 독립 표본을 가정한다. 배경을 공유하는 가상 운행(최대 15회 재사용)은 독립이 아니므로, 운행 묶음 분할 + permutation 귀무분포(라벨 섞기 200회)가 더 안전하다.
  - 우리 진단은 정확도 대신 AUC를 썼다. AUC는 임계값에 덜 민감해 비교용으로 낫다. 다만 문헌의 정규근사 p값은 정확도용이므로 AUC에는 permutation p값을 쓴다.

**SDMetrics Detection 점수** 〔원문 확인〕 [SDV docs: Detection (single table)](https://docs.sdv.dev/sdmetrics/data-metrics/metrics-in-beta/detection-single-table)
- score = 1 − (max(ROC AUC, 0.5)·2 − 1). AUC는 교차검증 분할의 평균이다. 1.0은 구별 불가, 0.0은 완전 구별이다.
- 문서의 경고 두 가지: 실데이터 행을 복사해도 점수가 높아진다(프라이버시 문제의 신호일 수 있음). 점수는 쓰는 분류 알고리즘에 크게 좌우된다.
- 우리 값으로 환산하면 〔추론〕 AUC 0.91 → 0.18, 실-실 0.52 → 0.96.

**α-Precision / β-Recall / Authenticity** — Alaa, van Breugel, Saveliev, van der Schaar, ICML 2022(PMLR 162) 〔원문 확인〕 [arXiv 2102.08921](https://arxiv.org/abs/2102.08921)
- 정의
  - α-support는 확률질량 α를 담는 최소 부피 집합이다.
  - α-Precision P_α = P(가상 표본 ∈ 실데이터의 α-support): 충실도.
  - β-Recall R_β = P(실 표본 ∈ 가상의 β-support): 다양성.
  - α, β를 0~1로 쓸어 곡선과 적분값을 낸다.
- Authenticity: 가상 표본 j에 가장 가까운 실 표본 i*까지의 거리 d_g,j가, i*에서 다른 실 표본까지의 거리 d_r,i*보다 작으면 '복사(비진본)'로 본다.
- 표본 단위로 판정되므로, 품질이 낮은 가상 표본을 사후에 걸러내는 '감사(auditing)'에 쓸 수 있다.
- 이 과제에 주는 시사점 〔추론〕
  - 우리 가상 운행은 배경이 실데이터라서 운행 전체로 authenticity를 재면 정의상 낮게 나온다. 그래서 운행 전체가 아니라 **배경을 뺀 사건 신호(Δ)나 사건 창**에 적용해야 의미가 있다.
  - "운행별 특징이 퍼짐이 좁다"는 진단은 **β-Recall이 낮다**는 말과 같다. 실데이터 꼬리 운행이 가상의 support 밖에 있다는 뜻이다. 그래서 이 지표가 문제를 그대로 수치화한다.

**synthcity** 〔원문 확인〕 [GitHub vanderschaarlab/synthcity](https://github.com/vanderschaarlab/synthcity)
- 평가 지표가 한 패키지에 들어 있다.
  - sanity: nearest_syn_neighbor_distance 등
  - statistical: ks_test, wasserstein_dist, alpha_precision(β-recall·authenticity 포함), prdc
  - detection: detection_xgb, detection_mlp 등
  - performance: 실데이터 또는 가상데이터로 학습하고 보류 데이터로 평가
  - privacy
- 시계열 생성기로 TimeGAN, FourierFlows, TimeVAE를 제공한다. 평가 지표가 시계열 전용인지는 README에서 확인하지 못했다. 따라서 운행별 특징 표(표 형식)를 넣어 쓰는 것이 현실적이다.

**TSTR / TRTS** — Esteban, Hyland, Rätsch(RCGAN) 〔초록만〕 [arXiv 1706.02633](https://arxiv.org/abs/1706.02633)
- 가상데이터로 학습한 모델을 실 시험셋에서 평가한다. 초록은 반대 방향도 언급한다. TimeGAN의 predictive score는 synthetic_methods.md Q3에 있다.

**catch22** — Lubba et al. 〔초록만〕 [arXiv 1901.10200](https://arxiv.org/abs/1901.10200); pycatch22 〔원문 확인〕 [GitHub](https://github.com/DynamicsAndNeuralSystems/pycatch22)
- hctsa 4,791개 특징에서 93개 분류 데이터셋(시계열 14.7만 개 이상)으로 22개를 골랐다. 평균 정확도 하락은 7%, 계산은 약 1000배 빠르다.
- `pip install pycatch22`, `catch22_all(x, catch24=True)`를 쓴다. catch24는 평균·표준편차를 더한다.
- 쓰임 〔추론〕: 팀이 손으로 만든 26개 특징 외에 '모르는 단서'를 찾는 독립 특징 세트로 판별 시험을 한 번 더 돌린다.

**누수** — Kapoor & Narayanan 〔초록만〕 [arXiv 2207.07048](https://arxiv.org/abs/2207.07048)
- 누수를 8개 유형으로 분류했다. 17개 분야 329편이 영향을 받았고, 일부는 "지나치게 낙관적인 결론"에 이르렀다.

**판별 성능의 한계** — synthetic_methods.md Q3(TimeGAN 판별 점수만으로는 시점 간 의존 붕괴를 놓칠 수 있음)를 그대로 따른다.

### 1.2 배터리 (Python, 버전마다 자동 실행; 기준은 팀 제안값)

단위는 채널 운행이다. 실데이터는 운행 단위로 **기준 A(60%) / 기준 B(40%)**로 나눈다. 모든 지표는 "가상 대 실 A"와 "실 B 대 실 A(기준선)"를 **나란히** 낸다. 판정은 기준선과의 차이로 한다.

| ID | 무엇을 재나 | 구현 | 녹(통과) | 황(주의) | 적(실패) | 현재 추정 |
|---|---|---|---|---|---|---|
| V1 | 전체 판별 C2ST | 26개 특징 + catch24, GradientBoosting, **GroupKFold(배경 ID / 실 운행 ID)**, AUC 평균과 부트스트랩 95% CI, permutation p | AUC ≤ 0.65 | 0.65–0.75 | > 0.75 | 적(0.91) |
| V1a·b | 층별 C2ST: 배경만, 사건 창만 | 같은 방식 | ≤ 0.65 | 0.65–0.75 | > 0.75 | 배경 0.83 → 적 |
| V2 | 특징별 분포 일치 | 특징마다 KS D와 표준화 Wasserstein(W1 ÷ 실데이터 IQR) | 모든 핵심 특징 W1/IQR ≤ 0.10 | 1~2개가 0.10–0.25 | 하나라도 > 0.25 | 출발 온도·lag-1 AC 적 예상 |
| V3 | **운행 간 퍼짐(이질성)** | 운행별 표준편차·IQR·d_p99·lag-1 AC 각각의 '운행 간 IQR' 비 = 가상/실 | 0.8–1.25 | 0.67–0.8 또는 1.25–1.5 | 그 밖 | 적(퍼짐 좁음) |
| V4 | 커버리지 | synthcity alpha_precision의 적분 α-Precision, β-Recall (운행별 특징 표준화 공간) | 둘 다 기준선 −0.05 이내 | −0.05~−0.15 | 더 낮음 | β-Recall 낮을 것으로 예상 |
| V5 | 재사용·복제 | (a) 배경 최대 재사용 횟수, (b) 서로 다른 배경 수 ÷ 가상 운행 수, (c) 사건 Δ 신호 authenticity | (a) ≤ 3, (b) ≥ 0.33, (c) 복사 판정 ≤ 5% | (a) 4–6 | (a) > 6 | 적(15회, 521/1,500=0.35) |
| V6 | 관측 가능 과제 TSTR | '향후 30분 내 범위 이탈' 예측기(실데이터에서 라벨이 자연히 생김)를 가상으로 학습하고 실 B로 평가(TSTR). 실 A로 학습하고 실 B로 평가(TRTR)와 비교 | AUC 차 ≤ 0.03 | 0.03–0.08 | > 0.08 | 미측정 |
| V7 | **엔진 순위 일치** | 엔진 변형 5~10개의 (알림 수/10h, 이탈 포착률, 중앙 리드타임) 순위를 실 B와 가상에서 비교, Kendall τ | τ ≥ 0.7, 1위가 같음 | 0.4–0.7 | < 0.4 또는 1위가 다름 | 미측정 |
| V8 | 사소함 | 사건 유형별 one-liner·현행 규칙·무작위 점수 탐지율(synthetic_methods.md Q1) | one-liner < 90%인 유형이 대부분 | — | one-liner ≈ 100%인 유형은 '쉬움' 표시만(실패 아님) | 미측정 |
| V9 | 라벨 감사 | should_alert ∧ ¬detectable 비율, 겹침률, 블라인드 육안 감사(3절) | 채점 대상에서 ¬detectable 0%, 겹침률 ≤ 실 후보 밀도 | — | — | 적(45%·19.5%) |

- **기준 숫자 근거**: 위 0.65/0.75 등은 문헌값이 아니라 팀 제안이다.
  - 실-실 0.52를 '완전 구별 불가'로 두었다. 운행별 특징 26개로는 0.65 근처까지가 "운행 하나하나를 보고도 쉽게 구별되지는 않는다"고 말할 수 있는 선이라고 판단했다.
  - 보고서에는 숫자와 기준을 함께 적어 독자가 직접 판단하게 한다.
- **우선순위**: V1·V3·V5·V9가 진단에서 지적된 실패 그대로이므로 먼저 고친다. V7은 "가상 결과를 믿어도 되는가"에 가장 직접 답하는 시험이므로 v2부터 넣는다.

### 1.3 정직한 보고 방식

1. **결과 등급 3단**(synthetic_methods.md Q6과 같다): [A] 실데이터 성능(관측), [B] 가상 원인별 시험(가정 의존), [C] 반사실 손실(시나리오). 이번 배터리는 [B]의 '자격 심사' 표로 [B] 앞에 둔다.
2. **신호등 표**: V1~V9의 값, 실-실 기준선, 판정을 한 표로 싣는다. 적이 남아 있으면 [B]의 모든 숫자에 "판별 AUC x.xx인 가상데이터 기준"이라고 단다.
3. **단서 목록 공개**: V1·V1a·V1b의 permutation importance 상위 5개와, 분류기가 가장 확실히 '가상'이라고 본 운행 3개의 그림을 부록에 싣는다(C2ST 해석 방법 1·2).
4. **해석 범위 문장**: "가상데이터는 실데이터의 운행별 통계 중 ○○는 재현하고 ××는 재현하지 못한다. 따라서 [B]의 결과는 ××에 민감한 질문(예: 출발 직후 판정)에는 적용하지 않는다." 이 형식으로 쓴다.
5. **데이터시트**: 생성기 가정(사건 빈도, 물리 파라미터 출처, 라벨 규칙)을 Datasheets for Datasets(Gebru et al., CACM 2021) 형식으로 붙인다. 〔초록만〕 [arXiv 1803.09010](https://arxiv.org/abs/1803.09010)

---

## 2. 생성 방식 비교·추천

### 2.1 문헌 근거

- **STL + 블록 부트스트랩 잔차** — Bergmeir, Hyndman, Benítez, *IJF* 32(2):303–312, 2016 〔검색요약〕 [RePEc](https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:2:p:303-312); [Monash WP](https://ideas.repec.org/p/msh/ebswps/2014-11.html)
  - 절차: Box-Cox 변환 → STL로 추세·계절·나머지 분해 → 나머지를 moving block bootstrap으로 재표본 → 다시 조립해 새 시계열을 만든다.
  - 후속 연구(Petropoulos, Hyndman, Bergmeir 2018)는 circular block bootstrap 같은 다른 방식도 쓸 수 있다고 적는다. 블록 길이 선택의 세부는 원문을 확인하지 못했다.
- **블록 길이 자동 선택** 〔원문 확인〕 [arch: optimal_block_length](https://arch.readthedocs.io/en/latest/bootstrap/generated/arch.bootstrap.optimal_block_length.html)
  - Politis & White(2004)를 Patton, Politis, White(2009)의 수정까지 반영해 구현했다. stationary bootstrap(b_sb)과 circular bootstrap(b_cb)의 최적 블록 길이를 준다.
- **GRATIS** — Kang, Hyndman, Li 〔초록만〕 [arXiv 1903.02787](https://arxiv.org/abs/1903.02787)
  - mixture autoregressive(MAR) 모형 파라미터를 조절해 '다양하고 통제 가능한 특징'을 가진 시계열을 만든다. 생성된 시계열이 특징 공간을 얼마나 덮는지 조사한다.
- **딥 생성모형**
  - TimeGAN: synthetic_methods.md Q3에 있다.
  - Diffusion-TS(Yuan & Qiao, ICLR 2024) 〔초록만〕 [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b5b66077d016c037576cc56a82f97f66-Abstract-Conference.html); [GitHub](https://www.github.com/Y-debug-sys/Diffusion-TS)
    - 추세·계절 분해 디코더를 쓰고, 잡음 대신 표본을 직접 복원하며, Fourier 손실을 쓴다. 모형을 바꾸지 않고 예측·보간 같은 조건부 생성으로 확장할 수 있다고 한다.
  - CSDI(Tashiro et al., NeurIPS 2021) 〔초록만〕 [arXiv 2107.03502](https://arxiv.org/abs/2107.03502)
    - 관측값을 조건으로 하는 score 기반 diffusion으로 보간한다. 기존 확률적 보간보다 40–65%, 결정적 보간보다 오차를 5–20% 줄였다고 보고한다.
- **주입 방식 비판**
  - CAPMix(Mou et al., arXiv 2509.06419) 〔원문 확인〕 [HTML](https://arxiv.org/html/2509.06419v1)
    - 기존 이상 가정형 주입의 문제를 "patchy generation(흩어진 사전지식 → 약한 주입)"과 "anomaly shift(정상과 너무 비슷하거나 실제 이상에서 너무 먼 가짜 이상)"로 요약한다.
  - TSB-AD(Liu & Paparrizos, NeurIPS 2024) 〔검색요약〕 [PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf)
    - 가상 데이터셋 하나로 튜닝한 하이퍼파라미터를 전체 평가에 쓰면 결론이 오도될 수 있다고 지적한다.
  - Sarfraz et al.(ICML 2024, "Position: Quo Vadis, Unsupervised TSAD?") 〔검색요약〕 [PMLR](https://proceedings.mlr.press/v235/sarfraz24a.html)
    - SOTA 딥 모델을 선형층 하나로 증류해도 F1이 비슷했다. 단순 기준선 대비 평가와 범위 기반 지표를 요구한다.
- **실 대 가상 성능 차이의 실례** — Kuznar et al., *Expert Systems* 2017 〔원문 확인〕 [PDF(IJS)](https://dis.ijs.si/mitjal/documents/Kuznar-An_intelligent_system_to_monitor_refrigeration_devices-ES-17.pdf)
  - 냉장설비 이상 사건 탐지에서 실데이터(137개 시계열, 사람 3명 중 2명 이상이 '이상'으로 표시한 사건 500여 개) 민감도는 **84%**였다.
  - 가상데이터에서는 민감도 **99.96%**, 정밀도 62%였다.
  - 같은 알고리즘이 가상에서 훨씬 좋게 나온 사례로, [B]등급 숫자를 실성능처럼 쓰면 안 된다는 근거다.

### 2.2 비교

| 방식 | 사실성 | 라벨 통제 | 1주 내 가능성 | 이 과제 판단 |
|---|---|---|---|---|
| (현행) 실 깨끗한 운행 + 물리 사건 **더하기** | 배경은 실제지만 편향(AUC 0.83). 사건 구간에서 물리가 깨짐(정지 중 톱니 잔존) | 완전 | — | 그대로는 불합격 |
| **A. 분해형 하이브리드**: 실 구간 → 기준선 + 사이클 + 잔차. 사건은 물리 모델로 기준선·사이클을 교체하고 잔차는 유지 | 높음. lag-1 AC·꼬리를 잔차가 보존 | 완전 | 가능(2~3일) | **추천 1순위** |
| **B. 잔차 블록 부트스트랩으로 배경 증식**: 실 잔차를 stationary bootstrap으로 다른 운행의 기준선·사이클에 붙임 | 중~높음. 운행 간 결합(잔차 크기와 평균 수준의 상관)이 깨질 수 있어 운행 단위 결합 표본으로 보완 | 완전 | 가능(1~2일) | A와 같이 씀(재사용 ≤3 달성용) |
| **C. 계층적 운행 파라미터**: offset·진폭·주기·σ·꼬리를 실 운행별 값의 결합분포에서 뽑음 | 운행 간 퍼짐 회복 | 완전 | 가능(1일) | **필수**(V3 대응) |
| **D. 실 이벤트 이식(mine-and-transplant)** | 가장 높음(사건 모양이 실제) | 원인 라벨이 약한 규칙 추정이라 불완전 | 일부 유형만 가능(문 열림·평탄·공백) | 검증용 '실 앵커' 세트로(synthetic_methods.md Q1) |
| E. GRATIS류 통계 생성 | 특징 커버리지는 좋으나 냉동기 물리가 없음 | 약함 | 가능하지만 이득 작음 | 비추천 |
| F. TimeGAN / Diffusion-TS / CSDI | 학습이 잘 되면 높음. 1분 × 수백 분 × 5천 운행이면 학습·튜닝에 주 단위가 걸림. 사건 라벨을 조건으로 넣으려면 라벨된 실 사건이 필요한데 실데이터에는 없음 | 약함(라벨이 생성 과정 밖) | **어려움** | 이번 범위 제외. 다만 CSDI/Diffusion-TS의 '보간' 기능으로 배경의 결측만 채우는 제한적 사용은 가능 〔추론〕 |

### 2.3 추천 설계 (A + B + C, 1주)

〔추론, 진단 노트 v2 초안과 같은 방향〕

1. **분해**: 깨끗한 구간마다 기준선 b(t)를 구한다(예: 30분 이동 중앙값). 사이클 c(t)는 냉동기 on/off 톱니로, (x − b)의 저주파 주기 성분이다. 잔차 r(t)는 나머지이며 측정 잡음과 1분 튐을 담는다. 실데이터에 정지 신호가 없으므로 c와 r의 경계는 경험적으로 정한다. 기준은 '잔차의 lag-1 AC가 실데이터 전체 1분 변화량의 lag-1 AC와 맞도록'으로 둔다.
2. **운행 파라미터 뽑기(C)**: 실 운행 하나를 통째로 뽑아 그 운행의 (offset, 진폭, 주기, σ_r, d_p99)를 가져오고, 약간의 지터를 준다. 결합분포를 유지하려는 것이다.
3. **배경 조립(B)**: b'(t) = 설정값 + offset + 출발 온도에서 시작하는 풀다운. c'(t)는 뽑은 진폭·주기의 실 사이클 조각으로 만든다. r'(t)는 같은 채널 유형의 실 잔차를 stationary bootstrap(b_sb)으로 뽑는다.
4. **사건 주입(A)**: 냉동기 정지·고장·제상·냉각 안 됨 구간에서는 c'를 0으로 하고 b' 대신 물리 모델 궤적을 쓴다. **r'는 그대로 더한다.** 문 열림은 c'를 유지한 채 공기 교환 열을 더한다(냉동기는 계속 돎).
5. **설정 문제**: 냉동 배경을 위로 옮기지 않는다. 처음부터 해당 온도대의 실 상시 이탈 운행(학습 구간)을 쓰거나, 그 온도대 운행의 파라미터로 1~3단계를 다시 한다.
6. **검증**: V1~V9를 돌린다. V1a(배경만)가 먼저 녹색이 되어야 사건 쪽을 손볼 의미가 있다.

---

## 3. 라벨 타당성

### 3.1 문헌 근거

- **Exathlon**(Jacob et al.) 〔초록만〕 [arXiv 2010.05073](https://arxiv.org/abs/2010.05073)
  - Spark 클러스터의 실제 작업 실행에 6종의 교란을 일부러 넣었다.
  - 이상마다 **원인 구간(root cause interval)과 더 긴 확장 영향 구간(extended effect interval)** 두 라벨을 붙였다.
  - 우리 문제의 '사건 구간'과 '온도 영향 구간'을 나누는 근거다.
- **Kuznar et al. 2017** 〔원문 확인〕(위 링크)
  - 제상 스파이크는 상한을 넘지 않으면 이상 사건으로 세지 않는다.
  - 실데이터 라벨은 사람 3명이 독립으로 표시하고 2명 이상이 표시한 것만 썼다.
  - 사용자가 '문 열림' 군집을 정상으로 표시하면 그 군집은 더 이상 경보하지 않는다. 그래도 문을 오래 열어 두거나 압축기가 고장 나면 경보한다.
- **CAPMix 라벨 수정** 〔원문 확인〕(위 링크)
  - 주입된 이상이 정상 중심에 DTW 거리로 가까우면 hard label 1 대신 **soft label 1/γ**를 준다.
  - 다만 본문과 식(7)의 임계 부호가 서로 맞지 않는다(μ_d − γσ_d 대 μ_d + γσ_d). 다변량에서는 효과가 작았다고 저자가 밝힌다.
- **TSB-AD 계열 지적** 〔검색요약〕 [PaAno arXiv 2602.01359](https://arxiv.org/pdf/2602.01359): 이상으로 라벨됐지만 정상과 구별되지 않는 관측(labeling inconsistency)이 기존 벤치마크의 결함으로 꼽힌다.
- **Wu & Keogh**(synthetic_methods.md Q1): 라벨 오류, 비현실적 밀도, 시험 시계열당 이상 1개 권고.

### 3.2 이 과제의 라벨 규칙 제안 〔추론〕

| 라벨 | 정의 | 쓰임 |
|---|---|---|
| `cause` | 생성기가 넣은 원인(복수 가능) | 원인 분류 채점 |
| `should_alert_cf` | **반사실 결과**: 같은 사건을 개입 없이 끝까지 진행했을 때(생성기는 계산 가능) 범위 이탈이 v3 중대 이탈 정의(하한 −1℃ 아래, 냉장 30·냉동 60분 넘게 미복귀, 가상 제품온도 노출)를 만족하는가 | 조기 탐지 채점. 리드타임 = 반사실 이탈 시각 − 첫 알림 |
| `should_alert_policy` | 정책상 원인 자체로 알려야 하는 것(예: 고장·성능 저하·설정 문제는 범위 안이라도 '정보성' 알림) | 따로 '정보성 알림' 표로. 주 채점에 섞지 않음 |
| `detectable` | 배경 반사실(사건 없이 같은 배경) 대비 \|관측 − 배경\| ≥ k·σ_r이 m분 이상 지속, 또는 범위 이탈. k·m은 잔차 분포에서 정한다(예: k=3, m=5는 자리표시값) | 채점 대상 = should_alert_cf ∧ detectable. ¬detectable은 '온도만으로는 불가능' 층으로 보고하고, 추가 센서의 정보가치 논거로 쓴다 |
| `episode_id` | 같은 채널에서 시간이 겹치거나 30분 이내로 이어진 사건 묶음 | 겹침 층 분리 채점 |
| `difficulty` | detectable 여유(관측 차이 ÷ kσ), one-liner 탐지 여부 | 난이도별 성능 곡선 |

- **45% 문제의 처리**: '알림 필요'를 정책이 아니라 반사실 결과로 다시 정한다. 그러면 범위 안에 머무는 문 열림·제상은 자연히 should_alert_cf = 0이 된다. 반면 범위 안이지만 방치하면 이탈할 초기 고장은 1로 남는다. 이렇게 하면 "엔진이 조기에 잡았는가"는 리드타임으로, "보이지 않는 사건을 놓쳤다고 감점"하는 문제는 detectable로 나뉜다.
- **겹침 19.5%의 처리**
  - 생성 쪽: 실데이터에서 약한 규칙으로 캐낸 후보 사건(급상승·평탄·공백 등)의 '같은 채널 30분 내 동시 발생률'을 재서 상한으로 둔다.
  - 채점 쪽: 탐지는 에피소드 단위로 하고, 원인 분류는 단일 원인 에피소드만으로 하거나 다중 라벨 F1로 한다.
- **라벨 노이즈 감사**: 무작위 50~100개 사건 창(실 후보 창과 섞음)을 팀원 3명이 블라인드로 보게 한다. 두 가지를 묻는다: (a) '가상인가?', (b) '알릴 필요가 있나?'. Kuznar식 2/3 다수결과 Fleiss κ를 보고한다. (a) 정답률이 50%에 가까울수록 사실적이다. (b)가 should_alert_cf와 많이 다르면 라벨 규칙을 다시 본다.
- **soft label 대안**: detectable 여유가 경계 근처(예: 0.8~1.2)인 사건은 CAPMix처럼 채점 가중을 0.5로 낮추는 방식을 민감도 분석으로 함께 낸다.

---

## 4. 문제 P1~P9별 관련 연구와 반영점

### 4.0 공통: 경보 피로·오경보 감소

- **Drew et al., *PLOS ONE* 2014 (UCSF Alarm Study)** 〔원문 확인〕 [PLOS ONE 10.1371/journal.pone.0110274](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0110274)
  - 규모: 성인 ICU 5곳(77병상), 환자 461명, 31일간 고유 경보 **2,558,760건**. 이 중 가청 경보는 381,560건으로 **병상당 하루 187건**이었다.
  - 정확도: 사람이 주석한 부정맥 경보 12,671건 중 **88.8%가 위양성**이었다.
  - 원인: 움직임 아티팩트, **환자에 맞지 않는 기본 설정**(예: 지속성 심방세동 환자의 심박 임계값), 조치가 필요 없는 사건. 신호 품질 불량은 위양성의 9.3%로 주원인이 아니었다.
  - 권고: 모든 리드를 써서 아티팩트가 아닌 리드를 식별, 반복 경보 시 설정 조정을 유도, **지연 시간 설정 가능**(ST 변화는 1분 지속 + 인접 두 리드).
- **SpO₂ 경보 지연** 〔검색요약〕 [BMC Nursing 2016 / PMC4891882](https://pmc.ncbi.nlm.nih.gov/articles/PMC4891882); [AAMI/Masimo 2011](https://www.aami.org/docs/default-source/foundation/alarms/bit/2011horizons_evidence_based.pdf); [NICU 지연 연구 PubMed 27834782](https://pubmed.ncbi.nlm.nih.gov/27834782/)
  - 지연: 15초 지연을 더하면 경보가 크게 준다(연구마다 60~71%). 다만 일부 출처는 장비 회사 자료다.
  - 집중도: 상위 10% 환자 기록이 경보의 57.4%를 냈다(SpO₂ 90%·15초 기준, MIMIC-II 후향 시뮬레이션).
  - 대가: 임계를 낮추면 저산소 사건을 놓칠 수 있다.
- 경보 표준 수치(ISA-18.2/EEMUA)는 academic_alert_loss.md Q2에 있다.
- **반영점** 〔추론〕
  1. 평가 지표에 **경보 집중도**를 넣는다: 상위 10% 운행(또는 차량)이 낸 알림 비율과 로렌츠 곡선. 실데이터에서 먼저 재고, 가상데이터가 같은 집중도를 재현하는지 V2처럼 비교한다. 만성 설정 문제 운행이 알림을 독점하는 현상(Drew의 '기본 설정 부적합'과 같은 구조)을 보여 준다.
  2. **지연–놓침 곡선**: 지연 0/2/5/10/20/30분마다 (알림 수/10h, should_alert_cf 포착률, 중앙 리드타임)을 한 그림에 그린다. SpO₂ 연구들이 '지연 = 경보 감소 + 놓침 위험'을 같이 보고한 형식을 따른다.

### P1. 문 열림 오경보

- **관련 연구**
  - Kuznar et al. 2017 〔원문 확인〕
    - 문 열림 군집을 사용자가 정상으로 표시하면 그 군집은 더 이상 경보하지 않는다.
    - 다만 '오래 열린 문'은 정상 군집에 속하지 않아 여전히 경보한다.
    - 이상 유형 분류 (a1) 스파이크, (a2) 범위 밖 ΔT 이상 지속은 단순 규칙으로 잡힌다.
  - Gillespie et al. 2023(academic_alert_loss.md Q1): 운행/정차 게이트, 2회 연속, 90분 재경보 억제.
  - 국내 실측: 문 개폐 시 식품 표면 +0.55℃(냉장). 같은 노트에 있다.
- **반영점** 〔추론〕
  - **사건 모델**: 문 열림 지속시간 분포를 '짧은 다수 + 긴 소수'의 혼합으로 둔다. 긴 꼬리 쪽만 should_alert_cf = 1이 되도록 반사실 라벨을 쓴다.
  - **채점**
    - should_alert_cf = 0인 문 열림에서 울린 알림 = '문 열림 오경보', 단위는 /100 운행시간.
    - should_alert_cf = 1인 긴 문 열림은 포착률로 채점한다.
    - 둘을 한 그래프(지연 sweep)로 그린다.
  - **실 앵커**: 실데이터의 '급상승 후 지수 회복' 후보 창으로 V1b(사건 창 판별)를 돌린다.

### P2. 제상 오경보

- **관련 연구**
  - IBM 특허 US10935309B2 〔원문 확인〕 [Google Patents](https://patents.google.com/patent/US10935309)
    - 제상 플래그·일정·기울기 변화로 제상 구간을 찾는다.
    - 제상 전후 30분 평균이 설정 범위 밖인 주기와 작업지시로 끝난 주기는 버린다.
    - 남은 제상 주기를 DTW 계층 군집으로 묶어 중앙값 서명을 만들고, **서명과의 DTW 거리 98번째 백분위**를 임계로 둔다.
    - 평소보다 약 25% 차가운 제상(코일에 얼음이 남을 수 있음)도 이상 증상으로 다룬다.
    - 다만 순수 온도만으로 하는 방식은 아니다.
  - Kuznar et al.: 상한을 넘지 않는 제상 스파이크는 이상이 아니다. 제상은 하루 여러 번 또는 며칠 간격으로 돈다.
  - 컨테이너 리턴 센서의 제상 주기 상승(reefer_physics.md Q4).
- **반영점** 〔추론〕
  - **사건 모델**: 운행 내 제상을 **주기적**(간격·지속·높이가 운행마다 고정에 가깝게)으로 넣는다. 운행마다 독립 무작위로 흩뿌리지 않는다. 이상 변형은 '연장 제상', '제상 후 회복 실패'를 고장 쪽 원인으로 따로 둔다.
  - **채점**
    - 정상 제상 중 알림 비율.
    - 엔진이 같은 운행의 앞선 제상 모양을 기억해 쓰는 경우를 공정하게 재려면, 운행에 제상이 2회 이상 있는 경우와 1회인 경우를 층으로 나눈다.

### P3. 정차 중 냉동기 꺼짐

- **관련 연구**
  - Gillespie et al.(academic_alert_loss.md): 정차 중(야간 주차·냉동기 off)에는 경보하지 않는 게이트.
  - Lorenc et al. 2021 〔원문 확인〕 [FME Transactions 49(2):315–326 PDF](https://simlab.mas.bg.ac.rs/_media/istrazivanje/fme/vol49/2/6_a_lorenc_et_al.pdf): 회사들이 보고한 문제로 '운송 중 이유 없이 쿨박스를 여는 것'을 들고, 교란 상태 8개(절반이 교란)를 15분 간격 다음 상태 예측 문제로 정의한다.
- **반영점** 〔추론〕
  - GPS가 없으므로 '정차'는 데이터에서 보이지 않는다. 사건 모델은 꺼짐 지속시간과 외기(계절 시나리오)에 따른 상승률로 정한다.
  - **채점**: 꺼짐 지속시간을 구간별(<15, 15–30, 30–60, >60분, 자리표시값)로 나눠 should_alert_cf 포착률과 리드타임을 낸다. '짧은 정지는 알리지 않음'이 맞는 행동인지가 구간별로 드러난다.
  - Tier 1(가상 GPS 정차 레이어) 실험은 synthetic_methods.md Q6의 '상한 해석'을 따른다.

### P4. 고장·성능 저하 조기 탐지

- **관련 연구**
  - Kuznar et al. 2017 〔원문 확인〕: 조기 경보 대상 서명을 셋으로 구분한다.
    - (b1) 정상 운전 중 평균 온도 변화: 설정 표류
    - (b2) **운전 주기성의 변화**: 냉매 누설·압축기 고장 징후
    - (c) 더 빠르거나 진폭이 큰 진동
    - 창 길이를 정상 사이클 주기에 맞추고, 짧은 창(짧은 사건)과 여러 주기에 걸친 창(표류)을 병행한다.
  - 리퍼 컨테이너 moments 기반 비지도 고장 탐지와 time-to-failure(IEEE CCTA 2018), Wronski & Jonsson(IIR 2013)은 synthetic_methods.md Q2에 있다.
  - Lorenc et al.: '느린 냉각' 상태가 전체의 10.5%, 교란의 35.7%였다. ANN은 느린 냉각·냉각 중 이상·'최저 도달 온도가 요구보다 높음'을 90% 넘게 맞혔다.
  - 단, Lorenc의 라벨은 저자의 수학적 규칙 모델이 만든 상태이고 ANN은 그 상태를 예측한다. 즉 **규칙이 만든 라벨을 학습한 순환 구조**다. 우리 가상데이터 채점에도 같은 위험이 있다.
- **반영점** 〔추론〕
  - **사건 모델**: 성능 저하를 '온도 경사'만으로 넣지 않는다. 냉각 용량 감소 → **사이클 on 비율 증가, 주기 길어짐, 하단이 설정까지 못 내려감, 문 열림 후 회복 τ 증가**로 넣는다(Kuznar b2·c). 그래야 '범위 안 조기 신호'가 물리적으로 의미를 가진다.
  - **리드타임 정의**: L = (반사실 중대 이탈 시각) − (첫 알림 시각). 범위 안에서 울린 알림도 L > 0이면 조기 탐지로 인정한다. 발병 시각 대비 탐지 지연(첫 알림 − 저하 시작)도 함께 낸다. 저하 속도(용량 감소율)별 곡선으로 보고한다.
  - **기준선**: CUSUM 같은 단순 변화점 방법을 one-liner와 함께 기준선에 넣는 것을 권한다(사이클 평균·하단의 누적합). 단, 이번 조사에서 CUSUM 원문은 확인하지 않았다.

### P5. 예냉 부족

- **관련 연구**
  - Lorenc et al. 2021 〔원문 확인〕
    - '준비 과정 시작 때 쿨박스가 너무 뜨거웠거나 냉각 시간이 짧았던' 문제가 분석 기간 **4,740건**이었다.
    - '준비 안 된(뜨거운) 쿨박스 사용' 상태는 전체의 2.5%, 교란의 8.6%였다.
    - ANN 예측 정확도가 이 상태에서만 **49%**로 다른 상태(90% 이상)보다 크게 낮았다. 출발 시점 정보가 부족하면 예측이 어렵다는 사례다.
  - Thermo King 적재 지침 〔검색요약〕 [Thermo King loading procedure](https://www.emea-user-manuals.thermoking.com/etech-emea-public/thermoking-emea/Minneapolis%20-%20Vehicle%20Powered%20Truck/Literature/Operation%20or%20Owners/0005650784.xml/$/0005642603): 운송 냉동기는 적재 온도를 '유지'하도록 설계됐고 화물 온도를 끌어내리도록 설계되지 않았으므로 화물을 예냉하라.
  - 국내 예냉 미흡 출발 사례와 파라미터 추정은 reefer_physics.md Q6에 있다.
- **반영점** 〔추론〕
  - **출발 온도를 실 경험분포로**(0절 #3). 진단의 1순위 단서를 없애면서 동시에 P5 사건의 사실성도 올라간다.
  - **채점**: '출발 후 첫 알림까지 시간'과 '출발 직후 유예 규칙(현행 엔진의 grace)'의 상충을 따로 표로 낸다. 실데이터 냉동의 10%가 +6.5℃ 이상에서 출발한다는 진단값은 이 문제가 실데이터에서 직접 관측 가능하다는 뜻이다. 따라서 P5는 [B]가 아니라 **[A] 실데이터 등급으로 보고할 수 있는 몇 안 되는 원인**이다.

### P6. 하한 이탈(냉장 과냉) 놓침

- **관련 연구**
  - 동결 장해 〔검색요약〕 [GCCA Freezing Injury](https://www.gcca.org/system/files/FreezingInjury_0_0.pdf); [USDA 1957 Freezing points report](https://ageconsearch.umn.edu/record/310551/files/mrr196.pdf)
    - 동결 장해는 품목의 어는점 아래에서 생기고, 보통 25–30°F(약 −3.9~−1.1℃) 범위다.
    - 가장 민감한 품목은 한 번의 가벼운 동결로도 손상된다.
    - 1957 USDA 보고서는 대부분의 과일이 27–30°F, 채소가 29–31°F에서 언다고 적는다.
  - Lorenc et al.: '냉매 과다 → 요구보다 낮은 온도'를 회사 보고 문제로 든다.
  - Kuznar et al.: 규칙 `T > Thigh or T < Tlow`로 하한도 상한과 대칭으로 잡는다.
  - 2칸 차량 칸막이 누설 등 과냉 원인은 reefer_physics.md Q6에 있다.
- **반영점** 〔추론〕
  - **비대칭 손실**: 하한 이탈은 '한 번의 가벼운 동결'로 손상될 수 있으므로, 상한처럼 지속시간·누적 노출로 판정하면 놓칠 수 있다. 결정기록의 v3 '하한 −1℃ 아래'는 이 문헌 범위(−1.1℃ 이하에서 동결 시작)와 대체로 맞는다.
  - **채점**: 상한·하한 포착률을 **따로** 보고한다. 하한 사건의 리드타임 대신 '하한 이탈 후 첫 알림까지 분'을 쓴다.
  - **사건 모델**: 과냉은 냉동칸 문 개방·냉동기 강운전 직후의 간헐 사건과 설정 오류형 상시 사건으로 나눠 넣는다(V2에서 실 하한 이탈 길이 분포와 비교).

### P7. 설정 문제 4종

- **관련 연구**
  - Drew et al. 2014 〔원문 확인〕: 위양성의 큰 원인이 **개별 환자에 맞게 조정되지 않은 기본 설정**이었다. 반복 경보가 나면 설정 조정을 제안하는 프롬프트를 권고했다.
  - Kuznar et al.: (b1) 평균 온도 변화가 소프트웨어·하드웨어 문제로 인한 설정 표류를 뜻할 수 있다.
  - 경보 표준의 stale(24시간 이상 지속 경보) 개념은 academic_alert_loss.md Q2에 있다.
- **반영점** 〔추론〕
  - 실데이터에 이미 설정 문제 4유형 1,326개 채널이 있다(결정기록 2026-11-24). 따라서 P7은 가상 주입 없이 **실데이터 [A]로 채점 가능**하다. 가상은 '운행 중간에 설정이 바뀌는' 변형처럼 실데이터에 드문 형태에만 쓴다.
  - **채점**: "운행당 알림 1회로 끝났는가"(Drew의 '시작·종료만 알림' 권고와 같은 구조)와 "설정 문제 알림 뒤 실제 상승이 묻혔는가"(E5 차단 문제)를 지표로 둔다.

### P8. 평탄·조작 값과 데이터 공백

- **관련 연구**
  - Sharma, Golubchik, Govindan, *ACM TOSN* 2010 〔원문 확인〕 [PDF](https://qed.usc.edu/papers/SharmaGG10.pdf)
    - 센서 데이터 결함 세 모델을 정의한다.
      - **CONSTANT**: 많은 연속 표본이 상수이고, 그 값이 정상보다 매우 높거나 낮으며 물리 현상과 상관없음.
      - **SHORT**: 연속 두 점 사이의 급변.
      - **NOISE**: 여러 연속 표본의 분산 증가.
    - 검출 방법을 규칙·추정·시계열·학습 4류로 비교했다. 시계열 방법은 SHORT에는 강하지만 위양성이 많다. 저전압 배터리는 온도 센서에서 NOISE와 CONSTANT를 함께 만들었다.
  - Al-Marzouki et al., *BMJ* 2005 〔검색요약〕 [PMC1181252](https://pmc.ncbi.nlm.nih.gov/articles/PMC1181252); [LSHTM PDF](https://lshtm-eprints-repo-prod.lshtm-eprints.cdl.cosector.com/13500/1/267.full.pdf)
    - 조작 의심 임상시험에서 기저 변수 22개 중 **분산이 16개에서, 끝자리 분포가 14개에서** 대조군과 유의하게 달랐다.
    - 조작 데이터는 크고 명백한 불일치를 피하는 경향이 있어 미묘한 통계 서명(분산, 끝자리 선호)이 필요하다고 적는다.
  - 기록계 변조 방지 〔검색요약〕 [Analog Devices Thermochron White Paper 7](https://www.analog.com/en/resources/technical-articles/white-paper-7-thermochronreg-mission-authentication-and-security.html)
    - 로그 메모리를 읽기 전용으로 두면, 위반을 숨기는 방법은 미션을 지우고 다시 시작하는 것뿐이다.
    - 그러면 경과시간보다 기록 수가 적어져 드러난다. 본문은 시간 초과로 직접 읽지 못했다.
  - 국내 조작 기록계 유통 사례는 reefer_physics.md Q7, 조사 A에 있다.
- **반영점** 〔추론〕
  - **사건 모델 세분**: '평탄'을 셋으로 나눈다.
    - (i) CONSTANT형: 단선 후 마지막 값 유지, 0.0℃ 고정.
    - (ii) **조작형**: 그럴듯한 수준, 작은 잡음, 사이클 톱니 소멸, 끝자리 분포 치우침, lag-1 AC가 실데이터와 다름.
    - (iii) 공백 뒤 재시작: 기록 수가 경과시간보다 적음.
    - 공백 길이·위치는 실 결측 분포에서 뽑는다.
  - **채점의 함정**: 냉동 −21℃에서 아주 안정적인 실 운행(진단 원인 1의 냉동 배경)은 '평탄'과 헷갈린다. 따라서 P8의 위양성률은 **실데이터의 정상 저분산 운행**에서 재야 한다([A]등급). 특징으로는 운행 내 분산 대비 '사이클 톱니 존재 여부'와 끝자리(0.1℃ 단위) 분포의 χ² 검정을 제안한다.

### P9. 운행 단위 판정·회피 가능 손실

- **관련 연구**
  - 비용 민감 임계 — Elkan(IJCAI 2001)의 결과를 정리한 Ling & Sheng(Encyclopedia of ML, 2008) 〔원문 확인〕 [PDF](https://www.csd.uwo.ca/~xling/papers/cost_sensitive.pdf); Elkan 서지 [IJCAI 2001](https://ijcai.org/proceedings/2001/133)
    - 맞춘 경우의 비용을 0으로 정규화하면, P(1|x) ≥ **p\* = C_FP / (C_FP + C_FN)** 일 때 양성으로 판정하는 것이 비용 최소다.
    - 확률 추정이 정확하지 않으면 학습 데이터에서 비용 최소 임계를 경험적으로 찾는 방법(Empirical Thresholding)도 있다.
  - Lorenc et al. 2021 〔원문 확인〕: 실제 화물 손실 자료가 없어 절감액을 추정할 수 없었다. 그래서 **ROI를 거꾸로 계산**했다.
    - 3년 투자비 136,000 EUR을 회수하려면 운송 주문의 0.73% 이상에서 손실을 막아야 한다.
    - 교란 비율 35.7%와 비교하면 최소 탐지 효율은 2.05%다.
  - shelf-life 모델과 반사실 손실 레시피는 academic_alert_loss.md Q3·Q4, synthetic_methods.md Q5에 있다.
- **반영점** 〔추론〕
  - **운행 판정 임계를 비용비로 표현**: '버림/조건부 수용/수용' 판정 임계를 C_FP:C_FN 비(예: 1:5, 1:20, 1:100)마다 계산해 곡선으로 보인다. 손실 단가를 모르는 상황에서 단가 하나를 가정하지 않아도 된다.
  - **역산형 보고**: "엔진이 회사 규칙 대비 운행 x%에서 손실을 막으면 손익분기"처럼 **break-even**을 headline으로 쓴다. Lorenc식이며, synthetic_methods.md Q5의 break-even Δ와 같은 계열이다.
  - **가상데이터 역할**: 반사실 궤적(개입 vs 무개입)을 만들 수 있는 것은 가상뿐이다. 따라서 P9는 [C] 시나리오 등급으로만 쓴다. 판정의 '버림' 비율 자체는 실데이터에서도 계산되므로 [A]로 함께 낸다.

### 4.10 콜드체인 이상탐지 연구에서 본 '평가 관행'의 함정 (참고)

- Harrabi et al., *Frontiers in AI* 2024(백신 냉장고 CAE) 〔원문 확인〕 [PMC11324578](https://pmc.ncbi.nlm.nih.gov/articles/PMC11324578/)
  - 데이터는 실데이터에 '모의 이상'을 섞었다고만 하고 주입 방법을 밝히지 않았다.
  - 표 2(정밀도 0.86, 재현율 0.95)와 본문(0.92, 0.90)의 수치가 다르다.
  - 임계는 학습 표본 재구성 MAE의 최댓값으로 정했다.
- Xie et al., *PLOS ONE* 2025(냉장차 3대, 1분, 차량당 노드 30개 × 센서 5종) 〔원문 확인〕 [PMC11892858](https://pmc.ncbi.nlm.nih.gov/articles/PMC11892858/)
  - 정답 라벨을 어떻게 얻었는지 불분명하다. 초록과 표의 수치가 약간 다르다.
  - 노드 5개 설정에서는 제안법 AUC 0.64가 SVM 0.74보다 낮았다.
- **시사점** 〔추론〕: 이 분야 논문 다수가 주입 방법·라벨 출처를 밝히지 않는다. 그러므로 우리 보고서가 V1~V9와 라벨 규칙을 공개하는 것 자체가 차별점이다.

---

## 5. 참고문헌 (이번 노트에서 새로 쓴 것; 상태 표기)

**검증·평가 방법**
- Lopez-Paz, D., Oquab, M. (2017). Revisiting Classifier Two-Sample Tests. ICLR. 〔원문 확인〕 https://arxiv.org/abs/1610.06545
- Alaa, A. M., van Breugel, B., Saveliev, E., van der Schaar, M. (2022). How Faithful is your Synthetic Data? Sample-level Metrics for Evaluating and Auditing Generative Models. ICML, PMLR 162. 〔원문 확인〕 https://arxiv.org/abs/2102.08921
- SDV. SDMetrics Detection (single table): LogisticDetection / SVCDetection. 〔원문 확인〕 https://docs.sdv.dev/sdmetrics/data-metrics/metrics-in-beta/detection-single-table
- van der Schaar Lab. synthcity. 〔원문 확인(README)〕 https://github.com/vanderschaarlab/synthcity
- Esteban, C., Hyland, S. L., Rätsch, G. (2017). Real-valued (Medical) Time Series Generation with Recurrent Conditional GANs. 〔초록만〕 https://arxiv.org/abs/1706.02633
- Lubba, C. H. et al. (2019). catch22: CAnonical Time-series CHaracteristics. 〔초록만〕 https://arxiv.org/abs/1901.10200 ; pycatch22 〔원문 확인(README)〕 https://github.com/DynamicsAndNeuralSystems/pycatch22
- Kapoor, S., Narayanan, A. Leakage and the Reproducibility Crisis in ML-based Science. 〔초록만〕 https://arxiv.org/abs/2207.07048
- Gebru, T. et al. (2021). Datasheets for Datasets. CACM. 〔초록만〕 https://arxiv.org/abs/1803.09010

**생성 방법**
- Bergmeir, C., Hyndman, R. J., Benítez, J. M. (2016). Bagging exponential smoothing methods using STL decomposition and Box–Cox transformation. IJF 32(2):303–312. 〔검색요약〕 https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:2:p:303-312
- arch: optimal_block_length (Politis & White 2004; Patton, Politis & White 2009). 〔원문 확인(문서)〕 https://arch.readthedocs.io/en/latest/bootstrap/generated/arch.bootstrap.optimal_block_length.html
- Kang, Y., Hyndman, R. J., Li, F. GRATIS: GeneRAting TIme Series with diverse and controllable characteristics. 〔초록만〕 https://arxiv.org/abs/1903.02787
- Yuan, X., Qiao, Y. (2024). Diffusion-TS: Interpretable Diffusion for General Time Series Generation. ICLR. 〔초록만〕 https://proceedings.iclr.cc/paper_files/paper/2024/hash/b5b66077d016c037576cc56a82f97f66-Abstract-Conference.html
- Tashiro, Y., Song, J., Song, Y., Ermon, S. (2021). CSDI. NeurIPS. 〔초록만〕 https://arxiv.org/abs/2107.03502
- Mou, X. et al. CAPMix: Robust Time Series Anomaly Detection Based on Abnormal Assumptions with Dual-Space Mixup. 〔원문 확인〕 https://arxiv.org/html/2509.06419v1
- Liu, Q., Paparrizos, J. (2024). The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD). NeurIPS D&B. 〔검색요약〕 https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf
- Sarfraz, M. S. et al. (2024). Position: Quo Vadis, Unsupervised Time Series Anomaly Detection? ICML, PMLR 235. 〔검색요약〕 https://proceedings.mlr.press/v235/sarfraz24a.html
- PaAno (arXiv 2602.01359): TSB-AD 라벨 비일관성 언급. 〔검색요약〕 https://arxiv.org/pdf/2602.01359
- Jacob, V. et al. Exathlon: A Benchmark for Explainable Anomaly Detection over Time Series. 〔초록만〕 https://arxiv.org/abs/2010.05073

**도메인**
- Drew, B. J. et al. (2014). Insights into the Problem of Alarm Fatigue with Physiologic Monitor Devices. PLOS ONE 9(10):e110274. 〔원문 확인〕 https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0110274
- SpO₂ 경보 지연·설정 연구(BMC Nursing 2016; AAMI 2011; NICU). 〔검색요약〕 https://pmc.ncbi.nlm.nih.gov/articles/PMC4891882 ; https://www.aami.org/docs/default-source/foundation/alarms/bit/2011horizons_evidence_based.pdf ; https://pubmed.ncbi.nlm.nih.gov/27834782/
- Kuznar, D., Piltaver, R., Gradišek, A., Gams, M., Luštrek, M. (2017). An intelligent system to monitor refrigeration devices. Expert Systems, DOI 10.1111/exsy.12199. 〔원문 확인〕 https://dis.ijs.si/mitjal/documents/Kuznar-An_intelligent_system_to_monitor_refrigeration_devices-ES-17.pdf
- IBM. US10935309B2 Predictive maintenance of refrigeration cases. 〔원문 확인(Google Patents)〕 https://patents.google.com/patent/US10935309
- Sharma, A. B., Golubchik, L., Govindan, R. (2010). Sensor faults: Detection methods and prevalence in real-world datasets. ACM TOSN. 〔원문 확인〕 https://qed.usc.edu/papers/SharmaGG10.pdf
- Lorenc, A., Czuba, M., Szarata, J. (2021). Big data analytics and anomaly prediction in the cold chain to supply chain resilience. FME Transactions 49(2):315–326. 〔원문 확인〕 https://simlab.mas.bg.ac.rs/_media/istrazivanje/fme/vol49/2/6_a_lorenc_et_al.pdf
- Harrabi, M. et al. (2024). Real-time temperature anomaly detection in vaccine refrigeration systems using deep learning on a resource-constrained microcontroller. Front. AI 7:1429602. 〔원문 확인〕 https://pmc.ncbi.nlm.nih.gov/articles/PMC11324578/
- Xie, Z. et al. (2025). An anomaly detection scheme for data stream in cold chain logistics. PLOS ONE 20(3):e0315322. 〔원문 확인(일부)〕 https://pmc.ncbi.nlm.nih.gov/articles/PMC11892858/
- Ling, C. X., Sheng, V. S. (2008). Cost-Sensitive Learning and the Class Imbalance Problem (Elkan 2001 정리). 〔원문 확인〕 https://www.csd.uwo.ca/~xling/papers/cost_sensitive.pdf ; Elkan (2001) IJCAI 〔서지만〕 https://ijcai.org/proceedings/2001/133
- Al-Marzouki, S., Evans, S., Marshall, T., Roberts, I. (2005). Are these data real? BMJ 331:267–270. 〔검색요약〕 https://pmc.ncbi.nlm.nih.gov/articles/PMC1181252
- Analog Devices. Thermochron White Paper 7: Mission Authentication and Security. 〔검색요약〕 https://www.analog.com/en/resources/technical-articles/white-paper-7-thermochronreg-mission-authentication-and-security.html
- GCCA Commodity Storage Manual: Freezing Injury; USDA (1957) Freezing Points of Fruits, Vegetables and Florist Stocks. 〔검색요약〕 https://www.gcca.org/system/files/FreezingInjury_0_0.pdf ; https://ageconsearch.umn.edu/record/310551/files/mrr196.pdf
- Thermo King, Loading Procedure. 〔검색요약〕 https://www.emea-user-manuals.thermoking.com/etech-emea-public/thermoking-emea/Minneapolis%20-%20Vehicle%20Powered%20Truck/Literature/Operation%20or%20Owners/0005650784.xml/$/0005642603

### 이번 조사의 빈칸
- 시계열 semi-synthetic(실 배경 + 주입)에 C2ST·α-precision을 적용하면서 배경 공유(비독립)를 다룬 문헌은 찾지 못했다. 묶음 분할과 permutation은 일반 원칙에 따른 제안이다.
- 다음 문헌은 원문을 확인하지 못했다: Bergmeir 2016의 블록 길이 선택 세부, Elkan 원문(정리 문헌으로 대체), Thermochron 본문, SpO₂ 지연 연구 원문.
- '온도만으로 제상·문 열림을 구별해 정확도를 보고한' 동료심사 논문은 이번에도 찾지 못했다(IBM 특허는 제상 플래그·일정도 씀). academic_alert_loss.md Q1의 빈칸과 같다.
- 통과 기준 숫자(0.65/0.75, 0.8–1.25 등)는 문헌값이 아니다. 실-실 기준선의 부트스트랩 분포(예: 실 A/B 분할 50회의 AUC 95번째 백분위)로 다시 정하는 것을 권한다.
