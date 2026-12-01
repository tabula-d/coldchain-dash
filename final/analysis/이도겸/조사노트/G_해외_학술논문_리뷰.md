# G. 해외 동료심사 학술논문 체계적 리뷰 — 냉장·냉동 탑차 온도 감시·경보·손실 산정 (위밋 콜드아이, 2026-11-27)

> **범위.** 1분 간격 공기온도(차량당 프로브 1~2개)와 채널별 허용 최소·최대만 있는 조건에서 (a) 2단계 경보 엔진, (b) 품목별 손실 시나리오, (c) 물리 + 실 배경 가상데이터를 만들 때 근거로 쓸 **해외 동료심사 논문**을 문제 P1~P9별로 정리했다.
>
> **방법.** OpenAlex 검색 API(질의 약 60개, 질의당 15건), Semantic Scholar Graph API(검색·batch), Crossref 서지 검색으로 후보를 모았다. 웹검색과 공개 원문(저자 사본·OA PDF)으로 초록과 숫자를 확인했다. 리뷰 논문(Ndraha 2018, Loisel 2021, Jedermann 2014 특집호 서문)의 인용을 따라 눈덩이식으로 넓혔다. OpenAlex 무료 일일 한도에 걸려 후반 검색은 Crossref와 S2로 대신했다.
>
> **표기.**
> - 인용 수: 별도 표시가 없으면 OpenAlex 2026-11 값이다. S2 = Semantic Scholar, CR = Crossref 값이다. 출처마다 수치가 다르므로 크기만 보는 용도로 쓴다.
> - 확인 수준:
>   - 〔원문〕 본문을 직접 읽음
>   - 〔원문 일부〕 저자 사본의 초록·일부 절만 읽음
>   - 〔초록〕 API·출판사 초록만 읽음
>   - 〔서지〕 서지 정보만 확인함(내용은 제목 수준)
>   - 〔미확인〕 확인하지 못함
> - 〔추론〕은 문헌에 없는 이 팀의 제안이다.
>
> **중복 회피.** 아래 문헌은 기존 노트에 이미 있어 이름만 참조한다. 본문에서 다시 요약하지 않는다.
> - `A_물리_실측_데이터셋.md`: ORNL 데이터셋, 리퍼선 제상 JMSE 2026, 해상 컨테이너 고장 조사 NTPE 2018 등
> - `B_검증법_생성법_관련연구.md`: Kuznar 2017, Lorenc 2021, Drew 2014, Harrabi 2024, Xie 2025, Sharma 2010, C2ST·α-precision·TSB-AD·Exathlon 등
> - `위밋 콜드아이 과제 통합 심층 조사\academic_alert_loss.md`: Gillespie 2023, Tsaloumi 2022, Koutsoumanis 2006, Bruckner 2013, Mercier 2017, Giannakourou & Taoukis 2018 메타분석, ISA-18.2/EEMUA 191 수치, Scientific Data 2021 FDD 데이터셋 등
>
> 적재 위치·하역(E)과 배송 모델 유형(F)은 다른 조사자가 맡았으므로, 여기서는 학술 논문만 짧게 넣었다.

---

## 0. 한눈에 — 가장 쓸모 있는 10편

| 순위 | 논문 | 왜 쓸모 있나 (우리 과제에 바로 들어가는 것) | P# |
|---|---|---|---|
| 1 | **Loisel et al. 2021**, *Trends Food Sci Technol* 112:391–399 〔원문〕 | 콜드체인 '단절(break)'의 정의를 수식으로 제시한다. f(제품온도)의 구간 평균 > 임계, 운송 단위에서는 'n개 품목 중 s% 이상'으로 정의한다. 원인 라벨 질문(시작·끝·원인이 문 열림·고장·상하차 중 무엇인가)을 명시한다. **'물리 기반 간이(zonal) 모델로 시나리오를 대량 생성해 ML 학습 데이터로 쓰라'**고 권고한다. 또 "ML이 온도 예측에는 쓰였지만 단절 **탐지**에는 아직 쓰이지 않았다"고 정리한다. 우리 생성기·라벨 설계와 '학계 공백' 주장을 그대로 뒷받침한다. | P1·P8·P9·§11 |
| 2 | **Giliberto, Paradiso & Wozabal 2026**, *Transportation Science* 〔초록〕 | 배송 탑차의 **확률적 문 열림 시간**과 **팔레트마다 다른 초기 제품온도**를 불확실성으로 모델링한다. 실데이터로 실험했다. 확률 정책이 결정론 정책보다 평균 35% 좋고, 위반 시간이 같을 때 연료를 최대 40% 덜 쓴다. **"팔레트 수준 열 상태가 가장 결정적인 정보"**라는 결과는 P5(예냉) 경보의 근거가 된다. | P1·P5·F |
| 3 | **Fallmann, Poks & Kozek 2022a·b**, *Applied Thermal Engineering* 119719 / 118147 〔초록〕 | 라스트마일 **소형 냉장 탑차 적재함**을 저차 lumped 하이브리드 오토마톤으로 모델링했다. 문 열림, 벽 열용량, 냉각기 on/off를 명시하고, 실측 18.4 h로 적합도 86.2%를 얻었다. 동반 논문은 칼만필터·gray-box로 실제 공기온도를 83% 이상 맞췄다. 우리 생성기의 물리 코어와 '유닛 센서 ≠ 적재함 공기온도' 근거로 쓴다. | P1·P2·§10·§11 |
| 4 | **Verreydt et al. 2024**, *Food Control* 160:110672 〔초록〕 | 상용 트레일러에 센서 108개를 넣고 30회 운송을 추가 측정했다. 24 h 예냉 후에도 일부 과실이 설정 4–6 °C에 못 미쳤다(**예냉 부족**). 중앙부는 >10 °C로 재가열됐다. 운송 간 평균 IQR은 1.5 °C, 운송 간 평균 차이는 최대 9 °C였다. 상용 운송은 보통 **뒤쪽 공기온도 하나만** 잰다. P5와 운행 간 이질성의 수치 근거다. | P5·§10·§11 |
| 5 | **Abhiraman et al. 2022**, *Int J Refrigeration* 〔초록〕 | 백신 냉장고 고장 탐지 CNN을 **열역학 모델로 합성한 데이터만으로** 학습했다. 모델을 실제 냉각 시스템에 보정하면 시스템별 고장을 식별할 수 있다고 보였다. '물리 생성 → 실 보정 → 고장 분류'의 직접 선례다. | P2·P6·§11 |
| 6 | **Wang, Yang, Chen & Shah 2015**, *IEEE T-ASE* (인용 320) 〔초록〕 | 경보 과부하의 4대 원인을 정리했다: ① 잡음에 의한 **채터링**, ② **잘못 설정된 경보 변수**, ③ 관련 변수와 분리된 경보 설계, ④ 물리 연결을 따른 이상 전파. P1(채터링·오경보)과 P4(설정 문제)를 학계 용어로 묶는 틀이다. | P1·P4 |
| 7 | **Hanson et al. 2017**, *Vaccine* 35:2127 (인용 215) 〔초록〕 | 연구 45편을 종합해 '권장보다 **너무 차가운**' 노출이 흔함을 보였다. 운송 구간에서 고소득국 연구의 38%, 저소득국 연구의 19.3%에서 관측됐다. 냉장 하한 이탈(P3)이 '드문 예외'가 아님을 보여 주는 가장 큰 근거다. | P3 |
| 8 | **Herron et al. 2022**, *Front. Sustain. Food Syst.* 6:1018807 〔초록〕 | LTL(다수 정차) 문 개폐를 4 °C 2 h ↔ 23 °C 2 h 반복으로 모사했다(닭가슴살 팔레트). 유통기한이 2.25일(APC) 줄었고, 층별로 >4 °C 도달 위험이 95%/43%/27%/75%였다. **>4 °C 8 h 노출 시 손실 위험 43.8%**였다. 다중 하차 손실 시나리오의 숫자 앵커다. | P9·F·§10 |
| 9 | **Zou et al. 2023**, *J Food Eng* 111518 (인용 47) 〔초록〕 | 다온도 배송차에서 공기온도 + 외기·초기 제품온도·문 상태·상하차 시각으로 **제품온도를 추정**했다. 규칙 기반 대비 RMSE가 냉장 77%, 냉동 79% 줄었다. '가상 제품온도'의 입력 목록과, 우리 데이터에 없는 입력의 정보가치를 보여 준다. | P8·P9·§10 |
| 10 | **Jedermann, Ruiz-Garcia & Lang 2009**, *Comput Electron Agric* (인용 308) + **Jedermann et al. 2019** 장(章) 〔초록 / 장 원문〕 | 독일 도매 칸막이 트럭 15회 운송에서 같은 칸 안의 온도차를 관측하고 최소 센서 수를 추정했다. 후속 장(章)은 냉동칸 공기온도가 −30.4~−22.4 °C로 갈린다고 적었다. 2~12년 된 리퍼 컨테이너는 설정보다 평균 2.5~4.9 °C 높았고 가장 오래된 것이 가장 높았다. **센서 0.5 °C 오차는 대구 유통기한 0.7일(8%) 차이**로 이어진다(Jevinger 2014 재인용). §10, P6, P7에 쓴다. | §10·P6·P7 |

차점: Kim et al. 2022(AAAI, point-adjust 비판), Göransson et al. 2018(현장 다중 연구의 동적 유통기한), Badia-Melis et al. 2023(냉각 정지 시 4→10 °C 도달 162~506분), Kaced et al. 2019(FAR·MAR·AAD 지연타이머 설계).

---

## 1. P1 — 정상 운영(문 열림·제상)에 의한 오경보와 경보 피로

### 1.1 논문 표

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Wang, Yang, Chen, Shah (2015) | An Overview of Industrial Alarm Systems: Main Causes for Alarm Overloading, Research Status, and Open Problems | IEEE Trans. Autom. Sci. Eng. | 10.1109/TASE.2015.2464234 | 320 | 리뷰 + 대형 화력발전소 사례 | 과부하 4대 원인(채터링, 설정 오류, 고립 설계, 전파), 경보 수명주기 연구문제 8개 | 엔진 문서에서 오경보 원인을 이 4분류로 매핑한다(문 열림 스파이크 = 채터링·일시 교란, 설정 문제 = 'incorrectly configured', 2채널 동시 상승 = 전파). | 초록 |
| Kaced, Kouadri, Baiche (2019) | Designing alarm system using modified generalized delay-timer | J. Loss Prev. Process Ind. | 10.1016/j.jlp.2019.04.010 | 29 | 일반화 지연타이머(n 중 m 표본) + 추가 설정점, 시뮬 + 산업 사례 | FAR(오경보율)·MAR(누락률)·AAD(평균 경보 지연) 3지표로 설계를 최적화 | **평가 지표 이름을 이 셋으로 통일**한다. 1차(운전자)·2차(관리자) 경보마다 FAR/MAR/AAD를 따로 보고한다. | 초록 |
| Xu et al. (2018) | A multi-setpoint delay-timer alarming strategy for industrial alarm monitoring | J. Loss Prev. Process Ind. | 10.1016/j.jlp.2018.02.004 | 31 (S2) | 다중 설정점 + 지연타이머, 시뮬 + 산업 사례 | 설정점 수를 늘리면 FAR·MAR·AAD 사이 균형을 개선 | 2단계 경보를 '설정점 2개 + 지연 2개'로 형식화한다(예: 상한 + 0 °C·m₁분 → 1차, 상한 + Δ 또는 m₂분 → 2차). | 초록 |
| (IFAC 2015) | Design and Analysis of Improved Alarm Delay-Timers | IFAC-PapersOnLine | 10.1016/j.ifacol.2015.09.045 | 22 (S2) | 마르코프 체인으로 지연타이머 성능 해석 | 지연타이머는 FAR·MAR을 줄이지만 응답이 늦어진다. 일부 상태를 건너뛰는 개선안 제시 | 지연 sweep 곡선(B노트 '지연–놓침 곡선')의 이론 근거. 1분 표본에서 마르코프 해석으로 FAR/MAR을 닫힌 꼴로 계산할 수 있다 〔추론〕. | 초록 |
| Aslansefat et al. (2020) | Performance evaluation and design for variable threshold alarm systems through semi-Markov process | ISA Transactions | 10.1016/j.isatra.2019.08.015 | 42 | 가변 임계, semi-Markov, GA 최적화 | 비정규 분포 측정에서도 AAD·MAR·FAR 평가 가능 | '상황별 가변 임계'(예: 문 열림 직후 몇 분간 임계 완화)를 정식 설계 대상으로 삼는 근거. | 초록 |
| Dörgő, Tandari, Szabó, Palazoğlu (2021) | Quality vs. quantity of alarm messages — How to measure the performance of an alarm system | Chem. Eng. Res. Des. | 10.1016/j.cherd.2021.06.022 | 20 | 지표 7범주 정리, 알킬화 공정 합리화 전후 비교 | 표준은 '양'(부하) 지표에 치우쳐 있어 **과도한 경보 감축 위험**이 있다. 질적 평가(운영자 조치)가 필요하다 | "알림 수만 줄였다"는 주장을 피하고 **조치 가능 비율(actionable %)**을 함께 보고한다. | 초록 |
| Shanmugham et al. (2018) | Alarm-Related Workload in Default and Modified Alarm Settings … | JMIR Human Factors | 10.2196/11704 | 36 | 시뮬레이터 30명, 기본 설정 대 조정 설정, NASA-TLX | 설정 조정이 작업부하·응답률과 관련됨(정량은 초록 범위 밖) | 관리자 2차 경보의 '부하' 근거로 쓴다. P4와 연결. | 초록 |
| Rai, Sun, Tassou (2019) | Numerical investigation of the protective mechanisms of air curtain in a refrigerated truck during door openings | Energy Procedia | 10.1016/j.egypro.2019.02.084 | 32 | CFD, 에어커튼 유무 | 배송 트럭 문 개방 침입열은 전체 냉동부하의 **약 34%**(문헌값 인용). 아래로 찬 공기가 빠지고 위로 더운 공기가 들어오는 구조 | 문 열림 사건 강도의 물리 근거. 프로브 높이에 따라 반응이 다르다(상부 프로브가 더 크게 반응) 〔추론〕. | 초록 |
| Lafaye de Micheaux, Ducoulombier, Moureh 외 (2015) | Experimental and numerical investigation of the infiltration heat load during the opening of a refrigerated truck body | Int. J. Refrigeration 54:170–189 | 10.1016/j.ijrefrig.2015.02.009 | 71 (CR) | 실험 + CFD, 개구비·온도차 변화 | 침입은 두 단계다: ① 밀도차 유동이 만든 큰 열부하 피크, ② 이후 내벽을 따른 자연대류(적재함 온도가 올라 감쇠) | 문 열림 사건 파형을 '빠른 상승 + 지수 감쇠 2단'으로 넣는 근거. 피크 크기는 외기–내기 온도차에 비례하게 둔다. | 서지 + IIR 요약 |
| Jeong et al. (2022) | Numerical analysis of the thermoaeraulic behavior of air during the opening of the door of a refrigerated truck trailer equipped with cold plates | Appl. Therm. Eng. | 10.1016/j.applthermaleng.2022.118057 | 24 | 3D/2D CFD(Lafaye de Micheaux 2015로 검증), 공정판(eutectic) 냉동 트레일러 | **화물이 있으면** 재순환 영역이 사라져 외기 침입이 제한된다. 판 위치에 따라 평균온도가 다르다 | 적재율에 따라 문 열림 반응 크기가 달라야 한다(빈 차일수록 큼). 생성기 파라미터로 '적재율' 축을 둔다 〔추론〕. | 초록 |
| Ben Taher et al. (2021) | Thermal performance investigation of door opening and closing processes in a refrigerated truck equipped with different phase change materials | J. Energy Storage | 10.1016/j.est.2021.103097 | 64 | 수치 해석(PCM) | 초록 미확보 | 문 열림·닫힘 회복 동특성 참고문헌으로만. | 서지 |
| Maldonado et al. (2018) | Control strategies for defrost and evaporator fans operation in walk-in freezers | Int. J. Refrigeration | 10.1016/j.ijrefrig.2018.05.025 | 21 | 워크인 냉동고 실험 | 착상량에 따라 제상을 필요할 때만 실행하는 제어가 에너지 성능을 개선 | 제상 = '주기적 또는 수요형' 두 모드. 생성기에서 제상 간격을 고정 주기와 착상 의존형 혼합으로 둔다 〔추론〕. | 초록 |
| Badri et al. (2021) | Review on frosting, defrosting and frost management techniques in industrial food freezers | Renew. Sustain. Energy Rev. | 10.1016/j.rser.2021.111545 | 51 | 리뷰 | 초록 미확보 | 제상 방식 분류의 배경 문헌으로만. | 서지 |

### 1.2 정리
- **학계에서 '문 열림·제상 오경보'를 냉장 탑차 데이터로 정량화한 논문은 찾지 못했다.** 오경보 이론(지연타이머, 가변 임계, FAR/MAR/AAD)은 공정산업 문헌에 성숙해 있다. 문 열림의 물리(침입열 34%, 2단 동특성, 적재율 효과)는 CFD·실험 문헌에 있다. 두 축을 잇는 것이 우리 과제의 몫이다.
- **엔진 반영** 〔추론〕
  - 경보 규칙을 'm-of-n 지연 + 이중 설정점'으로 형식화한다(Kaced 2019; Xu 2018).
  - 지연을 바꿀 때마다 FAR·MAR·AAD 세 지표를 그린다.
  - 문 열림 직후 k분은 '회복 기울기 확인' 상태로 두는 가변 임계를 쓴다(Aslansefat 2020).
- **발표 근거**: "공정산업의 표준 지표(FAR·MAR·AAD)를 냉장 탑차에 처음 옮겨 적용했다"는 문장은 Wang 2015와 Kaced 2019를 함께 인용하면 방어할 수 있다.

---

## 2. P2 — 냉동기 정지·고장·냉각 저하의 조기 탐지(이탈 전)

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Vukšić, Ćelić, Ogrizović, Perić Hadžić (2026) | Early Anomaly Detection in Maritime Refrigerated Containers Using a Hybrid Digital Twin and Deep Learning Framework | Applied Sciences 16(4):1887 | 10.3390/app16041887 | 2 | 경량 물리 디지털트윈 잔차 + 정상만으로 학습한 conv-AE. **보정 시뮬레이터 + 점진·급변 고장 주입**으로 평가 | 임계값 경보보다 이른 탐지. 짧은 과도를 '보수적 지속 게이트(persistence gating)'로 억제 | 우리 설계(물리 잔차 + 지속 게이트)와 구조가 거의 같다. 고장을 '점진형/급변형' 두 축으로 주입하고 평가를 나누는 방식을 그대로 따른다. | 초록 |
| Fallmann, Poks, Kozek (2022a) | Control-oriented hybrid model of a small-scale refrigerated truck chamber | Appl. Therm. Eng. | 10.1016/j.applthermaleng.2022.119719 | 22 | 1원리 lumped, 이산 하이브리드 오토마톤, 문 열림·벽 열용량·2차 축냉 루프 포함, 실측 18.4 h | 검증 적합도: 주요 온도 86.2%, 전력 88.7%. 저자들이 soft-sensor·**고장 탐지**에 쓸 수 있다고 명시 | 생성기 물리 코어(벽 열용량 노드 포함 2~3 노드). 잔차 = 실측 − 모델 예측으로 '냉각 저하'를 본다. | 초록 |
| Fallmann, Poks, Kozek (2022b) | Hybrid model-based online estimation of air temperature in mobile small-scale cooling chambers | Appl. Therm. Eng. | 10.1016/j.applthermaleng.2022.118147 | 8 | 칼만필터(lumped) 대 gray-box 역모델, 실측 14 h | 유닛 내장 센서는 팬 on/off·문 상태에 따라 실제 공기온도와 크게 다르다. 두 추정기 모두 적합도 > 83% | 우리 BLE 프로브는 적재함 안 → 유닛 센서 문제는 작지만 **프로브 위치에 따른 편차**를 생성기 잡음 모델에 반영한다. (academic_alert_loss.md Q1에 짧게 언급, 여기서는 수치만 보충.) | 초록 |
| Badia-Melis et al. (2023) | Evaluation of Pallet Covers Performance for Produce Protection in Cold Chain Logistics for Chard, Cucumbers and Carrots | Foods 12(15):2961 | 10.3390/foods12152961 | 2 (S2) | **냉동기 고장 모사** 실험, 덮개 3종 대 무덮개, 채소 3종 | 제품온도 **4 → 10 °C 도달 시간: 무덮개 162~211분, 덮개 214~506분** | '이탈까지 남은 시간' 추정의 **현실 범위 앵커**(냉장 채소, 냉동기 정지 시 시간 단위). 생성기 정지 사건의 상승 시상수 검증에 쓴다. | 초록 |
| Ferraz, Cato, Fox, Rawlins (2024) | Temperature Excursions in Cold Chain Management — Assessing the Accuracy of Refrigerator Temperature Probes | Hospital Pharmacy | 10.1177/00185787241282245 | 6 | 의약품 냉장고 정전 모사, 고정 프로브 대 선반·상자 안 로거 | >8 °C 도달: 프로브 **12.5분** 대 로거 23–26분. 복귀: 프로브 17.5분 대 로거 70.5–89분 | **공기 프로브는 제품보다 빨리 이탈하고 빨리 복귀한다** → 공기 기준 경보는 이탈은 과대, 복귀 판단은 과소. 가상 제품온도(1차 지연)를 쓰는 근거. | 초록 |
| Jiang, Peng, Liu, Liu (2023) | Environmental Prediction in Cold Chain Transportation of Agricultural Products Based on K-Means++ and LSTM | Processes 11(3):776 | 10.3390/pr11030776 | 21 | 다센서 융합 + LSTM, **10분 앞** 예측 | 온도 RMSE 0.5707, MAE 0.2484, R² 0.966 | 단기 예측 기준선으로 쓴다. 단, 이탈 '사건' 리드타임은 보고하지 않음 → 우리 기여점(§12). | 초록 |
| Taguta, Nturambirwe, Nyirenda (2026) | Towards IoT-Fog-ML integration for temperature break detection and prediction in fresh produce cold chains: a systematic review | Front. Artif. Intell. | 10.3389/frai.2026.1830032 | 3 | PRISMA, 레코드 830건 → 관련 14편 | 고유 데이터셋 연구 12편 중 7편(58.3%)이 기본 센서, 3편 WSN | 2026년 체계적 리뷰조차 관련 연구가 **14편**뿐 → '온도 단절 탐지·예측 연구가 적다'는 공백 근거. | 초록 |
| Loisel et al. (2021) | Cold chain break detection and analysis: Can machine learning help? | Trends Food Sci Technol 112:391–399 | 10.1016/j.tifs.2021.03.052 | 82 (S2) | 리뷰 | 단절 원인을 '냉동설비 정지, 잘못된 설정, 공기 분배 불균일'로 구분한다. Derens 2006 프랑스 현장조사에서 운송·플랫폼 제품의 약 12%가 평균온도 권장 초과(원인은 식별 불가). **"ML은 온도 예측에 쓰였지만 단절 탐지에는 쓰이지 않았다."** 예측정비식 '단절 예측'과 **시계열 조기분류(early classification)**를 제안 | 원인 분류 라벨 정의, 이탈 '예측'(P2)의 방법론 근거. | 원문 |
| Achenchabe, Bondu, Cornuéjols, Dachraoui (2021) | Early classification of time series | Machine Learning | 10.1007/s10994-021-05974-z | 23 (S2) | 오분류 비용 + 지연 비용 최적화, 비근시(non-myopic) 알고리즘 | 조기성–정확도 상충을 비용 함수로 풀고, 근시 방법보다 좋음 | **'지금 경보 대 더 기다림'**을 비용으로 정하는 틀. 2단계 경보(1차는 이르게, 2차는 확실하게)의 이론적 형식 〔추론〕. | 초록 |
| Giliberto, Paradiso, Wozabal (2026) | Stochastic Programming for Dynamic Temperature Control of Refrigerated Road Transport | Transportation Science | 10.1287/trsc.2025.0329 | 4 | 고정 경로 냉장 트럭, 고정밀 열역학 + 다단계 확률계획(SDDP), 산업 파트너 실데이터 | 결정론 벤치마크 대비 평균 35% 개선. 위반 시간 고정 시 연료 최대 40% 절감 | 문 열림 시간 분포·초기 온도 이질성을 확률변수로 넣는 생성기 설계 근거. | 초록 |

**정리.**
- 냉장 탑차에서 '이탈 전 고장 징후'를 리드타임으로 보고한 동료심사 논문은 여전히 없다. 가장 가까운 것은 해상 리퍼 하이브리드 트윈(Vukšić 2026, 시뮬 평가)과 단기 LSTM 예측(Jiang 2023)이다.
- 우리 엔진의 '이탈까지 남은 시간'은 **물리 lumped 모델(Fallmann) + 상승 시상수 앵커(Badia-Melis 2023: 4→10 °C 162~506분; Ferraz 2024: 공기 프로브 12.5분)**로 구성하는 것이 문헌상 가장 방어 가능하다.

---

## 3. P3 — 냉장 하한 이탈(동결 피해) 놓침

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Hanson, George, Sawadogo, Schreiber (2017) | Is freezing in the vaccine cold chain an ongoing issue? A literature review | Vaccine | 10.1016/j.vaccine.2016.09.070 | 215 | 문헌 45편(29편이 '너무 차가움' 평가), 운송 15편 | 보관 중 권장 미만 노출: 고소득국 33%, 저소득국 37.1%. **운송 중 노출이 관측된 연구 비율: 고소득국 38%, 저소득국 19.3%** | P3가 실제로 흔하다는 정량 근거(백신이지만 '냉장 2–8 °C 하한' 구조가 같다). 하한 경보를 상한과 **같은 우선순위**로 두자는 주장의 근거. | 초록 |
| Ndraha et al. (2018) | Time-temperature abuse in the food cold chain: Review of issues, challenges, and recommendations | Food Control 89:12–21 | 10.1016/j.foodcont.2018.01.027 | 498 | 리뷰 | 남용 보고는 선진국 콜드체인에 많다. 육·유제품·어류·과채 중심. Jedermann 2019 장은 이 리뷰가 다룬 연구들에서 **권장 초과 비율이 13.6–58%**라고 재인용 | 상한 남용의 빈도 근거. 하한(동결) 자료는 거의 다루지 않았다는 점 자체가 공백이다 〔추론, 초록 기준〕. | 초록(+재인용) |

**정리.**
- 식품 탑차에서 **동결(하한 이탈) 빈도를 로거로 잰 동료심사 연구는 찾지 못했다.** 산물별 동결점 표는 USDA·GCCA 자료로 B노트에 이미 있다.
- 백신 콜드체인 문헌(Hanson 2017)이 '하한 이탈은 상한 못지않게 흔하다'는 가장 강한 근거다. 발표에서는 "식품 분야는 하한 이탈 실태가 측정되지 않았다(공백)"와 함께 쓴다.
- 엔진 반영 〔추론〕
  - 하한 경보는 지연을 상한보다 짧게 둔다(동결은 비가역).
  - 냉장 채널이 0 °C 근처로 내려가는 '설정 과냉' 패턴을 P4와 연결해 원인 힌트로 쓴다.

---

## 4. P4 — 설정 문제(잘못된 설정점·허용 범위)가 경보를 지배

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Wang et al. (2015) | (§1 참조) | IEEE T-ASE | 10.1109/TASE.2015.2464234 | 320 | — | 과부하 원인 2번 = **잘못 설정된 경보 변수** | 설정 문제를 '경보 시스템 결함'으로 분리해 집계하는 근거. | 초록 |
| Novaes, Lima, de Carvalho, Bez (2015) | Thermal performance of refrigerated vehicles in the distribution of perishable food | Pesquisa Operacional | 10.1590/0101-7438.2015.035.02.0251 | 32 | 경로 순서에 따른 제품온도 변화(비선형), 하차 후 회복시간, **공정능력지수(PCI)** + SA | 경로 대안을 PCI 최소값 제약으로 평가 | **Cpk로 '설정 범위가 운행 실제 분포에 맞는가'를 판정**한다(Cpk < 1이면 범위가 운영 능력보다 좁다 → 설정 문제 후보) 〔추론〕. | 초록 |
| Novaes, Lima, de Carvalho, Aragão (2015) | Process capability index Cpk for monitoring the thermal performance in the distribution of refrigerated products | Production | 10.1590/0103-6513.170514 | 10 | 위와 같은 틀, 배송 경로 | Cpk로 경로의 열 성능을 감시 | 위와 같다. 운행별 Cpk 분포를 '설정 문제 탐지' 특징으로 쓴다. | 초록 |
| Skawińska & Zalewski (2022) | Economic Impact of Temperature Control during Food Transportation — A COVID-19 Perspective | Foods 11(3):467 | 10.3390/foods11030467 | 63 | 프레임워크(RFID·IoT·**SPC 관리도**) | 남용 경보뿐 아니라 공정 불안정의 원인 조사·완화에 SPC를 쓰자는 제안 | 차량별 관리도(평균·범위)로 '만성 편차 = 설정 문제'와 '일회성 사건'을 구분하는 근거. | 초록 |
| Loisel et al. (2021) | (§2 참조) | TIFS | 10.1016/j.tifs.2021.03.052 | 82 (S2) | — | 단절 원인에 '잘못된 온도 설정'을 명시 | 원인 라벨 목록에 setpoint_wrong을 넣는 학술 근거. | 원문 |
| Jedermann et al. (2019) [장(章)] | Temperature deviations during transport as cause for food losses | in Yahia (ed.), *Preventing food losses and waste…*, Burleigh Dodds | (DOI 미확인) | — | 리뷰 장 | Maersk 인용: 리퍼 클레임의 59% 이상이 '냉동기 오작동, 전원 차단 관리 미흡, **잘못된 설정점**'에서 나온다(원출처는 업계 자료 Orbcomm 2016) | 업계 수치이므로 **'업계 보고, 학술 재인용'**으로 표기해서 쓴다. | 원문(장) |

**정리.**
- 설정 오류를 데이터로 탐지하는 학술 방법은 따로 없다. 다만 Cpk·SPC(공정관리)와 경보관리 문헌의 'misconfigured alarm' 범주가 개념 틀을 준다.
- 우리 설정 문제 탐지기 〔추론〕
  - 운행 중 정상 사이클 구간의 중앙값과 IQR을 잰다.
  - 이를 허용 범위와 비교해 Cpk를 계산하고, 차량 단위로 여러 운행에 걸쳐 지속되는지 본다.
  - 이 방식은 Novaes·Skawińska를 인용해 설명할 수 있다.

---

## 5. P5 — 출발 시 예냉 부족

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Verreydt et al. (2024) | Identifying cooling heterogeneity during precooling and refrigerated trailer transport for the citrus supply chain by extensive temperature monitoring within full-scale experiments | Food Control | 10.1016/j.foodcont.2024.110672 | 14 | 그리스→스위스 상용 운송, 센서 108개 + 추가 30회 운송 뒤쪽 측정 | 24 h 실내 예냉 뒤에도 설정 4–6 °C 미달 과실 존재. 중앙부 재가열 >10 °C. 운송 간 평균 IQR 1.5 °C, 운송 간 평균 차이 최대 9 °C. 상용 운송은 보통 뒤쪽 공기온도만 잰다 | **예냉 부족 = 실제로 일어나는 사건**이라는 1차 근거. 생성기 운행 간 offset 퍼짐(IQR 1.5 °C, 최대 9 °C 차)을 검증 기준으로 쓴다. | 초록 |
| Defraeye, Verboven, Opara, Nicolaï, Cronjé (2015) | Feasibility of ambient loading of citrus fruit into refrigerated containers for cooling during marine transport | Biosystems Engineering | 10.1016/j.biosystemseng.2015.03.012 | 83 | 냉각용량 계산 + 실규모 실험 | 이론상 컨테이너는 5일 안에 냉각 가능했지만, **실제로는 그 냉각 속도에 못 미쳤다**(단계 냉각 적용) | '운송 장비로 예냉을 대신하면 느리다'의 근거. 탑차는 리퍼보다 용량 여유가 작아 더 심하다 〔추론〕. | 초록 |
| Defraeye et al. (2016) | Integral performance evaluation of the fresh-produce cold chain: A case study for ambient loading of citrus in refrigerated containers | Postharvest Biol. Technol. 112:1–13 | 10.1016/j.postharvbio.2015.09.033 | 136 | 냉각속도·품질·유통기한·방제 효과·공간 균일성·에너지 동시 측정 | 표준 ambient loading은 약 **3일에 7/8 냉각시간(SECT)** 도달. 기류 '채널링'은 냉각은 비슷하나 수분 손실이 적고 품질이 좋았다. 수평 기류는 모든 면에서 나빴다 | **7/8 냉각시간(SECT)**을 예냉 지표로 쓴다: 출발 후 (T − T_set)이 초기 차이의 1/8로 줄 때까지 걸린 시간. 공기온도 pull-down에도 같은 정의를 쓴다 〔추론〕. | 원문 일부 |
| Wu & Defraeye (2018) | Identifying heterogeneities in cooling and quality evolution for a pallet of packed fresh fruit by using virtual cold chains | Appl. Therm. Eng. | 10.1016/j.applthermaleng.2017.11.049 | 98 | CFD '가상 콜드체인', 80상자·5,120과실 | 공기 흐름 방향으로 냉각시간 차가 크다. 이질성은 예냉에서 가장 작고 저장에서 가장 크다 | '가상 콜드체인(virtual cold chain)' 용어로 우리 가상 제품온도를 설명할 수 있다. | 초록 |
| Giliberto et al. (2026) | (§2 참조) | Transp. Sci. | 10.1287/trsc.2025.0329 | 4 | — | 팔레트 수준 초기 열 상태가 가장 결정적인 정보 | 예냉 부족 경보(출발 후 첫 N분 pull-down 기울기)의 가치 근거. | 초록 |

**정리.**
- 예냉 부족은 학술적으로 '냉각 이질성·SECT' 문제로 다뤄진다.
- 우리 데이터로 가능한 지표 〔추론〕
  - (i) 출발 시점 공기온도 − 설정
  - (ii) 출발 후 pull-down의 SECT
  - (iii) 첫 문 열림 이후 회복 시상수가 평소보다 긴지(화물 열용량이 덜 식었다는 신호)
- 생성기는 B노트 권고(출발 온도를 실 '경과 0' 분포에서 뽑기)와 Verreydt의 운행 간 퍼짐을 함께 쓴다.

---

## 6. P6 — 온도만으로 하는 냉동기 예측정비

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Katipamula & Brambley (2005) | Methods for Fault Detection, Diagnostics, and Prognostics for Building Systems — A Review, Part II | HVAC&R Research (현 STBE) | 10.1080/10789669.2005.10391133 | 447 | 고전 리뷰 | HVAC&R FDD·예지 방법 분류 | 방법 분류(정량 모델 / 정성 모델 / 이력 기반)를 엔진 문서 '관련 연구' 절의 뼈대로 쓴다. | 초록 |
| Behfar, Yuill, Yu (2017) | Automated fault detection and diagnosis methods for supermarket equipment (RP-1615) | STBE | 10.1080/23744731.2017.1333352 | 35 | 리뷰 + 슈퍼마켓 현장 데이터 분석 | 냉매 누설이 흔한 문제. 다른 분야 FDD를 슈퍼마켓에 옮길 가능성 평가 | 냉매 부족 → '사이클 길어짐·하한 도달 못함' 패턴을 고장 원인 목록에 넣는 근거. | 초록 |
| Soltani, Sørensen, Leth, Bendtsen (2022) | Fault detection and diagnosis in refrigeration systems using machine learning algorithms | Int. J. Refrigeration | 10.1016/j.ijrefrig.2022.08.008 | 58 | 고충실 Simscape 모델로 고장 20종 모사, CNN/SVM/PCA-SVM/LDA 비교 | 잘 학습된 SVM이 다른 시스템 구성 데이터에서 20종을 **95%** 정확도로 분류. **성능은 학습 데이터가 운전 영역을 얼마나 덮는가에 크게 좌우** | 가상데이터는 '운전 영역 커버리지'가 핵심 → B노트 V4(β-Recall) 근거 보강. | 초록 |
| Abhiraman et al. (2022) | Fault detection for vaccine refrigeration via CNNs trained on simulated datasets | Int. J. Refrigeration | 10.1016/j.ijrefrig.2022.12.019 | 18 | 열역학 모델로 합성, 실제 시스템에 보정 | 다양한 운전 조건에서 시스템별 고장 식별 가능 | §0 참조. | 초록 |
| Mtibaa, Sessa, Guérassimoff, Alajarin (2024) | Refrigerant leak detection in industrial vapor compression refrigeration systems using machine learning | Int. J. Refrigeration | 10.1016/j.ijrefrig.2024.02.016 | 30 | **실제 운전 설비** 데이터, 정상 수액기 액위 예측 − 실측 잔차 | 실험실 데이터 중심 FDD의 한계를 지적하고 실설비 배포 결과 제시 | '정상 예측 − 실측 = 잔차' 구조를 공기온도에 적용한다(정상 사이클 예측 대비 잔차 누적). | 초록 |
| Maldonado et al. (2020) | Frost detection method on evaporator in vapour compression systems | Int. J. Refrigeration | 10.1016/j.ijrefrig.2019.10.023 | 16 | 워크인 냉동고·다중 냉장실 실험, 새 지표 TVE(thermal variation easiness) | TVE가 ΔT 방법과 일치하고 다실 시스템에도 적용 가능 | 착상 진행 = 같은 냉각 구간의 온도 하강 속도가 느려지는 것 → **사이클별 하강 기울기 추세**를 착상·성능저하 특징으로 쓴다 〔추론〕. | 초록 |
| Forbicini, Pinciroli Vago, Fraternali (2025) | Time series analysis in compressor-based machines: a survey | Neural Comput. Appl. | 10.1007/s00521-025-11065-0 | 16 | 리뷰(FD·FP·예측·변화점 탐지) | 과제 4종 분류와 공백 정리 | 변화점 탐지(CPD)를 '성능 저하 시작 시점' 추정에 쓰는 근거. | 초록 |
| Jedermann et al. (2019) [장] | (§4 참조) | — | — | — | 리퍼 2주 해상운송 측정 | 2~12년 된 리퍼가 설정 13.9 °C보다 **평균 2.5~4.9 °C 높았고**, 가장 높은 offset은 가장 오래된 컨테이너 | **장비 노화 → 설정 대비 지속 offset**. 우리 '냉각 저하' 사건을 offset의 느린 상승으로 모델링하는 근거. | 원문(장) |

**정리.**
- 냉동기 FDD 문헌은 거의 모두 **압력·전력·공급/리턴 공기** 등 다변수를 쓴다. 적재함 공기온도만 쓰는 예측정비는 공백이다.
- 공기온도만으로 볼 수 있는 저하 신호 〔추론, 각 논문의 원리를 옮김〕
  - (i) 사이클별 하강 기울기 감소(Maldonado TVE 원리)
  - (ii) 듀티 증가(사이클 주기 대비 냉각 구간 비율)
  - (iii) 설정 대비 offset 상승(Jedermann)
  - (iv) 정상 모델 잔차 누적(Mtibaa)
- 평가는 '점진형 고장 주입 + 시작 시점 대비 탐지 지연'으로 한다(Vukšić 2026, Soltani 2022).

---

## 7. P7 — 조작(평탄·offset 위조)·센서 고장

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Ni et al. (2009) | Sensor network data fault types | ACM Trans. Sensor Networks | 10.1145/1525856.1525863 | 355 (CR) | 튜토리얼, 실배포 데이터 | 센서 고장을 체계적으로 정의하고 탐지 특징 세트를 제시 | 고장 유형 분류(이상치·스파이크·stuck-at·잡음 증가·드리프트 등은 B노트 Sharma 2010과 같은 계열)를 생성기 '센서 결함' 사건 목록으로 쓴다. | 초록 |
| de Bruijn, Nguyen, Bucur, Tei (2016) | Benchmark Datasets for Fault Detection and Classification in Sensor Data | SENSORNETS 2016 | 10.5220/0005637901850195 | 42 | 실 센서 데이터(실내 온도·조도 등) + **인위 주입 고장** + 점 단위 정답 | 벤치마크의 조건 3가지: 실데이터 기반, 자연·주입 고장 포함, 모든 점에 정답·고장 유형 | 우리 가상데이터 설계 원칙과 같다(실 배경 + 주입 + 점별 라벨). 발표 인용용. | 초록 |
| Jesus, Casimiro, Oliveira (2017) | A Survey on Data Quality for Dependable Monitoring in Wireless Sensor Networks | Sensors 17(9):2010 | 10.3390/s17092010 | 77 | 리뷰 | 센서에 영향을 주는 결함과 데이터 품질 정량화 방법 정리 | BLE 수집의 결측·지연·중복을 '데이터 품질' 층으로 분리 보고하는 근거. | 초록 |
| Long, Rampazzi, Sugawara, Fu (2021) | Protecting COVID-19 Vaccine Transportation and Storage from Analog Cybersecurity Threats | Biomed. Instrum. Technol. (AAMI) | DOI 미확인 (NSF PAR purl 10295625) | — | 초저온 냉동고 온도센서에 의도적 전자기간섭(EMI) 실험 | EMI가 냉동고 온도센서를 교란할 수 있음을 실험으로 확인. 간단한 물리·관리 통제로 위험을 크게 줄일 수 있다 | '기록 위조'는 사람의 조작만이 아니라 **센서 교란으로도 생긴다**. P7 위협 모델에 넣는다. | 원문 일부 |
| Ferraz et al. (2024) | (§2 참조) | Hospital Pharmacy | 10.1177/00185787241282245 | 6 | — | 프로브 위치에 따라 이탈·복귀 시각이 크게 다르다 | '정상인데 평탄해 보이는' 기록이 프로브 위치(단열 상자 안) 때문일 수 있다 → 평탄 판정에 위치 메타데이터 필요 〔추론〕. | 초록 |
| Khumalo, Goedhals-Gerber, Cronje, Berry (2022) | Product visibility in the South African citrus cold chain: Examining the efficacy of temperature loggers | Heliyon | 10.1016/j.heliyon.2022.e12732 | 10 | 기존 수동 로거 대 셀룰러 로거 비교 | 수동 로거는 사람이 다뤄야 해서 연속 접근이 불가능하다 | 수동 회수·사후 판독 체계는 조작 기회를 만든다 → 실시간 전송의 무결성 가치 〔추론〕. | 초록 |

**정리.**
- **냉장 운송 온도 기록의 '위조(평탄·offset)' 탐지를 다룬 동료심사 논문은 찾지 못했다.** 가장 가까운 것은 다음 세 가지다.
  - 센서 고장 유형 문헌(Ni 2009; B노트의 Sharma 2010)
  - 하드웨어·EMI 보안(Long 2021)
  - 임상시험 데이터 위조 탐지(B노트의 Al-Marzouki 2005)
- 우리 엔진의 평탄·위조 탐지 특징 〔추론〕
  - (i) 1분 차분 0의 연속 길이
  - (ii) 운행 내 분산 대비 차량 평소 분산 비
  - (iii) 2채널 간 상관 붕괴(한 채널만 평탄)
  - (iv) 제상·문 열림 흔적의 장기 부재
- 위 특징은 Ni의 '특징 기반 정의' 방식을 따른다고 설명한다.

---

## 8. P8 — 평균온도 대신 시간가중 노출(MKT, TOR, 도-분)

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Loisel et al. (2021) | (§2 참조) | TIFS | 10.1016/j.tifs.2021.03.052 | 82 (S2) | — | 단절 라벨 정식화: y[t1,t2] = 1{ (1/(t2−t1))∫f(Tp)dt > 임계 }. 운송 단위 F(평균 상태)와 G(단절 품목 비율). "품목 s% 이상이면 운송 단절" | **운행 판정식을 이 형식으로 쓴다.** f = 도-분 초과(max(0, T−T_hi)), 상대 부패속도(Arrhenius·√모델) 등 선택 가능. G는 '두 채널 중 단절 채널 비율'로 축소 적용 〔추론〕. | 원문 |
| Jenkins, Cancel, Layloff (2022) | Mean kinetic temperature evaluations through simulated temperature excursions and risk assessment with oral dosage usage for health programs | BMC Public Health | 10.1186/s12889-022-12660-9 | 20 | 기본 동역학 파라미터로 MKT 시뮬레이션, 여러 이탈 시나리오 | 최대 허용온도에서 장기 보관하면 이탈 즉시 유통기한 손실. 그보다 낮게 보관했으면 더 긴 이탈도 손실 없이 흡수 | **MKT의 '이력 의존성'**: 같은 이탈도 평소 운행 온도에 따라 손실이 다르다. 손실 시나리오에서 '이탈 전 여유 예산'을 계산하는 근거. | 초록 |
| Kumar & Jha (2016) | Temperature excursion management: A novel approach of quality system in pharmaceutical industry | Saudi Pharm. J. | 10.1016/j.jsps.2016.07.001 | 89 | 1차 자료 + 문헌 | 이탈을 기록·보고·조사하는 품질시스템 제안 | 2차(관리자) 경보 후 '이탈 보고서' 양식 근거. | 초록 |
| Xu & Lu (2022) | The time-temperature tolerance theory behind thermal kinetic models for shelf-life prediction of common foods | Food Sci. Technol. (Campinas) | 10.1590/fst.32722 | 5 | TTT 이론 일반화(1차 반응·Gompertz), 포도·고등어 검증 | 두 온도 사이 **등가 환산비(ECR)**는 온도만의 함수이고 유통기한 비와 같다 → 임의 이력을 등가 등온 시간으로 누적 가능 | 운행별 '기준온도 등가 시간(분)' 지표: Σ Δt·(SL(T_ref)/SL(T_i)). 발표에서 MKT보다 설명이 쉽다 〔추론〕. | 초록 |
| Koutsoumanis & Gougouli (2015) | Use of Time Temperature Integrators in food safety management | Trends Food Sci Technol | 10.1016/j.tifs.2015.02.008 | 60 (CR) | 리뷰 | 초록 미확보 | TTI = 시간가중 노출의 물리 구현. 배경 인용만. | 서지 |
| Albrecht et al. (2019) | Implementation of Time Temperature Indicators to Improve Temperature Monitoring and Support Dynamic Shelf Life in Meat Supply Chains | J. Packag. Technol. Res. | 10.1007/s41783-019-00080-x | 69 | OnVu TTI 동역학 모델, 실험실 검증 후 독일 가금 체인 실증 | TTI 변색 기반 유통기한 예측이 미생물 유통기한과 일치. 유연 유통기한으로 폐기 감소 | '노출 누적 → 잔여 유통기한' 변환을 실체인에서 검증한 사례. | 초록 |
| Novaes et al. (2015) ×2 | (§4 참조) | — | — | — | — | 경로 단위 Cpk | 운행 판정 보조 지표로 Cpk를 넣는다. | 초록 |

**정리.**
- 운행 단위 판정을 '평균'으로 하면 안 되는 이유는 문헌에서 세 갈래로 설명된다.
  - Loisel의 적분형 정의
  - Jenkins의 MKT 이력 의존성
  - Xu & Lu의 등가 시간
- MKT 공식과 ΔH 기본값은 academic_alert_loss.md Q3에 있으므로 반복하지 않는다.
- 권장 운행 지표 묶음 〔추론〕
  - TOR(범위 밖 누적 분, 상·하한 분리)
  - 도-분 초과(°C·min)
  - 최장 연속 이탈(분)
  - 등가 기준온도 시간
  - MKT
  - 운행 Cpk

---

## 9. P9 — 제품 손실과 회피 가능 손실(유통기한 모델, 경보 비용)

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Göransson, Nilsson, Jevinger (2018) | Temperature performance and food shelf-life accuracy in cold food supply chains — Insights from multiple field studies | Food Control 86:332–341 | 10.1016/j.foodcont.2017.10.029 | 101 (CR) | 스웨덴 다수 현장시험으로 공급망 시나리오 구성, 동적 예측 대 인쇄 유통기한 | 가장 효율적·비효율적 체인 사이, 동적 예측과 인쇄 유통기한 사이에 **유의한 유통기한 차이**. 생산→소매 유통은 효율적이었고 약점은 소매 진열 | '운송 구간이 늘 주범은 아니다' → 손실 귀속 시 운송 몫을 분리해 보고. | 초록(기관 저장소) |
| Göransson, Jevinger, Nilsson (2018) | Shelf-life variations in pallet unit loads during perishable food supply chain distribution | Food Control | 10.1016/j.foodcont.2017.08.027 | 31 (S2) | 팔레트 단위 측정 | 초록 미확보 | 팔레트 내 유통기한 편차 근거(§10과 연결). | 서지 |
| Jedermann, Nicometo, Uysal, Lang (2014) | Reducing food losses by intelligent food logistics | Phil. Trans. R. Soc. A 372:20130302 | 10.1098/rsta.2013.0302 | 212 (CR) | 특집호 서문 | 유통기한 = '품질이 허용 한계 아래로 떨어질 때까지 남은 시간'. FEFO로 잔여 유통기한과 예상 운송시간을 맞춰 잠재 손실을 막는다 | **잔여 유통기한(RSL)**을 손실 모듈의 기본 단위로 쓴다. Jedermann 2019 장은 FEFO로 8~14% 손실 회피 가능 연구들을 재인용(academic_alert_loss.md Q4와 같은 수치). | 초록 |
| Hertog et al. (2014) | Shelf life modelling for first-expired-first-out warehouse management | Phil. Trans. R. Soc. A | 10.1098/rsta.2013.0306 | 210 | 유통기한 지표를 비용함수에 넣은 조합 최적화 | 상용 콜드체인 규모에서 전수 탐색 가능 | '경보 후 조치 = 재배정(FEFO)'의 가치 계산 틀. | 초록 |
| Raab et al. (2008) | Generic model for the prediction of remaining shelf life in support of cold chain management in pork and poultry supply chains | J. Chain Netw. Sci. | 10.3920/JCNS2008.x089 | 141 | Pseudomonas 기반 유통기한 + 조직 간 콜드체인 + 온도 매핑(열전달) 3모델 | 유통기한 모델은 거의 완성, 나머지 둘은 추가 연구 필요 | 손실 모듈 구조를 '유통기한 모델 + 공기→제품 열전달 + 체인 단계'로 나누는 고전 근거. | 초록 |
| Giannakourou & Taoukis (2020) | Holistic Approach to the Uncertainty in Shelf Life Prediction of Frozen Foods at Dynamic Cold Chain Conditions | Foods 9(6):714 | 10.3390/foods9060714 | 22 | 1단계 비선형 추정 + 이중 몬테카를로(파라미터 + 온도 변동) | 냉동 완두 비타민C, 130일 유통 시나리오에서 잔여 유통기한 **93 ± 110일**(표시 기준 180일 가정 대비) | 손실 추정은 **점추정이 아니라 분포**로 낸다. 냉동 품목 시나리오의 불확실성 폭 근거. (2018 메타분석은 academic 노트에 있음) | 초록 |
| Herron et al. (2022) | Building "First Expire, First Out" models to predict food losses at retail due to cold chain disruption in the last mile | Front. Sustain. Food Syst. 6 | 10.3389/fsufs.2022.1018807 | — | 닭가슴살 팔레트, 4 °C 2 h ↔ 23 °C 2 h(24 h), 미생물 + 몬테카를로 | 유통기한 −2.25일(APC)/−1.5일(저온균). 층별 >4 °C 위험 94.96/43.20/27.20/75.12%. >4 °C 8 h 노출 → 손실 위험 43.8% | 다수 하차 손실 시나리오의 직접 앵커. 위·아래층이 취약 → 프로브 위치 해석. | 초록(원문 페이지) |
| Lamberty & Kreyenschmidt (2025) | Assessment of monetary implications of IoT-based temperature monitoring in supply chains of fresh plant-based produce | Agric. Food Econ. | 10.1186/s40100-025-00443-w | 8 | 이해관계자 인터뷰 + 3개 시나리오(토마토·딸기·살구) 비용–편익 | IoT 시스템·품목·포장 조합에 따라 상당한 순절감 가능. 일반 손익분기점은 제시 불가 | 경보 가치 산정을 '시나리오별'로 내는 근거. 우리 손실표 형식(품목 × 사건 × 대응)과 같은 구조. | 초록 |
| Wasserlauf-Pepper et al. (2025) | Variability of temperature exposure of dairy products during refrigerated e-commerce distribution and its impact on dairy quality | J. Dairy Sci. | 10.3168/jds.2025-27108 | 7 | 우유·그릭요거트, 3개 이커머스 채널(D2C, B2C, B2B2C) 실·모사 프로파일 | 채널별 온도 노출 변동과 품질 영향(세부 수치는 초록 범위 밖) | 배송 모델별 손실 차이의 학술 근거(F와 연결). | 초록 |
| Defraeye et al. (2019) | Digital twins probe into food cooling and biochemical quality changes for reducing losses in refrigerated supply chains | Resour. Conserv. Recycl. | 10.1016/j.resconrec.2019.06.002 | 232 | 망고 기계론적 '디지털 과실 트윈': **주변 공기온도 → 과육온도 → 품질** | 해상 대 항공 경로의 품질 차이를 in-silico로 정량 | '공기온도만으로 가상 제품온도와 품질을 계산'하는 우리 손실 모듈의 가장 직접적인 선례. | 초록 |
| Corradini (2018) | Shelf Life of Food Products: From Open Labeling to Real-Time Measurements | Annu. Rev. Food Sci. Technol. | 10.1146/annurev-food-030117-012433 | 165 | 리뷰 | 정적 라벨에서 실시간 잔여 유통기한 추정으로의 전환 단계 | 발표 도입부 근거. | 초록 |
| Cui et al. (2023) | Recent advances in shelf life prediction models for monitoring food quality | CRFSFS | 10.1111/1541-4337.13110 | 101 | 리뷰 | 유통기한 모델 분류와 적용 | 모델 선택표의 2차 근거. | 초록 |
| Qi, Xu, Fu, Trebar (2014) | C2SLDS: A WSN-based perishable food shelf-life prediction and LSFO strategy decision support system in cold chain logistics | Food Control | 10.1016/j.foodcont.2013.09.023 | 107 | WSN + 유통기한 예측 + LSFO(최소 유통기한 우선 출고) | 품질·경제 손실 감소용 의사결정 지원 | 경보 → 출고 순서 변경의 의사결정 연결 사례. | 요약(S2 TLDR) |

**정리.**
- 손실 모듈의 학술 뼈대는 '공기온도 → (열전달) → 제품온도 → (동역학) → 잔여 유통기한 → (의사결정) → 회피 가능 손실'이다(Raab 2008, Defraeye 2019, Jedermann 2014).
- 품목별 파라미터는 academic 노트에 있다.
- 새로 더할 것
  - (i) 불확실성을 분포로 보고(Giannakourou 2020)
  - (ii) 다수 하차 앵커(Herron 2022)
  - (iii) 시나리오별 경제성(Lamberty 2025)
- **경보 비용(오경보 1건의 비용)과 유통기한 손실을 한 식에 넣은 동료심사 논문은 이번에도 찾지 못했다**(§12).

---

## 10. 적재함 공간 온도와 센서 위치

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Jedermann, Ruiz-Garcia, Lang (2009) | Spatial temperature profiling by semi-passive RFID loggers for perishable food transportation | Comput. Electron. Agric. | 10.1016/j.compag.2008.08.006 | 308 | RFID 로거, 팔레트 시험 후 독일 도매 칸막이 트럭 15회 운송 | 같은 칸 안에서도 온도차 발견. 최소 센서 수 추정(수치는 원문 미확보). 후속 장: 냉동칸 공기 −30.4~−22.4 °C 분포 | 프로브 1~2개의 공간 대표성 한계 → 엔진은 '적재함 온도'가 아니라 '프로브 위치 온도'를 판정한다고 명시. | 초록 + 장 |
| So, Joe, Hwang, Jun 외 (2021) | Analysis of the Temperature Distribution in a Refrigerated Truck Body Depending on the Box Loading Patterns | Foods 10(11):2560 | 10.3390/foods10112560 | 27 | **0.5 t 냉장 트럭**, 적재 패턴 10종 실험 + CFD(k-ε, SST k-ω) | 센서는 보통 가장 더운 지점 1곳에 있어 제품 전체를 대표하지 못한다. 적재 패턴에 따라 상자 간 온도차. SST k-ω가 더 정확하나 최고온 지점은 두 모델 모두 잘 예측 | **한국 소형 탑차와 가장 가까운 실험.** 적재 패턴을 생성기 이질성 축으로 쓴다. | 초록 |
| Bai, Zhou, Liu (2023) | Evaluation of Temperature Uniformity in a Middle-Refrigerated Truck Loaded with Pig Carcasses | Foods 12(9):1837 | 10.3390/foods12091837 | 5 | 4.1 × 2.2 × 2.2 m 중형 냉장차 CFD + 실측 | 토출 5 m/s에서 가장 균일. 모델 오차 평균 0.35 °C(상대 9.23%) | 중형(3.5~5 t급) 탑차 공간 편차 크기 참고. | 초록 |
| Moureh, Tapsoba, Derens, Flick (2009) | Air velocity characteristics within vented pallets loaded in a refrigerated vehicle with and without air ducts | Int. J. Refrigeration | 10.1016/j.ijrefrig.2008.06.006 | 90 | 축소 모형 실험 | 덕트 유무에 따른 팔레트 내 풍속 분포(초록 미확보) | 덕트 없는 소형 탑차는 뒤쪽(문 쪽) 풍속이 약하다는 배경 인용. | 서지 |
| Defraeye et al. (2022) | Is there a systematic hidden 'hot spot' in refrigerated containers filled with fresh food in ventilated packaging? | Trends Food Sci Technol | 10.1016/j.tifs.2022.09.005 | 13 | 문헌·물리 검토 | 공급구 근처 재순환 '숨은 hot spot'은 물리적으로 그럴듯하며, 실규모 실험에서 그 위치를 재지 않아 가려졌을 수 있다 | 프로브 위치를 정할 때 '측정하지 않는 곳에 문제가 있을 수 있다'는 경고. | 초록(preprint 페이지) |
| Lukasse & Snels (2022) | Estimating temperatures in refrigerated containers and trailers: how many randomly placed cargo temperature sensors are necessary? | Wageningen Food & Biobased Research 보고서 | 10.18174/568806 | 4 | 물리 모델(명시적 검증 없음) + 통계 모델(경험 누적분포) | 무작위 배치 센서 수와 화물 온도 분포 추정 정확도 관계 | **동료심사 아님(기관 보고서).** 센서 수 논의의 참고용으로만. | 초록 |
| Duan, Meng, Wu, Zou (2025) | Data-driven virtual sensor systems for dynamic temperature monitoring along food supply chains | J. Stored Prod. Res. | 10.1016/j.jspr.2025.102844 | 7 | 딥러닝 가상센서, 수확후 처리·저장·운송 | 가상/물리 센서 비 16→32에서도 RMSE < 0.3 °C. 팔레트 내 배치 영향은 작고 데이터원·모델 구조 영향이 큼. 팔레트당 1개 + BiLSTM+attention이 우수 | '센서 위치보다 입력 데이터 종류가 중요' → 문 상태·외기 같은 입력 추가의 가치 논거. | 초록 |
| Zou et al. (2023) | (§0 참조) | J. Food Eng. | 10.1016/j.jfoodeng.2023.111518 | 47 | — | RMSE 77%/79% 감소, LSTM·DNN이 과적합을 줄임 | §0 참조. | 초록 |
| Wu & Defraeye (2018); Verreydt et al. (2024) | (§5 참조) | — | — | — | — | 공기 흐름 방향 이질성, 중앙부 재가열 | — | 초록 |
| Ben Taher, Ahachad, Mahdaoui, Zéraouli (2021) | A survey of computational and experimental studies on refrigerated trucks | J. Energy Storage | 10.1016/j.est.2021.103575 | 39 | 리뷰 | 초록 미확보 | 냉장 트럭 CFD·실험 문헌 목록의 출발점. | 서지 |

**정리.**
- 공간 편차는 모든 연구에서 관측되었다. 소형 트럭은 덕트가 없거나 짧아 편차가 커질 수 있다(Jedermann 2019 장: 트럭은 리턴 흐름이 구조화되지 않아 컨테이너보다 변동이 크다. 부분 적재·개방 선반 last-mile 차량이 최악).
- 우리는 프로브 1~2개만 있으므로 엔진 출력에 **'프로브 위치 기준'**을 명시한다. 제품 노출은 가상 제품온도 + 위치 불확실성 구간으로 낸다 〔추론〕.
- 2채널 차이(앞/뒤 또는 상/하)는 '기류 문제·적재 막힘' 원인 힌트로 쓸 수 있다. 다만 학술적으로 검증된 규칙은 없다.

---

## 11. 가상데이터 생성·검증과 이상탐지 평가 방법

| 저자(연도) | 제목 | 학술지 | DOI | 인용 | 데이터·방법 | 핵심 결과 | 가져다 쓸 것 | 확인 |
|---|---|---|---|---|---|---|---|---|
| Loisel et al. (2022) | Machine learning for temperature prediction in food pallet along a cold chain: Comparison between synthetic and experimental training dataset | J. Food Eng. | 10.1016/j.jfoodeng.2022.111156 | 40 | 합성(물리 모델) 대 실험 학습 데이터 비교 | 초록 미확보(결과 수치 미확인) | 콜드체인에서 '합성 대 실측 학습'을 직접 비교한 유일한 동료심사 논문으로 인용. **결과 수치는 원문 확인 후에만 사용.** | 서지 |
| Loisel et al. (2021) | (§2 참조) | TIFS | — | — | — | CFD는 계산이 수 분~수 일이라 비효율. **간이(zonal) 물리 모델은 수 초 만에 계산**되어 다수 시나리오 생성에 적합 | 우리 lumped 물리 생성기 선택의 근거 문장. | 원문 |
| Abhiraman et al. (2022); Soltani et al. (2022); Vukšić et al. (2026) | (§2·§6 참조) | — | — | — | 물리·Simscape 시뮬 + 고장 주입 | 합성 학습이 작동함. 단 **운전 영역 커버리지**가 성능을 좌우 | 생성기 검증 항목에 '운전 영역 커버리지'(계절·적재·정차 수)를 넣는다. | 초록 |
| de Bruijn et al. (2016) | (§7 참조) | SENSORNETS | — | — | 실데이터 + 주입 + 점별 정답 | — | 반실측(semi-synthetic) 벤치마크 설계 원칙 인용. | 초록 |
| Wu & Keogh (2021) | Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress | IEEE TKDE | 10.1109/TKDE.2021.3112126 | 484 | 기존 벤치마크 분석 | 대부분의 예제가 4가지 결함(사소함, 비현실적 밀도, 라벨 오류, run-to-failure 편향) 중 하나 이상을 가짐 | B노트에 반영됨(사소함 기준선). 여기서는 인용 위치만. | 초록 |
| Kim et al. (2022) | Towards a Rigorous Evaluation of Time-Series Anomaly Detection | AAAI | 10.1609/aaai.v36i7.20680 | 420 | 이론 + 실험 | **point-adjust(PA)** 평가는 성능을 과대평가해 무작위 점수도 SOTA처럼 보이게 한다. 학습 안 한 모델도 기존 방법과 비슷 | 우리 채점에서 **PA를 쓰지 않는다**고 명시. 사건 단위 탐지 + 리드타임으로 채점. | 초록 |
| Huet, Navarro, Rossi (2022) | Local Evaluation of Time Series Anomaly Detection Algorithms | KDD | 10.1145/3534678.3539339 | 231 | affiliation 기반 정밀도·재현율 | 매개변수 없이 해석 가능하고 무작위 기준선 대비 정규화 가능 | 사건 근접도 기반 채점의 대안 지표. | 초록 |
| Tatbul et al. (2018) | Precision and Recall for Time Series | NeurIPS | (arXiv 1803.03639) | 329 | 범위 기반 P/R | 범위 이상에 맞춘 P/R과 도메인 선호(앞부분 가중 등) | **앞부분 가중(front-bias)**으로 '이르게 잡을수록 점수'를 반영한다(조기 경보 목적에 맞음). B노트에 겹침 정의만 있음. | 초록 |
| Paparrizos et al. (2022) | Volume under the surface: a new accuracy evaluation measure for time-series anomaly detection | PVLDB | 10.14778/3551793.3551830 | 319 | 평가지표 대규모 비교 | 임계값 독립 지표(AUC 계열)가 잡음·어긋남에 강건. VUS 제안 | 임계를 고르기 전 단계의 엔진 비교 지표로 VUS-PR을 병기한다. | 초록 |

**정리.**
- 콜드체인 분야에서 '물리 생성 → ML 학습'은 정당한 방법으로 인정된다(Loisel 2021; Abhiraman 2022). 다만 **실 배경 + 물리 사건 하이브리드의 사실성을 판별 시험으로 검증한 콜드체인 논문은 없다**(B노트 '빈칸'과 같음).
- 평가 지표는 다음으로 정리한다.
  - (i) PA 금지(Kim 2022)
  - (ii) 사건 단위 + 앞부분 가중(Tatbul 2018)
  - (iii) 임계 독립 VUS(Paparrizos 2022)
  - (iv) FAR/MAR/AAD(Kaced 2019)

---

## 12. 연구 공백 — 학계에 없는 것 = 우리 과제의 기여점

1. **1분 공기온도 1~2채널만으로 하는 원인 분류(문 열림·제상·정지·고장·설정·예냉 부족)**
   - 동료심사 논문이 없다. Loisel 2021은 "ML이 단절 탐지에 쓰이지 않았다"고 정리했다. 2026 체계적 리뷰(Taguta)도 관련 연구가 14편뿐이다.
   - FDD 문헌(Soltani, Behfar, Katipamula)은 압력·전력 등 다변수에 의존한다.
2. **이탈 리드타임(이탈 전 몇 분에 경보했나) 벤치마크**
   - 예측 연구는 RMSE만 보고한다(Jiang 2023). 사건 단위 리드타임·FAR을 함께 보고한 냉장 운송 연구가 없다.
3. **'이탈까지 남은 시간'(생존형) 추정**
   - 조기분류(Achenchabe 2021)와 상승 시간 실험(Badia-Melis 2023, Ferraz 2024)은 있다. 그러나 냉장 운송 공기온도에 생존분석·남은 시간 예측을 적용한 논문은 찾지 못했다.
4. **설정 문제 탐지**
   - 경보관리 문헌은 '잘못 설정된 경보 변수'를 과부하 원인으로 꼽는다(Wang 2015). 그러나 온도 이력으로 잘못된 설정점·범위를 **자동 진단**하는 방법은 없다. Cpk·SPC(Novaes, Skawińska)는 개념만 준다.
5. **식품 운송의 하한(동결) 이탈 실태**
   - 백신 분야는 정량 근거가 있다(Hanson 2017). 식품 탑차의 하한 이탈 빈도를 잰 연구는 찾지 못했다.
6. **기록 위조·평탄 탐지**
   - 센서 고장 유형(Ni 2009)과 하드웨어 보안(Long 2021)만 있다. 운송 온도 기록의 조작 탐지 연구는 없다.
7. **경보 비용과 제품 손실의 통합 경제성**
   - IoT 도입의 비용–편익(Lamberty 2025)과 FEFO 가치(Hertog 2014)는 있다. 그러나 경보 1건의 순가치(오경보 비용 대 회피 손실)를 계산한 연구는 없다.
8. **소형(1~5 t) 다수 하차 탑차**
   - 학술 실험은 대형 트레일러·리퍼 컨테이너에 집중되어 있다. 소형 실험은 So 2021(0.5 t, 정차 없음), Fallmann 2022(라스트마일 소형 냉장실, 18.4 h), Herron 2022(실험실 모사) 정도다. 실운행 다수 하차 데이터로 경보를 평가한 연구는 없다.
9. **반실측 가상데이터의 사실성 검증**
   - 콜드체인에서 '실 배경 + 물리 사건' 데이터를 판별 시험·커버리지로 검증한 논문은 없다. Loisel 2022는 합성 대 실험 학습 비교에 그친다.

> 발표 문장 예시 〔추론〕: "선행연구는 ① 다변수 설비 FDD, ② 대형 트레일러·컨테이너의 공간 온도, ③ 실험실 유통기한 모델에 집중돼 있다. 공기온도 1~2채널만으로 원인·리드타임·손실을 함께 다룬 동료심사 연구는 없다(Loisel et al. 2021; Taguta et al. 2026)."

---

## 13. 우리 과제에 반영할 것

### 13.1 생성기
1. **물리 코어**를 Fallmann 2022a형으로 바꾼다. 2~3노드 lumped(공기·화물·벽)로 하고, 냉각기 on/off 하이브리드 상태와 문 열림 상태를 둔다. 수식 형태는 논문의 '벽 열용량 + 2차 루프' 구조를 따른다.
2. **문 열림 파형**은 2단으로 넣는다: 밀도차 유동 피크 → 자연대류 감쇠(Lafaye de Micheaux 2015). 크기는 (외기 − 내기)와 적재율에 의존한다(Jeong 2022: 화물이 침입을 제한).
3. **문 열림 시간**은 확률변수, **초기 화물온도**는 운행마다 다르게 뽑는다(Giliberto 2026).
4. **운행 간 이질성** 검증 기준: 운행 간 평균 공기온도 IQR 약 1.5 °C, 극단 차 최대 약 9 °C(Verreydt 2024, 트레일러 값이므로 참고 범위).
5. **냉동기 정지 사건**의 상승 시상수를 앵커로 검증한다: 냉장 채소 4→10 °C 162~211분(무덮개), 공기 프로브는 제품보다 훨씬 빠름(Badia-Melis 2023; Ferraz 2024: 12.5분 대 23–26분).
6. **성능 저하 사건**은 '설정 대비 offset의 느린 상승'과 '사이클 하강 기울기 감소' 두 형태로 넣는다(Jedermann 2019 장: 노후 리퍼 +2.5~4.9 °C; Maldonado 2020 TVE 원리).
7. **고장 주입은 점진형/급변형 두 축**으로 나누고 평가도 나눈다(Vukšić 2026).
8. **센서 결함 사건**: Ni 2009 / Sharma 2010 유형 + EMI·위치 교란(Long 2021)을 '센서 결함' 원인 라벨로 넣는다.
9. **커버리지 표**(계절 × 적재율 × 정차 수 × 차량 크기)를 생성기 데이터시트에 싣는다(Soltani 2022: 성능은 운전 영역 커버리지에 좌우).

### 13.2 엔진
1. 경보 규칙을 **이중 설정점 + m-of-n 지연**으로 형식화하고 1차/2차를 각각 FAR·MAR·AAD로 보고한다(Kaced 2019; Xu 2018).
2. 문 열림 직후 '회복 확인' 가변 임계를 둔다(Aslansefat 2020). 회복 기울기가 정상 분포 밖일 때만 경보한다.
3. '지금 경보 대 기다림'을 비용 기반 조기분류로 설명한다(Achenchabe 2021). 1차 경보는 이르게, 2차는 확실하게 둔다.
4. **이탈까지 남은 시간** = lumped 모델로 현재 상태에서 정지·저하 가정 시 상한 도달까지 외삽한다(Fallmann). 범위를 Badia-Melis·Ferraz 앵커와 대조한다.
5. **설정 문제 탐지**: 차량별 여러 운행의 정상 구간 분포로 Cpk와 관리도를 계산한다. Cpk < 1이 지속되면 '설정 점검' 정보성 알림으로 보낸다(Novaes 2015; Skawińska 2022; Wang 2015 원인 2).
6. **하한 경보**는 지연을 상한보다 짧게 두고 우선순위를 같게 한다(Hanson 2017).
7. **평탄·위조 탐지** 특징: 0차분 연속 길이, 분산비, 2채널 상관 붕괴, 제상·문 흔적 장기 부재(Ni 2009 방식의 특징 정의).
8. **예냉 부족**: 출발 시 (T − T_set), pull-down SECT, 첫 회복 시상수(Defraeye 2016; Verreydt 2024).
9. **채점**: PA 금지(Kim 2022), 사건 단위 + 앞부분 가중(Tatbul 2018), VUS-PR 병기(Paparrizos 2022). 'actionable %'를 함께 보고한다(Dörgő 2021).

### 13.3 손실
1. 운행 판정식을 Loisel 2021 형식으로 쓴다: y = 1{ 평균 f(T_prod) > 임계 }. f는 품목별로 도-분 초과·상대 부패속도를 쓴다.
2. 운행 지표 묶음: TOR(상·하한 분리), 도-분, 최장 연속 이탈, 등가 기준온도 시간(Xu & Lu 2022), MKT(공식은 academic 노트), 운행 Cpk.
3. **가상 제품온도**는 1차 지연을 쓴다. 위치 불확실성을 구간으로 표시하고, 입력 부족(문 상태·초기 온도 없음)을 명시한다(Zou 2023; Duan 2025; Defraeye 2019).
4. **손실은 분포로**: 파라미터 + 온도 이력 이중 몬테카를로(Giannakourou 2020).
5. **다수 하차 앵커**: >4 °C 8 h → 손실 위험 43.8%, 유통기한 −2.25일(닭가슴살; Herron 2022).
6. 회피 가능 손실 = (경보 없을 때 RSL 손실) − (경보 후 조치 시 RSL 손실). 조치 효과는 FEFO 재배정·재냉각 시나리오로 둔다(Hertog 2014; Jedermann 2014). 시나리오별 경제성 표(Lamberty 2025 형식).
7. **센서 오차의 손실 민감도**: ±0.5 °C → 유통기한 약 8%(대구 4 °C, Jevinger 2014 재인용)를 민감도 분석의 기본 폭으로 쓴다.

### 13.4 발표 근거(인용할 문장과 논문)
- "온도 단절은 어디서나 관측된다(권장 초과 13.6–58%)." — Ndraha 2018(Jedermann 2019 재인용)
- "냉장 하한 이탈도 흔하다(운송 연구의 19–38%)." — Hanson 2017
- "ML 단절 탐지는 아직 없다 / 관련 연구 14편." — Loisel 2021; Taguta 2026
- "경보 과부하의 원인은 채터링과 잘못된 설정." — Wang 2015
- "공기 프로브는 제품보다 빨리 이탈하고 빨리 복귀한다." — Ferraz 2024
- "상용 운송은 뒤쪽 공기온도 하나만 잰다 / 예냉 부족이 실제로 일어난다." — Verreydt 2024
- "물리 시뮬로 만든 데이터로 학습한 고장 탐지가 작동한다." — Abhiraman 2022; Soltani 2022
- "point-adjust 평가는 무작위 점수도 SOTA로 만든다 → 우리는 사건 단위로 채점." — Kim 2022

---

## 14. 참고문헌(전체 목록)

> 형식: 저자 (연도). 제목. 학술지/학회. DOI 또는 URL. 〔확인 수준〕. 기존 노트에 있는 문헌은 맨 끝 '참조만'에 따로 모았다.

**경보관리·오경보 (P1·P4)**
1. Wang, J., Yang, F., Chen, T., Shah, S. L. (2015). An Overview of Industrial Alarm Systems: Main Causes for Alarm Overloading, Research Status, and Open Problems. IEEE Trans. Autom. Sci. Eng. https://doi.org/10.1109/TASE.2015.2464234 〔초록〕
2. Kaced, R., Kouadri, A., Baiche, K. (2019). Designing alarm system using modified generalized delay-timer. J. Loss Prev. Process Ind. https://doi.org/10.1016/j.jlp.2019.04.010 〔초록〕
3. Xu, X. et al. (2018). A multi-setpoint delay-timer alarming strategy for industrial alarm monitoring. J. Loss Prev. Process Ind. https://doi.org/10.1016/j.jlp.2018.02.004 〔초록; 저자 전체 미확인〕
4. (저자 미확인) (2015). Design and Analysis of Improved Alarm Delay-Timers. IFAC-PapersOnLine. https://doi.org/10.1016/j.ifacol.2015.09.045 〔초록〕
5. Aslansefat, K., Bahar Gogani, M., Kabir, S., Aliyari Shoorehdeli, M. (2020). Performance evaluation and design for variable threshold alarm systems through semi-Markov process. ISA Transactions. https://doi.org/10.1016/j.isatra.2019.08.015 〔초록〕
6. Dörgő, G., Tandari, F., Szabó, T., Palazoğlu, A. 외 (2021). Quality vs. quantity of alarm messages — How to measure the performance of an alarm system. Chem. Eng. Res. Des. https://doi.org/10.1016/j.cherd.2021.06.022 〔초록〕
7. Shanmugham, M., Strawderman, L., Babski-Reeves, K., Bian, L. (2018). Alarm-Related Workload in Default and Modified Alarm Settings… JMIR Human Factors. https://doi.org/10.2196/11704 〔초록〕
8. Novaes, A. G., Lima, O. F., de Carvalho, C. C., Bez, E. T. (2015). Thermal performance of refrigerated vehicles in the distribution of perishable food. Pesquisa Operacional. https://doi.org/10.1590/0101-7438.2015.035.02.0251 〔초록〕
9. Novaes, A. G., Lima, O. F., de Carvalho, C. C., Aragão, D. P. (2015). Process capability index Cpk for monitoring the thermal performance in the distribution of refrigerated products. Production. https://doi.org/10.1590/0103-6513.170514 〔초록〕
10. Skawińska, E., Zalewski, R. I. (2022). Economic Impact of Temperature Control during Food Transportation — A COVID-19 Perspective. Foods 11(3):467. https://doi.org/10.3390/foods11030467 〔초록〕

**문 열림·제상 물리 (P1)**
11. Rai, A., Sun, J., Tassou, S. A. (2019). Numerical investigation of the protective mechanisms of air curtain in a refrigerated truck during door openings. Energy Procedia. https://doi.org/10.1016/j.egypro.2019.02.084 〔초록〕
12. Lafaye de Micheaux, T., Ducoulombier, M., Moureh, J., Sartre, V. 외 (2015). Experimental and numerical investigation of the infiltration heat load during the opening of a refrigerated truck body. Int. J. Refrigeration 54:170–189. https://doi.org/10.1016/j.ijrefrig.2015.02.009 〔서지 + IIR 요약 https://iifiir.org/en/fridoc/experimental-and-numerical-investigation-of-the-infiltration-heat-load-138421〕
13. Jeong, J., Benchikh Le Hocine, A. E., Croquer, S. D., Poncet, S. (2022). Numerical analysis of the thermoaeraulic behavior of air during the opening of the door of a refrigerated truck trailer equipped with cold plates. Appl. Therm. Eng. https://doi.org/10.1016/j.applthermaleng.2022.118057 〔초록〕
14. Ben Taher, M. A., Kousksou, T., Zéraouli, Y., Ahachad, M., Mahdaoui, M. (2021). Thermal performance investigation of door opening and closing processes in a refrigerated truck equipped with different phase change materials. J. Energy Storage. https://doi.org/10.1016/j.est.2021.103097 〔서지〕
15. Maldonado, J. M., Zsembinszki, G., de Gracia, A., Moreno, P. 외 (2018). Control strategies for defrost and evaporator fans operation in walk-in freezers. Int. J. Refrigeration. https://doi.org/10.1016/j.ijrefrig.2018.05.025 〔초록〕
16. Badri, D., Toublanc, C., Rouaud, O., Havet, M. (2021). Review on frosting, defrosting and frost management techniques in industrial food freezers. Renew. Sustain. Energy Rev. https://doi.org/10.1016/j.rser.2021.111545 〔서지〕

**조기 탐지·모델·예측 (P2)**
17. Vukšić, M., Ćelić, J., Ogrizović, D., Perić Hadžić, A. (2026). Early Anomaly Detection in Maritime Refrigerated Containers Using a Hybrid Digital Twin and Deep Learning Framework. Applied Sciences 16(4):1887. https://doi.org/10.3390/app16041887 〔초록〕
18. Fallmann, M., Poks, A., Kozek, M. (2022). Control-oriented hybrid model of a small-scale refrigerated truck chamber. Appl. Therm. Eng. https://doi.org/10.1016/j.applthermaleng.2022.119719 〔초록〕
19. Fallmann, M., Poks, A., Kozek, M. (2022). Hybrid model-based online estimation of air temperature in mobile small-scale cooling chambers. Appl. Therm. Eng. https://doi.org/10.1016/j.applthermaleng.2022.118147 〔초록〕
20. Badia-Melis, R., Ruiz-Garcia, L., Robla-Villalba, J. I., Hoyos-Echevarria, P. 외 (2023). Evaluation of Pallet Covers Performance for Produce Protection in Cold Chain Logistics for Chard, Cucumbers and Carrots. Foods 12(15):2961. https://doi.org/10.3390/foods12152961 〔초록〕
21. Ferraz, K., Cato, M., Fox, E., Rawlins, M. D. M. (2024). Temperature Excursions in Cold Chain Management — Assessing the Accuracy of Refrigerator Temperature Probes. Hospital Pharmacy. https://doi.org/10.1177/00185787241282245 〔초록〕
22. Jiang, J., Peng, C., Liu, W., Liu, S. (2023). Environmental Prediction in Cold Chain Transportation of Agricultural Products Based on K-Means++ and LSTM Neural Network. Processes 11(3):776. https://doi.org/10.3390/pr11030776 〔초록〕
23. Taguta, J., Isingizwe Nturambirwe, J. F., Nyirenda, C. (2026). Towards IoT-Fog-ML integration for temperature break detection and prediction in fresh produce cold chains: a systematic review and architectural framework. Front. Artif. Intell. https://doi.org/10.3389/frai.2026.1830032 〔초록〕
24. Loisel, J., Duret, S., Cornuéjols, A., Cagnon, D., Tardet, M., Derens-Bertheau, E., Laguerre, O. (2021). Cold chain break detection and analysis: Can machine learning help? Trends Food Sci. Technol. 112:391–399. https://doi.org/10.1016/j.tifs.2021.03.052 〔원문〕
25. Achenchabe, Y., Bondu, A., Cornuéjols, A., Dachraoui, A. (2021). Early classification of time series. Machine Learning. https://doi.org/10.1007/s10994-021-05974-z 〔초록〕
26. Giliberto, F., Paradiso, R., Wozabal, D. (2026). Stochastic Programming for Dynamic Temperature Control of Refrigerated Road Transport. Transportation Science. https://doi.org/10.1287/trsc.2025.0329 〔초록〕

**하한 이탈·남용 실태 (P3)**
27. Hanson, C. M., George, A. M., Sawadogo, A., Schreiber, B. (2017). Is freezing in the vaccine cold chain an ongoing issue? A literature review. Vaccine. https://doi.org/10.1016/j.vaccine.2016.09.070 〔초록〕
28. Ndraha, N., Hsiao, H.-I., Vlajic, J., Yang, M.-F. 외 (2018). Time-temperature abuse in the food cold chain: Review of issues, challenges, and recommendations. Food Control 89:12–21. https://doi.org/10.1016/j.foodcont.2018.01.027 〔초록; 13.6–58%는 Jedermann 2019 장의 재인용〕

**예냉·냉각 이질성 (P5)**
29. Verreydt, C., Cobbinah-Sam, E., Mikler Celis, A., Meckesheimer, M. 외 (2024). Identifying cooling heterogeneity during precooling and refrigerated trailer transport for the citrus supply chain by extensive temperature monitoring within full-scale experiments. Food Control. https://doi.org/10.1016/j.foodcont.2024.110672 〔초록〕
30. Defraeye, T., Verboven, P., Opara, U. L., Nicolaï, B., Cronjé, P. (2015). Feasibility of ambient loading of citrus fruit into refrigerated containers for cooling during marine transport. Biosystems Engineering. https://doi.org/10.1016/j.biosystemseng.2015.03.012 〔초록〕
31. Defraeye, T., Nicolaï, B., Kirkman, W., Moore, S., van Niekerk, S., Verboven, P., Cronjé, P. (2016). Integral performance evaluation of the fresh-produce cold chain: A case study for ambient loading of citrus in refrigerated containers. Postharvest Biol. Technol. 112:1–13. https://doi.org/10.1016/j.postharvbio.2015.09.033 〔원문 일부(저자 사본 https://lirias.kuleuven.be/retrieve/64b20a12-5a95-4c88-bd83-7a4c1d188075)〕
32. Wu, W., Defraeye, T. (2018). Identifying heterogeneities in cooling and quality evolution for a pallet of packed fresh fruit by using virtual cold chains. Appl. Therm. Eng. https://doi.org/10.1016/j.applthermaleng.2017.11.049 〔초록〕

**예측정비·FDD (P6)**
33. Katipamula, S., Brambley, M. R. (2005). Methods for Fault Detection, Diagnostics, and Prognostics for Building Systems — A Review, Part II. HVAC&R Research. https://doi.org/10.1080/10789669.2005.10391133 〔초록〕
34. Behfar, A., Yuill, D., Yu, Y. (2017). Automated fault detection and diagnosis methods for supermarket equipment (RP-1615). Sci. Technol. Built Environ. https://doi.org/10.1080/23744731.2017.1333352 〔초록〕
35. Soltani, Z. E., Sørensen, K. K., Leth, J., Bendtsen, J. D. (2022). Fault detection and diagnosis in refrigeration systems using machine learning algorithms. Int. J. Refrigeration. https://doi.org/10.1016/j.ijrefrig.2022.08.008 〔초록〕
36. Abhiraman, B., Fotis, R., Eskin, L. D., Rubin, H. N. (2022). Fault detection for vaccine refrigeration via convolutional neural networks trained on simulated datasets. Int. J. Refrigeration. https://doi.org/10.1016/j.ijrefrig.2022.12.019 〔초록〕
37. Mtibaa, A., Sessa, V., Guérassimoff, G., Alajarin, S. (2024). Refrigerant leak detection in industrial vapor compression refrigeration systems using machine learning. Int. J. Refrigeration. https://doi.org/10.1016/j.ijrefrig.2024.02.016 〔초록〕
38. Maldonado, J. M., de Gracia, A., Zsembinszki, G., Moreno, P. 외 (2020). Frost detection method on evaporator in vapour compression systems. Int. J. Refrigeration. https://doi.org/10.1016/j.ijrefrig.2019.10.023 〔초록〕
39. Forbicini, F., Pinciroli Vago, N. O., Fraternali, P. (2025). Time series analysis in compressor-based machines: a survey. Neural Comput. Appl. https://doi.org/10.1007/s00521-025-11065-0 〔초록〕
40. Jedermann, R., Praeger, U., Geyer, M., Lang, W. (2019). Temperature deviations during transport as cause for food losses. In: Yahia, E. (ed.), *Preventing food losses and waste to achieve food security and sustainability*. Burleigh Dodds. **책의 장(학술지 아님)**. 저자 사본 https://icia.uni-bremen.de/files2020/TemperaturDeviationsAuthorsVersion.pdf 〔원문(장)〕

**센서 결함·조작 (P7)**
41. Ni, K., Ramanathan, N., Chehade, M. N. H., Balzano, L. 외 (2009). Sensor network data fault types. ACM Trans. Sensor Networks. https://doi.org/10.1145/1525856.1525863 〔초록〕
42. de Bruijn, B., Nguyen, T. A., Bucur, D., Tei, K. (2016). Benchmark Datasets for Fault Detection and Classification in Sensor Data. SENSORNETS. https://doi.org/10.5220/0005637901850195 〔초록〕
43. Jesus, G., Casimiro, A., Oliveira, A. (2017). A Survey on Data Quality for Dependable Monitoring in Wireless Sensor Networks. Sensors 17(9):2010. https://doi.org/10.3390/s17092010 〔초록〕
44. Long, Y., Rampazzi, S., Sugawara, T., Fu, K. (2021). Protecting COVID-19 Vaccine Transportation and Storage from Analog Cybersecurity Threats. Biomed. Instrum. Technol. (AAMI). https://par.nsf.gov/servlets/purl/10295625 〔원문 일부; DOI 미확인〕
45. Khumalo, G., Goedhals-Gerber, L. L., Cronje, P. J. R., Berry, T. M. (2022). Product visibility in the South African citrus cold chain: Examining the efficacy of temperature loggers. Heliyon. https://doi.org/10.1016/j.heliyon.2022.e12732 〔초록〕

**시간가중 노출 (P8)**
46. Jenkins, D. W., Cancel, A., Layloff, T. P. (2022). Mean kinetic temperature evaluations through simulated temperature excursions and risk assessment with oral dosage usage for health programs. BMC Public Health. https://doi.org/10.1186/s12889-022-12660-9 〔초록〕
47. Kumar, N., Jha, A. K. (2016). Temperature excursion management: A novel approach of quality system in pharmaceutical industry. Saudi Pharm. J. https://doi.org/10.1016/j.jsps.2016.07.001 〔초록〕
48. Xu, Y. H., Lu, L. (2022). The time-temperature tolerance theory behind thermal kinetic models for shelf-life prediction of common foods. Food Sci. Technol. https://doi.org/10.1590/fst.32722 〔초록〕
49. Koutsoumanis, K., Gougouli, M. (2015). Use of Time Temperature Integrators in food safety management. Trends Food Sci. Technol. https://doi.org/10.1016/j.tifs.2015.02.008 〔서지〕
50. Albrecht, A., Ibald, R., Raab, V., Reichstein, W. 외 (2019). Implementation of Time Temperature Indicators to Improve Temperature Monitoring and Support Dynamic Shelf Life in Meat Supply Chains. J. Packag. Technol. Res. https://doi.org/10.1007/s41783-019-00080-x 〔초록〕

**손실·유통기한·경제성 (P9)**
51. Göransson, M., Nilsson, F., Jevinger, Å. (2018). Temperature performance and food shelf-life accuracy in cold food supply chains — Insights from multiple field studies. Food Control 86:332–341. https://doi.org/10.1016/j.foodcont.2017.10.029 〔초록(Lund 저장소 https://lup.lub.lu.se/record/2701aec2-0b00-46f3-af6a-e5568adec5ce)〕
52. Göransson, M., Jevinger, Å., Nilsson, F. (2018). Shelf-life variations in pallet unit loads during perishable food supply chain distribution. Food Control. https://doi.org/10.1016/j.foodcont.2017.08.027 〔서지〕
53. Jedermann, R., Nicometo, M., Uysal, I., Lang, W. (2014). Reducing food losses by intelligent food logistics. Phil. Trans. R. Soc. A 372:20130302. https://doi.org/10.1098/rsta.2013.0302 〔초록〕
54. Hertog, M. L. A. T. M., Uysal, I., McCarthy, U., Verlinden, B. E. 외 (2014). Shelf life modelling for first-expired-first-out warehouse management. Phil. Trans. R. Soc. A. https://doi.org/10.1098/rsta.2013.0306 〔초록〕
55. Raab, V., Bruckner, S., Beierle, E., Kampmann, Y. 외 (2008). Generic model for the prediction of remaining shelf life in support of cold chain management in pork and poultry supply chains. J. Chain Netw. Sci. https://doi.org/10.3920/JCNS2008.x089 〔초록〕
56. Giannakourou, M. C., Taoukis, P. S. (2020). Holistic Approach to the Uncertainty in Shelf Life Prediction of Frozen Foods at Dynamic Cold Chain Conditions. Foods 9(6):714. https://doi.org/10.3390/foods9060714 〔초록〕
57. Herron, C. B., Garner, L. J., Siddique, A., Huang, T.-S., Campbell, J. C., Rao, S., Morey, A. (2022). Building "First Expire, First Out" models to predict food losses at retail due to cold chain disruption in the last mile. Front. Sustain. Food Syst. 6. https://doi.org/10.3389/fsufs.2022.1018807 〔초록(원문 페이지)〕
58. Lamberty, A., Kreyenschmidt, J. (2025). Assessment of monetary implications of IoT-based temperature monitoring in supply chains of fresh plant-based produce. Agric. Food Econ. https://doi.org/10.1186/s40100-025-00443-w 〔초록〕
59. Wasserlauf-Pepper, Z. D., Su, J., Trmčić, A., Martin, N. H. 외 (2025). Variability of temperature exposure of dairy products during refrigerated e-commerce distribution and its impact on dairy quality. J. Dairy Sci. https://doi.org/10.3168/jds.2025-27108 〔초록〕
60. Defraeye, T., Tagliavini, G., Wu, W., Prawiranto, K. 외 (2019). Digital twins probe into food cooling and biochemical quality changes for reducing losses in refrigerated supply chains. Resour. Conserv. Recycl. https://doi.org/10.1016/j.resconrec.2019.06.002 〔초록〕
61. Corradini, M. G. (2018). Shelf Life of Food Products: From Open Labeling to Real-Time Measurements. Annu. Rev. Food Sci. Technol. https://doi.org/10.1146/annurev-food-030117-012433 〔초록〕
62. Cui, F., Zheng, S., Wang, D., Tan, X. 외 (2023). Recent advances in shelf life prediction models for monitoring food quality. CRFSFS. https://doi.org/10.1111/1541-4337.13110 〔초록〕
63. Qi, L., Xu, M., Fu, Z., Trebar, M. 외 (2014). C2SLDS: A WSN-based perishable food shelf-life prediction and LSFO strategy decision support system in cold chain logistics. Food Control. https://doi.org/10.1016/j.foodcont.2013.09.023 〔요약(TLDR)〕
64. Chaudhuri, A., Dukovska-Popovska, I., Subramanian, N., Chan, H. K. 외 (2018). Decision-making in cold chain logistics using data analytics: a literature review. Int. J. Logist. Manag. https://doi.org/10.1108/IJLM-03-2017-0059 〔초록〕 — 38편 내용분석, '연속 감시를 잔여 유통기한·의사결정으로 바꾸는 방법이 필요'

**공간 온도·센서 위치 (§10)**
65. Jedermann, R., Ruiz-Garcia, L., Lang, W. (2009). Spatial temperature profiling by semi-passive RFID loggers for perishable food transportation. Comput. Electron. Agric. https://doi.org/10.1016/j.compag.2008.08.006 〔초록〕
66. So, J. H., Joe, S. Y., Hwang, S.-H., Jun, S. 외 (2021). Analysis of the Temperature Distribution in a Refrigerated Truck Body Depending on the Box Loading Patterns. Foods 10(11):2560. https://doi.org/10.3390/foods10112560 〔초록〕
67. Bai, H., Zhou, G., Liu, X. 외 (2023). Evaluation of Temperature Uniformity in a Middle-Refrigerated Truck Loaded with Pig Carcasses. Foods 12(9):1837. https://doi.org/10.3390/foods12091837 〔초록〕
68. Moureh, J., Tapsoba, S., Derens, E., Flick, D. (2009). Air velocity characteristics within vented pallets loaded in a refrigerated vehicle with and without air ducts. Int. J. Refrigeration. https://doi.org/10.1016/j.ijrefrig.2008.06.006 〔서지〕
69. Defraeye, T., Lukasse, L., Shrivastava, C., Verreydt, C., Schemminger, J., Cronjé, P., Berry, T. (2022). Is there a systematic hidden 'hot spot' in refrigerated containers filled with fresh food in ventilated packaging? Trends Food Sci. Technol. https://doi.org/10.1016/j.tifs.2022.09.005 〔초록(engrXiv https://engrxiv.org/preprint/view/2426)〕
70. Lukasse, L. J. S., Snels, J. C. M. A. (2022). Estimating temperatures in refrigerated containers and trailers: how many randomly placed cargo temperature sensors are necessary? Wageningen Food & Biobased Research report. https://doi.org/10.18174/568806 〔초록; 동료심사 아님〕
71. Duan, F., Meng, X., Wu, W., Zou, Y. 외 (2025). Data-driven virtual sensor systems for dynamic temperature monitoring along food supply chains. J. Stored Prod. Res. https://doi.org/10.1016/j.jspr.2025.102844 〔초록〕
72. Zou, Y., Wu, J., Wang, X., Morales, K. M. 외 (2023). An improved artificial neural network using multi-source data to estimate food temperature during multi-temperature delivery. J. Food Eng. https://doi.org/10.1016/j.jfoodeng.2023.111518 〔초록〕
73. Ben Taher, M. A., Ahachad, M., Mahdaoui, M., Zéraouli, Y., Kousksou, T. (2021). A survey of computational and experimental studies on refrigerated trucks. J. Energy Storage. https://doi.org/10.1016/j.est.2021.103575 〔서지〕

**가상데이터·평가 (§11)**
74. Loisel, J., Cornuéjols, A., Laguerre, O., Tardet, M., Cagnon, D., Duchesne de Lamotte, O., Duret, S. (2022). Machine learning for temperature prediction in food pallet along a cold chain: Comparison between synthetic and experimental training dataset. J. Food Eng. 335:111156. https://doi.org/10.1016/j.jfoodeng.2022.111156 〔서지 — 결과 미확인〕
75. Wu, R., Keogh, E. (2021). Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress. IEEE TKDE. https://doi.org/10.1109/TKDE.2021.3112126 〔초록〕
76. Kim, S., Choi, K., Choi, H.-S., Lee, B. 외 (2022). Towards a Rigorous Evaluation of Time-Series Anomaly Detection. AAAI. https://doi.org/10.1609/aaai.v36i7.20680 〔초록〕
77. Huet, A., Navarro, J. M., Rossi, D. (2022). Local Evaluation of Time Series Anomaly Detection Algorithms. KDD. https://doi.org/10.1145/3534678.3539339 〔초록〕
78. Tatbul, N., Lee, T. J., Zdonik, S., Alam, M. 외 (2018). Precision and Recall for Time Series. NeurIPS. https://arxiv.org/abs/1803.03639 〔초록〕
79. Paparrizos, J., Boniol, P., Palpanas, T., Tsay, R. S. 외 (2022). Volume under the surface: a new accuracy evaluation measure for time-series anomaly detection. PVLDB. https://doi.org/10.14778/3551793.3551830 〔초록〕

**배송 모델(F와 접점, 학술만)**
80. Tabares Osorio, C. D., Orejuela Cabrera, J. P., Bravo, J. J. (2025). Refrigerated electric vehicle routing considering time-dependent temperature energy consumption models. Ann. Oper. Res. https://doi.org/10.1007/s10479-025-06579-8 〔초록〕 — 시간대별 외기를 넣으면 평균온도 모델보다 냉동 에너지 추정이 최대 16% 다르다. 냉동이 총에너지의 약 44%, 그중 제품부하 80%·침입 17%.

**배경 리뷰(서지만, 본문에서 짧게 인용)**
81. James, S. J., James, C. (2010). The food cold-chain and climate change. Food Res. Int. https://doi.org/10.1016/j.foodres.2010.02.001 〔서지〕
82. Badia-Melis, R., Mc Carthy, U., Ruiz-Garcia, L., Garcia-Hierro, J. 외 (2018). New trends in cold chain monitoring applications — A review. Food Control. https://doi.org/10.1016/j.foodcont.2017.11.022 〔요약(TLDR)〕

**참조만(기존 노트에 요약이 있음 — 다시 요약하지 않음)**
- Gillespie et al. 2023 *Sustainability* 15(3):2255; Mercier et al. 2017 *CRFSFS* 10.1111/1541-4337.12269; Tsaloumi 2022; Koutsoumanis 2006; Bruckner 2013; Giannakourou & Taoukis 2018 *Food Eng. Rev.* 10.1007/s12393-018-9183-0 → `academic_alert_loss.md`
- Kuznar et al. 2017 *Expert Systems*; Lorenc et al. 2021 *FME Trans.*; Drew et al. 2014 *PLOS ONE*; Sharma et al. 2010 *ACM TOSN*; Harrabi 2024; Xie 2025; Lopez-Paz & Oquab 2017; Alaa 2022; Liu & Paparrizos 2024(TSB-AD); Jacob(Exathlon) → `B_검증법_생성법_관련연구.md`
- ORNL 데이터셋, 리퍼선 제상 JMSE 14(3):260, Maritime Containers Refrigeration Plant Faults Survey NTPE 2018 → `A_물리_실측_데이터셋.md`

---

### 이번 조사의 한계
- OpenAlex 무료 일일 한도에 걸려 후반 검색은 Crossref·S2 batch·웹검색으로 대신했다. 그래서 일부 주제(식품 탑차 동결 실태, 생존분석형 이탈 예측, 기록 위조)는 검색 깊이가 상대적으로 얕다. 다만 이 셋은 웹검색으로도 동료심사 선례가 나오지 않았다.
- Elsevier 논문 상당수는 초록을 API로 받지 못해 〔서지〕로 남겼다: Loisel 2022, Moureh 2009, Ben Taher 2021 ×2, Badri 2021, Koutsoumanis & Gougouli 2015, Göransson 2018b. 이 논문들의 결과 수치는 쓰지 않았다.
- Jedermann 2009의 최소 센서 수, Lafaye de Micheaux 2015의 침입량 수치는 원문을 확보하지 못해 싣지 않았다.
- 인용 수는 출처(OpenAlex/S2/Crossref)마다 다르다. 크기 비교용으로만 쓴다.
