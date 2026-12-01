# I. 동남아·대만 콜드체인 도로 운송 환경 — 열대 스트레스 시험과 엔진 현지화용

작성 2026-11-27. 대상 도시: 싱가포르, 호찌민, 하노이, 타이베이, 가오슝. 비교 기준은 서울이다.

이미 정리된 내용은 다시 쓰지 않았다. 위밋의 해외 법인 추진, 리젠트 로지스틱스 PoC, 해외 보도에 콜드아이가 빠져 있다는 점, 롯데글로벌로지스 동나이 콜드체인 센터는 `위밋 콜드아이 과제 통합 심층 조사/wemeet_business_customers_deep.md` 1절에 있다. 문 개방 물리(Gosney–Olama)와 제상 모양은 `A_물리_실측_데이터셋.md`와 `E_적재위치_하역관행_품목온도.md`에 있다. 한국 운행 패턴은 `D_한국_냉장탑차_운행실태.md`에 있다.

신뢰도 표기(D 노트와 같음)
- **원문 확인**: 해당 페이지·문서를 직접 열어 숫자를 확인함
- **요약만**: 검색 요약이나 2차 보도로만 확인함
- **업체 주장**: 회사·판매처·리서치 판매사 자료라 독립 검증이 없음
- **추정**: 근거를 조합한 내 판단
- **계산**: 공개 원자료로 내가 직접 계산함(방법을 함께 적음)

기후 계산의 원자료는 Open-Meteo Historical API(ERA5 재분석)다. 2021-01-01~2025-12-31 시간별 기온·상대습도·이슬점·일사를 도시 중심 좌표로 받았다(각 43,824시간). 생성기의 `weather.get_overseas()`가 쓰는 자료와 같다. 계산 스크립트는 세션 임시폴더에 있어 남지 않는다. 다시 만들려면 5장 끝의 식을 쓰면 된다.

---

## 0. 한눈에 — 스트레스 시험에 넣을 값

| 도시 | 외기·습도(ERA5 2021–25, 계산) | 배송 형태 | 차량 | 규정(운송 온도·기록) | 생성기 파라미터 변경 |
|---|---|---|---|---|---|
| **서울(기준)** | 연평균 12.2℃, 7월 일최고 29.9℃, 1월 −3.1℃. 절대습도 연평균 8.1 g/kg. 32℃ 이상 연 73시간 | D 노트: 야간 출발 식자재, 편의점 2파, 새벽 가정배송 | 1t 냉탑 중심, 엔진 직결식 | 냉장 0~10℃, 냉동 −18℃ 이하(기존 노트) | 현재 기본값 |
| **싱가포르** | 1년 내내 일평균 25.6~27.5℃, 일최고 29.0~30.8℃(ERA5. 기상청 MSS는 31~33℃). 상대습도 83~88%, 절대습도 18.8 g/kg(서울의 2.3배). 이슬점이 3℃를 넘는 시간 100% | 대형 3PL·냉동창고 → 소매·외식 B2B. 온라인 장보기는 **냉동기 없는 단열 상자**(RedMart 최대 8시간, Ninja Cold)가 많다 | 냉장·냉동차 **6,014대**(2025말). 총중량 3.5~7t가 54%, 3.5t 이하 33%. 10ft·14ft 로리, 24ft 박스 신규 투자 | SFA 안내: 냉장 **공기 4℃ 이하·심부 7℃ 이하**, 냉동 **−18℃ 이하·심부 −12℃ 이하**. SS 668(자율 인증), HSA GDP(의약품, 차량 매핑·모니터링) | 외기: 한국 7~8월 낮 수준을 1년 내내. 잠열·성에 계수 ↑(5.1). 차량 크기 ↑(로리). 패시브 상자 채널 신설. 냉장 경보 상한 10→4℃ 템플릿 |
| **호찌민** | 일평균 26.6~29.1℃, 3~4월 일최고 34.1~34.8℃(건기, 오후 상대습도 41~53%). 우기 5~11월 상대습도 81~87%. 32℃ 이상 연 717시간, 35℃ 이상 106시간 | **배송의 70%가 야간, 운행당 최대 4~5곳**(USDA·GCCA 2020). 전통시장 비중 큼(2019 소매 86%). B2C는 아이스박스 오토바이 | 전문 3PL 차량 1~14t(일본·한국산), 소형 도시배송은 **2t 미만 개조 밴(에어컨 냉각)**. ABA Cooltrans 약 200~300대 | 국가 차원의 도로 운송 온도 수치 규정은 못 찾음. 식품안전법 21조: "생산자 지침대로 보관 조건 유지". 냉장육 5℃ 미만·72시간(농업환경부, 보도) | 출발 시각 70%를 21~06시로. 정차 수 4~5/회전 × 다회전. 냉동기 끄기 확률 ↑. 건기 오후 35℃대 꼬리. 하역 장소 노상(침기 계수 1.0) |
| **하노이** | 1월 일평균 17.1℃(서울 늦봄), 6~7월 일평균 29.2~29.3℃·일최고 33℃·95분위 34.7℃. 연 35℃ 이상 89시간. 절대습도 15.7 g/kg | 시장 지출의 90% 이상이 전통시장(2020 보고서). 북부는 냉장 운송사가 적고 단거리 위주 | 남부와 같으나 업체 수가 적다 | 호찌민과 같음. **2t 이상 트럭은 순환3도로 안쪽에서 21~06시만 운행**(결정 01/2026) | 계절 대비가 커서 겨울은 한국 봄·가을, 여름은 서울보다 더움(7~8월 문 개방 열부하 서울 여름의 1.23배). 2t 이상은 출발을 21~06시로 강제 |
| **타이베이** | 7~8월 일최고 33.4℃(ERA5. 기상서 CWA 평년 34.8/34.2℃). 1월 15.8℃. 상대습도 75~80%. 연 35℃ 이상 70시간 | 편의점(7-ELEVEN·全家) 다온도 매장 배송, 택배 저온(黑貓·宅配通), 음식배달 오토바이 | 2020년 영업용 화물차 8.1만 대 중 **9,680대(12%)가 저온 화물 운송**. 1.75t·3.49t 냉장차(Lalamove) | GHP 준칙(2025-06-04 개정) 8조: **냉장 적재함 7℃ 이하, 냉동 적재함 −12℃ 이하**, 수령·적재·분류·하역 때 적재함 온도 **측정·기록**, 기록 5년 보존. 편의점 도시락 등 **18℃ 층** | 여름 장기(6~9월). 공회전 규칙: 상·하차 중 냉동차만 예외, 그 밖은 3분 뒤 정지(예보 최고 30℃ 초과일은 예외) → 대기 중 냉동기 정지 시나리오. 18℃ 채널 템플릿 |
| **가오슝** | 1년 내내 따뜻함(1월 18.9℃, 7월 28.7℃). 일최고는 ERA5 31.3℃(CWA 32.7℃). 절대습도 15.8 g/kg | 타이베이와 같은 체계로 추정(별도 자료 못 찾음) | 같음 | 같음 | 싱가포르와 타이베이의 중간. 생성기 `OVERSEAS`에 아직 없음 → 추가 권장 |

핵심 해석(추정): 열대 도시는 **"서울 한여름이 1년 내내"**에 가깝다. 낮 시간 문 개방 열유입(공기 엔탈피 차)을 계산하면, 싱가포르·호찌민의 연평균이 서울 7~8월 낮과 비슷하다(1.07~1.09배). 반면 서울 연평균과 비교하면 3.1배다. 하노이·타이베이·가오슝은 여름이 서울 여름보다 17~23% 더 무겁고, 겨울은 서울 봄·가을 수준이다. 그래서 한국 데이터로 학습한 엔진은 **새로운 영역보다는 '여름 비중 25% → 100%'라는 분포 이동**을 겪는다. 새 영역은 호찌민 건기(35℃대)와 하노이 6~7월의 고온 꼬리, 상시 결로, 소형 개조 밴, 야간 위주 배송, 규정 범위(4℃, −12℃, 18℃)다.

---

## 1. 기후와 냉동기 영향

### 1-1. 도시별 외기(ERA5, 2021–2025, 계산)

월평균(℃)과 습도. "일최고"는 하루 최고기온의 월평균이고 "14시 RH"는 14시 상대습도의 월평균이다.

| 도시 | 가장 더운 달 일평균 / 일최고 | 가장 서늘한 달 일평균 | 연 32℃↑ 시간 | 연 35℃↑ 시간 | 절대습도 연평균 | 14시 RH 범위 | 낮 최대 일사(월평균) |
|---|---|---|---|---|---|---|---|
| 서울 | 7월 26.1 / 29.9 | 1월 −3.1 | 73 | 17 | 8.1 g/kg | 42~68% | 417~739 W/m² |
| 싱가포르 | 5월 27.5 / 30.8 | 1월 25.6 | 100 | 0 | 18.8 | 67~75% | 703~833 |
| 호찌민 | 4월 29.1 / 34.1(3월 34.8) | 12월 26.6 | 717 | 106 | 18.1 | 41~77% | 744~896 |
| 하노이 | 6월 29.3 / 33.0 | 1월 17.1 | 527 | 89 | 15.7 | 53~74% | 437~780 |
| 타이베이 | 7월 29.2 / 33.4 | 1월 15.8 | 511 | 70 | 14.6 | 64~71% | 368~814 |
| 가오슝 | 7월 28.7 / 31.3 | 1월 18.9 | 105 | 0 | 15.8 | 57~78% | 607~835 |

- 출처: Open-Meteo Archive API(ERA5) — 계산. 야간(21~05시) 평균 기온은 서울 10.1℃, 싱가포르 25.1, 호찌민 25.5, 하노이 22.3, 타이베이 21.3, 가오슝 23.3℃다(계산). 열대 도시는 **야간 배송도 서울 여름 낮 수준의 외기**에서 이뤄진다.
- **ERA5는 관측소보다 낮 최고가 약 1.4℃ 낮다.** CWA 1991–2020 평년의 7월 평균 최고는 타이베이 34.8℃, 가오슝 32.7℃다(원문 확인, [CWA 평균최고](https://www.cwa.gov.tw/V8/E/C/Statistics/MonthlyMean/MOD/Taiwan_meantxmax.html)). ERA5는 33.4℃, 31.3℃였다. 같은 평년 7월 상대습도는 타이베이 70.7%로 ERA5(78.2%)보다 낮다(원문 확인, [CWA 상대습도](https://www.cwa.gov.tw/V8/E/C/Statistics/MonthlyMean/MOD/Taiwan_rh.html)). 싱가포르 기상청은 "최저 23~25℃, 최고 31~33℃, 새벽 90% 이상, 오후 약 60%, 연평균 상대습도 약 82%"라고 적는다(원문 확인, [MSS Climate of Singapore](https://www.weather.gov.sg/climate-climate-of-singapore/)). ERA5는 일최고 29~31℃, 상대습도 83~88%라서 역시 덜 덥고 더 습하게 나온다. 즉 **ERA5는 열대 스트레스를 낮게 잡는다.**
- 한국 쪽 생성기 외기가 기상청 관측(`kma`, `datagokr`)이고 해외가 ERA5라면, 두 지역 차이가 실제보다 작게 보인다(추정). 비교 실험에서는 서울도 ERA5로 돌리거나, 해외 낮 최고에 +1~1.5℃ 보정을 시나리오로 따로 두는 것이 낫다.
- 베트남 공식 평년값(QCVN 02:2022/BXD 표 A.3, NCHMF)은 원문을 열지 못했다. 7장에 적었다.

### 1-2. 문 개방 열유입과 결로·성에(계산)

문을 열 때 들어오는 열은 바깥 공기와 안쪽 공기의 **엔탈피 차**에 비례한다(Gosney–Olama 식의 (h_out − h_in) 항, A 노트). 같은 문 개방이라도 습한 곳에서는 수증기가 증발기에 얼면서 나오는 잠열이 크다. 냉장 안쪽은 3℃ 포화, 냉동은 −20℃ 포화로 두고 06~18시 평균을 냈다.

| 도시 | 냉장 Δh(kJ/kg) 낮 평균 | 서울 연평균 대비 | 서울 7~8월 낮 대비 | 냉동 수분차 ΔW(g/kg) 낮 평균 | 서울 연평균 대비 | 7~8월 잠열/현열(냉장·냉동) |
|---|---|---|---|---|---|---|
| 서울 | 19.6 | 1.00 | 0.35 | 7.5 | 1.00 | 1.27 · 0.87 |
| 싱가포르 | 61.2 | 3.13 | 1.09(연평균), 7~8월 1.10 | 18.2 | 2.44 | 1.42 · 0.95 |
| 호찌민 | 59.9 | 3.06 | 1.07(연평균), 7~8월 1.14 | 17.2 | 2.31 | 1.45 · 0.97 |
| 하노이 | 50.9 | 2.60 | 1.23(7~8월) | 15.1 | 2.02 | 1.50 · 1.01 |
| 타이베이 | 47.2 | 2.41 | 1.17(7~8월) | 14.0 | 1.88 | 1.32 · 0.92 |
| 가오슝 | 51.6 | 2.64 | 1.18(7~8월) | 15.1 | 2.02 | 1.46 · 0.98 |

- 서울 7~8월 낮의 냉장 Δh는 56.2 kJ/kg다. 싱가포르는 가장 서늘한 달도 57.7, 가장 더운 달은 64.8이다(계산).
- **결로**: 이슬점이 3℃를 넘는 시간이 서울은 62%이고, 다섯 도시는 99~100%다(계산). 열대에서는 문을 열 때마다 냉장 화물·내벽·센서 표면에 이슬이 맺힌다고 봐야 한다. 냉동 화물을 꺼낼 때는 서리가 낀다.
- **성에**: 성에가 쌓이는 양은 대략 들어온 공기량 × (바깥 절대습도 − 증발기 표면 포화습도)에 비례한다. 냉동 기준으로 열대 도시는 서울 연평균의 1.9~2.4배, 서울 한여름의 1.0~1.1배다(계산). 수요형(demand) 제상이라면 제상 간격이 서울 연평균의 약 1/2로 줄고, 시간형 제상이라면 제상 직전 능력 저하가 더 깊어진다(추정).
- 학술 근거는 정성적이다. IIR 2015 실험(Lafaye de Micheaux 외)은 냉장차 문 개방에서 "잠열 부하가 현열에 비해 무시할 수 없다"고 보고했다(초록만, [IIR fridoc 31426](https://iifiir.org/en/fridoc/experimental-investigation-of-energy-balance-during-the-door-opening-of-31426)). IIR 2018(Suquet 외)은 배송 중 문 개방이 차량 내벽과 증발기에 결로·성에를 만든다고 적는다(초록만, [IIR fridoc 33416](https://iifiir.org/en/fridoc/effects-of-door-openings-during-deliveries-in-refrigerated-transport-33416)). USDA 기술보고서 TB1375는 문 개방 공기교환을 헬륨 추적자로 재고, 문 개방 냉각부하가 "냉동기 선정의 지배적 요인일 수 있다"고 했다(요약만, [ageconsearch TB1375](https://ageconsearch.umn.edu/record/171539/files/tb1375.pdf)). **열대 배송에서 문 개방 1회당 상승폭이나 제상 빈도를 잰 공개 실측은 찾지 못했다.**

### 1-3. 냉동기 능력과 외기(32~38℃)

- 운송 냉동기 능력은 보통 **ATP 조건 외기 30℃**에서 표기한다. 캐리어 Supra(인도 판매 사이트) 표는 모두 "A.T.P. Conditions at 30° C ambient"다. 예: Supra 1250 엔진 구동 0℃ 12,050 W, −20℃ 6,990 W. 전기 대기(스탠바이) 구동은 0℃ 9,100 W, −20℃ 6,300 W다(원문 확인, [Carrier Supra 1250](https://www.carrier.com/truck-trailer/en/in/products/in-truck-trailer/truck/supra-1250)).
  - 계산: 스탠바이 능력은 엔진 구동의 **76~86%**다(0℃: 1250 75.5%, 1150 84.8%, 550 85.6%. [Supra 1150](https://www.carrier.com/truck-trailer/en/in/products/in-truck-trailer/truck/supra-1150) 원문 확인).
- **외기 40℃ 권장 적재함 크기**: 같은 표에서 Supra 750은 0℃ 적재함 54→39 m³, −20℃ 38→31 m³로 줄어든다. 850은 65→46, 55→43이고 1050은 77→55, 65→51이다(원문 확인). 줄어드는 비율은 0℃에서 0.71~0.72, −20℃에서 0.78~0.82다.
  - 해석(추정): 이 감소의 대부분은 단열 상자 열부하가 내외 온도차에 비례해 커지는 것(0℃ 상자 30→40K는 1.33배, −20℃ 상자 50→60K는 1.2배)으로 설명된다. 그래서 이 표만으로는 **장비 능력 자체가 몇 % 떨어지는지 분리되지 않는다.**
- 아시아 소형 장비는 35℃ 기준 표기가 보인다. 미쓰비시중공업 TDJS35SA는 "외기 35℃"에서 0℃ 3,750 W, −18℃ 2,250 W, −25℃ 1,700 W다. 같은 계열 SCE는 30℃ 기준이다(원문 확인, [MHI TDJS35](https://www.mhi.com/group/mth/business/reefer/products/direct-driven/tdjs35.html)). 모델이 달라 30℃ 대 35℃ 감소율을 계산할 수는 없다.
- **외기 1℃당 능력 감소율의 공개 수치는 찾지 못했다.** 생성기의 `derate = 1~2%/℃(30℃ 기준)`은 근거 없는 가정으로 남는다. 열대에서는 낮 시간의 17~37%가 30℃ 이상이다(싱가포르 19%, 호찌민 37%, 하노이 23%, 타이베이 21%, 가오슝 17%; 서울 4%, 계산). 그래서 이 가정이 결과를 크게 바꾼다.
- 정리(추정): 설계 여유 1.75배(선정 지침, 요약만, [Scribd 선정 안내](https://www.scribd.com/document/611028898/2012selectionguide))인 냉장차가 외기 38℃를 만나면, 상자 부하는 30℃ 대비 (38−3)/(30−3) = 1.30배가 되고 일사가 더해진다. 능력 감소를 0~10%로 잡으면 여유는 1.75 × (0.9~1.0) / 1.30 ≈ **1.2~1.35배**로 줄어든다. 문을 자주 여는 다중배송에서는 회복 시간이 눈에 띄게 길어질 수준이다.

---

## 2. 시장·배송 형태

### 2-1. 베트남(호찌민·하노이)

**구조**
- 2019년 식품·음료 소매 510억 달러 중 전통 소매(재래시장·영세 점포)가 440억 달러, **86%**다. 하노이는 과일·채소·육류·계란 지출의 90% 이상이 재래시장에서 일어난다(원문 확인, USDA 신흥시장 프로그램·GCCA, *Cold Chain in Vietnam* 2020, p.16, [GCCA PDF](https://www.gcca.org/wp-content/uploads/2024/02/2022-GCCF-Vietnam-Cold-Chain-Assessment.pdf)). 같은 보고서는 시장 규모를 1.69억 달러(세계은행 2019 인용)로 적는다. 리서치 판매사는 2024년 약 12억 달러로 추정해 정의 차이가 크다(업체 주장, [Ken Research](https://www.kenresearch.com/vietnam-cold-chain-refrigerated-logistics-market)).
- 돼지고기는 아직 '따뜻한 고기(hot meat)' 선호가 강하다. 냉장·냉동 돈육은 시장의 "약 5%"이고, 호찌민의 하루 돈육 중 현대식 공급망 물량은 "70~80%뿐"이다(원문 확인, [Viet Nam News 2025-07-07](https://vietnamnews.vn/economy/1720898/clean-meat-warm-habits-viet-nam-grapples-with-hygiene-gaps.html)).

**차량과 운송사**
- 운송은 두 종류다. (i) ABA Cooltrans, Tan Nam Chinh 같은 신규 전문사의 **1~14t 전문 냉동차**: 실시간 정보, GPS, 온도 데이터로거, 다온도. "대부분 일본·한국에서 수입". (ii) 영세 운송사의 **개조 냉동차**: 도시배송용 소형, 국산(THACO 등), **2t 미만**이 대부분. 개조 밴은 **에어컨을 달아 냉각**하는데, 상부 덕트가 없어 냉기가 고르게 돌지 않는다(원문 확인, ERIA Khoi 외 2019 p.88, [ERIA 3장](https://www.eria.org/uploads/media/7_RPR_FY2018_11_Chapter_3.pdf); 같은 내용 GCCA p.26). ERIA는 2t 미만 개조차 가격을 5억~7억 동으로 적는다.
- 차량 대수(모두 회사 웹사이트 기준): ABA 200대(1~14t), Tan Nam Chinh 100대, Tan Bao An 35대(0~5℃, −25~−18℃), Binh Minh Tai 30대(1.4~18t), Konoike Vina 15대(2016년, 5~15t)다(원문 확인, ERIA 표 3.5 p.90). GCCA 2020은 "냉동 운송 경쟁사 10곳, 최대 400대"라고 적는다(원문 확인, p.26).
- 최근 값: ABA는 2026년 중반 "자체 냉동차 약 200대", 하노이·호찌민 냉동창고 합계 약 37,000 팔레트다. 고객은 Bach Hoa Xanh, Vinmart, Masan이다(원문 확인, 투자사 페이지, [Mekong Capital](https://www.mekongcapital.com/our-investment/aba-cooltrans-2/)). ABA 자체 사이트는 "약 300대, 하루 약 5,000개 배송지"라고 적어 숫자가 다르다(업체 주장, [aba.com.vn](https://aba.com.vn/en/)). 300대로 나누면 차량당 하루 약 17곳이다(계산, 업체 주장 기반).
- 플랫폼 차량: THACO 조립 Kia K200·K250(봉고 계열), 현대 Porter H150에 냉동 적재함을 얹은 매물이 흔하다. H150 냉동차 매물 하나는 "한국 Thermal Master 냉동기, −18℃, 적재 1,150 kg"이다(업체 주장, 판매 게시물, [Chợ Tốt](https://xe.chotot.com/mua-ban-thanh-pho-thuan-an-binh-duong/133786333.htm)). **한국 1t 냉탑과 같은 차대**가 현지 도시배송에 쓰인다는 점은 한국 데이터의 이전 가능성을 높인다(추정).
- 리서치 판매사는 냉동차 1,499대(2024)라고 하고, 2019년 미국 상무부는 냉장 트럭·밴 700대라고 했다(둘 다 요약만, [Ken Research](https://www.kenresearch.com/vietnam-cold-chain-refrigerated-logistics-market), [trade.gov](https://trade.gov/market-intelligence/vietnamese-cold-chain-food-market)). 공식 총계는 없다고 ERIA가 명시한다(원문 확인, p.88).

**배송 패턴**
- 호찌민 시내는 러시아워 통행 제한 때문에 **배송의 70%가 야간**이고 **운행당 최대 4~5곳**이다(원문 확인, GCCA p.27). 같은 보고서에 "화물차 시내 통행은 21:00~09:00 비혼잡 시간에만"이라는 서술도 있다(p.27, 2020년 기준).
- B2C는 아이스박스를 뒤에 단 오토바이로 배송하는데, "더운 날에는 아이스박스가 저온을 유지하지 못한다"(원문 확인, ERIA p.89, GCCA p.19). 수입 신선 농산물 유통사 한 곳은 "쿨러팩과 온도 태그를 단 오토바이"로 배송하고, 편의점은 중앙 물류센터 없이 점포 직배송이 많다(원문 확인, GCCA p.30).
- 많은 매장에 **냉장 하역장이 없어 하역을 바깥 더위 속에서 한다**(원문 확인, GCCA p.27). 공차 회송률은 50~70%다(원문 확인, GCCA p.26).
- 음식배달 GMV는 2025년 약 21억 달러, ShopeeFood·GrabFood가 각각 48%다(요약만, Momentum Works 인용, [VnExpress](https://e.vnexpress.net/news/business/data-speaks/vietnamese-spend-2-1b-on-food-delivery-in-2025-5011109.html)). GrabMart는 15~30분 배송을 내세운다(요약만, [Viet Nam News](https://vietnamnews.vn/economy/1723090/super-apps-wage-billion-dollar-race-for-viet-nam-s-digital-shopping-carts.html)).

**통행 제한**
- **하노이**(결정 01/2026/QĐ-UBND, 2026-01-15 시행, 순환3도로 안쪽): 2t 미만은 "러시아워 외, 즉 09:00~16:00와 19:30~24:00"에 운행할 수 있고, **2t 이상은 21:00~06:00만** 운행할 수 있다(원문 확인, [LuatVietnam](https://luatvietnam.vn/giao-thong/nam-2026-nhung-loai-xe-tai-nao-bi-cam-vao-noi-do-863-107963-article.html); [The Investor 2026-03-23](https://theinvestor.vn/most-pickup-trucks-face-nighttime-only-access-to-inner-hanoi-d18671.html)). 냉장·신선식품 예외는 기사에 없다. 적재 950 kg 미만 픽업·밴은 승용차로 분류된다(QCVN 41:2019 3.24, 같은 기사).
- **호찌민**: 경트럭(450 kg~2.5t)은 06~09시와 16~20시 금지, 2.5t 이상은 06~22시 금지, 950 kg 미만 밴은 제한이 없다고 한 물류사 블로그가 정리했다(결정 23/2018 인용, 요약만, [GHN 2026-05 갱신](https://ghn.vn/blogs/thong-tin-giao-hang/gio-cam-tai-tphcm)). 2026년에 금지 기준을 **2.5t → 1t, 06~22시**로 낮추는 초안이 논의됐다. 채택 여부는 확인하지 못했다(요약만, [Tiền Phong](https://tienphong.vn/tphcm-du-kien-cam-o-to-tai-tren-1-tan-xe-khach-tren-29-cho-vao-noi-do-tu-6-22h-post1843158.tpo)). 2027년 7월 도심 저배출구역 시범도 제안됐다(요약만, [SCMP](https://scmp.com/news/asia/southeast-asia/article/3365307/vietnams-ho-chi-minh-city-plans-low-emission-zone-clear-downtown-air)).

### 2-2. 싱가포르

- **차량 통계(공식)**: 2025-12-31 기준 냉장·냉동차(Refrigerated Vehicles) **6,014대**로 화물·기타 차량 142,696대의 4.2%다. 최대적재총중량(MLW)별로는 3.5t 이하 2,011대(33%), **3.5~7t 3,232대(54%)**, 7~11t 225대, 11~16t 439대, 16~20t 86대, 26t 초과 21대다. 2023년 5,937대, 2024년 5,993대였다(원문 확인 + 비율 계산, [LTA MVP01-9](https://www.lta.gov.sg/content/dam/ltagov/who_we_are/statistics_and_publications/statistics/pdf/MVP01-9_GVP_by_MLW.pdf)). 한국 1t 냉탑(총중량 약 3t대)에 해당하는 것은 3.5t 이하 구간이고, 주력은 그보다 한 단계 큰 10~14ft 로리로 보인다(추정).
- 차량 공유 플랫폼 Lalamove는 2020년 **10ft·14ft 냉장 로리**를 내놓았다. 냉장 0~10℃, 냉동 −15℃이고, 도매상은 "한 번에 20곳 이상" 다중배송을 한다고 적었다(업체 주장, [Lalamove 2020-12-28](https://www.lalamove.com/en-sg/blog/deliver-even-fresher-with-lalamoves-refrigerated-trucks)). 여기서 '냉장 0~10℃'는 SFA의 공기 4℃ 이하 안내(3장)와 맞지 않는다. 시장 관행과 규정 사이에 간극이 있다는 신호다(추정).
- 리스사 Skylink는 2026-08에 S$300만을 들여 **24ft 냉장 박스트럭**을 들이고, 2026-10부터 인도한다고 발표했다. 냉장식품 유통망 고객과 맺은 3년 S$220만 계약이 계기다(요약만, [Treasury Today](https://treasurytoday.com/?p=122244)).
- 냉동창고 사례: Jurong Cold Store는 SS 668 도입 뒤 "배송 트럭이 −18℃를 유지하는지 확인"하는 절차를 전사에 적용했다. 그 전에는 온도 이탈로 4~5 팔레트(최대 5t)를 잃은 적이 있고 연 손실이 5% 이상이었다고 한다. 도입 첫 3개월에 $5만을 절감했다고 주장한다(업체 주장, Enterprise Singapore 사례, [EnterpriseSG](https://www.enterprisesg.gov.sg/resources/inspiring-stories/jurong-cold-store)). 같은 글에 SS 668이 입고 구역 이송을 **30분**으로 제한한다는 서술이 있다(요약만, 표준 원문 미확인).
- **온라인 장보기는 냉동기 없는 쪽으로 갔다.** RedMart는 냉동탑차 대신 일반 트럭을 쓴다. 재사용 단열재와 "산업용 아이스 플레이트"를 넣은 토트로 "최대 8시간 넘게, 고객 문 앞까지" 온도를 유지한다고 한다. 냉동탑차는 일반 트럭의 "최대 3배" 비용이라고 했다(업체 주장, 2019, [FoodNavigator](https://www.foodnavigator.com/Article/2019/05/06/Unbroken-cold-chain-How-Redmart-keeps-food-deliveries-fresh-without-traditional-cold-chain-in-the-heat-of-Singapore/)). Ninja Van의 'Ninja Cold'도 동력 없는 단열 상자다(업체 주장, 수치 없음, [Ninja Van](https://www.ninjavan.co/en-sg/blog/temperature-controlled-delivery)).
- 대형 3PL: Lineage가 Mandai Link Logistics를 인수해 싱가포르에 진출했다(제목만 확인, 요약만, [refindustry](https://refindustry.com/news/lineage-logistics-acquires-mandai-link-logistics-for-major-expansion-into-singapore/)). SCS Global, FairPrice·GrabMart의 냉장 배송 방식, Swire Cold Chain의 싱가포르 차량 운영은 이번에 확인하지 못했다.
- 통행: 시간대별 트럭 통행 금지는 찾지 못했다(ERP는 혼잡 통행료다). 공회전 규칙은 4장에 적었다.

### 2-3. 대만(타이베이·가오슝)

- 2020년 영업용 화물차 약 8.1만 대 중 **약 9,680대(12.0%)가 저온 화물**을 실었다. 전년 대비 41.9% 늘었고 2017년의 두 배가 넘는다(원문 확인, 未來流通研究所 산업지도, [數位時代 2022-01-27](https://www.bnext.com.tw/article/67513/cold-chain-logistics-map)).
- 같은 자료의 업체(원문 확인, 모두 업체 발표 기반): 저온 택배 점유 1위는 統一速達(黑貓宅急便), 2위는 台灣宅配通이다. 新竹物流는 2021년 온도관리 차량 200대 이상을 늘렸다. 全家 계열 全台物流는 가오슝 岡山 다온도 센터(2018~)를 운영한다. 嘉里大榮, 統昶行銷(통일그룹 저온물류)도 있다. Lalamove 대만은 **1.75t·3.49t 냉장차 약 100대**다. 7-ELEVEN·全家는 2021년 '저온 점포 간 배송'을 시작했다. 음식배달(foodpanda, Uber Eats 등)은 보온·보냉 가방을 실은 오토바이다.
- 통일그룹은 상온(捷盟), 저온(統昶), 다온도 매장 배송(捷盛)을 계열사별로 나눈다(요약만, [數位時代](https://www.bnext.com.tw/article/67801/uni-president-logistics-park)).
- **18℃ 층**: 대만 편의점 도시락·주먹밥 같은 '鮮食'은 일본 방식대로 18℃ 안팎에서 생산·배송해 왔다. 萊爾富는 유통기한이 24시간뿐이라 4℃ 鮮食을 개발했다(요약만, [FoodNEXT](https://www.foodnext.net/issue/paper/5234460204)). 7-ELEVEN 鮮食 관리 온도를 "18℃±2℃"로 적은 글도 있다(요약만, 출처 불명확). **한국 엔진의 '냉장 0~10℃ / 냉동 −18℃' 이분법에 없는 온도대**다.
- 통행: 타이베이는 시 전체 시간대 금지가 아니라 **노선별 공고**다(예: 특정 도로 6.5t 이상 06~09시·16~19시 금지). 10t 초과 대형차는 통행증이 필요하다(요약만, [타이베이시 금지노선표](https://www-ws.gov.taipei/001/Upload/456/relfile/22396/3462754/01274945-693b-4258-ac96-41c2caf553a1.pdf), [UDN](https://udn.com/news/story/7323/9330061)). 가오슝 자료는 찾지 못했다.

### 2-4. 아세안 공통 지침

- 'ASEAN–Japan 콜드체인 물류 가이드라인'(2018-11, 2017년 제15차 아세안–일본 교통장관회의 승인 사업)은 온도대를 **냉동 −18℃ 이하(참치 −40℃ 미만), 냉장 −18~+10℃, 정온 +5~+18℃**로 나눈다. 운송사에게는 다음을 권고한다. "적재 전 예냉 확인", "외기 노출 시간 한도", "**적재함 온도를 실시간으로 보고 기록하는 통신 체계**", "**설정 범위를 크게 벗어나면 알리는 경보 체계**", "비상시 외 운행 중 문 열지 않기", "기상·혼잡·과거 운행시간을 고려한 경로 결정"(원문 확인, pp.2, 19~22, [MLIT PDF](https://www.mlit.go.jp/common/001444815.pdf)). 구속력은 없다.

---

## 3. 규정·표준

| 구분 | 냉장 | 냉동 | 기록·경보 | 성격 | 근거 |
|---|---|---|---|---|---|
| 한국(참고) | 0~10℃ | −18℃ 이하 | 기록계(10분 간격 기록 등, D 노트) | 법정 | 기존 노트 |
| 싱가포르 SFA 운송 안내 | 공기 **4℃ 이하**, 심부 7℃ 이하 | 공기 **−18℃ 이하**, 심부 −12℃ 이하 | 안내문에는 기록 요건 없음 | 교육자료(2024-10 파일) | 원문 확인, [SFA 안내문](https://www.sfa.gov.sg/docs/default-source/educational-materials/transport-frozen-and-chilled-food.pdf) |
| 싱가포르 육류 운송 규칙(WMFA) | 4℃ 이하 | −18℃ 이하(심부 7℃/−12℃) | 냉장차에 **기록 온도계** 요구, 검사관 정차·검사 권한 | 법정(육류·수산) | 요약만(SSO 403), [WMFA1999-R5](https://sso.agc.gov.sg/SL/WMFA1999-R5) |
| 싱가포르 SS 668(2020, 5부) | 표준 본문 유료 | 같음 | 1부: 온도·시간 측정, 콜드체인 검증. 인증 감사는 1부 | **자율 인증** | 요약만, [TÜV SÜD](https://www.tuvsud.com/en-my/services/auditing-and-system-certification/ss-668), [SS eShop](https://www.singaporestandardseshop.sg/Product/SSPdtDetail/b1eba146-150e-4bd7-b73d-4237c8208431) |
| 싱가포르 HSA GDP(의약품) | 라벨 조건 | 라벨 조건 | "냉장차·운송용기가 주된 온도관리 수단이면 **매핑·모니터링**", 이탈 처리 절차, 냉장실 경보·예비전원 | 수입·도매업자 의무 | 원문 확인(2020-09 초안본 GUIDE-MQA-013-011, 15~17쪽), [HSA PDF](https://isomer-user-content.by.gov.sg/409/daa8e2a1-d318-49f0-b58d-0cc46c229d60/hsa-guidance-notes-on-gdp_nov-2020.pdf) |
| 대만 食品良好衛生規範準則(2025-06-04 전면개정) 8조 | 적재함 **7℃ 이하** | 적재함 **−12℃ 이하** | 매일 수령·적재·분류·하역 때 **적재함 내부 온도를 측정하고 기록**(8조 1항 6호). 기록 **5년 보존**(11조). 물류업자는 제조사 설정 온도대로 운송(23조). 배달 플랫폼은 "외송 시간·온도 관리"(25조 6호) | 법정, 모든 식품업자 | 원문 확인(비공식 사본, [6laws](https://6laws.net/6law/law3/食品良好衛生規範準則.htm)) + 보도자료 원문 확인([衛福部](https://www.mohw.gov.tw/cp-16-82682-1.html)) |
| 대만 냉동식품 정의 | — | 제품 중심 −18℃ 이하 | — | 법정 | 요약만 |
| 베트남 식품안전법 55/2010 21조 | 수치 없음 | 수치 없음 | "생산·판매자 지침에 따라 운송 내내 보관 조건 보장". 도시의 신선식품 운송로는 관할 기관이 정함 | 법정 | 원문 확인, [21조](https://hethongphapluat.com/luat-an-toan-thuc-pham-2010/dieu-21) |
| 베트남 냉장육 | **5℃ 미만**, 72시간 내 진열 철수. 온도 미관리 고기는 상온 8시간 | — | — | 농업환경부 규정(번호 미확인) | 원문 확인(기사), [Viet Nam News](https://vietnamnews.vn/economy/1720898/clean-meat-warm-habits-viet-nam-grapples-with-hygiene-gaps.html) |
| 베트남 TCVN(Codex 계열) | TCVN 12429:2018 냉장육 | 급속냉동 −18℃(TCVN 9771:2013, 11511:2024) | — | 국가표준 | 요약만 |
| ASEAN–Japan 지침 | −18~+10℃ | −18℃ 이하 | 실시간 모니터링·경보 권고 | 권고 | 원문 확인(2-4) |

해설
- **대만은 2024년 초안보다 완화된 채로 확정된 것으로 보인다.** 2024-01-18 예고안에는 "냉장 온도를 동결점 이상 4℃ 이하로", "냉장·냉동 저장설비에 **온도 이상 경보장치**"가 있었다(요약만, [식약서 예고](https://www.fda.gov.tw/tc/newsContent.aspx?cid=4&id=31086)). 그런데 2025-06-04 공포본 사본에서는 4℃와 경보장치 조문을 찾지 못했다(원문 확인, 비공식 사본). 공식본으로 대조가 필요하다.
- **대만의 냉동 −12℃는 '적재함 공기' 기준**이다. 한국·싱가포르의 −18℃ 공기 기준보다 느슨하다. 대신 **상·하차 시점마다 측정·기록**을 요구하므로, 연속 기록에서 그 시점 값을 뽑아 주는 기능이 바로 쓸모가 있다(추정).
- **싱가포르의 공기 4℃ 기준**은 한국 0~10℃보다 상한이 6℃ 낮다. 같은 냉장차를 같은 방식으로 운영해도 경보 상한 초과가 훨씬 많아진다(5-2).
- **베트남은 수치형 운송 온도 의무를 찾지 못했다.** 2020년 보고서도 "규제 틀은 있지만 집행이 핵심 과제"라고 적는다(원문 확인, GCCA p.32). 수요는 규정보다 수출업체·현대 유통·외국계 고객의 요구에서 나올 가능성이 크다(추정).
- 과제 지시에 있던 'TR 99'는 싱가포르 표준 목록에서 확인하지 못했다. SS 668이 이전 TR·CP를 대체했다는 보도는 있다(요약만).

---

## 4. 문제 사례·손실

**베트남**
- 식품 손실은 연 880만 t, 39억 달러(GDP의 2%, 농업 GDP의 12%)로 추정된다. 수확 단계 부패는 20% 가까이 된다(원문 확인, GCCA p.24. 원 출처는 Food Logistics 기사).
- 운영 문제(원문 확인, GCCA p.27·p.30):
  - "운송 중 **냉동기 발전기(genset)를 꺼서** 화물이 데워진다"
  - "냉동기 정비 문제가 잦다"
  - "**운영자가 냉각장치를 끄는 것**이 가장 큰 온도 문제"
  - "고객 대부분이 연간 이력 데이터를 지운다"
- 살모넬라 오염은 전통 도축장에서 최대 52%, **도심을 지나는 오토바이 운송 중에는 최대 60%**로 올라간다(ILRI 연구 인용, 원문 확인, Viet Nam News 2025).
- 전력: 2023년 5~6월 북부 순환 정전의 비용을 세계은행이 14억 달러로 추정했다(요약만, [VnExpress](https://e.vnexpress.net/news/economy/power-outages-cost-vietnam-1-4b-world-bank-4640388.html)). 박닌의 한 식품가공업체는 냉동창고를 돌리려 하루 1,100만 동(약 473달러)짜리 발전기를 썼다(요약만, [VnExpress](https://e.vnexpress.net/news/business/economy/northern-power-shortage-acts-as-drag-on-economic-output-4616466.html)). GCCA도 "전력 공급이 불안정하다"고 적는다(원문 확인, p.30).
- 냉동 장비 기술자가 부족하고 예비 냉동 시스템이 제한적이다(원문 확인, GCCA p.29).

**대만**
- 2014-07 신베이시 소비자보호처가 11개 물류사 차량 15대를 점검했다. 6대(40%)가 보관온도 미달이었고, 宅配通 냉동차 한 대는 적재함 **32.8℃**였다. **15대 모두 종이 온도기록이 없었다**(원문 확인, [風傳媒 2014-07-16](https://www.storm.mg/article/33468)). 같은 해 후속 점검에서는 48대 중 35대(약 73%)가 미달이었다는 보도가 있다(요약만). 업체는 "문을 여닫아 생긴 일시적 차이"라고 반박했다(요약만).
- 2017-01 식약서가 4대 물류사 냉장·냉동차 96대를 점검한 결과 94대가 적합했다. 부적합 사유는 냉장·냉동품 혼적과 적재함 온도 미달이었다(원문 확인, [衛福部 2017-01-11](https://www.mohw.gov.tw/cp-16-9228-1.html)). 3년 사이 개선된 모습이지만, 표본이 대형 4사뿐이다.

**싱가포르**
- 공개된 운송 온도 위반·손실 통계는 찾지 못했다. 업체 사례로 Jurong Cold Store의 과거 손실(연 5% 이상, 이탈 1회에 최대 5t)이 있다(업체 주장).

**아세안 일반**
- 방콕 근교에서 냉동기 없는 컨테이너 트럭으로 19~05시(7시간) 배송한 닭 소시지 온도가 6.5℃에서 10.3℃로 올랐다(요약만, 출라롱꼰대 학위논문 2012, [Chula ETD](https://digital.car.chula.ac.th/chulaetd/61982)). 야간 배송이라도 냉동기 없이는 7시간에 약 4℃가 오른다는 단일 사례다.
- **동남아 냉장차의 이탈 시간 비율, 문 개방당 상승폭 같은 실측 통계는 찾지 못했다**(7장).

---

## 5. 엔진·가상데이터에 주는 시사점

### 5-1. 생성기(이도겸 v2, `이도겸/synth/physics.py`·`weather.py`, 브랜치 data/lee-dogyeom-synth) 파라미터

현재 구현을 읽고 확인한 점이다(코드는 고치지 않음).
- 해외 외기는 `weather.OVERSEAS`의 싱가포르·호찌민·하노이·타이베이 4곳에서 ERA5로 가져온다. 가오슝은 없다.
- 잠열 몫은 `latent = q_door × clip((RH−30)/100, 0, 0.6)`로 성에 지표 F에만 쌓인다. Q_unit에서 잠열을 빼지는 않는다.
- 능력 감쇠는 `max(0.2, 1 − derate·(T_amb − 30))`이고 `derate`는 U(0.01, 0.02)다. 30℃ 아래에서는 1보다 커진다.
- 일사 가산 `solar_gain`은 800 W/m²에서 3~6℃다.

| 파라미터 | 현재 | 바꿀 값·시나리오 | 근거 | 신뢰도 |
|---|---|---|---|---|
| 외기 자료 | 한국은 관측소(또는 ERA5), 해외는 ERA5 | (a) 서울도 ERA5로 맞춘 비교 1벌 (b) 해외 낮 최고 +1.0~1.5℃ 보정 시나리오 (c) 가오슝(22.627, 120.301, Asia/Taipei) 추가 | CWA·MSS 대비 ERA5 낮 최고 약 −1.4℃ | 계산 + 원문 확인 |
| 잠열 계수 | 상대습도 기반 계수, 최대 0.6 × 현열 | **절대습도 기반**: 잠열 = ṁ·max(W_amb − W_sat(T_air), 0)·h_fg. 7~8월 잠열/현열은 냉장 1.3~1.5, 냉동 0.9~1.0, 서울 연평균 냉동 0.55 | 1-2 계산 | 계산 |
| 잠열의 냉동기 부담 | 성에(F)만 증가 | 문 개방 중·직후 잠열 일부를 Q_unit 사용량에 더해 회복을 늦춤(비율 0.3~0.7, 보정 대상) | 물리 추정 | 추정 |
| 성에 증가 속도 | 상대습도 비례 | 냉동 기준 서울 연평균의 1.9~2.4배(열대), 서울 한여름의 1.0~1.1배 | 1-2 계산 | 계산 |
| 제상 | 국산형 3h 시간형 등 | 시간형은 유지하되 κ·F 상한 도달 빈도 ↑. 수요형 제상 비율이 있다면 간격 ×0.4~0.6 | 위 비율 | 추정 |
| 능력 감쇠 `derate` | 1~2%/℃ | 기본 0.5%/℃와 상한 2%/℃ 두 시나리오. 30℃ 미만에서 1 초과 상한을 1.0~1.1로 자르는 안을 검토(한국 겨울 능력이 과대해지는 문제) | 공개 감쇠율 없음(1-3) | 추정 |
| 스탠바이 | 한국 8% | 능력 ×0.76~0.86(캐리어 표). 베트남은 전원 불안정 → 스탠바이 중단 사건 추가 | 1-3, 4장 | 원문 확인 + 추정 |
| 일사 | 데이터 그대로 | 싱가포르·호찌민·가오슝은 낮 최대 일사가 1년 내내 600~900 W/m²(서울 11~2월 420~550의 1.5~2배). 하노이·타이베이 겨울은 서울과 비슷 | 1-1 | 계산 |
| 출발 시각 | 한국 혼합분포 | 호찌민: 70%를 21~06시. 하노이: 2t 이상은 21~06시만, 2t 미만은 09~16시·19:30~24시. 싱가포르·대만은 한국 분포 유지(자료 없음) | 2-1 | 원문 확인 / 요약만 |
| 정차 수 | 고객군별 | 호찌민 냉동차: 회전당 4~5곳 × 2~4회전(회전 수는 추정). ABA 평균 하루 약 17곳 | GCCA p.27, ABA | 원문 확인 / 업체 주장 + 계산 |
| 하역 환경 | 도크 침기 계수 0.3~0.5(D 노트 제안) | 베트남: 냉장 도크 없는 노상 하역 → 계수 1.0, 문 개방 시간 ×1.2~1.5(좁은 골목·수레 운반, 추정) | GCCA p.20·27, ERIA p.88 | 원문 확인 + 추정 |
| 냉동기 끔 | 기사 25%가 정차의 30~70% | 베트남: 끄는 기사 비율 ↑(예: 40~50%, 운행 중 genset 끔 사건 추가). 대만: 상·하차 외 대기는 3분 뒤 시동 정지 의무(예보 최고 30℃ 초과일 제외) → 서늘한 날 대기 중 엔진 직결식 정지 | GCCA p.27·30, 대만 공회전 규칙 4조 | 원문 확인 + 추정(비율) |
| 차량 종류 | 1t 탑차 중심 | 싱가포르: 3.5~7t 로리 54% → 적재함 열용량·UA ×1.5~2(추정). 베트남: **에어컨 개조 밴**(2t 미만) 유형 신설, 능력 ×0.3~0.6, 냉기 불균일(문 쪽 프로브 편차 ↑) | LTA, ERIA p.88 | 원문 확인 + 추정(계수) |
| 패시브 상자 | 없음 | 싱가포르·베트남 B2C용: 냉동기 없는 채널(초기 저온 → 단조 상승, 8시간 안팎 유지) | RedMart, ERIA p.89 | 업체 주장 + 원문 확인 |
| 결로·센서 | 없음 | 이슬점 > 화물 온도가 상시 → 문 개방 직후 센서 결로로 짧은 이상치·응답 지연(센서 시간상수 τ_s ↑) 시나리오 | 1-2 계산 | 추정 |
| 온도대 | 냉장·냉동 | 대만 18℃ 층(16~20℃) 채널 추가 | 2-3 | 요약만 |

### 5-2. 엔진 경보 규칙의 현지화

1. **범위 템플릿을 나라별로 둔다.** 엔진은 라벨 대신 차량에 설정된 범위로 판단한다(`coldeye/sim/sim.py` 주석). 그래서 범위 표만 바꾸면 된다.
   - 싱가포르: 냉장 공기 상한 4℃(심부 7℃), 냉동 −18℃(심부 −12℃)
   - 대만: 냉장 7℃, 냉동 적재함 −12℃, 鮮食 18±2℃
   - 베트남: 화주 지침 + 냉장육 5℃
   - 공기 기준(4℃)과 심부 기준(7℃)이 함께 있는 싱가포르는 **2절점 모델로 추정한 화물 온도**를 두 번째 판정선으로 쓰면, 문 개방 스파이크로 생기는 경보를 줄일 수 있다(추정).
2. **같은 냉장차라도 싱가포르에서 경보가 폭증한다.** 상한 10℃→4℃와 열대 문 개방 열부하(서울 연평균 대비 약 3배)가 겹치기 때문이다. 기존 노트의 경보 예산(시간당 6건/관제사)을 지키려면 지속시간·면적(℃·분) 기준 경보가 필요하다(추정).
3. **원인 추정 규칙의 외기 조건을 손본다.** `coldeye/engine/cause.py`의 규칙 판정은 순서대로 이렇다: "주행 중 꾸준한 상승 → 냉동기 이상"을 먼저 보고, 그다음 `amb_diff > 30`이면 "외기 영향"이다.
   - 열대에서 능력이 모자라 생기는 상승(정상 장비, 외기 과부하)이 "냉동기 이상"으로 분류될 가능성이 크다.
   - 냉동 −20℃ 차량은 외기 10℃만 넘어도 `amb_diff > 30`이 되어, 열대에서는 이 조건이 항상 참이다.
   - 열대용으로 "외기 > 30℃ 이고 상승률이 외기 부하 예측과 일치하면 외기 과부하"를 '냉동기 이상'보다 먼저 보는 규칙을 시험해 볼 만하다(추정).
4. **'계절' 특징을 외기 특징으로 바꾼다.** `coldeye/engine/model.py`는 3단계 보정에 "계절 특징"을 쓴다. 이것이 월(month) 기반이라면 싱가포르(계절 없음)나 대만(긴 여름)에 그대로 옮길 수 없다. 외기 기온·절대습도·일사로 대체하는 것이 안전하다(추정, 특징 정의는 확인하지 않음).
5. **한국 7~8월 실데이터를 '열대 대리 시험'으로 먼저 쓴다.** 열대·아열대 도시의 문 개방 부하가 서울 한여름과 비슷하다(싱가포르·호찌민 연평균 1.07~1.09배, 다섯 도시 7~8월 1.10~1.23배). 그래서 실데이터 5,644운행 중 7~8월 운행만 떼어 엔진 성능을 재면, 가상 스트레스 시험 결과와 견줄 기준선이 생긴다(추정). 가상 시험 결과가 이 기준선보다 지나치게 나쁘면 생성기 가정(derate, 잠열)을 먼저 의심해야 한다.
6. **상·하차 시점 기록 출력.** 대만 GHP 8조의 "수령·적재·분류·하역 때 적재함 온도 측정·기록"은 연속 기록에서 정차 시작·종료 시점의 값을 뽑으면 자동으로 채울 수 있다(추정). 엔진의 정차 감지를 보고서 기능으로 재활용하는 셈이다.

### 5-3. 재현용 식

- 수증기압 e = 6.112·exp(17.67·Td/(Td+243.5)) hPa, 절대습도 W = 622·e/(1013.25−e) g/kg
- 엔탈피 h = 1.006·T + W·(2501 + 1.86·T)/1000 kJ/kg
- 안쪽은 포화로 둠: 3℃ → W 4.69 g/kg, −20℃ → W 0.63 g/kg(얼음 위 포화)
- 낮 = 06~18시, 기간 = 2021~2025, 자료 = Open-Meteo archive `temperature_2m, relative_humidity_2m, dew_point_2m, shortwave_radiation`, `timezone=auto`

---

## 6. 위밋 해외 전략과의 연결(과장 금지)

**확인된 사실**(기존 노트, 보도)
- 해외 서사는 **루티 TMS(배차·경로)** 중심이다. 2024-11 싱가포르 2개사 계약, 2025-02 리젠트 로지스틱스 PoC, 2025-09 "싱가포르·대만·베트남 법인 추진, 국내 대기업 고객 일부가 해외 거점에서 루티 테스트", 2026-09 "싱가포르 법인 설립" 순이다. **해외 보도에 콜드아이는 거의 없다**(보도, `wemeet_business_customers_deep.md` 1절).
- 과제 지시의 "더벨 2025-10-01, 헤럴드경제 2026-06-17"은 이번에 따로 열어 보지 않았다. 기존 노트의 더벨 기사는 2025-09-11자다(날짜 대조 필요).
- 기존 고객사 롯데글로벌로지스가 2026-05 베트남 동나이에 콜드체인 센터를 열었다(보도·검색 요약, 기존 노트).

**연결 가설**(모두 추정, 위밋 확인 필요)

| 가설 | 근거 | 등급 | 주의 |
|---|---|---|---|
| ① 루티에 얹는 '온도만 쓰는' 경보 모듈 | 해외 진출 축이 루티다. 엔진은 온도 + GPS만 쓴다. 베트남 전문 운송사는 이미 데이터로거·GPS를 단다(ERIA) | 추정 | 해외 차량의 기존 텔레매틱스와 겹친다. BLE 센서·기록계 연동이 현지 장비에서 되는지 모른다 |
| ② 대만: GHP 8조 상·하차 시점 측정·기록 + 5년 보존 자동화 | 법정 의무(원문 확인). 2014년 점검에서 기록 0%였음(원문 확인) | 근거 있음 + 추정(수요) | 대형 4사는 2017년 점검에서 이미 대부분 적합. 영세 운송사·배달 플랫폼(25조)이 더 큰 공백일 수 있음 |
| ③ 싱가포르: SS 668 인증 감사 대응 리포트, HSA GDP 차량 모니터링 | SS 668은 자율 인증, 온도·시간 측정과 검증이 1부 범위(요약만). GDP는 차량 매핑·모니터링(원문 확인) | 추정 | 표준 본문 미확인. 의약품은 위밋의 '의약품·바이오' 방향과 맞지만 현지 GDP 운송 시장 규모는 모름 |
| ④ 베트남: 규정보다 화주 요구 | 수치 의무 없음, 집행 약함(원문 확인). 문제는 냉동기 끄기·이력 삭제(원문 확인) | 추정 | 기사 행동 감시(정차 중 냉동기 정지 탐지)가 가장 직접적인 가치일 수 있으나, 운영자 반발 가능 |
| ⑤ 한국 고객의 해외 거점 | 롯데 동나이 센터(보도), "국내 대기업 고객이 해외 거점에서 루티 테스트"(보도) | 보도 + 추정 | 그 거점이 냉장 배송을 직접 운영하는지, 콜드아이 계약이 따라가는지는 모름 |

발표에서 쓸 수 있는 문장(추정 수위 유지): "위밋의 해외 진출은 루티 중심이며, 콜드아이 해외 적용은 공개된 바 없다. 우리는 엔진이 열대 외기와 현지 규정에서 어떻게 달라져야 하는지를 가상 시험으로 미리 점검했다." 열대 시험 결과를 '해외 적용 가능성 입증'으로 표현하면 안 된다. 배경 운행은 한국 기록이고 외기만 바꿨기 때문이다(`weather.py` 주석과 같음).

---

## 7. 못 찾은 것

- **열대 실측**: 동남아·대만 냉장차의 1분 온도 기록, 문 개방당 상승폭, 이탈 시간 비율, 제상 빈도. 공개 데이터셋도 찾지 못했다.
- **외기별 냉동기 능력 곡선**: 같은 모델의 30·35·40℃ 능력표(감쇠율). 캐리어·서모킹 인도·동남아 사이트에서 30℃ 값만 확인했다.
- **베트남 공식 기후 평년값**(QCVN 02:2022/BXD 표, NCHMF)과 **베트남 도로 운송 온도 수치 규정**(Decree 15/2018 해당 조, 농업환경부 냉장육 규정 번호, QCVN 01-190 실체).
- **싱가포르**: SS 668 본문(차량 예냉·기록 보존 기간), 'TR 99'의 실체, WMFA 운송 규칙 원문(403), SFA 운송차량 면허 요건, 시간대 트럭 제한, 공회전 규칙 21조(2)항 "부수 목적 기계 작동" 예외가 냉동기에 적용된다는 공식 해석(조문 원문은 확인: "machinery is required to be worked for some ancillary purpose", [규정 PDF](https://policy.asiapacificenergy.org/sites/default/files/Environmental%20Protection%20and%20Management%20%28Vehicular%20Emissions%29%20Regulations%20%282022%20Ed.%29.pdf). 냉동차에 적용된다는 서술은 2차 자료뿐이다).
- **대만**: CNS 저온물류 표준, 저온물류 인증 제도, 편의점 매장 배송 빈도(하루 몇 회), 가오슝 통행 제한, 냉장차 냉동기 브랜드 분포, 2025 개정본의 공식 조문(사본만 확인).
- **차량·장비 브랜드 비중**: 나라별 서모킹·캐리어·한국산(화성, Thermal Master 등) 비중.
- **도시 혼잡·운행시간**: 싱가포르·타이베이 배송 차량의 운행 시간, 정차 수 분포. 베트남은 GCCA 정성 서술(4~5곳, 야간 70%)뿐이다.
- **스탠바이·전기 냉동기 보급률**(세 나라 모두).
- **SCS Global, Emergent Cold, Swire Cold Chain, T.Join, President Logistics(統昶)의 차량 대수·온도 모니터링 방식.**
- **위밋 측**: 해외 법인의 콜드아이 판매 계획, 해외 PoC 고객의 냉장 배송 여부.

---

## 8. 참고문헌

기후·냉동기
1. Open-Meteo Historical Weather API (ERA5), https://archive-api.open-meteo.com/v1/archive — 2021–2025 시간별, 6개 도시 계산
2. Meteorological Service Singapore, Climate of Singapore, https://www.weather.gov.sg/climate-climate-of-singapore/ — 원문 확인
3. CWA 월평균 최고기온·상대습도 1991–2020, https://www.cwa.gov.tw/V8/E/C/Statistics/MonthlyMean/MOD/Taiwan_meantxmax.html , https://www.cwa.gov.tw/V8/E/C/Statistics/MonthlyMean/MOD/Taiwan_rh.html — 원문 확인
4. Carrier Supra 1250 / 1150 (인도), https://www.carrier.com/truck-trailer/en/in/products/in-truck-trailer/truck/supra-1250 , https://www.carrier.com/truck-trailer/en/in/products/in-truck-trailer/truck/supra-1150 — 원문 확인
5. Mitsubishi Heavy Industries TDJS35, https://www.mhi.com/group/mth/business/reefer/products/direct-driven/tdjs35.html ; TU900-1250, https://www.mhi.com/group/mth/business/reefer/products/diesel-driven/tu900-1100-1250.html — 원문 확인
6. Lafaye de Micheaux 외(IIR 2015), https://iifiir.org/en/fridoc/experimental-investigation-of-energy-balance-during-the-door-opening-of-31426 — 초록만
7. Suquet 외(IIR 2018), https://iifiir.org/en/fridoc/effects-of-door-openings-during-deliveries-in-refrigerated-transport-33416 — 초록만
8. USDA TB1375(문 개방 공기교환), https://ageconsearch.umn.edu/record/171539/files/tb1375.pdf — 요약만

베트남
9. USDA EMP·GCCA, *Cold Chain in Vietnam* (2020-02 평가, 2020-12 보고), https://www.gcca.org/wp-content/uploads/2024/02/2022-GCCF-Vietnam-Cold-Chain-Assessment.pdf — 원문 확인(pp.16, 19, 20, 24, 26, 27, 29, 30, 31, 32. 쪽수는 보고서 인쇄 쪽)
10. Khoi 외, "Overview of the Cold Chain for Agriculture in Viet Nam", ERIA RPR FY2018 No.11 3장(2019), https://www.eria.org/uploads/media/7_RPR_FY2018_11_Chapter_3.pdf — 원문 확인(pp.77–78, 88–90)
11. Mekong Capital, ABA Cooltrans, https://www.mekongcapital.com/our-investment/aba-cooltrans-2/ — 원문 확인(투자사 서술)
12. ABA Cooltrans, https://aba.com.vn/en/ — 업체 주장
13. Viet Nam News, "Clean meat, warm habits" (2025-07-07), https://vietnamnews.vn/economy/1720898/clean-meat-warm-habits-viet-nam-grapples-with-hygiene-gaps.html — 원문 확인
14. 식품안전법 55/2010/QH12 21조, https://hethongphapluat.com/luat-an-toan-thuc-pham-2010/dieu-21 — 원문 확인
15. LuatVietnam, 하노이 결정 01/2026, https://luatvietnam.vn/giao-thong/nam-2026-nhung-loai-xe-tai-nao-bi-cam-vao-noi-do-863-107963-article.html — 원문 확인
16. The Investor (2026-03-23), https://theinvestor.vn/most-pickup-trucks-face-nighttime-only-access-to-inner-hanoi-d18671.html — 원문 확인
17. GHN 블로그, 호찌민 화물차 금지 시간, https://ghn.vn/blogs/thong-tin-giao-hang/gio-cam-tai-tphcm — 요약만(업체 블로그)
18. Tiền Phong, 호찌민 1t 기준 초안, https://tienphong.vn/tphcm-du-kien-cam-o-to-tai-tren-1-tan-xe-khach-tren-29-cho-vao-noi-do-tu-6-22h-post1843158.tpo — 요약만
19. SCMP, 호찌민 저배출구역, https://scmp.com/news/asia/southeast-asia/article/3365307/vietnams-ho-chi-minh-city-plans-low-emission-zone-clear-downtown-air — 요약만
20. VnExpress, 정전 비용 14억 달러, https://e.vnexpress.net/news/economy/power-outages-cost-vietnam-1-4b-world-bank-4640388.html ; 북부 전력난, https://e.vnexpress.net/news/business/economy/northern-power-shortage-acts-as-drag-on-economic-output-4616466.html — 요약만
21. VnExpress, 2025 음식배달 21억 달러, https://e.vnexpress.net/news/business/data-speaks/vietnamese-spend-2-1b-on-food-delivery-in-2025-5011109.html — 요약만
22. Viet Nam News, 슈퍼앱 장보기 경쟁, https://vietnamnews.vn/economy/1723090/super-apps-wage-billion-dollar-race-for-viet-nam-s-digital-shopping-carts.html — 요약만
23. Chợ Tốt, H150 냉동차 매물, https://xe.chotot.com/mua-ban-thanh-pho-thuan-an-binh-duong/133786333.htm — 업체 주장
24. Ken Research, https://www.kenresearch.com/vietnam-cold-chain-refrigerated-logistics-market ; trade.gov, https://trade.gov/market-intelligence/vietnamese-cold-chain-food-market — 요약만

싱가포르
25. SFA, Transport Frozen & Chilled Food (파일 2024-10), https://www.sfa.gov.sg/docs/default-source/educational-materials/transport-frozen-and-chilled-food.pdf — 원문 확인
26. Wholesome Meat and Fish (Transportation of Meat Products) Rules, https://sso.agc.gov.sg/SL/WMFA1999-R5 — 요약만(접속 차단)
27. SS 668: TÜV SÜD, https://www.tuvsud.com/en-my/services/auditing-and-system-certification/ss-668 ; SS eShop, https://www.singaporestandardseshop.sg/Product/SSPdtDetail/b1eba146-150e-4bd7-b73d-4237c8208431 — 요약만
28. Enterprise Singapore, Jurong Cold Store 사례, https://www.enterprisesg.gov.sg/resources/inspiring-stories/jurong-cold-store — 원문 확인(업체 주장)
29. HSA, Guidance Notes on GDP (GUIDE-MQA-013-011, 2020-09 초안), https://isomer-user-content.by.gov.sg/409/daa8e2a1-d318-49f0-b58d-0cc46c229d60/hsa-guidance-notes-on-gdp_nov-2020.pdf — 원문 확인
30. LTA, MVP01-9 Goods & Other Vehicle Population by Type of Body and MLW (2018–2025), https://www.lta.gov.sg/content/dam/ltagov/who_we_are/statistics_and_publications/statistics/pdf/MVP01-9_GVP_by_MLW.pdf — 원문 확인
31. Environmental Protection and Management (Vehicular Emissions) Regulations, reg. 21, https://policy.asiapacificenergy.org/sites/default/files/Environmental%20Protection%20and%20Management%20%28Vehicular%20Emissions%29%20Regulations%20%282022%20Ed.%29.pdf — 원문 확인 ; NEA 독자 답신(2018-12-22), https://www.nea.gov.sg/media/readers-letters/index/nea-continues-outreach-to-raise-awareness-and-deter-drivers-from-leaving-their-engines-on-while-parked — 원문 확인
32. FoodNavigator, RedMart (2019-05-06), https://www.foodnavigator.com/Article/2019/05/06/Unbroken-cold-chain-How-Redmart-keeps-food-deliveries-fresh-without-traditional-cold-chain-in-the-heat-of-Singapore/ — 원문 확인(업체 주장)
33. Ninja Van, https://www.ninjavan.co/en-sg/blog/temperature-controlled-delivery — 업체 주장
34. Lalamove SG (2020-12-28), https://www.lalamove.com/en-sg/blog/deliver-even-fresher-with-lalamoves-refrigerated-trucks — 업체 주장
35. Treasury Today, Skylink (2026-08-11), https://treasurytoday.com/?p=122244 — 요약만
36. refindustry, Lineage–Mandai Link, https://refindustry.com/news/lineage-logistics-acquires-mandai-link-logistics-for-major-expansion-into-singapore/ — 요약만(제목)

대만
37. 食品良好衛生規範準則(2025-06-04 전면개정) 비공식 사본, https://6laws.net/6law/law3/食品良好衛生規範準則.htm — 원문 확인(공식본 대조 필요)
38. 衛福部 보도자료(2025-06-04), https://www.mohw.gov.tw/cp-16-82682-1.html — 원문 확인
39. 衛福部(2017-01-11) 냉장·냉동차 96대 점검, https://www.mohw.gov.tw/cp-16-9228-1.html — 원문 확인
40. 食藥署 2024-01 개정 예고(4℃·경보장치), https://www.fda.gov.tw/tc/newsContent.aspx?cid=4&id=31086 — 요약만
41. 風傳媒(2014-07-16) 신베이 점검, https://www.storm.mg/article/33468 — 원문 확인
42. 數位時代(2022-01-27) 冷鏈物流地圖, https://www.bnext.com.tw/article/67513/cold-chain-logistics-map — 원문 확인
43. 數位時代, 統一 新市物流園區, https://www.bnext.com.tw/article/67801/uni-president-logistics-park — 요약만
44. 汽車停車怠速管理辦法(2019-01-25 개정) 3·4조, https://6laws.net/6law/law3/汽車停車怠速管理辦法.htm — 원문 확인(비공식 사본)
45. FoodNEXT, 萊爾富 4℃ 鮮食(18℃ 배송 관행), https://www.foodnext.net/issue/paper/5234460204 — 요약만
46. 타이베이시 대형차 금지 노선표, https://www-ws.gov.taipei/001/Upload/456/relfile/22396/3462754/01274945-693b-4258-ac96-41c2caf553a1.pdf ; UDN 10t 통행증, https://udn.com/news/story/7323/9330061 — 요약만

아세안·기타
47. ASEAN–Japan Transport Partnership, *ASEAN-Japan Guidelines on Cold Chain Logistics* (2018-11), https://www.mlit.go.jp/common/001444815.pdf — 원문 확인
48. Chulalongkorn Univ. 학위논문(2012, 방콕 소시지 배송), https://digital.car.chula.ac.th/chulaetd/61982 — 요약만

내부 자료(읽기만 함)
49. `wemeet-algo` 브랜치 data/lee-dogyeom-synth(ca5ea36) `이도겸/synth/physics.py`, `weather.py`; main `coldeye/engine/cause.py`, `coldeye/sim/sim.py`
50. `research_notes/위밋 콜드아이 과제 통합 심층 조사/wemeet_business_customers_deep.md`, `company_materials_full.md`
