# 이도겸 — 문제 9개와 사건 주입형 가상데이터 (2026-11-27)

위밋이 풀려는 문제를 9개로 정하고, 정답(원인·시작 시각·품목)이 필요한 부분을 채점할 가상데이터를 만든 작업이다.
자세한 설명·보정 결과·현행 규칙 기준선은 [문제정의_가상데이터_2026-11-27.md](문제정의_가상데이터_2026-11-27.md).

| 경로 | 내용 |
|---|---|
| `synth/problems.py` | 문제 P1~P9 정의와 사건 13종 대응표 |
| `synth/weather.py` | 외기(기상청 API허브·공공데이터포털 키가 있으면 공식 ASOS, 없으면 Open-Meteo) |
| `synth/physics.py` | 탑차 열수지(v2.3부터 공기·내벽·화물 3절점), 프로브, 1분 축약 |
| `synth/generate.py` | 실제 운행(학습 구간) 배경 + 사건 주입 → 위밋 형식 CSV + 정답. `--policy v2.6`(기본, 문서 16장: 대표 배경) / v2.5(문서 13·15장)·v2.4·v2.3·v2.2·v2·v1(재현용) |
| `synth/validate.py` | 실데이터와 충실도 비교, 현행 규칙의 사건 유형별 반응, 손실 |
| `synth/cargo.py` | (v2.2) 화물 층: 적재 6구역·역순 적재·하역·지상 대기·품목별 겉면/속 온도 → 상자별 손실(위치 반영 vs 센서만) |
| `synth/engine_eval.py` | 실데이터로 학습한 엔진을 가상데이터 정답으로 채점(현행 규칙과 사건 유형별 비교) |
| `synth/gap_eval.py` | (v2.3) 공백·백필 평가: 도착 지연이 알림에 주는 영향, E7 공백 경보, E9 소급 경보(제안) |
| `p2/early.py`, `p2/evaluate.py`, `p2/picked_params.json` | P2 조기 발견 감지기 E8(냉각 정지·두 칸 동시 상승·느린 상승)과 평가(실데이터 + 가상, 조정/보고 세트 분리), 고른 운영 지점 |
| `synth/realism.py` | (v2) 사실감 시험: 채널 운행별 통계 26개 판별 AUC·KS·배경 재사용 |
| `insights.py` | 실데이터·팀 전처리 표시로 본 문제별 인사이트 |
| `data/v1/`(Open-Meteo 외기), `data/v1.1/`(기상청 ASOS 외기), `data/v2/`(사실감 보완, 기상청 ASOS)의 `validation.txt`, `meta.json` | 가상데이터 v1의 검증표와 설정(작은 파일만). **생성 CSV(약 40MB)는 git에 넣지 않는다** — 아래 명령으로 똑같이 다시 만든다(같은 seed → 같은 데이터) |
| `tests/` | 가짜 데이터 시험 |

실행(저장소 루트에서, 공용 코드 `coldeye/`를 쓴다):
```
# 가상데이터 v2.3(기본, 문서 10장): v2.2 + 3절점 물리·공백/백필 — 판별 AUC 0.51(real-rate)
.venv\Scripts\python -m 이도겸.synth.generate --mode real-rate --n 1500 --seed 0 --out 이도겸/data/v2.3/real-rate
.venv\Scripts\python -m 이도겸.synth.generate --mode enriched --n 1500 --seed 0 --out 이도겸/data/v2.3/enriched
# v2.2 다시 만들기: --policy v2.2 (문서 9장)
.venv\Scripts\python -m 이도겸.synth.generate --mode real-rate --n 1500 --seed 0 --out 이도겸/data/v2.2/real-rate
.venv\Scripts\python -m 이도겸.synth.generate --mode enriched --n 1500 --seed 0 --out 이도겸/data/v2.2/enriched
.venv\Scripts\python -m 이도겸.synth.engine_eval --synth 이도겸/data/v2.2/enriched          # 엔진 채점
# 열대 스트레스 시험: --weather overseas
# v2.1 다시 만들기(--policy v2, 문서 8·9.1장). data/v2/의 검증표는 v2.0(커밋 ca5ea36)으로 만든 것
.venv\Scripts\python -m 이도겸.synth.generate --mode real-rate --n 1500 --seed 0 --out 이도겸/data/v2.1/real-rate --policy v2
.venv\Scripts\python -m 이도겸.synth.generate --mode enriched --n 1500 --seed 0 --out 이도겸/data/v2.1/enriched --policy v2
# 가상데이터 v1.1 다시 만들기(--policy v1)(각 5분 안팎). 외기는 기상청 API허브(환경변수 KMA_APIHUB_KEY, 활용신청 필요)에서 받아 cache/에 저장, 키가 없으면 Open-Meteo로 대신(v1)
.venv\Scripts\python -m 이도겸.synth.generate --mode enriched --n 1500 --seed 0 --out 이도겸/data/v1.1/enriched --policy v1
.venv\Scripts\python -m 이도겸.synth.generate --mode real-rate --n 1500 --seed 0 --out 이도겸/data/v1.1/real-rate --policy v1
.venv\Scripts\python -m 이도겸.insights                                              # → out/real_insights/
.venv\Scripts\python -m pytest -q 이도겸/tests
```
가상데이터 CSV는 `coldeye.real.data.read_raw`로 원본과 똑같이 읽힌다. 생성기 v1은 동결(`--policy v1`로 똑같이 재현). v2·v2.2(2026-11-27)도 동결 — 고치면 v3로 올리고 결과를 나란히 낸다.
