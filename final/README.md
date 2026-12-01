# 최종 제출물 — 가상데이터·시뮬레이션·경보 체계·배차 최적화 (2026-12-01)

보류해 둔 평가 구간(실데이터 운행번호 80~100%)을 2026-12-01 08:44에 한 번 열어 최종 판정한 뒤의 상태입니다. 원래 작업 저장소 `wemeet-algo`(비공개, 브랜치 `analysis/sealed-ready-2026-11-30`)의 해당 시점 사본입니다.

## 먼저 읽을 것
1. [`analysis/이도겸/결과종합_2026-12-01.md`](analysis/이도겸/결과종합_2026-12-01.md) — 최종 판정·주요 수치·말할 때 지킬 것(한 장 요약부터)
2. [`analysis/이도겸/사전등록_2026-11-29.md`](analysis/이도겸/사전등록_2026-11-29.md) — 가설·판정 규칙과 변경 1~26, 평가 구간 열기 결과(맨 끝 절들)
3. [`analysis/이도겸/pilot/파일럿_사전등록_2026-12-01.md`](analysis/이도겸/pilot/파일럿_사전등록_2026-12-01.md) — 새 데이터로 경보 체계를 다시 검증하는 규칙

## 최종 판정 (Holm 7개, 유의수준 0.05)
| 가설 | 내용 | 최종 |
|---|---|---|
| H2 | 가상데이터 사전 학습(실데이터 10%에서 PR-AUC +0.030) | 통과 |
| H5c | 회복 대기 개선 지침(P4c) | 통과 |
| H3c | 손실 인지 배차(P3+, 돈 손실) — 등록 정의에서만 | 통과 |
| H1 | 경보 체계(경보 69% 감소는 확실, 포착 비열등은 보정 뒤 입증 못 함) | 미통과 |
| H3 · H5 · H2′ | 처음 배차 가설 · 고정 대기 · 가상 사건의 몫 | 미통과 |

판정 파일: [`analysis/이도겸/data/Holm_판정.json`](analysis/이도겸/data/Holm_판정.json), 평가 구간 열기 기록: [`analysis/이도겸/data/봉인_열기기록.json`](analysis/이도겸/data/봉인_열기기록.json).

## 폴더
| 위치 | 내용 |
|---|---|
| `analysis/이도겸/` | 우리 파트의 코드와 문서 전체 |
| ├ `synth/` | 가상데이터 생성기(실데이터 보정, v2.7) |
| ├ `alarm/` | 경보 체계(① 설정 점검 · ② 예고 A·지속 B · ③ 누적 노출), H1 판정 |
| ├ `h2/` | 가상데이터 사전 학습 실험(H2·H2′) |
| ├ `routesim/` | 배차 시뮬레이터 v4, 정책(P1·P3·P3+·P4a~c), 확정 실행·강건성·사후 분석 |
| ├ `explore16/` | 탐색 E1·E2·E3·E5(두 칸 패턴, 냉동기 고장 감지, 30분 누적 이탈 예측, 결측 강건성), 관제 보조 순위 — E4 CVaR는 `routesim/cvar_analyze.py` |
| ├ `loss/` · `losslink/` | 손실 정의와 ℃·분 → 원 번역 |
| ├ `pilot/` | 새 데이터 파일럿(올리기 → 점검 → 고정 모델 채점 → 재학습 후보) |
| ├ `dash/` | 대시보드 서버·데이터 내보내기·화면 |
| ├ `open_sealed.py` · `holm.py` · `posthoc_sealed.py` | 평가 구간 열기(한 번), Holm 판정, 열기 뒤 사후 계산 |
| ├ `조사노트/` · `부록/` | 가정의 근거 조사, 규제·부담 주체 정리 |
| `analysis/coldeye/` | 팀 공통 패키지(실데이터 읽기·평가) — 코드가 함께 씀 |
| `models/` | 최종 판정에 쓴 학습 모델·보정 파일(경보 예고 모델 A, 30분 예측 GRU·부스팅, P3+ 손실 예측 GRU·부스팅, 차량·사건·도로·운행 길이 보정). 원래 경로 그대로라 저장소 맨 위에 복사하면 됨. 15개 모두 평가 구간 열기 때 고정한 해시와 같음(`models/README.md`) |
| `process/` | 과정 문서: 가상데이터 정리와 계획(11/28), 설계 진행 설명(11/30), 가상데이터 v2.7 정합성 점검, 초기 실행 기록(11/19~20) |
| `results/out/` | 원래 저장소 `out/`에서 고른 결과 전부(비공개 wemeet-algo main과 같은 1,293개): 학습 실행 기록(`runs/`), E3·관제 보조 순위(`explore16/`), 시뮬레이터 v4 요약·판정·강건성(`robust_v4/`)·효과 나누기·CVaR·사후 분석·보정·패턴, 회복 표, 모델(E3 GRU·P3+ GRU·부스팅·v2 대리 모델). 목록은 `results/out/README_산출물.md` |

## 큰 파일(릴리스 `final-2026-12-01` 첨부)
| 파일 | 내용 |
|---|---|
| `synthetic_v27_train.zip` · `synthetic_v27_val.zip` · `synthetic_v27_eval.zip` | 가상데이터 v2.7(enriched · context · real-rate 세 변형). context는 실데이터 운행을 배경으로 써서 실데이터가 섞여 있음. eval은 평가 구간 운행을 배경으로 만든 세트 |
| `sim_v4_raw.zip` | 시뮬레이터 v4 확정 실행 원자료(난수 80000번대 compare_*·G5), 강건성(robust_v4), CVaR(E4) |
| `dashboard_data.json.zip` | 대시보드 데이터 묶음(실운행 150개 온도 그래프 포함). 풀어서 나온 .json을 대시보드 화면에 끌어다 놓으면 토큰 없이 보임 |

실데이터 원본(`data/raw/temperature_3months.csv`)과 회사 자료는 여기에 넣지 않았습니다(원래 저장소에만).

## 다시 돌리기
원래 저장소 맨 위 폴더 기준입니다(여기 사본은 `analysis/`가 저장소 맨 위에 해당). 파이썬 3.12, `pip install -r requirements.txt`, 실행은 `PYTHONPATH=.`.
- 준비: `models/` 안의 것을 저장소 맨 위에 그대로 복사, `results/out/`도 `out/`으로 복사, 릴리스 zip(`sim_v4_raw.zip`, `synthetic_v27_*.zip`)은 `out/` 폴더 안에 풀기(zip 안 경로가 `routesim/…`, `v27_splits/…`).
- 확정 판정 요약: `python -m 이도겸.routesim.compare_analyze --seed 80000` → `out/routesim/compare_요약_80000.csv`
- 효과 나누기·배차 비교 요약: `python -m 이도겸.routesim.ablation_v4`, `python -m 이도겸.routesim.dispatch_v4_summary`
- 열기 뒤 사후 계산: `python -m 이도겸.posthoc_sealed`
- 대시보드: `python -m 이도겸.dash` → http://127.0.0.1:8050
- 평가 구간 열기(`open_sealed.py`)는 이미 한 번 했고 다시 하지 않습니다.
