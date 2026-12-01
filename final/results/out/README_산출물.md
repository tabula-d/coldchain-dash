# out/ — 실험 결과·모델 (2026-12-02 정리)

`out/`은 원래 git에서 빼 두는 폴더다. 최종 판정과 문서가 가리키는 결과·모델만 골라 강제로 올렸다(`git add -f`).

| 위치 | 내용 |
|---|---|
| `runs/` | 학습 실행 기록(GRU ①②, H2·H2v2 사전학습/실데이터만, 재학습) — 대시보드 '모델 학습' 화면 자료 |
| `explore16/` (json·csv·md) · `explore16/models/` | E3 30분 누적 이탈 예측(GRU-A·GRU-B·사전학습·부스팅), 관제 보조 순위 카드, 평가 구간 결과 |
| `routesim/` (json·csv·md) | 시뮬레이터 v4 확정 실행 요약, 짝 비교, ablation_v4, dispatch_v4, 보정(calib) 결과, 강건성(robust_v4), CVaR, 사후 분석(posthoc) |
| `routesim/plus/model_gru.pkl` · `model_gb.pkl` · `학습보고.json` | P3+ 손실 예측 GRU(본 방식)·부스팅(비교) |
| `routesim/surr/` | v2 배차 대리 모델(GRU 3시드·부스팅)과 위험 확률 대리 모델 — 판정 미통과, 기록용 |
| `routesim/vehicle_calibrated.pkl` | 시뮬레이터 차량 보정 결과 |
| `../이도겸/data/alarm/_cache/modelA.pkl` | 경보 ② A 예고 모델(부스팅) |

올리지 않은 것(용량): 가상데이터 v2.7 원본(`v27_splits/`, 615MB), 시뮬레이터 원자료(`routesim/data_*.pkl`, `*_logs/`), 특성 캐시(`gru_feats.pkl`, `le_cache/` 등), 도로망(`osrm/`, 2.1GB).
가상데이터 v2.7·시뮬레이터 v4 원자료·대시보드 묶음은 이 저장소 릴리스 `final-2026-12-01`(그리고 공개 저장소 coldchain-dash 같은 이름 릴리스)에 zip으로 있다. 다시 만들려면 `이도겸/synth`, `이도겸/routesim`의 스크립트를 쓴다(각 README).
