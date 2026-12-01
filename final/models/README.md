# 최종 학습 모델·보정 파일

원래 저장소 맨 위 기준 경로 그대로입니다. 저장소 맨 위에 복사하면 코드가 그대로 읽습니다. 모두 평가 구간 열기(2026-12-01) 때 고정한 sha256(앞 16자리)과 같습니다 — `analysis/이도겸/open_sealed.py`의 `EXPECT`.

| 파일 | 무엇 |
|---|---|
| `이도겸/data/alarm/_cache/modelA.pkl` | 경보 ② A 예고 모델(부스팅, 학습 구간) — 문턱은 `이도겸/data/alarm/params.json`(analysis 안) |
| `out/explore16/models/gru_B.pkl` 외 4개 | E3 30분 누적 이탈 예측: GRU-A·GRU-B·GRU-B 사전학습·부스팅-A·B(평가 구간 S1 통과 = GRU-B) |
| `out/routesim/plus/model_gru.pkl` · `model_gb.pkl` · `학습보고.json` | P3+ 손실 예측 GRU(본 방식)·부스팅(비교), 학습 보고 |
| `out/routesim/vehicle_pool.csv` · `vehicle_calibrated.pkl` | 시뮬레이터 차량 표본과 실데이터 보정 결과 |
| `out/routesim/calib_*.json` | 사건·습관·도로·운행 길이·급식 차량 묶음 보정 |

H2 사전 학습 모델은 `analysis/이도겸/data/h2/models_v2/`, 1안 모델은 `plan1/model/`에 있습니다.
