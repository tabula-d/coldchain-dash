# 1안 최종 모델 (위밋 9번 · 긴 이탈 조기경보)

조재현 · 2026-11-29 · 시연 키트 v5.1과 같은 파일(바이트 단위 동일 확인)

## 모델
| 경보 | 모델 | 파일 |
| --- | --- | --- |
| A. 예고: 지금 범위 안인데 1~10분 안에 긴 이탈이 시작될 점수 | m1_L(HGB) + ce_L_hist(HGB) 순위 평균 | models/m1_L_np.joblib, models/ce_L_hist_np.joblib |
| B. 긴 이탈 경보: 진행 중 이탈이 D분(냉장 30·냉동 60) 이상 갈 점수 | B3 = m1_B(HGB) + 딥러닝 5종×씨드 3 앙상블 순위 평균 | models/m1_B_np.joblib, models/dl_B_np.joblib |
| 기준값 | 냉장·냉동별 임계값(A: 100시간당 불필요 경보 10/20/50, B: 짧은 이탈 오경보 10%/20%) | models/calib.json |

## 파일
- `models.py` — 특징 계산 + 점수: `score_A(state)`, `score_B(state)`, `observe(state)`(매분 호출), `threshold(state, "A"|"B")`
- `numpy_hgb.py` — HGB 트리를 numpy로 계산 (scikit-learn 불필요)
- `dl_numpy.py` — 딥러닝 5종(tcn·gru·lstm·trf·inc)을 numpy로 계산 (torch 불필요)
- `models/rule_B3_deploy.json` — B3 채택 근거·보정 설정 기록
- `models/sklearn_원본/` — 같은 HGB의 scikit-learn 원본 (참고용, 실행엔 불필요)

## 쓰는 법
- 필요한 것: `pip install numpy joblib`
- `state`는 시연 키트 `server.py`의 `State` 객체입니다. 분별 온도(`temps`), 현재 분(`minute`), 설정(`cfg`: `lo`, `hi`, 선택 `kind`)과 이탈 진행 상태를 담습니다.
- 매분 `observe(state)`를 먼저 부르고, `score_A`, `score_B`를 `threshold`와 비교합니다.
- 경보 규칙(예냉 제외, 5분 병합, A 10분 재알림)은 `server.py`의 `decide`에 있습니다. 실제 사용 예시는 시연 키트 전체를 참고하세요.

## 주의
- 학습 데이터는 위밋 3개월 1분 공기 온도입니다. 외기·GPS·정차 정보는 0으로 학습했습니다.
- 성능: A 508/1,383건(불필요 경보 100시간당 10건), B 강한 규칙보다 냉장 +4.0분·냉동 +4.3분 일찍(B3는 냉동에서 약 1분 더). 자세한 내용은 1안 결과보고서.
