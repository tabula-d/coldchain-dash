"""E3 30분 누적 이탈량 예측 — 봉인 구간 한 번 평가 (사전 등록 변경 17, 2026-11-30 봉인 열기 전 작성).

저장된 모델·정규화·문턱을 그대로 쓴다(다시 학습하지 않음). 모델: 기준선(지금 이탈 × 30), 부스팅-A/B, GRU-A/B, GRU-B 사전 학습.
  S1(주): GRU-B 대 기준선 — MAE 감소의 운행 단위 부트스트랩 95% 하한 > 0 이면 '딥러닝 30분 누적 이탈 예측이 단순 예측보다 낫다'.
  S2(변수 값어치): GRU-A → GRU-B, 부스팅-A → 부스팅-B — 같은 구간으로 보고만.
  S3(참고): 큰 이탈 MAE(문턱 = 학습 구간 90% 분위, cum30_검증결과.json 값), 상위 10% 포착, 순위상관 — 모든 모델.
  Holm 묶음에는 넣지 않는다(부차 분석).
--part 검증 은 같은 코드로 검증 구간을 다시 계산하는 예행(검증 결과와 같아야 한다). --part 봉인 은 cum30_data --part 봉인 뒤 한 번만.
실행: python -m 이도겸.explore16.cum30_sealed --part 봉인 → out/explore16/cum30_봉인결과.json
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

from 이도겸.explore16.cum30_pairs import gru_pred
from 이도겸.explore16.cum30_train import MD, OUT, Norm, load, metrics, paired  # noqa: F401 (Norm: 저장 모델 pickle 복원용 — 학습 때 __main__ 이름으로 저장됨)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["검증", "봉인"]); a = ap.parse_args()
    outp = os.path.join(OUT, f"cum30_{a.part}결과" + ("_예행" if a.part == "검증" else "") + ".json")
    if a.part == "봉인" and os.path.exists(outp):
        raise SystemExit("봉인 평가는 이미 했다. 다시 하지 않는다.")
    D = load(a.part); y = D.y.to_numpy(); trips = D.vid.to_numpy()
    thr = json.load(open(os.path.join(OUT, "cum30_검증결과.json"), encoding="utf-8"))["큰이탈_문턱"]      # 학습 구간 90% 분위(고정)
    P = {"기준선": D.excess.to_numpy() * 30.0}
    for nm in ("A", "B"):
        gb = pickle.load(open(os.path.join(MD, f"gb_{nm}.pkl"), "rb")); P[f"부스팅-{nm}"] = gb.predict(D[gb.feature_names_in_])
    for nm, key in (("GRU-A", "A"), ("GRU-B", "B"), ("GRU-B 사전학습", "B_pre")):
        P[nm] = gru_pred(key, D)
    res = dict(구간=a.part, 시점=len(D), 운행=int(D.vid.nunique()), 큰이탈_문턱=thr,
               모델={k: metrics(y, v, trips, thr) for k, v in P.items()}, 짝비교={})
    for x, z in (("기준선", "GRU-B"), ("GRU-A", "GRU-B"), ("부스팅-A", "부스팅-B"), ("기준선", "GRU-A"), ("기준선", "부스팅-B"), ("부스팅-B", "GRU-B"), ("GRU-B", "GRU-B 사전학습")):
        ci, m = paired(y, P[x], P[z], trips); res["짝비교"][f"{x} → {z}"] = dict(MAE_감소=m, 구간95=ci)
    s1 = res["짝비교"]["기준선 → GRU-B"]
    res["S1"] = dict(MAE_감소=s1["MAE_감소"], 구간95=s1["구간95"], 통과=bool(s1["구간95"][0] > 0))
    json.dump(res, open(outp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "모델"}, ensure_ascii=False, indent=1))
    print({k: round(v["MAE"], 3) for k, v in res["모델"].items()})


if __name__ == "__main__":
    main()
