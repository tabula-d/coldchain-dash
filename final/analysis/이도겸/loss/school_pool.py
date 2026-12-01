"""검수형(급식) 손실 시나리오를 시뮬레이터 v4 급식 가정과 맞추기 (2026-11-30, 사전 등록 변경 19·20).

v4: 급식 냉장 차량 = 설정 0℃ 초과 하위 25%(설정 ≤ calib_t2pool.json 묶음_설정_최대 3.9℃) — 학교급식 위생관리 지침서 CCP1(육류·생선 5℃ 이하).
기존 손실 시나리오의 검수형 값은 '모든 냉장 운행이 급식 기준으로 납품하면'(조건부 상한)이다. 여기서는 같은 손실 모델(evidence_model.run_real, school=True)을
  ① 냉장 칸 전체 ② 칸 운행 중앙 온도 0℃ 초과 ~ 묶음 최대(급식형 칸) ③ 그 밖 으로 나눠 낸다.
실데이터 학습·검증 구간(운행번호 0~80%)만 쓴다(봉인 구간 80~100%는 쓰지 않음).
실행: python -m 이도겸.loss.school_pool → 이도겸/data/loss/검수형_급식형칸_0-80.csv
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.loss.evidence_model import CARGO_VALUE_WON, run_real
from 이도겸.routesim.vehicles import OUT as ROUT, ROOT, split_ids


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, se = split_ids(L.vid.unique())
    keep = np.concatenate([tr, va])                                   # 봉인 구간 제외
    cap = json.load(open(os.path.join(ROUT, "calib_t2pool.json"), encoding="utf-8"))["묶음_설정_최대"]
    Rc = R[R.vid.isin(keep) & (R.kind == "chilled")][["vid", "ch", "T_med", "cls"]]
    Lc = L[L.vid.isin(keep)].merge(Rc[["vid", "ch"]], on=["vid", "ch"])
    mid = sum(CARGO_VALUE_WON) / 2; rows = []
    for school, sc in ((True, "검수형(급식 기준)"), (False, "일반(검수 없음)")):      # 일반도 같은 나눔: v4에서 일반 거래처는 '그 밖' 차량이 맡는다
        D = run_real(Lc, school=school).merge(Rc, on=["vid", "ch"], how="left")
        D["묶음"] = np.where((D.T_med > 0) & (D.T_med <= cap), "급식형 칸(0℃ 초과~%.1f℃)" % cap, "그 밖")
        for g, X in [("냉장 칸 전체", D)] + list(D.groupby("묶음")):
            rows.append(dict(시나리오=sc, 묶음=g, 칸운행=len(X), 칸몫=len(X) / len(D), 손실률_평균=X.합계.mean() * 100, 중앙=X.합계.median() * 100,
                             상위5=X.합계.quantile(.95) * 100, 반품_착지비율=X.반품_착지비율.mean(), 운행당_원=X.합계.mean() * mid,
                             **{f"{c}_pct": X[c].mean() * 100 for c in X.columns if c.startswith(("A_", "B_", "C_", "D_", "E_"))}))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(ROOT, "이도겸", "data", "loss", "검수형_급식형칸_0-80.csv"), index=False, encoding="utf-8-sig")
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
