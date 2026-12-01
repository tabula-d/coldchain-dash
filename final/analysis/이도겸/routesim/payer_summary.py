"""손실 부담 주체 분석 (2026-11-30, 변경 13-2 탐색 — 판정 아님).

정책 비교 결과(compare_T*_<seed>_*.csv)의 손실 경로 A~E를 '누가 내나'로 묶는다. 규칙은 손실 번역(losslink/engine.py, loss/ledger_run.py)과 같다:
  A 검수 반품 = 공급사(화주), C 해동·D 동결 피해 = 운송인(클레임, 상법 135조 과실 추정), B 안전 폐기 = 수령처, E 유통기한 단축 = 수령처(숨은 손실).
출력: 유형 × 정책별 하루(시나리오) 평균 부담(원)과 P1 대비 줄어든 몫 — 위밋 고객(화주·운송사·수령처)별로 무엇이 좋아지는지.
실행: python -m 이도겸.routesim.payer_summary --seed 30000 → out/routesim/부담주체_<seed>.csv
"""
import argparse
import glob
import re
import os
import sys

import pandas as pd

from 이도겸.routesim.vehicles import OUT

PAY = {"공급사(화주)": ["loss_A_검수반품"], "운송인(클레임)": ["loss_C_해동", "loss_D_동결피해"], "수령처": ["loss_B_안전폐기"], "수령처(숨은 손실)": ["loss_E_유통기한단축"]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=30000); ap.add_argument("--base", default="P1"); a = ap.parse_args()
    fs = [f for f in glob.glob(os.path.join(OUT, f"compare_T?_{a.seed}_*.csv")) if "smoke" not in f and not re.search(r"_(a\d+|r\d)_", os.path.basename(f))]
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for who, cols in PAY.items():
        R[who] = R[[c for c in cols if c in R]].sum(1)
    G = R.groupby(["type", "policy"])[list(PAY)].mean()
    base = G.xs(a.base, level="policy")
    rows = []
    for (t, pn), r in G.iterrows():
        b = base.loc[t]
        row = dict(유형=t, 정책=pn, **{f"{w}_원": r[w] for w in PAY})
        row.update({f"{w}_P1대비_감소율": (b[w] - r[w]) / b[w] if b[w] > 0 else float("nan") for w in PAY})
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, f"부담주체_{a.seed}.csv"), index=False, encoding="utf-8-sig")
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
