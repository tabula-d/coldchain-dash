"""P3+ 효과 나누기 — 운영 수단 몫 대 후보 고르기 몫, GRU 대 부스팅 (2026-12-01, 사후 탐색 · 판정 아님).

새 시뮬레이션 없이 v4 확정 실행(난수 80000번대, 유형마다 1,000개)에 함께 돌린 탐색 정책을 비교한다(변경 13-2에서 탐색으로 둔 것).
  P3+fix : P3+의 공통 운영 수단만(P1 경로·대기 없음·설정 그대로·출발 그대로)
  P3+dl  : GRU 예측만으로 후보 고르기(시뮬레이션 확인 없음)
  P3+gb  : 부스팅 예측만으로 후보 고르기
  P3+    : 본 방식(GRU 상위 3개 → 시뮬레이션 반복으로 확인)
돈 손실(원) 합의 감소율, 시나리오 단위 부트스트랩 2,000회(씨드 0) 95% 구간.
실행: PYTHONPATH=. .venv/Scripts/python -m 이도겸.routesim.ablation_v4 → out/routesim/ablation_v4.json
"""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out", "routesim")
POL = ("P1", "P3+fix", "P3+dl", "P3+gb", "P3+")


def main():
    fs = [f for f in glob.glob(os.path.join(OUT, "compare_T[123]_80000_*.csv")) if not os.path.basename(f).count("_a")]
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig", usecols=["type", "scen", "policy", "loss_won"]) for f in fs])
    W = d.groupby(["type", "scen", "policy"]).loss_won.sum().unstack()
    rng = np.random.default_rng(0)
    res = {"_주": "사후 탐색 — 판정 아님. 감소율 = 1 − 후보 합 / 기준 합, [95% 구간]"}
    for t in ("T1", "T2", "T3"):
        w = W.loc[t].dropna(subset=list(POL))
        assert len(w) == 1000, (t, len(w))
        idx = [rng.integers(0, len(w), len(w)) for _ in range(2000)]

        def red(a, b):
            p = 1 - w[a].sum() / w[b].sum()
            bs = [1 - w[a].to_numpy()[i].sum() / w[b].to_numpy()[i].sum() for i in idx]
            return [round(float(p), 4)] + [round(float(x), 4) for x in np.quantile(bs, [0.025, 0.975])]
        res[t] = {"n": len(w),
                  "P1_대비": {p: red(p, "P1") for p in POL[1:]},
                  "고르기_몫(P3+fix_대비)": {p: red(p, "P3+fix") for p in ("P3+dl", "P3+gb", "P3+")},
                  "P3+_대_P3+gb": red("P3+", "P3+gb"),
                  "P3+_대_P3+dl": red("P3+", "P3+dl")}
    json.dump(res, open(os.path.join(OUT, "ablation_v4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
