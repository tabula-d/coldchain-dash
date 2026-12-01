"""대시보드 '배차 시뮬레이션' 화면용 v4 비교 요약 (2026-12-01, 표시용 — 판정은 compare_판정_80000.json·Holm_판정.json).

v4 확정 실행(난수 80000번대: T1·T2·T3 각 1,000개, T5·T6 각 200개)의 정책 짝 비교를 돈 손실·℃·분 두 지표로 낸다.
예전 v2 화면(reweight.csv: ℃·분, 실제 운행 길이 가중, v2 대리 모델 추천기 포함)을 대신한다. v4 판정은 가중 없이 했으므로 여기도 가중하지 않는다.
값: 기준 대비 감소율 %(합 비율), 시나리오 단위 부트스트랩 2,000회(씨드 0) 95% 구간. '전체' = T1~T3 합친 것(T5·T6은 보고만이라 뺌).
실행: PYTHONPATH=. .venv/Scripts/python -m 이도겸.routesim.dispatch_v4_summary → out/routesim/dispatch_v4.json
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out", "routesim")
CMPS = [("P3+", "P1"), ("P3+fix", "P1"), ("P3+", "P3+fix"), ("P3", "P1"), ("P4c", "P4a"), ("P4b", "P4a"), ("P3+", "P3+gb")]
METRICS = {"돈 손실": "loss_won", "℃·분": "cmin"}
NEED = {"T1": 1000, "T2": 1000, "T3": 1000, "T5": 200, "T6": 200}


def main():
    fs = [f for f in glob.glob(os.path.join(OUT, "compare_T?_80000_*.csv")) if not re.search(r"_(a\d+|r\d)_", os.path.basename(f))]
    d = pd.concat([pd.read_csv(f, encoding="utf-8-sig", usecols=["type", "scen", "policy", "loss_won", "cmin"]) for f in fs])
    assert not d.duplicated(["type", "scen", "policy"]).any(), "중복 행"
    rng = np.random.default_rng(0)
    rows = []
    scopes = {t: [t] for t in NEED} | {"전체": ["T1", "T2", "T3"]}
    for lab, col in METRICS.items():
        W = d.pivot_table(index=["type", "scen"], columns="policy", values=col, aggfunc="sum")
        for sc, ts in scopes.items():
            w = W.loc[W.index.get_level_values(0).isin(ts)]
            for a, b in CMPS:
                x = w[[a, b]].dropna()
                if sc in NEED:
                    assert len(x) == NEED[sc], (sc, a, b, len(x))
                xa, xb = x[a].to_numpy(), x[b].to_numpy()
                pt = 100 * (1 - xa.sum() / xb.sum())
                bs = []
                for _ in range(2000):
                    i = rng.integers(0, len(x), len(x)); bs.append(100 * (1 - xa[i].sum() / xb[i].sum()))
                lo, hi = np.quantile(bs, [0.025, 0.975])
                rows.append(dict(w=lab, scope=sc, cmp=f"{a} 대 {b}", n=int(len(x)), ci=[round(pt, 1), round(float(lo), 1), round(float(hi), 1)]))
    json.dump(dict(note="v4 확정 실행(난수 80000번대), 가중 없음. 감소율 %·95% 구간(시나리오 부트스트랩).", rows=rows),
              open(os.path.join(OUT, "dispatch_v4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r in rows:
        if r["scope"] in ("전체", "T1", "T2", "T3") and r["cmp"] in ("P3+ 대 P1", "P3+fix 대 P1", "P4c 대 P4a"):
            print(r["w"], r["scope"], r["cmp"], r["ci"])


if __name__ == "__main__":
    main()
