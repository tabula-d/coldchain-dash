"""H3c p의 방법 의존성 점검(보고만, 2026-12-01 세 번째 독립 감사 반영). 판정은 compare_판정_80000.json(등록한 백분위 p) 그대로.

H3c p = T1~T3 중 두 번째로 작은 유형 p(등록 정의). 여기서는 같은 정의를 BCa로 바꿨을 때의 한쪽 p를 유형마다 이분법으로 찾는다:
  p_BCa = BCa 한쪽 하한이 0이 되는 α(씨드 1·2·3, 4,000회). 대시보드·사전 등록 문장은 이 파일 값을 읽는다.
실행: python -m 이도겸.routesim.h3c_method → out/routesim/h3c_method_check.json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from 이도겸.routesim.vehicles import OUT


def bca_lower(d, alpha, seed):
    r = stats.bootstrap((d,), np.mean, n_resamples=4000, method="BCa", confidence_level=1 - 2 * alpha, random_state=seed)
    return r.confidence_interval.low


def p_bca(d, seed, lo=1e-4, hi=0.2, tol=2e-4):
    """하한 > 0 이 되는 가장 작은 α(= BCa 한쪽 p 어림)."""
    if bca_lower(d, hi, seed) <= 0:
        return hi
    if bca_lower(d, lo, seed) > 0:
        return lo
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if bca_lower(d, mid, seed) > 0:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    J = json.load(open(os.path.join(OUT, "compare_판정_80000.json"), encoding="utf-8"))
    res = dict(등록_p=J["H3c"]["p"], 유형={}, 설명="BCa 한쪽 p(이분법, 씨드 1·2·3, 4,000회). H3c p = 유형 p 중 두 번째로 작은 값.")
    for t in ("T1", "T2", "T3"):
        R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, f"compare_{t}_80000_[0-9]*.csv"))])
        W = R.pivot_table(index="scen", columns="policy", values="loss_won")
        if len(W) != 1000 or W[["P1", "P3+"]].isna().any().any():           # 감사 5-22
            raise SystemExit(f"{t}: 시나리오 {len(W)}개(계획 1,000) 또는 빈 값")
        d = (W["P1"] - W["P3+"]).to_numpy()
        res["유형"][t] = [("≤0.0001" if v <= 1e-4 else round(v, 4) if v < 0.2 else "≥0.2") for v in (p_bca(d, s) for s in (1, 2, 3))]   # 실험 감사 5-1: 탐색 하한·상한에 닿으면 부등호로   # 감사 A-34: 탐색 상한에 닿으면 '≥0.2'로
        print(t, res["유형"][t], flush=True)
    num = lambda v: (1e-4 if v.startswith("≤") else 1.0) if isinstance(v, str) else v
    sec = [sorted(num(res["유형"][t][i]) for t in res["유형"])[1] for i in range(3)]
    res["H3c_p_BCa_범위"] = [min(sec), max(sec)]
    res["7p_BCa_범위"] = [round(7 * min(sec), 4), round(7 * max(sec), 4)]
    json.dump(res, open(os.path.join(OUT, "h3c_method_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
