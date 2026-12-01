"""E4 P3+cv(CVaR 75%) 탐색 분석 (사전 등록 변경 22, 2026-11-30 밤). 판정(H3c)과 별개 — 보고만.

자료: out/routesim/cvar/compare_T?_300000_cv_*.csv (정책 P1·P3+·P3+cv, T1~T3 각 1,000, 시뮬레이터 v4).
짝 비교(시나리오 단위):
  돈 손실 평균 차이(기준 − 후보)의 BCa 95%(4,000회), 꼬리 5% 손실(각 정책 분포의 상위 5% 평균), 반품 생긴 시나리오 짝(정확 McNemar 한쪽),
  km·℃·분 변화.
읽는 규칙(미리 정함, 변경 22-2로 바로잡음): '위험 회피가 도움' = T2에서 반품 시나리오가 줄고(McNemar 한쪽 p < 0.05)
  T1·T2·T3 모두에서 평균 돈 손실 차이(P3+ − P3+cv)의 95% 하한 > −(P3+ 평균의 5%). (T1·T3는 급식 노선이 없어 반품 0건)
실행: python -m 이도겸.routesim.cvar_analyze → out/routesim/cvar/cvar_요약.csv, cvar_판정.json
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binomtest

from 이도겸.routesim.vehicles import OUT

CD = os.path.join(OUT, "cvar")


def load():
    fs = sorted(glob.glob(os.path.join(CD, "compare_T?_300000_cv_*.csv")))
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    R["key"] = R.seed.astype(str) + "_" + R.scen.astype(str)
    dup = R.duplicated(["type", "key", "policy"])
    if dup.any():
        raise SystemExit(f"겹친 결과 {int(dup.sum())}행")
    cnt = R.groupby(["type", "policy"]).key.nunique()                 # 감사 3: 부분 결과(강제 종료 등)가 조용히 섞이지 않게
    if not ((cnt == 1000).all() and len(cnt) == 9):
        raise SystemExit(f"결과 수가 유형·정책마다 1,000이 아님: {cnt.to_dict()}")
    return R


def pair(R, t, base, cand):
    X = R[R.type == t]
    W = {c: X.pivot_table(index="key", columns="policy", values=c) for c in ("loss_won", "loss_A_검수반품", "km", "cmin")}
    PK = X.pivot_table(index="key", columns="policy", values="pick", aggfunc="first") if "pick" in X else None
    k = W["loss_won"][[base, cand]].dropna().index
    b, c = W["loss_won"].loc[k, base].to_numpy(), W["loss_won"].loc[k, cand].to_numpy()
    d = b - c
    meth = "BCa"
    if np.allclose(d, 0):                                  # 감사 2: 늘 같은 후보 → 차이 0(구간 [0, 0])
        lo_, hi_, meth = 0.0, 0.0, "차이 모두 0"
    else:
        ci = stats.bootstrap((d,), np.mean, n_resamples=4000, method="BCa", random_state=1).confidence_interval
        lo_, hi_ = ci.low, ci.high
        if not (np.isfinite(lo_) and np.isfinite(hi_)):    # BCa 불안정(희소한 차이) → 백분위로 대신, 기록
            rng = np.random.default_rng(1); B = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            lo_, hi_, meth = np.quantile(B, .025), np.quantile(B, .975), "백분위(BCa 불안정)"
    ci = type("CI", (), dict(low=lo_, high=hi_))
    tail = lambda v: float(np.sort(v)[-max(int(len(v) * .05), 1):].mean())
    rb, rc = W["loss_A_검수반품"].loc[k, base].to_numpy() > 0, W["loss_A_검수반품"].loc[k, cand].to_numpy() > 0
    nb, nc = int((rb & ~rc).sum()), int((~rb & rc).sum())
    mc = float(binomtest(nc, nb + nc, 0.5, alternative="less").pvalue) if nb + nc else np.nan
    km = W["km"].loc[k]; cm = W["cmin"].loc[k]
    return dict(유형=t, 비교=f"{cand} 대 {base}", n=len(k), 구간방법=meth, 다른후보_시나리오=(int((PK.loc[k, base] != PK.loc[k, cand]).sum()) if PK is not None and base in PK and cand in PK else None),
                손실다른_시나리오=int((~np.isclose(d, 0)).sum()), 나은_비율=float((d > 0).mean()), 나쁜_비율=float((d < 0).mean()), 기준_평균=float(b.mean()), 감소율=float(d.mean() / b.mean()),
                하=float(ci.low / b.mean()), 상=float(ci.high / b.mean()), 차이_하_원=float(ci.low),
                꼬리5_기준=tail(b), 꼬리5_후보=tail(c), 꼬리5_감소율=1 - tail(c) / tail(b),
                반품_기준=int(rb.sum()), 반품_후보=int(rc.sum()), 기준만_반품=nb, 후보만_반품=nc, McNemar_p=mc,
                km_증가율=float((km[cand] - km[base]).mean() / km[base].mean()), cmin_감소율=float((cm[base] - cm[cand]).mean() / cm[base].mean()))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    R = load()
    rows = [pair(R, t, b, c) for t in ("T1", "T2", "T3") for b, c in (("P3+", "P3+cv"), ("P1", "P3+cv"), ("P1", "P3+"))]
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(CD, "cvar_요약.csv"), index=False, encoding="utf-8-sig")
    X = S[S.비교 == "P3+cv 대 P3+"].set_index("유형")
    rej = bool(X.loc["T2", "McNemar_p"] < 0.05) if "T2" in X.index else False
    noharm = (X.하 > -0.05).to_dict()
    J = dict(T2_반품감소=rej, 평균_해치지않음=noharm, 도움=bool(rej and all(noharm.values()) and len(noharm) == 3),
             규칙="T2 반품 시나리오 감소(McNemar 한쪽 p<0.05) & T1~T3 모두 평균 돈 손실 차이 하한 > −5%(P3+ 대비) — 변경 22-2", 성격="탐색(변경 22), H3c 판정과 별개", 주의="검정력 미계산 — P3+와 P3+cv는 같은 상위 3개·같은 반복에서 순서가 뒤집힐 때만 달라 엇갈린 쌍이 적을 수 있다. 미검출은 효과 없음이 아니다.")
    json.dump(J, open(os.path.join(CD, "cvar_판정.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(S.round(4).to_string(index=False)); print(json.dumps(J, ensure_ascii=False))


if __name__ == "__main__":
    main()
