"""정책 비교 분석 (2026-11-30, 사전 등록 H3·H5·변경 5·6).

시나리오(하루) 단위 짝 차이를 부트스트랩(2,000회)한다. 손실·℃·분은 '줄어든 몫'(기준 − 비교)이 양수면 좋아진 것.
  H3: P3 대 P1 — T1·T2·T3 중 2개 이상에서 화물 손실 감소 95% 구간 하한 > 0 이고 그 유형 km 증가 ≤ 5%(점추정).
      (가정 13개 하나씩 0.5·2배 부호 유지 조건은 G5 실행에서 따로 본다.)
  H5: P4b 대 P4a — T1·T2·T3 중 2개 이상에서 팀 ℃·분 감소 95% 구간 하한 > 0.
  Holm용 p: 유형마다 한쪽 p(감소 ≤ 0 비율), 가설 p = T1~T3 중 두 번째로 작은 값(2개 이상 규칙).
탐색: P1R 대 P1(운영 규칙의 몫), P3 대 P1R(경로 변경의 몫), P2 대 P1, 비용 교환 비율(손실 1% 줄이는 데 드는 대기 분·공회전 h·CO₂ kg).
주의: 시뮬레이터 패턴 최종 판정(봉인 구간) 전이라 '잠정'. 절대 금액은 말하지 않고 상대 차이(%)로만 말한다(설계 6-1).
실행: python -m 이도겸.routesim.compare_analyze → out/routesim/compare_요약.csv, compare_판정.json
"""
import glob
import re
import json
import os
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim.vehicles import OUT

MET = ["loss_won", "loss_won_true", "cmin", "cmin_true", "n_long", "km", "co2_kg", "refrig_co2_kg", "wait_min", "idle_h", "work_min", "late_min", "ontime", "total_cost_won", "loss_won_B10"]
PAIRS = [("P3", "P1", "H3"), ("P4b", "P4a", "H5"), ("P1R", "P1", "탐색: 회복 대기 규칙의 몫"), ("P1D", "P1", "탐색: 문 한 번에의 몫"),
         ("P1T", "P1", "탐색: 출발 시각 조정의 몫"), ("P3", "P1R", "탐색: 경로·배정·예냉·운행 중 판단의 몫"),
         ("P2", "P1", "탐색: 고정 벌점"), ("P4a", "P1", "탐색: 현장 관행 대 루티식"),
         ("P3+", "P1", "H3b"), ("P4c", "P4a", "H5b"), ("P3+", "P3", "탐색: 보완(손실 인지)의 몫"), ("P3+gb", "P1", "탐색: 부스팅으로 고른 P3+"),
         ("P3+dl", "P3+gb", "탐색: 딥러닝만 대 부스팅만"), ("P3+dl", "P1", "탐색: 딥러닝만으로 고른 P3+"), ("P3+", "P3+dl", "탐색: 시뮬레이션 확인의 몫"), ("P4c", "P4b", "탐색: 개선 지침 대 기존 지침"),
         ("P3+fix", "P1", "탐색: P3+ 운영 수단만(고르기 없음)"), ("P3+", "P3+fix", "탐색: 딥러닝 고르기의 몫"), ("P3+mc", "P1", "탐색: 시뮬레이션 반복으로 고른 P3+(느린 기준)"),
         ("P3+", "P3+mc", "탐색: 혼합 대 느린 기준"), ("P1rt", "P1", "탐색: 운행 중 대응 층(재배차·환적)"), ("P3+rt", "P3+", "탐색: P3+에 운행 중 대응 더하기")]
HYP = {10000: (("P3", "P1", "H3", "loss_won", True), ("P4b", "P4a", "H5", "cmin", False)),
       30000: (("P3+", "P1", "H3b", "loss_won", True), ("P4c", "P4a", "H5b", "cmin", False)),
       80000: (("P3+", "P1", "H3c", "loss_won", True), ("P4c", "P4a", "H5c", "cmin", False))}      # 변경 19: 시뮬레이터 v4 확정 판정      # 변경 13: 30000번대 = 확정 판정


def boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed); m = len(d)
    B = d[rng.integers(0, m, (n, m))].mean(1)
    return float(np.quantile(B, .025)), float(np.quantile(B, .975)), float((B <= 0).mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=10000); args = ap.parse_args()
    suf = "" if args.seed == 10000 else f"_{args.seed}"
    fs = [f for f in glob.glob(os.path.join(OUT, f"compare_T?_{args.seed}_*.csv")) if "struct" not in f and "smoke" not in f
          and not re.search(r"_(a\d+|r\d)_", os.path.basename(f))]     # 변경 21: 배정 민감도(a50·a100)·강건성(r1~r3) 파일이 확정 자료에 섞이지 않게
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for t_, g_ in R.groupby("type"):                                    # 감사 5-22: 정책마다 시나리오 수가 같은지(덜 끝난 조각이 dropna 로 조용히 빠지지 않게)
        cnt_ = g_.groupby("policy").scen.nunique()
        if cnt_.nunique() > 1:
            raise SystemExit(f"{t_}: 정책마다 시나리오 수가 다르다 {cnt_.to_dict()}")
        if args.seed == 80000 and cnt_.iat[0] != {"T5": 200, "T6": 200}.get(t_, 1000):
            raise SystemExit(f"{t_}: 확정 시나리오 수가 계획과 다르다({cnt_.iat[0]})")
    dup = R.duplicated(["type", "scen", "policy"], keep=False)
    if dup.any():                                          # 검토 v3b-11: 같은 시나리오·정책이 두 번 들어오면 조용히 평균내지 않고 멈춘다
        raise SystemExit(f"겹친 결과 {int(dup.sum())}행 — 다시 돌린 조각이 섞였는지 확인: {R[dup][['type', 'scen', 'policy']].head().values.tolist()}")
    rows = []
    for t, g in R.groupby("type"):
        W = g.pivot_table(index="scen", columns="policy", values=[m_ for m_ in MET if m_ in g])
        for a, b, lab in PAIRS:
            if args.seed == 80000 and lab in ("H3b", "H5b"):     # 감사 3: v4 확정은 H3c·H5c(변경 19)
                lab = lab[:2] + "c"
            elif args.seed == 80000 and lab in ("H3", "H5"):     # 감사 A-24: 공식 H3·H5는 v2 — v4의 같은 비교는 보고만
                lab = f"보고만(v4): {lab}와 같은 비교"
            if t not in ("T1", "T2", "T3") and lab[:2] in ("H3", "H5"):   # 실험 감사 1-3: 판정은 T1~T3만 — T5·T6은 보고만
                lab = f"보고만({t}): {lab}"
            if (("loss_won", a) not in W) or (("loss_won", b) not in W):
                continue
            ok = W[[("loss_won", a), ("loss_won", b)]].dropna().index
            r = dict(유형=t, 비교=f"{a} 대 {b}", 의미=lab, 시나리오=len(ok))
            for mname in [m_ for m_ in ("loss_won", "loss_won_true", "cmin", "cmin_true", "n_long", "total_cost_won", "loss_won_B10") if (m_, a) in W]:
                base = W.loc[ok, (mname, b)].to_numpy(); cand = W.loc[ok, (mname, a)].to_numpy()
                d = base - cand                                   # 줄어든 양
                lo, hi, p = boot(d)
                r.update({f"{mname}_감소": d.mean(), f"{mname}_감소율": d.mean() / max(base.mean(), 1e-9), f"{mname}_하": lo, f"{mname}_상": hi, f"{mname}_p": p})
            for mname in ("km", "co2_kg", "wait_min", "idle_h", "work_min", "late_min"):
                base = W.loc[ok, (mname, b)].to_numpy(); cand = W.loc[ok, (mname, a)].to_numpy()
                r[f"{mname}_증가"] = (cand - base).mean(); r[f"{mname}_증가율"] = (cand - base).mean() / max(base.mean(), 1e-9)
            for mname in ("loss_won", "cmin"):                     # 꼬리 위험: 정책마다 자기 분포의 상위 5% 평균(CVaR 95) — 실험 감사 1-1: 기준 정책의 상위 시나리오로 고르면 평균 회귀로 늘 '감소'가 나와 바꿈
                base = W.loc[ok, (mname, b)].to_numpy(); cand = W.loc[ok, (mname, a)].to_numpy()
                tail = lambda v: np.sort(v)[-max(int(len(v) * 0.05), 1):].mean()
                r[f"{mname}_꼬리5%_감소율"] = (tail(base) - tail(cand)) / max(tail(base), 1e-9)
            red_pct = 100 * r["loss_won_감소율"]
            if red_pct > 0:                                       # 손실 1% 줄이는 데 드는 비용
                r["손실1%당_대기분"] = r["wait_min_증가"] / red_pct; r["손실1%당_공회전h"] = r["idle_h_증가"] / red_pct; r["손실1%당_CO2kg"] = r["co2_kg_증가"] / red_pct
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, f"compare_요약{suf}.csv"), index=False, encoding="utf-8-sig")
    J = {}
    hyps_ = HYP.get(args.seed) or [(a_, b_, f"탐색({args.seed})_{h_}", m_, e_) for a_, b_, h_, m_, e_ in HYP[30000]]   # 감사 6-16: 등록 안 된 씨드는 '탐색' 이름
    for a, b, hyp, metric, extra in hyps_:
        if not (S.비교 == f"{a} 대 {b}").any():
            continue
        X = S[(S.비교 == f"{a} 대 {b}") & S.유형.isin(["T1", "T2", "T3"])].set_index("유형")
        ok = (X[f"{metric}_하"] > 0) & ((X["km_증가율"] <= 0.05) if extra else True)
        if extra:                                           # H3 세 번째 조건: G5 하나씩 0.5·2배에서 손실 감소 부호 유지(유형별)
            gfile = os.path.join(OUT, f"g5_요약{suf}.csv")
            if os.path.exists(gfile):
                G = pd.read_csv(gfile)
                for t_ in X.index:
                    col = f"loss_won:{a}-{b}%"
                    g = G[G.type == t_]; base = g[g.가정 == "기준"][col] if col in g else pd.Series(dtype=float)
                    flips = int((np.sign(g[g.가정 != "기준"][col]) != np.sign(base.iat[0])).sum()) if len(base) else -1
                    ok[t_] = bool(ok[t_]) and flips == 0
                    X.loc[t_, "G5_부호바뀜"] = flips
            else:
                ok[:] = False
        # 감사 6-15: H3·H5 p = 세 유형 p의 두 번째 값(km·G5 조건과 관계없이, 등록 정의). 엄격한 '2개 이상 유형' p는 2배(변경 24)
        ps = sorted(X[f"{metric}_p"].tolist())
        J[hyp] = dict(유형별_통과={k: bool(v) for k, v in ok.items()}, 통과_유형수=int(ok.sum()), 잠정_통과=bool(ok.sum() >= 2),
                      G5_부호바뀜=(X["G5_부호바뀜"].to_dict() if "G5_부호바뀜" in X else None),
                      p=float(ps[1]) if len(ps) >= 2 else np.nan, 비고="시뮬레이터 패턴 최종 판정 전(잠정), G5 부호 조건 별도" if extra else "시뮬레이터 패턴 최종 판정 전(잠정)")
    json.dump(J, open(os.path.join(OUT, f"compare_판정{suf}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cols = ["유형", "비교", "시나리오", "loss_won_감소율", "loss_won_하", "cmin_감소율", "cmin_하", "km_증가율", "wait_min_증가", "co2_kg_증가율", "work_min_증가"]
    print(S[cols].round(3).to_string(index=False)); print(json.dumps(J, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
