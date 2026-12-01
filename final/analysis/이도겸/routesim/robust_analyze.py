"""변경 15 강건성 라운드 분석 (2026-11-30).

R1 시뮬레이터 안 재현(새 난수 60000·70000 — 외부 타당성 아님, 변경 24): H3b-R = T1·T2·T3 중 2개 이상에서 P1 − P3+ 돈 손실 차이 평균의 BCa 95% 하한 > 0, 그 유형 km 증가 ≤ 5%.
   H5b-R = 2개 이상 유형에서 P4a − P4c ℃·분 차이 평균의 BCa 하한 > 0. (scipy.stats.bootstrap, 4,000회, 시나리오 단위 짝)
R2 손실 모델 흔들기(탐색): 같은 배차안, 손실만 다시 채점 — 동결 피해 비율 0.1·0.5, 제품 반응 시간 0.5·2배.
R3 세상 가정 동시 흔들기(탐색): g5.KEYS 46개를 시나리오마다 동시에 0.5~2배, 배차 쪽은 기준 가정.
감소율 구간 = 차이(기준 − 후보) 평균의 구간을 기준 평균으로 나눈 근사(비율 자체의 부트스트랩 아님 — 감사 6-22).
실행: python -m 이도겸.routesim.robust_analyze → out/routesim/robust_판정.json, robust_요약.csv
     --v4 : 변경 20 v4 다시 점검(out/routesim/robust_v4, 난수 90000번대, H3c-R·H5c-R) → robust_v4_판정.json, robust_v4_요약.csv
            + 배정 민감도(robust_v4/compare_T?_80000_a{50,100}_*.csv, 같은 확정 시나리오의 본 분석과 짝)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

from 이도겸.routesim.vehicles import OUT

V4 = "--v4" in sys.argv
RD = os.path.join(OUT, "robust_v4" if V4 else "robust")
R1PAT, RSEED, TAG = ("compare_T?_90000_r1_*.csv", "90000", "H3c") if V4 else ("compare_T?_[67]0000_r1_*.csv", "60000", "H3b")
SUF = "_v4" if V4 else ""


def load(pat):
    fs = sorted(glob.glob(os.path.join(RD, pat)))
    if not fs:
        return None
    R = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    R["key"] = R.seed.astype(str) + "_" + R.scen.astype(str)
    dup = R.duplicated(["type", "key", "policy"])
    if dup.any():
        raise SystemExit(f"겹친 결과 {int(dup.sum())}행: {pat}")
    return R


def bca(base, cand, n=4000, seed=1):
    d = base - cand
    r = stats.bootstrap((d,), np.mean, n_resamples=n, method="BCa", random_state=seed)
    lo, hi = r.confidence_interval.low, r.confidence_interval.high
    return dict(n=int(len(d)), 감소율=float(d.mean() / base.mean()), 하=float(lo / base.mean()), 상=float(hi / base.mean()), 차이_하_원=float(lo))


def compare(R, a, b, met, t):
    W = R[R.type == t].pivot_table(index="key", columns="policy", values=met)
    if V4 and (len(W[[a, b]].dropna()) != 1000 or W[[a, b]].isna().any().any()):   # 감사 5-22: v4 점검은 유형마다 시나리오 1,000개가 다 있어야
        raise SystemExit(f"{t} {a}·{b}: 시나리오 {len(W[[a, b]].dropna())}개(계획 1,000) 또는 빈 값")
    return bca(W[b].to_numpy(), W[a].to_numpy())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out, rows = {}, []
    R1 = load(R1PAT)
    if R1 is not None:
        for hyp, a, b, met, kmrule in ((f"{TAG}-R", "P3+", "P1", "loss_won", True), (f"H5{TAG[-1]}-R", "P4c", "P4a", "cmin", False)):
            per = {}
            for t in ("T1", "T2", "T3"):
                r = compare(R1, a, b, met, t)
                if kmrule:
                    W = R1[R1.type == t].pivot_table(index="key", columns="policy", values="km")
                    r["km_증가율"] = float((W[a] - W[b]).mean() / W[b].mean())
                r["통과"] = bool(r["하"] > 0 and (r.get("km_증가율", 0) <= 0.05))
                per[t] = r; rows.append(dict(라운드="R1", 가설=hyp, 유형=t, **r))
            out[hyp] = dict(유형별=per, 통과_유형수=sum(v["통과"] for v in per.values()), 통과=sum(v["통과"] for v in per.values()) >= 2)
        for t in ("T1", "T2", "T3"):                             # 참고: 같은 자료의 백분위 구간
            W = R1[R1.type == t].pivot_table(index="key", columns="policy", values="loss_won")
            d = (W["P1"] - W["P3+"]).to_numpy(); rng = np.random.default_rng(0)
            B = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
            rows.append(dict(라운드="R1(참고: 백분위)", 가설=f"{TAG}-R", 유형=t, n=len(d), 감소율=d.mean() / W["P1"].mean(),
                             하=np.quantile(B, .025) / W["P1"].mean(), 상=np.quantile(B, .975) / W["P1"].mean()))
    def same_base(R, t):                                       # 변경 21: 같은 시나리오(키)의 기본(R1) 감소율 — R2·R3는 이것과 견줘 읽는다
        if R1 is None:
            return {}
        W1 = R1[R1.type == t].pivot_table(index="key", columns="policy", values="loss_won")
        k = W1.index.intersection(R[R.type == t].key.unique())
        if not len(k):
            return {}
        W = W1.loc[k]
        return {"같은키_기본_감소율": float((W["P1"] - W["P3+"]).mean() / W["P1"].mean()), "같은키_n": int(len(k))}

    for tg, lab in (("ff01", "동결 피해 비율 0.1"), ("ff05", "동결 피해 비율 0.5"), ("tau05", "제품 반응 시간 0.5배"), ("tau2", "제품 반응 시간 2배"),
                    ("tau05c", "제품 반응 시간 0.5배(측정 품목은 문헌 범위, 변경 21)"), ("tau2c", "제품 반응 시간 2배(측정 품목은 문헌 범위, 변경 21)")):
        R2 = load(f"compare_T?_{RSEED}_r2_{tg}_*.csv")
        if R2 is None:
            continue
        for t in ("T1", "T2", "T3"):
            rows.append(dict(라운드="R2", 가설=lab, 유형=t, **compare(R2, "P3+", "P1", "loss_won", t), **same_base(R2, t)))
    R3 = load(f"compare_T?_{RSEED}_r3_*.csv")
    if R3 is not None:
        for t in ("T1", "T2", "T3"):
            r = compare(R3, "P3+", "P1", "loss_won", t)
            W = R3[R3.type == t].pivot_table(index="key", columns="policy", values="loss_won")
            r["P3+가_나은_시나리오"] = float(((W["P1"] - W["P3+"]) > 0).mean()); r["나쁜_시나리오"] = float(((W["P1"] - W["P3+"]) < 0).mean())
            rows.append(dict(라운드="R3", 가설="세상 가정 46개 동시 0.5~2배", 유형=t, **r, **same_base(R3, t)))
    if V4:                                                     # 변경 20 배정 민감도: 같은 확정 시나리오(80000번대 처음 300)의 본 분석과 비교
        import glob as _g
        M = pd.concat([pd.read_csv(f) for f in sorted(_g.glob(os.path.join(OUT, "compare_T?_80000_*.csv"))) if "_a" not in os.path.basename(f)], ignore_index=True)
        if M.duplicated(["type", "seed", "scen", "policy"]).any():          # 감사 6-22
            raise SystemExit("배정 민감도 본 분석 자료에 겹친 행")
        M["key"] = M.seed.astype(str) + "_" + M.scen.astype(str)
        QS = {"": M, "a50": load("compare_T?_80000_a50_*.csv"), "a100": load("compare_T?_80000_a100_*.csv")}
        NEED = {"P1", "P3+", "P4a", "P4c"}
        full = lambda R: set(R[R.policy.isin(NEED)].groupby(["type", "key"]).policy.nunique().loc[lambda x: x == len(NEED)].index) if R is not None else set()
        keys = set.intersection(*[full(R) for R in QS.values() if R is not None])      # 변경 21: 세 배정 모두 정책 4개가 다 있는 (유형, 시나리오)만
        print("배정 민감도 공통 시나리오:", {t: sum(1 for k in keys if k[0] == t) for t in ("T1", "T2", "T3")}, flush=True)
        for qtag, lab in (("", "본 분석(급식 하위 25%)"), ("a50", "급식 하위 50%"), ("a100", "급식 무작위")):
            R = QS[qtag]
            if R is None:
                continue
            R = R[pd.MultiIndex.from_arrays([R.type, R.key]).isin(list(keys))]   # 같은 시나리오만
            for t in ("T1", "T2", "T3"):
                rows.append(dict(라운드="배정 민감도", 가설=lab + " · P3+ 돈 손실", 유형=t, **compare(R, "P3+", "P1", "loss_won", t)))
                rows.append(dict(라운드="배정 민감도", 가설=lab + " · P4c ℃·분", 유형=t, **compare(R, "P4c", "P4a", "cmin", t)))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, f"robust{SUF}_요약.csv"), index=False, encoding="utf-8-sig")
    json.dump(out, open(os.path.join(OUT, f"robust{SUF}_판정.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(S.round(3).to_string(index=False)); print(json.dumps({k: (v["통과_유형수"], v["통과"]) for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
