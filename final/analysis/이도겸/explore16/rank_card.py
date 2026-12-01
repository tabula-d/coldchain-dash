"""관제 보조 순위 카드 자료 (2026-11-30, 사전 등록 변경 16 E3 '대시보드에는 H1 경보와 별개인 관제 보조 순위로만').

검증 구간 실데이터(봉인 구간 아님)에서 '경보 시점' = 범위 밖이고 이탈이 시작된 지 5분 안인 시점(cum30 자료의 5분 간격 시점).
각 경보에 붙이는 것:
  순위 값 = GRU-B 30분 누적 이탈 예측(℃·분, 팀원 변수 포함 모델 — 검증 구간에서 GRU-A와 정확도 차이 확인 못 함(−0.03, −0.22~+0.14))
  큰 이탈 예상 = 예측 ≥ 학습 구간 90% 분위(49.1, cum30_train 의 '큰 이탈 문턱')
  원인·할 일 = E1 정정 결과(냉동 칸 상한 위에서만 '두 칸 함께 상승'이 긴 이탈과 관련, 냉장 칸은 관련 없음). 원인은 확인 못 한 가설이라 '확인 권장'만.
요약: 경보 12건이 한꺼번에 와 있는 묶음(같은 운행은 한 번만)을 2,000번 뽑아 '실제 30분 누적 상위 3건'을
  GRU-B 순위 / 지금 이탈 크기 순 / 들어온 순(무작위)으로 몇 건 잡는지 비교.
화면에 차량 번호는 넣지 않는다(운행 번호를 다시 매김).
실행: python -m 이도겸.explore16.rank_card → out/explore16/rank_card.json (dash /api/rank, /rank.html)
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.explore16.cum30_data import OUT

THETA = 2.0          # E1 학습 구간에서 고른 값
BIG = None           # cum30_검증결과.json 의 큰이탈_문턱(학습 구간 90% 분위)
NB, BS, K = 2000, 12, 3


def cause(r):
    if r.to_hi >= 0:
        return "too_cold"
    if not r.frozen:
        return "chilled"
    if not r.peer_has or not np.isfinite(r.peer_ch5):
        return "frozen_nopeer"
    return "frozen_both" if r.peer_ch5 >= THETA else "frozen_single"


def e1_from_file():
    """E1(two_channel.json, 검증 구간): 냉동 칸에서 다른 칸 동시 상승일 때 대 이 칸만일 때 긴 이탈 비율, 차이 95%(동시 − 한칸만)."""
    J = json.load(open(os.path.join(OUT, "two_channel.json"), encoding="utf-8"))
    fz, ch = J["검증_칸종류별"]["frozen|chilled"], J["검증_칸종류별"]["chilled|frozen"]
    lo, hi = J["검증_칸종류별_차이_95"]["frozen|chilled"]            # 한칸만 − 동시
    clo, chi = J["검증_칸종류별_차이_95"]["chilled|frozen"]                 # 감사 B-39: 냉장 칸 차이 구간도(동시 − 한칸만)
    return dict(frozen_both=round(fz["동시"]["긴이탈_비율"], 3), frozen_single=round(fz["한칸만"]["긴이탈_비율"], 3), ci=[round(-hi, 3), round(-lo, 3)],
                chilled_diff=round(ch["동시"]["긴이탈_비율"] - ch["한칸만"]["긴이탈_비율"], 3), chilled_ci=[round(-chi, 3), round(-clo, 3)])


def cum30_from_file():
    """E3(cum30_검증결과_예행.json, 검증 구간): 기준선(지금 이탈 × 30) → GRU-B 평균 오차 감소와 운행 단위 95%."""
    J = json.load(open(os.path.join(OUT, "cum30_검증결과_예행.json"), encoding="utf-8"))["짝비교"]["기준선 → GRU-B"]
    return dict(MAE_감소=round(J["MAE_감소"], 2), ci=[round(x, 2) for x in J["구간95"]])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    va = pickle.load(open(os.path.join(OUT, "cum30_검증.pkl"), "rb")).reset_index(drop=True)
    P = pickle.load(open(os.path.join(OUT, "cum30_검증예측.pkl"), "rb"))
    assert (P["vid"] == va.vid.to_numpy()).all() and (P["i"] == va.i.to_numpy()).all() and (P["ch"] == va.ch.to_numpy()).all(), "예측과 자료 순서가 다름"
    big = json.load(open(os.path.join(OUT, "cum30_검증결과.json"), encoding="utf-8"))["큰이탈_문턱"]
    va["pred"] = np.maximum(P["GRU-B"], 0)
    A = va[(va.excess > 0) & (va.dur >= 1) & (va.dur <= 5)].copy().reset_index(drop=True)
    A["cause"] = A.apply(cause, axis=1)
    rng = np.random.default_rng(0)
    byv = A.groupby("vid").indices; vids = np.array(list(byv))
    hit = {"GRU-B 예측 순": [], "지금 이탈 크기 순": [], "들어온 순(무작위)": []}; big_hit = {k: [] for k in hit}
    for _ in range(NB):
        pick = [rng.choice(byv[v]) for v in rng.choice(vids, BS, replace=False)]
        B = A.loc[pick]; top = set(B.y.nlargest(K).index); bigs = set(B.index[B.y >= big])
        for k, s in (("GRU-B 예측 순", B.pred), ("지금 이탈 크기 순", B.excess), ("들어온 순(무작위)", pd.Series(rng.random(BS), index=B.index))):
            sel = set(s.nlargest(K).index); hit[k].append(len(sel & top) / K)
            if bigs:
                big_hit[k].append(len(sel & bigs) / min(len(bigs), K))
    summ = {k: dict(상위3_포착=float(np.mean(hit[k])), 큰이탈_포착=float(np.mean(big_hit[k]))) for k in hit}
    rb, D = np.random.default_rng(1), []                         # 운행 단위 부트스트랩(300 × 묶음 200): GRU-B − 지금 이탈 크기 순
    for _ in range(300):
        vs, d = rb.choice(vids, len(vids)), []
        for _ in range(200):
            B = A.loc[sorted({int(rb.choice(byv[v])) for v in rb.choice(vs, BS, replace=False)})]
            top = set(B.y.nlargest(K).index)
            d.append((len(set(B.pred.nlargest(K).index) & top) - len(set(B.excess.nlargest(K).index) & top)) / K)
        D.append(np.mean(d))
    summ["차이_GRU-B−지금이탈_95"] = [float(np.quantile(D, .025)), float(np.quantile(D, .975))]
    cs = A.groupby("cause").agg(n=("y", "size"), 실제_평균=("y", "mean"), 큰이탈_비율=("y", lambda s: float((s >= big).mean()))).round(3)
    ren = {v: j + 1 for j, v in enumerate(rng.permutation(A.vid.unique()))}
    rows = [dict(id=int(j), trip=ren[r.vid], kind="냉동" if r.frozen else "냉장", ex=round(float(r.excess), 2), dur=int(r.dur), T=round(float(r["T"]), 1),
                 hi=round(float(r["T"] + r.to_hi), 1), lo=round(float(r["T"] - r.to_lo), 1), pred=round(float(r.pred), 1), y=round(float(r.y), 1), cause=r.cause,
                 peer=None if not np.isfinite(r.peer_ch5) else round(float(r.peer_ch5), 1),
                 seq=[None if not np.isfinite(x) else round(float(x), 1) for x in (np.asarray(r.seq)[:, 0])])
            for j, r in A.iterrows()]
    res = dict(made="2026-11-30", part="검증 구간(실데이터, 봉인 구간 아님)", n=len(rows), big=round(big, 1), bundle=BS, k=K, n_bundles=NB, theta=THETA,
               summary=summ, by_cause=cs.reset_index().to_dict("records"),
               e1=e1_from_file(), cum30=cum30_from_file(), rows=rows)
    json.dump(res, open(os.path.join(OUT, "rank_card.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("경보 시점", len(rows), "운행", A.vid.nunique()); print(json.dumps(summ, ensure_ascii=False, indent=1)); print(cs)


if __name__ == "__main__":
    main()
