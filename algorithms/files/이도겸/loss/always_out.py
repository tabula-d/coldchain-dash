"""C③ '내내 범위 밖' 칸 분류와 예방 가능성 (2026-11-29).

팀 정의(team_def)로 '운행 내내 범위 밖'인 채널 운행을 운영 온도대로 나누고,
출발 후 W분(기본 30) 기록만으로 '허용 범위와 다른 온도대로 운영 중'을 알아챌 수 있는지 본다(= 출발 직후 설정 점검 알림으로 예방).
분류(채널 운행 전체의 측정 중앙값 기준, 설명용):
  냉동 범위인데 냉장 온도대     용도·범위는 냉동(상한 ≤ −10)인데 중앙값이 −10 ~ +12℃
  냉장 범위인데 냉동 온도대     범위는 냉장인데 중앙값 ≤ −5℃
  냉각 안 됨(외기 수준)         중앙값 > +12℃
  상한 조금 위(설정 높음)       중앙값이 상한 위 0~5℃
  하한 조금 아래(너무 차가움)    중앙값이 하한 아래 0~5℃
  그 밖
조기 신호(출발 후 W분, 미래 정보 없음): 첫 W분 측정이 모두 범위 밖이고 그 중앙값이 범위에서 2℃ 넘게 떨어짐.
  평가: 내내 범위 밖 칸 중 신호가 켜진 비율(재현율), 신호가 켜진 칸 중 실제 내내 범위 밖 비율(정밀도),
        신호가 켜진 정상 칸의 다수는 늦은 예냉 → 뒤에 범위로 들어옴(오경보로 셈).
실행: python -m 이도겸.loss.always_out
"""
import os
import sys

import numpy as np
import pandas as pd

from 이도겸.loss.team_def import CATS, classify, load_long

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "loss")


def channel_table(C):
    t0 = C.groupby(["trip", "ch"], sort=False).el.transform("min")
    C = C.assign(m=(C.el - t0) / 60.0)
    g = C.groupby(["trip", "ch"], sort=False)
    T = pd.DataFrame(dict(usage=g.usage.first(), lo=g.lo.first(), hi=g.hi.first(), n=g.meas.sum(), dur_min=g.m.max(),
                          med=g["T"].median(), anyin=g.inr.max(), dev=g.dev.sum()))
    for c in CATS:
        T[c] = C[C.cat == c].groupby(["trip", "ch"]).dev.sum().reindex(T.index).fillna(0)
    return T, C


def kind_type(r):
    if r.anyin:
        return "범위 안 측정 있음"
    lo, hi, med = r.lo, r.hi, r.med
    if not np.isfinite(med):
        return "측정 없음"
    if hi <= -10 and -10 < med <= 12:
        return "냉동 범위인데 냉장 온도대"
    if hi > -10 and med <= -5:
        return "냉장 범위인데 냉동 온도대"
    if med > 12:
        return "냉각 안 됨(외기 수준)"
    if hi < med <= hi + 5:
        return "상한 조금 위(설정 높음)"
    if lo - 5 <= med < lo:
        return "하한 조금 아래(너무 차가움)"
    return "그 밖"


def early_signal(C, W=30.0, gap=2.0):
    E = C[(C.m <= W) & C.meas]
    g = E.groupby(["trip", "ch"])
    allout = ~g.inr.max()
    med = g["T"].median(); lo = g.lo.first(); hi = g.hi.first()
    far = (med > hi + gap) | (med < lo - gap)
    enough = g.size() >= W * 0.5
    return (allout & far & enough).rename("signal")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    C = classify(load_long())
    T, C = channel_table(C)
    T["유형"] = T.apply(kind_type, axis=1)
    always = ~T.anyin & (T.n > 0)
    tot = T.groupby("usage").dev.sum()
    print("채널 운행", len(T), "| 내내 범위 밖", int(always.sum()), f"({always.mean():.1%})")
    rows = []
    for (u, ty), x in T[always].groupby(["usage", "유형"]):
        rows.append({"용도": u, "유형": ty, "채널운행": len(x), "채널운행_비율": len(x) / (T.usage == u).sum(),
                     "벗어난양_℃분": x.dev.sum(), "측정된_벗어난양_대비": x.dev.sum() / tot[u], "중앙_운행분": x.dur_min.median()})
    A = pd.DataFrame(rows).sort_values(["용도", "벗어난양_℃분"], ascending=[True, False])
    print(A.round(3).to_string(index=False))
    for W in (15, 30, 60):
        s = early_signal(C, W).reindex(T.index).fillna(False)
        tp = (s & always).sum(); fp = (s & ~always).sum()
        late = T[s & ~always]
        print(f"출발 후 {W}분 신호: 내내 범위 밖 {always.sum()}칸 중 {tp}칸 잡음(재현율 {tp / always.sum():.1%}, 벗어난 양 기준 "
              f"{T.dev[s & always].sum() / T.dev[always].sum():.1%}), 신호 정밀도 {tp / max(tp + fp, 1):.1%}, "
              f"오신호 {fp}칸(이 칸들의 ① 운행 중 손실 {late[CATS[0]].sum():,.0f} ℃·분)")
        if W == 30:
            T["signal30"] = s
    os.makedirs(OUT, exist_ok=True)
    A.to_csv(os.path.join(OUT, "내내범위밖_유형.csv"), index=False, encoding="utf-8-sig")
    T.reset_index().to_csv(os.path.join(OUT, "채널운행_팀정의_분류.csv"), index=False, encoding="utf-8-sig")
    # 운행 단위: 내내 범위 밖 칸이 있는 운행 비율
    tr = T.reset_index().groupby("trip").apply(lambda x: (~x.anyin & (x.n > 0)).any())
    print(f"내내 범위 밖 칸이 하나라도 있는 운행 {tr.sum()} / {len(tr)} ({tr.mean():.1%})")


if __name__ == "__main__":
    main()
