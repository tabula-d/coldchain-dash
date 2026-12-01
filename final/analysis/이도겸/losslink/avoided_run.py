"""과제 3·4: 긴 이탈의 회피 가능 손실(경보 리드타임 → 조치 → 아낀 돈)과 경보 1건의 값어치 (2026-11-29).

방법(반사실 잘라내기):
  1) 기준 경보 시각 = 긴 이탈 시작 + k_rule. k_rule = 1안 강한 규칙('지금 범위 밖이고 경과 ≥ k면 경보', 짧은 이탈 오경보 10%)의
     경과 문턱을 학습 구간(0~60%)에서 long_exc.thr_B 로 다시 구한 값(냉장 약 14분, 냉동 약 41분).
  2) 리드 L분 빠른 경보 → 대응 시각 t = 시작 + k_rule − L + d(대응 지연). t 가 시작보다 앞이면 시작 시각(이탈 전체를 막음).
  3) 대응이 성공하면 t 부터 그 사건 끝까지의 범위 밖 공기 기록을 가장 가까운 허용 경계로 누른다(공기가 곧바로 범위로 돌아온다고 봄 — 낙관적).
     다른 사건과 범위 안 기록은 그대로 둔다.
  4) 아낀 돈 = p × [실제 손실 − 잘라낸 기록의 손실]. p = 대응 성공 확률(가정, 0.3·0.5·0.8). 손실은 손실 모델(평균 상자, 인계 시각 평균) 그대로.
  비교용 '회사 현행(이탈 즉시)' = 범위 밖 기록 1건이면 알림(결정 J) → t = 시작 + d.
실행: PYTHONPATH=. .venv\\Scripts\\python -m 이도겸.losslink.avoided_run [--jobs 30]   (--sealed 는 자리만, 돌리지 않음)
출력: 이도겸/data/losslink/회피손실_사건별.csv, 회피손실_격자.csv, 경보1건_값어치.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from 이도겸.losslink import engine as en
from 이도겸.losslink.translate_run import channel_bundles, krw, save
from 이도겸.risk import long_exc as lx

LS = (0, 3, 4, 11, 22)
DS = (5, 10)
PS = (0.3, 0.5, 0.8)
COMPANY_PER10H = 16.2          # 결정 J: 회사 현행(차량 20분 재알림 제한) 10시간당 알림


def rule_k(C, train_ids):
    """1안 강한 규칙의 경과 문턱(분)을 학습 구간에서."""
    X = C[C.trip.isin(train_ids)]
    L = pd.DataFrame(dict(trip=X.trip, ch=X.ch, t_min=X.el / 60.0, T=X["T"], lower=X.lo, upper=X.hi))
    E, G = lx.build(L)
    thr = lx.thr_B(G, E, lx.rule_B_scores(G))
    return {k: float(np.ceil(v)) for k, v in thr.items()}


def work(items, kr):
    en.patch()
    out = []
    for b, evs in items:
        full = en.eval_variant(b["t"], b["T"], b["lo"], b["hi"], b["zone"], b["w"], {})
        kind = b["nat"]
        for e in evs:
            k = kr[kind]
            rows = (b["ev"] == e["ev"]) & (b["cls"] != "")
            for lab, L, d in [(f"L{L}", L, d) for L in LS for d in DS] + [("회사즉시", None, d) for d in DS]:
                t_resp = max(e["start_m"] + (d if L is None else k - L + d), e["start_m"])   # 시작보다 앞이면 이탈 전체를 막음
                mask = rows & (b["m"] >= t_resp)
                if not mask.any():
                    out.append(dict(**e, 조건=lab, d=d, 공기_Cmin_아낌=0.0, 원_일반=0.0, 원_검수=0.0))
                    continue
                v = en.eval_variant(b["t"], en.clamp(b["T"], b["lo"], b["hi"], mask), b["lo"], b["hi"], b["zone"], b["w"], {})
                dv = full - v
                out.append(dict(**e, 조건=lab, d=d, 공기_Cmin_아낌=float(b["dev"][mask].sum()), 원_일반=krw(dv, False), 원_검수=krw(dv, True)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=30)
    ap.add_argument("--sealed", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    C, E, H, trip_h, sp = en.prepare(sealed=a.sealed)
    kr = rule_k(C, sp["학습"])
    print("강한 규칙 경과 문턱(학습 구간):", kr, f"{time.time() - t0:.0f}s", flush=True)
    B = channel_bundles(C, H)
    NT = C.trip.nunique()
    hours = float(trip_h.loc[C.trip.unique()].sum())
    # 사건: 긴 이탈, 내내 범위 밖·온도대 바뀐 칸 제외, ①(시작 측정이 운행 중)과 ②(종료 직전) 구분
    bmap = {(b["trip"], b["ch"]): b for b in B}
    Ev = E[E.long & ~E.precool].copy()
    Ev["묶음"] = np.where(Ev.team_cat == en.CATS[0], "①긴", np.where(Ev.team_cat == en.CATS[1], "②긴", "기타"))
    Ev = Ev[Ev.묶음 != "기타"]
    items = []
    for (tr, ch), g in Ev.groupby(["trip", "ch"]):
        b = dict(bmap[(tr, ch)])
        if b["always"] or b["zone"] is None or b["zone"] != b["nat"]:
            continue
        x = C[(C.trip == tr) & (C.ch == ch)]
        b.update(ev=x.ev.to_numpy(), m=x.m.to_numpy(), dev=x.dev.to_numpy())
        evs = [dict(trip=tr, ch=ch, ev=int(r.ev), 묶음=r.묶음, 용도=b["usage"], start_m=int(r.start_m), length=int(r.length)) for r in g.itertuples()]
        items.append((b, evs))
    n = max(1, len(items) // (a.jobs * 3))
    res = Parallel(n_jobs=a.jobs)(delayed(work)(items[i:i + n], kr) for i in range(0, len(items), n))
    R = pd.DataFrame([r for x in res for r in x])
    save(R, "회피손실_사건별.csv")

    # 격자: L × d × p × 시나리오, 사건당·100운행당(냉장·냉동 합과 따로)
    G = []
    for (grp, lab, d), x in R.groupby(["묶음", "조건", "d"]):
        for usage in ("전체", "냉장", "냉동"):
            y = x if usage == "전체" else x[x.용도 == usage]
            if not len(y):
                continue
            for sc, col in (("일반 거래처", "원_일반"), ("검수형 급식", "원_검수")):
                for p in PS:
                    G.append(dict(묶음=grp, 용도=usage, 조건=lab, d=d, p=p, 시나리오=sc, 사건수=len(y),
                                  원_사건당=p * y[col].mean(), 원_100운행=p * y[col].sum() / NT * 100,
                                  공기_Cmin_아낌_사건당=p * y.공기_Cmin_아낌.mean()))
    Gd = pd.DataFrame(G)
    save(Gd, "회피손실_격자.csv")

    # 경보 1건의 값어치: 10운행시간당 아낀 돈 ÷ 10운행시간당 알림. 회사 현행 16.2건 기준(결정 J)
    W = []
    for (lab, d), x in R[R.묶음 == "①긴"].groupby(["조건", "d"]):
        for sc, col in (("일반 거래처", "원_일반"), ("검수형 급식", "원_검수")):
            per10h = x[col].sum() / hours * 10
            W.append(dict(조건=lab, d=d, 시나리오=sc, 긴이탈_10시간당=len(x) / hours * 10, 아낀돈_10시간당_p1=per10h,
                          **{f"알림1건당_원_p{p}_회사16.2건": p * per10h / COMPANY_PER10H for p in PS}))
    save(pd.DataFrame(W), "경보1건_값어치.csv")
    pd.set_option("display.width", 250)
    show = Gd[(Gd.용도 == "전체") & (Gd.p == 0.5)].pivot_table(index=["묶음", "시나리오", "d"], columns="조건", values="원_100운행").round(0)
    print("p=0.5, 100운행당 아낀 돈(원)"); print(show.to_string())
    show2 = Gd[(Gd.용도 == "전체") & (Gd.p == 0.5)].pivot_table(index=["묶음", "시나리오", "d"], columns="조건", values="원_사건당").round(0)
    print("p=0.5, 긴 이탈 1건당(원)"); print(show2.to_string())
    print(Gd[(Gd.p == 0.5) & (Gd.d == 10) & (Gd.용도 != "전체") & (Gd.묶음 == "①긴")].pivot_table(index=["용도", "시나리오"], columns="조건", values="원_100운행").round(0).to_string())
    print(pd.DataFrame(W).round(1).to_string(index=False))
    print(f"운행 {NT}, 운행시간 {hours:.0f}h, 끝 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
