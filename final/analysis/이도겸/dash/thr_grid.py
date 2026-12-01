"""경보 설정 화면의 '기준값 시뮬레이터'용 표: 기준값 조합마다 검증 구간(운행번호 60~80%) 경보 수·포착률.

경보 계산은 이도겸/alarm/run.py 함수를 그대로 부른다(그 파일은 고치지 않는다). 봉인 구간(80~100%)은 쓰지 않는다.
조합: ② A 예고 문턱 배수 × ② B 지속 분(모든 칸) × ③ 누적 노출 예산. ① 설정 점검은 늘 켬, 같은 칸 10분 병합(관제 화면과 같은 규칙).

  .venv\\Scripts\\python -m 이도겸.dash.thr_grid          # → 이도겸/data/alarm/기준값_격자_검증.csv
"""
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

from 이도겸.alarm import data as D
from 이도겸.alarm import run as R

OUT = os.path.join(D.OUT, "기준값_격자_검증.csv")
A_FACTORS = [None, 0.6, 0.8, 1.0, 1.25, 1.6]        # None = A 예고 끔. 배수가 클수록 덜 울림
B_MIN = [None, 10, 15, 20, 30]                       # 냉장 분(냉동 = +1분, params 비율과 같게). None = B 끔
BUDGETS = [None, 50, 100, 200, 300, 500]             # ℃·분. None = ③ 끔


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    P = json.load(open(R.PARAMS, encoding="utf-8"))
    raw, L, _ = D.load()
    ids = D.split_ids(raw, L)["검증"]
    E, G = D.grid_part(L, ids, "검증")
    h = D.trip_hours(L, ids)
    clf = pickle.load(open(os.path.join(D.CACHE, "modelA.pkl"), "rb"))
    setup = R.setup_alerts(R.setup_signal(ids), G)
    Es = R.stable_events(E, G)
    sA = R.score_A_rows(clf, G)
    print(f"[준비] 검증 운행 {len(ids)}개, {h:.0f}시간, {time.time() - t0:.0f}초", flush=True)

    def routed(al):
        return R.route(al, setup) if len(al) else (al, al)

    A = {f: routed(R.alerts_A(G, sA, {k: v * f for k, v in P["thrA"].items()})) for f in A_FACTORS if f}
    B = {b: routed(R.alerts_B(G, Es.assign(stable0=True), {"chilled": b + 1e-12, "frozen": b + 1 + 1e-12})) for b in B_MIN if b}
    C = {b: routed(R.alerts_cum(G, {"chilled": b, "frozen": b})) for b in BUDGETS if b}
    empty = setup.iloc[:0]
    rows = []
    base = R.baseline(L, ids)
    rb, _ = D.score(base, E, G, h)
    rows.append(dict(a=None, b=None, budget=None, 현행=True, 경보_10h=rb["경보_10h"], 포착률=rb["포착률"], 포착률_등록=rb["포착률_등록"],
                     리드_중앙=rb["리드_중앙"], 덮음=rb["℃분_덮음"], 관리자_10h=0.0))
    for fa, bm, bg in itertools.product(A_FACTORS, B_MIN, BUDGETS):
        parts = [A[fa] if fa else (empty, empty), B[bm] if bm else (empty, empty), C[bg] if bg else (empty, empty)]
        disp = R.dispatch_merge(pd.concat([setup] + [p[0] for p in parts], ignore_index=True))
        mgr = sum(len(p[1]) for p in parts)
        r, _ = D.score(disp, E, G, h)
        rows.append(dict(a=fa, b=bm, budget=bg, 현행=False, 경보_10h=r["경보_10h"], 포착률=r["포착률"], 포착률_등록=r["포착률_등록"],
                         리드_중앙=r["리드_중앙"], 덮음=r["℃분_덮음"], 관리자_10h=10 * mgr / h))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(OUT, index=False, encoding="utf-8-sig")
    cur = T[(T.a == 1.0) & (T.b == 15) & (T.budget == 200)]
    print(f"[저장] {OUT} · 조합 {len(T) - 1}개 · {time.time() - t0:.0f}초", flush=True)
    print("현행:", T[T.현행].round(3).to_dict("records"))
    print("제안(params):", cur.round(3).to_dict("records"))


if __name__ == "__main__":
    main()
