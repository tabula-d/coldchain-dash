"""변경 19(v4): 급식(T2) 냉장 차량 묶음 몫 s 계산 — 패턴용 운행 혼합(fleet.MIX, 운행 길이 보정 반영)에서 냉장 차량 중 T2 차량 몫.

개발 난수 990으로 2,000일을 fleet.make_fleet 과 같은 방식(유형 뽑기 → orders.make_day → 차량 대수)으로 만들어 센다. 한 번 계산해 고정한다.
실행: python -m 이도겸.routesim.calib_t2pool → out/routesim/calib_t2pool.json
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import fleet as FL, orders as O
from 이도겸.routesim.vehicles import OUT, T2POOL


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(990); types, w = list(FL.MIX), np.array(list(FL.MIX.values()))
    n = {}
    for _ in range(2000):
        t = types[int(rng.choice(len(types), p=w / w.sum()))]
        date = pd.Timestamp("2026-08-01") + pd.Timedelta(days=int(rng.integers(0, 122)))
        day = O.make_day(t, rng, date)
        if day["kind"] == "chilled":
            n[t] = n.get(t, 0) + len(day["per_vehicle"])
    s = n.get("T2", 0) / sum(n.values())
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True]
    C = V[V.kind == "chilled"]; pos = np.sort(C.T_sp[C.T_sp > 0].to_numpy()); k = int(round(s * len(C)))
    res = dict(s=s, 냉장차량_유형별=n, 일수=2000, 난수=990, 묶음_차량수=k, 냉장_차량수=int(len(C)), 묶음_설정_최대=float(pos[k - 1]), mix=FL.MIX, 변경="사전 등록 변경 19")
    json.dump(res, open(T2POOL, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(res)


if __name__ == "__main__":
    main()
