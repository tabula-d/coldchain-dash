"""보완 1(설계 6-2): '정차마다 냉동기 끄는 기사' 비율(p_habit_off, 근거 등급 A 추정 0.25)을 실데이터 **학습 구간(0~60%)** 이탈 횟수에 맞춘다.
목표: 냉장·냉동 각각 100시간당 긴 이탈·짧은 이탈(1안 정의) 4개 값의 로그 비 제곱합 최소. 검증·봉인 구간은 쓰지 않는다.
후보: 0, 0.05, 0.1, 0.15, 0.25, 0.4. 개발 난수(0~999).
실행: python -m 이도겸.routesim.calib_habit → out/routesim/calib_habit.csv · .json
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import fleet as FL, patterns as PT, sim
from 이도겸.routesim.vehicles import OUT

CAND = (0.0, 0.05, 0.1, 0.25)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    Mt = PT.real_metrics("학습")
    tgt = {k: PT.summarize(Mt, k) for k in ("chilled", "frozen")}
    print("학습 구간 목표:", {k: (round(v["P2_long_100h"], 2), round(v["P2_short_100h"], 2)) for k, v in tgt.items()}, flush=True)
    trips = FL.make_fleet(150, seed=1, V=V)
    rows = []
    assert cal.get("stage") == "amp" and "ridge" in cal, "calib_events 를 먼저 새로 돌릴 것(변경 12)"
    sim.ASSUME["p_habit_off"] = (1.0,) + tuple(sim.ASSUME["p_habit_off"][1:])     # 배수 = 절대 비율(이 프로세스 안에서만; 기준값 0 이어도 동작)
    for os_, ds in cal["ridge"].items():
        for p in CAND:
            scale = {"door_scale": ds, "open_scale": float(os_), "p_habit_off": p}
            out = FL.run_fleet(trips, scale=scale)
            M = [dict(kind=o["kind"], trip=i, **PT.channel_metrics(o["rec"], o["lo"], o["hi"])) for i, o in enumerate(out)]
            st = {k: PT.summarize(M, k) for k in ("chilled", "frozen")}
            obj = sum(np.log(st[k][m] / tgt[k][m]) ** 2 for k in st for m in ("P2_long_100h", "P2_short_100h"))
            rows.append(dict(open_scale=float(os_), door_scale=ds, p_habit_off=p, obj=obj, **{f"{k}_{m}": st[k][m] for k in st for m in ("P2_long_100h", "P2_short_100h")}))
            print(rows[-1], flush=True)
    C = pd.DataFrame(rows).sort_values("obj")
    C.to_csv(os.path.join(OUT, "calib_habit.csv"), index=False, encoding="utf-8-sig")
    b = C.iloc[0]
    json.dump(dict(p_habit_off=float(b.p_habit_off), open_scale=float(b.open_scale), door_scale=float(b.door_scale),
                   target={k: {m: tgt[k][m] for m in ("P2_long_100h", "P2_short_100h")} for k in tgt}),
              open(os.path.join(OUT, "calib_habit.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cal.update(door_scale=float(b.door_scale), open_scale=float(b.open_scale), stage="joint", amp_only_best=dict(door_scale=cal["door_scale"], open_scale=cal["open_scale"]))
    json.dump(cal, open(os.path.join(OUT, "calib_events.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("고른 값:", b.to_dict())


if __name__ == "__main__":
    main()
