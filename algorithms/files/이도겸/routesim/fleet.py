"""검증·보정용 가상 차량 구성(실데이터 운행 구성을 흉내 냄, 2026-11-29, 설계 6절).
유형 비중은 조사 F 0-3 표의 차량 비중 추정 가운데값을 다시 나눈 것(가정): T1 41%(T7 포함), T2 20%, T3 20%, T6 15%, T5 4%(T4·T5 대리).
날짜는 실데이터 기간(8~11월)에서 고른다. 각 차량 운행은 현장 관행 순서(가까운 곳부터, R1 대리)로 돈다.
"""
import numpy as np
import pandas as pd

from 이도겸.routesim import orders as O, sim
from 이도겸.routesim import vehicles as VH

MIX = {"T1": 0.41, "T2": 0.20, "T3": 0.20, "T6": 0.15, "T5": 0.04}
# v2 운행 길이 보정(calib_length.py): 장거리(T3·T6) 비중을 실데이터 운행 길이 분포에 맞춘다. 비율은 T3:T6 = 20:15, 나머지는 원래 비율대로.
import json as _json, os as _os
_cl = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "out", "routesim", "calib_length.json")
_ls = float(_os.environ["ROUTESIM_LONG_SHARE"]) if _os.environ.get("ROUTESIM_LONG_SHARE") else (
    float(_json.load(open(_cl, encoding="utf-8"))["long_share"]) if _os.path.exists(_cl) else None)
if _ls is not None:
    _short = {k: v for k, v in MIX.items() if k not in ("T3", "T6")}; _ss = sum(_short.values())
    MIX = {**{k: v / _ss * (1 - _ls) for k, v in _short.items()}, "T3": _ls * 20 / 35, "T6": _ls * 15 / 35}


def make_fleet(n_days, seed, V):
    """하루 단위 시나리오 n_days개 → [(type, kind, plan, vehicle 행)] 운행 목록. 공통 난수를 위해 계획과 차량을 미리 고정한다."""
    rng = np.random.default_rng(seed)
    trips = []
    types, w = list(MIX), np.array(list(MIX.values()))
    for _ in range(n_days):
        t = types[int(rng.choice(len(types), p=w / w.sum()))]
        date = pd.Timestamp("2026-08-01") + pd.Timedelta(days=int(rng.integers(0, 122)))
        day = O.make_day(t, rng, date)                        # v2: 유형별 차량 대수
        D, T = O.matrices(day)
        start = 0
        for nper in day["per_vehicle"]:
            ids = list(range(start, start + nper)); start += nper
            seq = O.nearest_seq(D, ids)
            dep = day["date"] + pd.Timedelta(hours=day["depart_h"])
            plan = O.plan_route(day, seq, D, T, dep)
            v = VH.draw_vehicle(V, day["kind"], t, rng)                # 변경 19: 급식 냉장 차량은 급식 묶음에서
            trips.append(dict(type=t, kind=day["kind"], plan=plan, veh=v, seed=int(rng.integers(1 << 30))))
    return trips


def run_fleet(trips, scale=None):
    out = []
    for tr in trips:
        sc, rec, ev = sim.run_trip(tr["veh"], tr["plan"], np.random.default_rng(tr["seed"]), scale=scale)
        out.append(dict(type=tr["type"], kind=tr["kind"], rec=rec, lo=tr["veh"].lo, hi=tr["veh"].hi, h=tr["plan"]["end"] / 60.0, **{k: v for k, v in sc.items()}))
    return out
