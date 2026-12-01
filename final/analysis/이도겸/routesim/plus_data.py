"""P3+ 딥러닝 학습 자료 (2026-11-30, 사전 등록 변경 13 — 난수 40000~47999, 개발·확정 난수와 겹치지 않음).

시나리오 k마다: 유형(fleet.MIX) → 하루 주문 → 차량 → 그날 공통 사건(compare.day_events) → 같은 사건으로 배차안 3개를 채점
  (P3+ 후보 2개 + 운영 없는 P1·P4a·P4c 중 하나, 검토 v3-6) → 차량별 운행을 compare.eval_trip 으로 채점(돈 손실 경로 A~E 포함).
표본 = 운행 하나: plus.trip_features(배차 쪽이 아는 정보만) + 목표(돈 손실 원, 경로별, 팀 ℃·분, 긴 이탈 유무).
가정은 기준값(보정값) 그대로 — 배차 쪽 모델은 세상의 기준 가정을 배운다(G5 흔들기는 판정 때 세상 쪽에만).
실행: python -m 이도겸.routesim.plus_data --start 40000 --end 41000 → out/routesim/plus/data_40000_41000.pkl
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import compare as CP, dispatch as DP, fleet as FL, orders as O, plus as PL, sim
from 이도겸.routesim import vehicles as VH
from 이도겸.routesim.vehicles import OUT

K_PLUS = 2      # 시나리오마다 P3+ 후보 2개 + 운영 없는 정책 1개(같은 사건)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--type", default=None, help="유형 고정(변경 13-2: T3·T6 보충 자료, 난수 48000~49999)")
    a = ap.parse_args(argv)
    assert a.start >= 40000 and a.end <= 50000, "학습 자료 난수는 40000~49999(변경 13·13-2)"
    rec_table = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    os.makedirs(PL.PD, exist_ok=True)
    w = np.array(list(FL.MIX.values())); types = list(FL.MIX)
    out = []
    for k in range(a.start, a.end):
        rng = np.random.default_rng(k)
        t = types[int(rng.choice(len(types), p=w / w.sum()))]
        if a.type:
            t = a.type
        date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
        day = O.make_day(t, rng, date)
        D, T = O.matrices(day)
        depart0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
        n_veh = len(day["per_vehicle"])
        vehs = [VH.draw_vehicle(V, day["kind"], t, rng) for _ in range(n_veh)]      # 변경 19
        E = CP.day_events(day, n_veh, int(rng.integers(1 << 30)), scale)
        amb = float(sim.weather(day["site"]).reindex([depart0.floor("h")])["T"].iloc[0])
        # 검토 v3-6: 같은 날(같은 사건) 후보 여러 개를 채점해 모델이 '같은 날 후보 사이 차이'를 배우게 한다.
        # P3+ 후보 K_PLUS개(서로 다름) + 운영 없는 정책 1개(P1·P4a·P4c 중). 검토 v3-3·4: 평가와 같게 R9(정책 이름)·OR-Tools 길이(tl=3).
        sps = PL.specs(day); pick = rng.choice(len(sps), size=min(K_PLUS, len(sps)), replace=False)
        jobs = [("P3+", sps[int(j)]) for j in pick] + [(["P1", "P4a", "P4c"][int(rng.integers(3))], None)]
        cache = {}
        for pol, sp in jobs:
            if sp is not None:
                c = PL.build(sp, day, D, T, depart0, vehs, rec_table, cache, tl=3)
                label = f"P3+:{sp['route']}{'w' if sp['waits'] else ''}{'s' if sp['sp'] else ''}{'h' if sp['shift'] else ''}"
            else:
                op = DP.day_ops(pol, day, depart0)
                nm, routes, waits, vorder = DP.policy(pol, day, D, T, depart0, vehicles=vehs, rec_table=rec_table, tl=3)
                c = dict(name=nm, depart=depart0, routes=routes, waits=waits, vorder=vorder, ops=op); sp = dict(waits=False); label = pol
            for v, plan in PL.plans(c, day, D, T):
                ev = CP.trip_events(E, v, plan, scale, pol, amb)
                m, rec, ev = CP.eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=bool(c["ops"].get("trigger")))
                seq, st = PL.trip_features(day, plan, vehs[v], sp, depart0, sim.veh_combo(vehs[v], t))
                out.append(dict(scen=k, ttype=t, veh_i=v, label=label, seq=seq, **st, loss_won=m["loss_won"],
                                **{f"loss_{p}": m[f"loss_{p}"] for p in CP.PATHS}, cmin=m["c1"] + m["c2"], has_long=int(m["n_long"] > 0)))
        if (k - a.start + 1) % 50 == 0:
            print(k + 1, len(out), flush=True)
    pickle.dump(pd.DataFrame(out), open(os.path.join(PL.PD, f"data_{a.start}_{a.end}{'_' + a.type if a.type else ''}.pkl"), "wb"))
    print("done", len(out))


if __name__ == "__main__":
    main()
