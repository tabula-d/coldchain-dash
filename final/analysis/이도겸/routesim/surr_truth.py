"""대리 모델 시험 정답 만들기 (2026-11-30, 사전 등록 변경 3·6).

시험 시나리오 k(9000~9999)마다: 유형(fleet.MIX) → 하루 주문 → 정책 6개(P1·P2·P4a·P4b·P3·P1R)의 배차 → 차량별 운행을 10번 반복.
반복 r마다 정책끼리 같은 사건(compare.day_events, 공통 난수). 가정 배수는 기준값(1배) — 대리 모델의 정책 순위 판단을 본다.
저장: 시나리오·정책·차량마다 GRU 입력(정차 열·운행 값)과 10번 반복 팀 ℃·분 평균(정답), 표준편차.
실행: python -m 이도겸.routesim.surr_truth --start 9000 --end 9050 → out/routesim/surr/truth_9000_9050.pkl
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import compare as CP, dispatch as DP, fleet as FL, orders as O, sim
from 이도겸.routesim.surr_data import TYPES, static_features, stop_features
from 이도겸.routesim.vehicles import OUT

POL = ("P1", "P2", "P4a", "P4b", "P3", "P1R", "P1D", "P1T")
REPS = 10


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True); ap.add_argument("--prefix", default="truth")
    a = ap.parse_args(argv)
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    base = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": base["door_scale"], "open_scale": base["open_scale"]}
    sc_feat = {k: (base[k] if k in ("door_scale", "open_scale") else 1.0) for k in
               ["p_off_door", "p_habit_off", "idle_cap", "p_precool_fail", "precool_deficit", "defrost_interval_h", "defrost_min",
                "p_parking", "p_failure", "p_degraded", "evap_offset", "door_scale", "open_scale"]}
    rec_table = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
    w = np.array(list(FL.MIX.values())); out = []
    for k in range(a.start, a.end):
        rng = np.random.default_rng(k)
        t = TYPES[int(rng.choice(len(TYPES), p=w / w.sum()))]
        date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
        day = O.make_day(t, rng, date)
        nv = len(day["per_vehicle"])
        D, T = O.matrices(day)
        depart0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
        Vk = V[V.kind == day["kind"]]
        vehs = [Vk.iloc[int(rng.integers(len(Vk)))] for _ in range(nv)]
        Wt = sim.weather(day["site"]); amb0 = float(Wt["T"].asof(depart0))
        evs = [CP.day_events(day, nv, int(rng.integers(1 << 30)), scale) for _ in range(REPS)]
        for pn in POL:
            op = DP.opts(pn)
            depart = O.cool_depart(day, depart0, D, T, nv) if op["shift"] else depart0
            name, routes, waits, vorder = DP.policy(pn, day, D, T, depart, vehicles=vehs, rec_table=rec_table, amb=amb0)
            for i, (seq, wt) in enumerate(zip(routes, waits)):
                if not seq:
                    continue
                v = vorder[i] if vorder is not None else i
                plan = O.plan_route(day, seq, D, T, depart, wt, batch_doors=op["batch"], precool=op["precool"])
                cm = []
                for E in evs:
                    ev = CP.trip_events(E, v, plan, scale, pn, amb0)
                    m, _, _ = CP.eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=op["trigger"])
                    cm.append(m["c1"] + m["c2"])
                out.append(dict(scen=k, type_name=t, policy=pn, solved_as=name, veh_i=v, seq=stop_features(day, plan, Wt),
                                **static_features(vehs[v], t, amb0, sc_feat, base, sim.veh_combo(vehs[v], t)), cmin_mean=float(np.mean(cm)), cmin_sd=float(np.std(cm)),
                                hours=plan["end"] / 60.0))
        if (k - a.start + 1) % 10 == 0:
            print(k + 1, len(out), flush=True)
    os.makedirs(os.path.join(OUT, "surr"), exist_ok=True)
    pickle.dump(pd.DataFrame(out), open(os.path.join(OUT, "surr", f"{a.prefix}_{a.start}_{a.end}.pkl"), "wb"))
    print("done", len(out))


if __name__ == "__main__":
    main()
