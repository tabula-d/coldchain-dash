"""G5 가정 흔들기(하나씩 0.5배·2배) — H3 부호 조건·H5 함께 (2026-11-30, 결정 G5, 사전 등록 H3·변경 6).

정책 비교 본 실행과 같은 시나리오(난수 10000~, 유형마다 앞 N개)의 배차를 한 번 풀어 두고(배차는 가정과 무관),
가정 하나를 0.5배·2배로 바꿔 같은 사건 난수로 다시 돌린다. 정책: P1·P3·P4a·P4b·P1R.
H3 부호 조건: 가정마다 두 방향 모두에서 'P3 대 P1 손실 감소'의 부호(평균)가 기준과 같은가.
실행: python -m 이도겸.routesim.g5 --type T1 --n 100 → out/routesim/g5_T1.csv
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.loss import evidence_model as EM
from 이도겸.routesim import compare as CP, dispatch as DP, orders as O, sim
from 이도겸.routesim import vehicles as VH
from 이도겸.routesim.vehicles import OUT

KEYS = ["p_off_door", "p_habit_off", "idle_cap", "p_precool_fail", "precool_deficit", "defrost_interval_h", "defrost_min",
        "p_parking", "p_failure", "p_degraded", "evap_offset", "door_scale", "open_scale",
        "p_park_off", "p_recv_delay", "p_long_open", "p_late_dep", "p_overload", "p_setpt_err", "cong_scale", "p_shelter", "p_prestage", "p_ac_share", "combo_share", "p_combo", "batch_save", "precool_drop", "p_breakdown", "p_incident", "p_sensor_gap", "derate_scale", "p_jam", "p_inspect_queue", "p_dock_wait", "load_scale",
        "snow_crash_mult", "rain_crash_mult", "p_heat_equip", "p_heat_auto", "heat_frac", "p_alarm_fix", "leafy_off_evap", "school_sp_cap", "icy_mult", "p_queue_off", "p_rest_off"]      # v3(변경 13): 도로 노출·난방 가정. 예보 가정(fc_*)은 배차 쪽이라 여기서 흔들지 않는다(별도 점검)   # v2: 새 가정 포함(등급 A·E 모두 0.5·2배)
POL = ("P1", "P3", "P4a", "P4b", "P1R", "P1D", "P1T")      # v2 기본. v3는 --policies P1,P3+,P4a,P4c


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--type", required=True); ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed", type=int, default=10000); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--policies", default=None)
    ap.add_argument("--only", default=None, help="변경 21: 이 가정(쉼표)만 다시 — 결과는 _fix21 파일, g5_summary 가 같은 칸을 바꿔 끼움")
    ap.add_argument("--mults", default="0.5,2.0")
    a = ap.parse_args(argv)
    pols = tuple(a.policies.split(",")) if a.policies else POL
    tagf = "" if a.seed == 10000 else f"_{a.seed}"
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    base = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    rec_table = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
    mults = tuple(float(x) for x in a.mults.split(","))
    variants = [(k, m) for k in a.only.split(",") for m in mults] if a.only else [("기준", 1.0)] + [(k, m) for k in KEYS for m in (0.5, 2.0)]
    fsuf = ("_fix21" if a.only == "batch_save" else "_fix_" + a.only.replace(",", "-")) if a.only else ""   # 변경 23: 다시 돈 가정마다 파일 이름을 나눔
    rows = []
    for k in range(a.start, a.start + a.n):
        rng = np.random.default_rng(a.seed + CP.TYPE_OFF[a.type] + k)                       # compare.run_scenario 와 같은 뽑기 순서
        date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
        day = O.make_day(a.type, rng, date)
        nv = len(day["per_vehicle"])
        D, T = O.matrices(day)
        depart0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
        vehs = [VH.draw_vehicle(V, day["kind"], a.type, rng) for _ in range(nv)]      # 변경 19
        amb = float(sim.weather(day["site"]).reindex([depart0.floor("h")])["T"].iloc[0])
        ev_seed = int(rng.integers(1 << 30))
        plans = {}
        ops = {}
        for pn in pols:
            if pn in ("P3+", "P3+gb"):                     # 배차 쪽은 기준 가정의 모델로 한 번 고른다(세상 가정을 모름)
                from 이도겸.routesim import plus as PL
                c, _ = PL.choose(day, D, T, depart0, vehs, rec_table, kind={"P3+": "hybrid", "P3+gb": "gb"}[pn])
                ops[pn] = dict(DP.opts("P1"), **c["ops"]); plans[pn] = PL.plans(c, day, D, T)
                continue
            op = DP.day_ops(pn, day, depart0); ops[pn] = op
            depart = O.cool_depart(day, depart0, D, T, nv) if op["shift"] else depart0
            name, routes, waits, vorder = DP.policy(pn, day, D, T, depart, vehicles=vehs, rec_table=rec_table, amb=amb)
            plans[pn] = []
            for i, (seq, w) in enumerate(zip(routes, waits)):
                if not seq:
                    continue
                pl = O.plan_route(day, seq, D, T, depart, w, batch_doors=op["batch"], precool=op["precool"])
                DP.apply_ops(pl, op, day)
                plans[pn].append((vorder[i] if vorder is not None else i, pl))
        for key, m in variants:
            scale = dict(base)
            if key != "기준":
                scale[key] = scale.get(key, 1.0) * m
            E = CP.day_events(day, nv, ev_seed, scale)
            for pn in pols:
                loss = cm = co2 = 0.0
                for v, plan in plans[pn]:
                    ev = CP.trip_events(E, v, plan, scale, pn, amb)
                    mt, _, _ = CP.eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=bool(ops[pn].get("trigger")))
                    loss += mt["loss_won"]; cm += mt["c1"] + mt["c2"]; co2 += mt["co2_kg"]
                rows.append(dict(type=a.type, scen=k, 가정=key, 배수=m, policy=pn, loss_won=loss, cmin=cm, co2_kg=co2))
        if (k - a.start + 1) % 5 == 0:
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f"g5_{a.type}{tagf}_{a.start}{fsuf}.csv"), index=False, encoding="utf-8-sig"); print(k + 1, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"g5_{a.type}{tagf}_{a.start}{fsuf}.csv"), index=False, encoding="utf-8-sig")
    print("done")


if __name__ == "__main__":
    main()
