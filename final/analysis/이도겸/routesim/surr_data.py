"""대리 모델 학습 자료 만들기 (2026-11-29, 설계 7절, 사전 등록 변경 3).

시나리오 k(학습 1000~8999, 시험 9000~9999)마다: 유형(fleet.MIX) → 하루 주문 → 배차 정책 하나(P1·P2·P4a·P4b 중 무작위) → 차량별 운행.
가정 13개는 시나리오마다 0.5~2배(로그 균등, 라틴 하이퍼큐브)로 함께 뽑아 입력에 넣는다(G5 전역 민감도용).
운행 하나 = 표본 하나:
  정차 열(GRU 입력): 앞 정차에서 온 주행 분, 정차 전 대기 분, 정차 분, 계획 문 연 분 합, 문 연 횟수, 도착 시각(sin·cos), 도착 때 외기, 남은 적재율
  운행 값(정적 입력): 칸, 설정−하한, 상한−설정, 톱니 폭, 능력, 단열 UA, 열용량, 센서 지연, 센서 섞임, 유형, 출발 외기, 가정 배수 13개
  목표: 팀 ℃·분(①+②), 긴 이탈 유무, 최대 초과
실행: python -m 이도겸.routesim.surr_data --start 1000 --end 1500 → out/routesim/surr/data_1000_1500.pkl (여러 개 병렬로)
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import dispatch as DP, fleet as FL, orders as O, sim
from 이도겸.routesim.vehicles import OUT

LHS_KEYS = ["p_off_door", "p_habit_off", "idle_cap", "p_precool_fail", "precool_deficit", "defrost_interval_h", "defrost_min",
            "p_parking", "p_failure", "p_degraded", "evap_offset", "door_scale", "open_scale",
            "p_park_off", "p_long_open", "p_late_dep", "p_overload", "cong_scale", "p_shelter", "p_prestage", "combo_share", "batch_save", "precool_drop"]
TYPES = list(FL.MIX)


def lhs_scale(k, base):
    """시나리오 k의 가정 배수: 키마다 [0.5, 2] 로그 균등. 층(1000칸)을 k로 정하고 키마다 다른 순열 → 라틴 하이퍼큐브."""
    sc = {}
    for j, key in enumerate(LHS_KEYS):
        perm = np.random.default_rng(777 + j).permutation(1000)
        u = (perm[k % 1000] + np.random.default_rng(k * 31 + j).random()) / 1000.0
        sc[key] = float(2.0 ** (2 * u - 1))
    sc["door_scale"] *= base["door_scale"]; sc["open_scale"] *= base["open_scale"]     # 보정값을 중심으로 흔든다
    return sc


def stop_features(day, plan, W):
    """정차 열(v2, 11개): 앞에서 온 주행 분, 대기, 정차 분, 문 연 분 합, 문 연 횟수, 도착 시각 sin·cos, 외기, 남은 적재율, 도착 전 예냉, 물류센터 재상차."""
    rows, prev_end = [], 0.0
    n = len(plan["stops"])
    for j, s in enumerate(plan["stops"]):
        arr = plan["depart"] + pd.Timedelta(minutes=s["arrive"])
        h = arr.hour + arr.minute / 60.0
        amb = float(W["T"].asof(arr.floor("min"))) if len(W) else 20.0
        rows.append([s["arrive"] - s["wait"] - prev_end, s["wait"], s["service"], sum(x[1] for x in s["opens"]) * (sim.A("batch_save") if s.get("batched") else 1.0), len(s["opens"]),
                     np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24), amb, 1 - j / max(n, 1),
                     float(bool(plan.get("precool_before"))), float(bool(s.get("depot")))])
        prev_end = s["arrive"] + s["service"]
    return np.array(rows, np.float32)


def static_features(veh, t, amb0, scale, base, combo=0):
    b = veh.box
    return dict(combo=int(bool(combo)), kind=int(veh.kind == "frozen"), sp_lo=veh.T_sp - veh.lo, hi_sp=veh.hi - veh.T_sp, band=veh.band, Q=b.Q_rated, UA=b.UA,
                C=b.C_a + b.C_w, tau=veh.tau, s_probe=getattr(b, "s_probe", 0.0), type=TYPES.index(t), amb0=amb0,
                **{f"x_{k}": np.log2(scale.get(k, base.get(k, 1.0)) / base.get(k, 1.0)) for k in LHS_KEYS})          # 기준 대비 배수(log2, −1~1)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--p6", action="store_true", help="사후 탐색(변경 10): 정책 6개(P3·P1R 포함)에서 뽑는다. 차량을 배차 전에 뽑아 P3 배정에 쓴다")
    ap.add_argument("--prefix", default="data")
    a = ap.parse_args(argv)
    rec_table = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    base = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    os.makedirs(os.path.join(OUT, "surr"), exist_ok=True)
    out = []
    w = np.array(list(FL.MIX.values()))
    for k in range(a.start, a.end):
        rng = np.random.default_rng(k)
        t = TYPES[int(rng.choice(len(TYPES), p=w / w.sum()))]
        date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
        day = O.make_day(t, rng, date)
        D, T = O.matrices(day)
        depart = day["date"] + pd.Timedelta(hours=day["depart_h"])
        n_veh = len(day["per_vehicle"])
        POLS = ["P1", "P2", "P4a", "P4b", "P3", "P1R", "P1D", "P1T"]          # v2: 비교하는 정책 8개를 모두 학습에서 본다
        pol = POLS[int(rng.integers(len(POLS)))]
        scale = lhs_scale(k, base)
        Vk = V[V.kind == day["kind"]]
        W = sim.weather(day["site"])
        amb0 = float(W["T"].asof(depart))
        vehs = [Vk.iloc[int(rng.integers(len(Vk)))] for _ in range(n_veh)]
        op = DP.opts(pol)
        depart = O.cool_depart(day, depart, D, T, n_veh) if op["shift"] else depart
        name, routes, waits, vorder = DP.policy(pol, day, D, T, depart, vehicles=vehs, rec_table=rec_table, amb=amb0, tl=1)
        for i, (seq, wt) in enumerate(zip(routes, waits)):
            if not seq:
                continue
            veh = vehs[vorder[i] if vorder is not None else i]
            plan = O.plan_route(day, seq, D, T, depart, wt, batch_doors=op["batch"], precool=op["precool"])
            sc, rec, ev = sim.run_trip(veh, plan, np.random.default_rng(int(rng.integers(1 << 30))), scale=scale, trigger=op["trigger"])
            out.append(dict(scen=k, veh_i=i, policy=pol, solved_as=name, seq=stop_features(day, plan, W), **static_features(veh, t, amb0, scale, base, sim.veh_combo(veh, t, scale)),
                            cmin=sc["c1"] + sc["c2"], has_long=int(sc["n_long"] > 0), max_excess=sc["max_excess"], hours=plan["end"] / 60.0))
        if (k - a.start + 1) % 50 == 0:
            print(k + 1, len(out), flush=True)
    pickle.dump(pd.DataFrame(out), open(os.path.join(OUT, "surr", f"{a.prefix}_{a.start}_{a.end}.pkl"), "wb"))
    print("done", len(out))


if __name__ == "__main__":
    main()
