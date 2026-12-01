"""대시보드 '배차 예시'용 시나리오 내보내기 — 시뮬레이터 v4 (2026-12-01, 탐색 · 판정 아님).

v4 확정 실행(난수 80000번대)의 시나리오를 그대로 다시 돌려(compare.run_scenario 와 같은 순서·같은 난수) 차량별 경로·정차·온도 기록을 낸다.
유형마다 앞쪽 시나리오 2개(k = 0, 1 — 결과를 보고 고르지 않음). 정책: P1 지금 방식 · P3 온도 위험 배차 · P3+ 손실 인지 배차 ·
P3+fix 운영 규칙만 · P4a 현장 관행 · P4c 개선 지침. 내보낸 하루 합계(돈 손실·℃·분·km)가 확정 결과 파일(compare_T?_80000_*.csv)과 같은지 확인한다.
예전 dash_export.py(v2)는 v2 대리 모델 예측(℃·분·위험 확률)을 넣었지만, 그 모델은 판정 기준에 못 미쳐 쓰지 않으므로 여기서는 넣지 않는다.
실행: PYTHONPATH=. .venv/Scripts/python -m 이도겸.routesim.dash_export_v4 → out/routesim/dash_demo.json (예전 파일은 dash_demo_v2.json 으로 보관)
"""
import glob
import json
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import compare as CP, dispatch as DP, orders as O, places as PL, sim
from 이도겸.routesim import vehicles as VH
from 이도겸.routesim.dash_export import geometry
from 이도겸.routesim.vehicles import OUT

SEED = 80000
POL = ("P1", "P3", "P3+", "P3+fix", "P4a", "P4c")
TYPES = ("T1", "T2", "T3", "T5", "T6")
NAMES = {"P1": "지금 방식(이동 시간 최소)", "P3": "온도 위험 고려 배차", "P3+": "손실 인지 배차(보완안)", "P3+fix": "운영 규칙만(배차는 지금 방식)",
         "P4a": "현장 관행(회복 대기)", "P4c": "개선 지침(회복 대기)"}
TNAMES = {"T1": "식자재(수도권 광역)", "T2": "급식(근거리·검수 시각)", "T3": "프랜차이즈(장거리)", "T5": "새벽배송(확장)", "T6": "간선(선택)"}


def scenario(t, k, V, scale, rec_table):
    """compare.run_scenario 와 같은 뽑기 순서로 하루를 만들고 정책마다 차량별 상세를 낸다."""
    rng = np.random.default_rng(SEED + CP.TYPE_OFF[t] + k)
    date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
    day = O.make_day(t, rng, date)
    n_veh = len(day["per_vehicle"])
    D, T = O.matrices(day)
    depart0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
    vehs = [VH.draw_vehicle(V, day["kind"], t, rng) for _ in range(n_veh)]
    amb = float(sim.weather(day["site"]).reindex([depart0.floor("h")])["T"].iloc[0])
    E = CP.day_events(day, n_veh, int(rng.integers(1 << 30)), scale)
    depot = PL.DEPOTS[day["depot"]]
    sc = dict(seed=k, type=t, type_name=TNAMES[t], kind=day["kind"], date=str(day["date"].date()), depart=str(depart0), amb=round(amb, 1),
              depot=dict(name=day["depot"], lat=depot[0], lon=depot[1]),
              orders=[dict(oid=o["oid"], lat=round(o["lat"], 5), lon=round(o["lon"], 5), service=round(o["service"], 1),
                           open_min=round(sum(x[1] for x in o["opens"]), 1), window=o["window"], school=bool(o.get("school"))) for o in day["orders"]],
              vehicles=[dict(i=i, lo=float(v.lo), hi=float(v.hi), T_sp=round(float(v.T_sp), 1), Q_kW=round(float(v.box.Q_rated), 2), size=sim.size_class(v.box),
                             degraded=bool(sim.veh_deg(v) < 1.0), combo=bool(sim.veh_combo(v, t)),
                             margin=round(float(v.box.Q_rated * sim.veh_deg(v) * max(0.2, 1 - v.box.derate * (amb - 30)) / max(v.box.UA * max(amb - v.T_sp, 1), 1e-6)), 2),
                             events={kk: (vv if not isinstance(vv, float) else round(vv, 2)) for kk, vv in E["veh"][i].items()
                                     if kk in ("late_dep", "setpt_err", "overload", "precool_fail", "load_min", "shelter", "prestage", "habit_off", "off_on_door")})
                        for i, v in enumerate(vehs)], policies={})
    for pn in POL:
        extra = {}
        if pn == "P3+fix":
            from 이도겸.routesim import plus as PLS
            c = PLS.build(dict(route="P1", waits=False, sp=0.0, shift=False), day, D, T, depart0, vehs, rec_table)
            op = dict(DP.opts("P1"), **c["ops"]); depart = c["depart"]
            name, routes, waits, vorder = c["name"], c["routes"], c["waits"], c["vorder"]
        elif pn == "P3+":
            from 이도겸.routesim import plus as PLS
            c, S = PLS.choose(day, D, T, depart0, vehs, rec_table, kind="hybrid")
            op = dict(DP.opts("P1"), **c["ops"]); depart = c["depart"]
            name, routes, waits, vorder = c["name"], c["routes"], c["waits"], c["vorder"]
            ch = S[S.chosen].iloc[0]
            extra = dict(pick=f"{ch['route']}|w{int(ch['waits'])}|s{ch['sp']:g}|h{int(ch['shift'])}", n_cand=int(len(S)), pick_pred_loss=round(float(ch["pred_loss"])))
        else:
            op = DP.day_ops(pn, day, depart0)
            depart = O.cool_depart(day, depart0, D, T, n_veh) if op["shift"] else depart0
            name, routes, waits, vorder = DP.policy(pn, day, D, T, depart, vehicles=vehs, rec_table=rec_table, amb=amb)
        vrows = []
        for i, (seq, w) in enumerate(zip(routes, waits)):
            if not seq:
                continue
            v = vorder[i] if vorder is not None else i
            plan = O.plan_route(day, seq, D, T, depart, w, batch_doors=op["batch"], precool=op["precool"])
            DP.apply_ops(plan, op, day)
            ev = CP.trip_events(E, v, plan, scale, pn, amb)
            m, rec, ev = CP.eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=op["trigger"])
            tl = ev["_tl"]
            coords = [depot] + [((day["orders"][s_["oid"]]["lat"], day["orders"][s_["oid"]]["lon"]) if not s_.get("depot") else depot) for s_ in plan["stops"]] + [depot]
            vrows.append(dict(veh=int(v), seq=[int(o) for o in seq], geometry=geometry(coords), km=round(plan["km"], 1),
                              stops=[dict(oid=int(s_["oid"]), depot=bool(s_.get("depot")), arrive=round(tl["arr"][j] - tl["origin_off"], 1), queue=round(tl["q"][j], 1),
                                          service=round(tl["svc"][j], 1), wait=round(s_.get("wait", 0.0), 1), post_wait=round(s_.get("post_wait", 0.0), 1),
                                          open_min=round(sum(x[1] for x in s_["opens"]), 1)) for j, s_ in enumerate(plan["stops"])],
                              rec_offset_min=round(float(ev.get("late_dep", 0.0)), 1), load_min=round(tl["origin_off"], 1),
                              temp=[None if not np.isfinite(x) else round(float(x), 1) for x in rec[::2]],
                              cmin_run=round(m["c1"] + m["c2"], 1), n_long_run=int(m["n_long"]), co2_kg=round(m["co2_kg"], 2), loss_won=round(m["loss_won"]),
                              late_min=round(m["late_min"], 1), work_min=round(m["work_min"], 1)))
        sc["policies"][pn] = dict(name=NAMES[pn], solved_as=name, vehicles=vrows, depart=str(depart), **extra,
                                  km=round(sum(r["km"] for r in vrows), 1), co2_kg=round(sum(r["co2_kg"] for r in vrows), 2),
                                  loss_won=round(sum(r["loss_won"] for r in vrows)), cmin_run=round(sum(r["cmin_run"] for r in vrows), 1),
                                  n_long_run=int(sum(r["n_long_run"] for r in vrows)), late_min=round(sum(r["late_min"] for r in vrows), 1),
                                  work_min=round(max([r["work_min"] for r in vrows] or [0]), 1))
    return sc


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    rec_table = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
    for k_ in [k for k in os.environ if k.startswith(("ROUTESIM_", "PLUS_"))]:
        raise SystemExit(f"시뮬레이터 환경 변수 {k_} 가 있어 멈춤(확정 실행과 같은 조건이어야 함)")
    out, bad = [], []
    for t in TYPES:
        conf = pd.concat([pd.read_csv(f, encoding="utf-8-sig", usecols=["scen", "policy", "loss_won", "cmin", "km"])
                          for f in glob.glob(os.path.join(OUT, f"compare_{t}_{SEED}_*.csv"))])
        for k in (0, 1):
            sc = scenario(t, k, V, scale, rec_table)
            for pn, P in sc["policies"].items():                 # 확정 결과와 같은지(같은 경로를 다시 돈 것인지) 확인
                r = conf[(conf.scen == k) & (conf.policy == pn)]
                nv = max(len(P["vehicles"]), 1)                  # 차량마다 반올림한 값을 더하므로 차량 수만큼 반올림 오차 허용
                if len(r) != 1 or abs(float(r.loss_won.iloc[0]) - P["loss_won"]) > 0.5 * nv + 1 or abs(float(r.cmin.iloc[0]) - P["cmin_run"]) > 0.05 * nv + 0.1 or abs(float(r.km.iloc[0]) - P["km"]) > 0.05 * nv + 0.1:
                    bad.append((t, k, pn, P["loss_won"], r.loss_won.tolist(), P["cmin_run"], r.cmin.tolist()))
            out.append(sc)
            print(t, k, {p: P["loss_won"] for p, P in sc["policies"].items()}, flush=True)
    if bad:
        print("확정 결과와 다름:", bad)
        raise SystemExit("확정 실행과 같은 경로가 아니다 — 저장하지 않음")
    dst = os.path.join(OUT, "dash_demo.json")
    if os.path.exists(dst) and not os.path.exists(os.path.join(OUT, "dash_demo_v2.json")):
        shutil.copyfile(dst, os.path.join(OUT, "dash_demo_v2.json"))
    json.dump(dict(made=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), sim="v4", seed=SEED,
                   note="시뮬레이터 v4 확정 실행(난수 80000번대) 시나리오를 그대로 다시 돌린 예시(유형마다 앞쪽 2개). 하루 합계는 확정 결과 파일과 같음을 확인. 배송지는 OSM 일반 위치, 물류센터는 가정 위치. 돈 손실·℃·분은 시뮬레이션 한 번의 값이고 상대 비교용.",
                   policy_names=NAMES, scenarios=out), open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    print("저장", len(out), "시나리오 — 확정 결과와 모두 같음")


if __name__ == "__main__":
    main()
