"""배차 정책 비교 (2026-11-29, 결정 G4·G4-a, 사전 등록 H3·H5, 설계 5절).

같은 하루 주문·같은 차량 표본·같은 날씨·같은 사건(공통 난수)에서 정책만 바꿔 짝 비교한다.
  공통 난수: 운행 단위 사건(기사 습관·고장·성능 저하·제상·예냉·센서)은 '차량 번호'에, 정차 사건(주차 곤란)은 '주문 번호'에 묶는다.
            그래서 정책이 순서·배정을 바꿔도 같은 차량·같은 주문에는 같은 사건이 붙는다.
  정책: P1 루티식, P2 고정 비용, P4a 현장 관행, P4b 지침 준수, P3 온도 위험 인지(회복표가 있으면)
  채점(시나리오 = 하루, 차량 합): 화물 손실(원, evidence_model — 사전 등록 H3 주 지표, 급식은 검수형), 팀 ℃·분(①+②), 긴 이탈 수, 최대 초과, km, 연료·CO₂, 업무 시간(마지막 복귀), 늦은 도착(분, 시간창 있는 유형)
실행: python -m 이도겸.routesim.compare --type T1 --n 500 --seed 10000  → out/routesim/compare_<type>_<seed>.csv
  난수: 정책 비교 본 실행 10000~19999(사전 등록 0절). 개발 시험은 0~999.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

from 이도겸.loss import evidence_model as EM
from 이도겸.routesim import dispatch as DP, orders as O, sim

CARGO_WON = 4.45e6        # 운행당 화물 가치(evidence_model 7번: 410만~480만 원의 가운데)
from 이도겸.routesim import vehicles as VH
from 이도겸.routesim.vehicles import OUT

POLICIES = ("P1", "P2", "P4a", "P4b", "P3", "P1R", "P1D", "P1T")
TYPE_OFF = {"T1": 0, "T2": 4000, "T3": 5000, "T5": 6000, "T6": 7000}     # 검토 10: 유형끼리 같은 날·날씨가 되지 않게(10000~17499, 다른 용도와 겹치지 않음)


def day_events(day, n_veh, seed, scale):
    """하루치 공통 사건(v2, events 모듈): 주문별(정책이 순서를 바꿔도 같은 주문엔 같은 사건)·차량별 사건과 겸용 차."""
    from 이도겸.routesim import events as EV
    rng = np.random.default_rng(seed)
    t = day["type"]; dep = day["date"] + pd.Timedelta(hours=day["depart_h"])
    school = np.array([bool(o.get("school")) for o in day["orders"]])
    od = EV.order_draws(rng, len(day["orders"]), t, school, scale)
    veh = [EV.vehicle_draws(rng, t, dep.month, scale, dep.hour, O.peak_season(day["date"])) for _ in range(n_veh)]
    return dict(od=od, veh=veh)                         # 겸용 차는 차량 속성(sim.veh_combo)


R9_AMB = 28.0      # 지침 R9: 폭염(출발 외기 ≥ 28℃)이면 출발 전 예냉 확인 → 예냉 불량을 잡아낸다(사전 등록 H5의 4b 구성)


def trip_events(E, v, plan, scale, policy=None, amb=None):
    """하루 사건 → 이 운행(차량 v, 계획 plan)의 사건 dict(events.trip_from).
    policy == "P4b" 이고 출발 외기 ≥ 28℃면 R9(폭염 예냉·출발 전 확인)로 예냉 불량과 설정 오류를 없앤다. R7(냉동 앞쪽 적재)은 칸 하나 모델이라 표현할 수 없다(한계)."""
    from 이도겸.routesim import events as EV
    oids = [s["oid"] for s in plan["stops"]]
    e = EV.trip_from(E["od"], dict(E["veh"][v]), oids, plan, None, scale)
    if policy in ("P4b", "P4c", "P3+", "P3+dl", "P3+gb", "P3+fix", "P3+mc", "P3+cv") and amb is not None and amb >= R9_AMB:      # v3: 개선 지침·P3+도 R9(폭염 출발 전 확인)를 쓴다
        e["precool_fail"] = False; e["setpt_err"] = 0.0
    return e


PATHS = ("A_검수반품", "B_안전폐기", "C_해동", "D_동결피해", "E_유통기한단축")
# 유형별 냉장 품목 구성(조사 F 0-2 표 품목 열을 비중으로 옮김, 가정 A). 냉동 칸은 냉동식품 하나. T1·T6은 외식 식재료비 구성(evidence_model, 근거 E)
MIX = {"T2": {"엽채류": 0.25, "과채·근채·과일": 0.25, "적색육(진공)": 0.15, "가금육": 0.10, "수산(냉장)": 0.15, "조리식품·유제품": 0.10, "냉동식품": 1.0},
       "T3": {"가금육": 0.35, "조리식품·유제품": 0.45, "과채·근채·과일": 0.20, "냉동식품": 1.0},
       "T5": {"엽채류": 0.30, "조리식품·유제품": 0.50, "과채·근채·과일": 0.20, "냉동식품": 1.0}}


def eval_trip(day, plan, veh, ev, scale, rng_seed, trigger=False):
    """운행 하나를 돌려 채점(정책 비교·G5·정답·대시보드가 같이 씀). 반환 (지표 dict, 센서 기록, 사건)."""
    sc, rec, ev = sim.run_trip(veh, plan, np.random.default_rng(rng_seed), scale=scale, ev=ev, trigger=trigger)
    tl = ev["_tl"]; off = sc["rec_offset_min"]
    # 하역 시각 = 실제 도착 + 대기 + 정차 절반(계획 출발 기준) → rec 인덱스(늦은 출발만큼 뺌)
    ho = [int(a + q + v / 2 - off) for a, q, v, s in zip(sc["arr_min"], tl["q"], tl["svc"], plan["stops"]) if not s.get("depot")]
    ho = [h for h in ho if 0 <= h < len(rec)]
    orders = [day["orders"][s["oid"]] for s in plan["stops"] if not s.get("depot")]
    school = day["type"] == "T2" and np.mean([bool(o.get("school")) for o in orders] or [0]) >= 0.5      # 학교가 절반 넘는 노선만 검수형(요양원 등은 일반, 검토 36)
    pay = sim.SIZE[sc["size"]]["payload"]
    out = dict(c1=sc["c1"], c2=sc["c2"], c1_true=sc["c1_true"], c2_true=sc["c2_true"], n_long=sc["n_long"], max_excess=sc["max_excess"],
               km=sc["km"], fuel_l=sc["fuel_l"], co2_kg=sc["co2_kg"], refrig_co2_kg=sc["refrig_co2_kg"], idle_h=sc["idle_h"], unit_h=sc["unit_h"],
               work_min=plan.get("end_work", plan["end"]) + sc["delay_min"], delay_min=sc["delay_min"], payload=pay, redeliv_km=0.0, redeliv_co2_kg=0.0,
               wait_total=sc["wait_total"], combo=float(sc["combo"]))
    rec_l = np.asarray(rec, float).copy()
    if len(rec_l) and not np.isfinite(rec_l[0]):
        fv = np.flatnonzero(np.isfinite(rec_l))
        if len(fv):
            rec_l[:fv[0]] = rec_l[fv[0]]
    for nm, series in (("", rec_l), ("_true", sc["true_air_1min"])):
        pp = {"handover": ho, "mix": MIX.get(day["type"])}
        if not ev.get("_planner"):                              # 실험 감사 3-1: R2는 '배차안 그대로, 손실만 다시 채점' — 배차 쪽(mc_loss)은 기준 손실 모델
            pp.update(_LOSS_OVR)                                # 변경 15 R2: 손실 모델 흔들기(환경 변수, 없으면 빈 값)
        if plan.get("leafy_pos"):                               # 변경 13-2: 엽채를 냉각기 앞에서 떨어뜨려 싣기
            pp["policy"] = {"leafy_off_evap": sim.A("leafy_off_evap", scale)}
        lo_ = EM.channel_loss(np.arange(len(series), dtype=float), series, day["kind"], school=school, p=pp) if ho else None
        out["loss_won" + nm] = (lo_["합계"] if lo_ else 0.0) * CARGO_WON * pay
        if nm == "" and lo_:                                    # 검수 반품 → 재배송(조사 W7): 반품 착지 수 × 왕복(노선 평균 정차 간 거리 × 2 + 상차 30분)
            rej = float(lo_.get("반품_착지비율", 0.0)) * len(ho)
            per_km = (plan.get("km", 0.0) / max(len(ho), 1)) * 2.0
            out["redeliv_km"] = rej * per_km
            out["redeliv_co2_kg"] = rej * per_km * sim.A("fuel_drive_l_km", scale) * sim.CO2_PER_L
        if nm == "":
            for pth in PATHS:
                out["loss_" + pth] = (lo_[pth] if lo_ else 0.0) * CARGO_WON * pay
            lo10 = EM.channel_loss(np.arange(len(series), dtype=float), series, day["kind"], school=school, p=dict(pp, rte_limit=10.0)) if ho else None
            out["loss_won_B10"] = (lo10["합계"] if lo10 else 0.0) * CARGO_WON * pay      # 민감도: 바로 먹는 식품 폐기를 국내 냉장 기준 10℃로
    lm, ok, nw = late_minutes(day, plan, sc["arr_min"])
    out.update(late_min=lm, ontime_ok=ok, window_stops=nw)
    return out, rec, ev


DIESEL_WON_L = 1600.0     # 경유(원/L): 2025년 11~12월 오피넷 주간 평균 1,568~1,660원(언론 보도) — 근거 E, 흔들기 1,500~2,000
DRIVER_WON_H = 20000.0    # 기사 인건비(원/시간): 화물차 운전원 평균 연 4,500만 원(직업 정보, 2025) ÷ 연 약 2,300시간 ≈ 2만 원 — 가정 A, 1.5~3만 원


def total_cost(tot):
    """총비용(원, 보조 지표 — 사전 등록 변경 13): 화물 손실 + 연료(주행·냉동기·공회전) + 기사 근무 시간(차량 합) + 재배송 연료.
    재배송 기사 시간은 넣지 않는다(재배송 km 만 있음, 과소 추정 쪽)."""
    fuel = tot.get("fuel_l", 0.0) * DIESEL_WON_L
    labor = tot.get("work_sum", 0.0) / 60.0 * DRIVER_WON_H
    redeliv = tot.get("redeliv_km", 0.0) * sim.A("fuel_drive_l_km") * DIESEL_WON_L
    return float(tot.get("loss_won", 0.0) + fuel + labor + redeliv)


RESCUE_COST_WON = 75 / 60 * DRIVER_WON_H + 40 * 0.11 * DIESEL_WON_L     # 환적 1회: 대체 차량 기사 75분 + 왕복 약 40 km 연료(가정)
REDISPATCH_MIN_DELAY = 20.0                                               # 이만큼 넘는 지연(사고·정체·고장)이면 남은 정차를 다시 짠다


def realtime_redispatch(day, plan, ev, seq, w, D, T, depart, op, E, v, scale, pn, amb):
    """운행 중 재배차(탐색): 계획과 그날 사건으로 지연이 언제 어디서 나는지 본 뒤(그 시점에 아는 정보), 지연이 REDISPATCH_MIN_DELAY 분을 넘으면
    그 구간부터 남은 정차를 '학교(검수형) 먼저 → 시간창 마감 이른 순 → 원래 순서'로 다시 짠다. 사건은 같은 구간 번호에서 나게 고정한다.
    반환 (계획, 사건, 재배차 했으면 1)."""
    tl = sim.timeline(plan, dict(ev), sim.weather(plan["site"]))
    if not tl.get("disrupt") or tl["disrupt"][1] < REDISPATCH_MIN_DELAY:
        return plan, ev, 0
    L = tl["disrupt"][0]
    Lq = max(sum(1 for s_ in plan["stops"][:L] if not s_.get("depot")), 1)    # 첫 정차는 그대로(2회전 여부가 첫 주문으로 정해짐)
    if len(seq) - Lq < 2:
        return plan, ev, 0
    win = DP.windows_min(day, depart)
    split = sum(1 for s_ in plan["stops"][:next((i for i, s_ in enumerate(plan["stops"]) if s_.get("depot")), len(plan["stops"]))] if not s_.get("depot"))
    hi = split if (Lq < split < len(seq)) else len(seq)          # 검토 v3b-7: 2회전이면 같은 회전 안에서만 다시 짠다(아직 안 실은 주문을 섞지 않게)
    if hi - Lq < 2:
        return plan, ev, 0
    rest = sorted(seq[Lq:hi], key=lambda o: (not day["orders"][o].get("school"), win[o][1] if win[o] is not None else 1e9, seq.index(o)))
    if rest == list(seq[Lq:hi]):
        return plan, ev, 0
    plan2 = O.plan_route(day, list(seq[:Lq]) + rest + list(seq[hi:]), D, T, depart, w, batch_doors=op["batch"], precool=op["precool"])
    DP.apply_ops(plan2, op, day); plan2["rescue"] = plan.get("rescue", False)
    ev2 = trip_events(E, v, plan2, scale, pn, amb)
    ev2["_force_inc"] = tl.get("inc_leg"); ev2["_force_jam"] = tl.get("jam_leg")
    if ev2["_force_inc"] is None:
        ev2["u_inc"] = 2.0                                     # 원래 없던 사고가 새 순서에서 생기지 않게
    if ev2["_force_jam"] is None:
        ev2["u_jam"] = 2.0
    return plan2, ev2, 1


def late_minutes(day, plan, arr_min=None):
    """시간창 있는 정차의 늦은 분 합과 (늦지 않은 정차 수, 시간창 정차 수). arr_min = 실제 도착(출발 기준 분, run_trip 의 arr_min)."""
    late, ok, nw = 0.0, 0, 0
    for j, s in enumerate(plan["stops"]):
        if s.get("depot"):
            continue
        w = day["orders"][s["oid"]]["window"]
        if not w:
            continue
        a = arr_min[j] if arr_min is not None else s["arrive"]
        arr = plan["depart"] + pd.Timedelta(minutes=a)
        close = arr.normalize() + pd.Timedelta(hours=w[1])
        if close < arr - pd.Timedelta(hours=12):
            close += pd.Timedelta(days=1)
        lm = max((arr - close).total_seconds() / 60.0, 0.0)
        late += lm; nw += 1; ok += int(lm <= 0)
    return late, ok, nw


_LOSS_OVR = {k_: float(v_) for k_, v_ in (kv.split("=") for kv in filter(None, os.environ.get("ROUTESIM_LOSS_OVERRIDE", "").split(",")))}


def world_lhs(scale, seed, t, k):
    """변경 15 R3: 세상 쪽 가정(g5.KEYS)을 시나리오마다 동시에 0.5~2배(로그 균등). 배차 쪽은 기준 가정 그대로(plus·dispatch 는 scale 을 받지 않음)."""
    from 이도겸.routesim.g5 import KEYS
    r = np.random.default_rng(seed * 7 + TYPE_OFF[t] * 13 + k + 99991)
    sc = dict(scale)
    for key in KEYS:
        sc[key] = sc.get(key, 1.0) * float(2.0 ** (2 * r.random() - 1))
    return sc


def run_scenario(t, k, seed, V, scale, rec_table, n_veh=None, policies=POLICIES):
    if os.environ.get("ROUTESIM_WORLD_LHS") == "1":
        scale = world_lhs(scale, seed, t, k)
    rng = np.random.default_rng(seed + TYPE_OFF[t] + k)
    date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))     # 1년 날씨(G6)
    day = O.make_day(t, rng, date, n_veh=n_veh)
    n_veh = len(day["per_vehicle"])
    D, T = O.matrices(day)
    depart0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
    vehs = [VH.draw_vehicle(V, day["kind"], t, rng) for _ in range(n_veh)]      # 변경 19: 급식 냉장 차량은 급식 묶음에서
    depart = depart0
    amb = float(sim.weather(day["site"]).reindex([depart.floor("h")])["T"].iloc[0])
    E = day_events(day, n_veh, int(rng.integers(1 << 30)), scale)
    rows = []
    _CHOICE = {}
    for pn in policies:
        if pn.rstrip("rt") in ("P3", "P1R", "P3+", "P3+dl", "P3+gb", "P3+fix", "P3+mc", "P3+cv") and rec_table is None:
            continue
        t0 = time.time()
        extra = {}
        rt = pn.endswith("rt"); pn_full = pn; pn = pn[:-2] if rt else pn          # 탐색: '정책rt' = 그 정책 + 운행 중 대응 층(재배차·환적)
        if pn == "P3+fix":                                 # 탐색: P3+의 운영 수단만(P1 경로·대기 없음·설정 그대로·출발 그대로) — 고르기의 몫을 가르기
            from 이도겸.routesim import plus as PL
            c = PL.build(dict(route="P1", waits=False, sp=0.0, shift=False), day, D, T, depart0, vehs, rec_table)
            op = dict(DP.opts("P1"), **c["ops"]); depart = c["depart"]
            name, routes, waits, vorder = c["name"], c["routes"], c["waits"], c["vorder"]
        elif pn in ("P3+", "P3+dl", "P3+gb", "P3+mc", "P3+cv"):     # v3(변경 13·13-2): P3+ = 혼합(딥러닝 상위 3 → 시뮬레이션 확인), dl·gb·mc 는 탐색
            from 이도겸.routesim import plus as PL
            ck = ("choose", pn)
            if ck not in _CHOICE:                          # 같은 시나리오의 P3+ 와 P3+rt 는 같은 고르기를 쓴다(한 번만 계산)
                _CHOICE[ck] = PL.choose(day, D, T, depart0, vehs, rec_table, kind={"P3+": "hybrid", "P3+dl": "gru", "P3+gb": "gb", "P3+mc": "mc", "P3+cv": "hybrid_cvar"}[pn])
            c, S = _CHOICE[ck]
            op = dict(DP.opts("P1"), **c["ops"]); depart = c["depart"]
            name, routes, waits, vorder = c["name"], c["routes"], c["waits"], c["vorder"]
            ch = S[S.chosen].iloc[0]
            extra = dict(pick=f"{ch['route']}|w{int(ch['waits'])}|s{ch['sp']:g}|h{int(ch['shift'])}", pick_pred=float(ch["pred_loss"]), n_cand=len(S))
        else:
            op = DP.day_ops(pn, day, depart0)
            depart = O.cool_depart(day, depart0, D, T, n_veh) if op["shift"] else depart0
            name, routes, waits, vorder = DP.policy(pn, day, D, T, depart, vehicles=vehs, rec_table=rec_table, amb=amb)
        tot = dict(max_excess=-99.0, work_min=0.0, wait_min=0.0, stops=0)
        for i, (seq, w) in enumerate(zip(routes, waits)):
            if not seq:
                continue
            v = vorder[i] if vorder is not None else i
            plan = O.plan_route(day, seq, D, T, depart, w, batch_doors=op["batch"], precool=op["precool"])
            DP.apply_ops(plan, op, day)
            ev = trip_events(E, v, plan, scale, pn, amb)
            if rt:
                plan["rescue"] = True
                plan, ev, nre = realtime_redispatch(day, plan, ev, seq, w, D, T, depart, op, E, v, scale, pn, amb)
                tot["redispatch"] = tot.get("redispatch", 0) + nre
            m, rec, ev = eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=op["trigger"])
            if rt and ev.get("_rescued"):
                tot["rescued"] = tot.get("rescued", 0) + 1
            for key, val in m.items():
                if key in ("max_excess", "work_min", "payload", "wait_total"):
                    continue
                tot[key] = tot.get(key, 0.0) + float(val)
            tot["max_excess"] = max(tot["max_excess"], float(m["max_excess"]))
            tot["work_min"] = max(tot["work_min"], m["work_min"]); tot["work_sum"] = tot.get("work_sum", 0.0) + m["work_min"]
            tot["wait_min"] += m["wait_total"]; tot["stops"] += len(seq)
        tot["total_cost_won"] = total_cost(tot) + tot.get("rescued", 0) * RESCUE_COST_WON
        rows.append(dict(type=t, scen=k, seed=seed, policy=pn_full, solved_as=name, kind=day["kind"], depot=day["depot"], site=day["site"], date=str(date.date()), n_veh=n_veh,
                         depart_shift_h=(depart - depart0).total_seconds() / 3600.0,
                         depart_h=day["depart_h"], amb=amb, n_orders=len(day["orders"]), cmin=tot.get("c1", 0) + tot.get("c2", 0),
                         cmin_true=tot.get("c1_true", 0) + tot.get("c2_true", 0), ontime=tot.get("ontime_ok", 0) / max(tot.get("window_stops", 0), 1) if tot.get("window_stops") else np.nan,
                         solve_s=time.time() - t0, **extra, **tot))
    return rows


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True); ap.add_argument("--n", type=int, default=500); ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--no-p3", action="store_true"); ap.add_argument("--tag", default=""); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--policies", default=None, help="쉼표로 정책 목록(v3: P1,P3,P3+,P3+gb,P4a,P4b,P4c 등). 없으면 POLICIES")
    a = ap.parse_args(argv)
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    rt_path = os.path.join(OUT, "recovery_table.csv")
    rec_table = None if a.no_p3 or not os.path.exists(rt_path) else pd.read_csv(rt_path).query("unit_off == True")
    rows = []
    ap2 = a
    out = os.path.join(OUT, f"compare_{a.type}_{a.seed}{a.tag}.csv")
    for k in range(getattr(ap2, "start", 0), getattr(ap2, "start", 0) + a.n):
        rows += run_scenario(a.type, k, a.seed, V, scale, rec_table, policies=tuple(a.policies.split(",")) if a.policies else POLICIES)
        if (k + 1) % 25 == 0:
            pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig"); print(a.type, k + 1, flush=True)
    R = pd.DataFrame(rows); R.to_csv(out, index=False, encoding="utf-8-sig")
    print(R.groupby("policy")[["loss_won", "cmin", "n_long", "km", "co2_kg", "work_min", "late_min", "wait_min"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
