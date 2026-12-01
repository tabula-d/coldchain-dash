"""P3+ 손실 인지 배차 (2026-11-30, 사전 등록 변경 13).

원 구상: 동선 사건(주행 km·눈·비·도심 낮 정체) → 지연 → 온도 위험 → 돈 손실을 확률로 계산해 배차를 고른다.
  1) 후보 배차안을 만든다: 경로(P1 이동 시간 최소 / P3 회복 벌점 / P1H 사고·결빙 위험 구간 피하기 / P1S 학교 정차 앞으로) × 회복 대기(없음/회복표) × 냉장 설정 올림(0/+1℃) × 출발 시각 조정(안 함/함).
     모든 후보 공통 운영: 문 한 번에, 도착 전 예냉, 운행 중 센서 판단, 난방 장착 차 자동 모드, 냉각 여유 작은 차에 짧은 노선.
  2) 가상 데이터로 학습한 딥러닝(GRU, plus_train)이 후보마다 차량별 기대 돈 손실(원)을 예측한다. 입력은 배차 쪽이 아는 것만:
     정차 열(주행·대기·정차·문·시각·예보 외기·남은 적재·예냉·재상차·학교·구간 km·예보 눈·예보 비) + 차량 값(설정·능력·단열·난방 여부) + 운영 선택.
  3) 같은 날 P1 계획 km 대비 증가 ≤ 5%이고 계획상 늦음이 P1보다 5분 넘게 늘지 않는 후보 중 예측 손실 합이 가장 작은 안을 고른다(같으면 km 작은 안).
  공통 운영(변경 13-2): 대기 중 냉동기 유지, 경보 ① 설정 바로잡기. 추운 날(예보 ≤ 3℃): 엽채를 냉각기 앞에서 떨어뜨려 싣기 + 난방 장착 차에 긴 노선.
배차 쪽은 그날 실제 사건(사고·고장·설정 오류·습관)과 실제 날씨를 모른다(예보만).
"""
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.routesim import dispatch as DP, orders as O, roads, sim
from 이도겸.routesim.surr_data import stop_features
from 이도겸.routesim.vehicles import OUT

PD = os.path.join(OUT, "plus")
NSEQ = 17          # 변경 13-2: + 구간 사고 배수·결빙 지점 수
STATIC = ["combo", "kind", "sp_lo", "hi_sp", "band", "Q", "UA", "C", "tau", "s_probe", "type", "amb0", "heat_active", "sp_raise", "waits_on", "shift_h", "n_stops", "km",
          "keep_on", "leafy_pos", "alarm_fix", "late_plan"]
TYPES = ["T1", "T2", "T3", "T5", "T6"]
BASE_OPS = dict(batch=True, precool=True, trigger=True, heat=True, keep_on=True, alarm_fix=True)     # 변경 13-2: 대기 중 냉동기 유지, 경보 ① 설정 바로잡기


def specs(day):
    """그날 가능한 후보 목록."""
    routes = ["P1", "P3", "P1H"] + (["P1S"] if any(o.get("school") for o in day["orders"]) else [])     # P1H: 사고·결빙 위험 구간 피하기(변경 13-2)
    sps = (0.0, 1.0) if day["kind"] == "chilled" else (0.0,)
    shifts = (False, True) if O.TYPES[day["type"]].get("shift") else (False,)
    return [dict(route=r, waits=w, sp=s, shift=h) for r in routes for w in (False, True) for s in sps for h in shifts]


def build(spec, day, D, T, depart0, vehs, rec_table, cache=None, tl=3):
    """후보 하나 → dict(depart, routes, waits, vorder, ops). cache: (경로, 출발) → 노선(같은 날 여러 후보가 OR-Tools 풀이를 나눠 씀)."""
    cache = {} if cache is None else cache
    depart = O.cool_depart(day, depart0, D, T, len(day["per_vehicle"])) if spec["shift"] else depart0
    base = "P1" if spec["route"] == "P1S" else spec["route"]
    key = (base, depart)
    if key not in cache:
        if base == "P1H":
            nm, r = DP.hazard_routes(day, D, T, depart, tl=tl)
        else:
            nm, r, _, _ = DP.policy(base, day, D, T, depart, vehicles=None, rec_table=rec_table, tl=tl)
        cache[key] = (nm, r)
    nm, routes = cache[key]
    Tm = roads.travel_min(T, D, depart.hour)
    if spec["route"] == "P1S":
        routes = DP.school_first(routes, day, D, Tm, depart)
    FC = sim.forecast(day["site"], day.get("fc_seed"))
    amb = float(FC["T"].asof(depart.floor("h")))
    waits = DP.recovery_waits(routes, day, Tm, depart, FC["T"], rec_table) if spec["waits"] else [dict() for _ in routes]
    cold = DP.cold_day(day, depart)
    if cold:                                           # 변경 13-2: 추운 날은 냉각 여유 대신 난방 장착 차에 긴 노선(동결 노출이 큰 노선)
        dur = [sum(Tm[a, b] for a, b in zip([0] + [x + 1 for x in r], [x + 1 for x in r])) for r in routes]
        order_r = list(np.argsort(dur)[::-1])
        eq = [sim.veh_heat(v)[0] for v in vehs]
        order_v = sorted(range(len(vehs)), key=lambda i: (not eq[i], i))
        routes = [routes[i] for i in order_r]; waits = [waits[i] for i in order_r]; vorder = order_v
    else:
        routes, waits, vorder = DP.margin_assign(routes, waits, vehs, Tm, amb)
    ops = dict(BASE_OPS, sp_raise=spec["sp"], leafy=cold)
    return dict(name=nm, depart=depart, routes=routes, waits=waits, vorder=vorder, ops=ops, amb_fc=amb)


def plans(cand, day, D, T):
    """후보 → [(차량 번호, 계획)]."""
    out = []
    op = cand["ops"]
    for i, (seq, w) in enumerate(zip(cand["routes"], cand["waits"])):
        if not seq:
            continue
        v = cand["vorder"][i] if cand["vorder"] is not None else i
        plan = O.plan_route(day, seq, D, T, cand["depart"], w, batch_doors=op.get("batch", False), precool=op.get("precool", False))
        DP.apply_ops(plan, op, day)
        out.append((v, plan))
    return out


def trip_features(day, plan, veh, spec_like, depart0, combo=0):
    """배차 쪽이 아는 정보만으로 운행 하나의 (정차 열, 차량·운영 값)."""
    FC = sim.forecast(day["site"], day.get("fc_seed"))
    seq = stop_features(day, plan, FC)
    ext = []
    for s in plan["stops"]:
        tt = (plan["depart"] + pd.Timedelta(minutes=s["arrive"])).floor("h")
        sn = float(FC["snow"].asof(tt) > 0.1) if "snow" in FC else 0.0
        rn = float(FC["precip"].asof(tt) > 0.5) if "precip" in FC else 0.0
        ext.append([float(bool(s.get("school"))), float(s.get("leg_km", 0.0)), sn, rn, float(s.get("haz", 1.0)), float(s.get("icy", 0.0))])
    seq = np.c_[seq, np.array(ext, np.float32)].astype(np.float32)
    b = veh.box
    h_eq, h_auto = sim.veh_heat(veh)
    sp = sim.eff_sp(veh, plan)
    st = dict(combo=int(bool(combo)), kind=int(veh.kind == "frozen"), sp_lo=sp - veh.lo, hi_sp=veh.hi - sp, band=veh.band, Q=b.Q_rated, UA=b.UA,
              C=b.C_a + b.C_w, tau=veh.tau, s_probe=getattr(b, "s_probe", 0.0), type=TYPES.index(day["type"]),
              amb0=float(FC["T"].asof(plan["depart"].floor("h"))), heat_active=int(h_eq and (h_auto or plan.get("heat_on"))),
              sp_raise=(sp - float(veh.T_sp)) if veh.kind == "chilled" else 0.0,           # 실제로 적용된 올림(급식 상한에 걸리면 줄어듦)
              waits_on=int(bool(spec_like.get("waits"))), shift_h=(plan["depart"] - depart0).total_seconds() / 3600.0,
              n_stops=len(plan["stops"]), km=float(plan.get("km", 0.0)),
              keep_on=int(bool(plan.get("keep_on"))), leafy_pos=int(bool(plan.get("leafy_pos"))), alarm_fix=int(bool(plan.get("alarm_fix"))),
              late_plan=plan_late(day, plan))
    return seq, st


def plan_late(day, plan):
    """계획상 시간창 늦은 분 합(배차 쪽이 아는 값)."""
    from 이도겸.routesim import compare as CP
    return float(CP.late_minutes(day, plan)[0])


_MODEL = {}


def load_model(kind="gru"):
    if kind not in _MODEL:
        p = os.path.join(PD, f"model_{kind}.pkl")
        _MODEL[kind] = pickle.load(open(p, "rb")) if os.path.exists(p) else None
    return _MODEL[kind]


def predict_loss(rows, kind="gru"):
    """rows: [(정차 열, 차량 값 dict)] → 운행별 기대 돈 손실(원) 예측."""
    M = load_model(kind)
    if M is None:
        raise RuntimeError(f"P3+ 모델 없음: {PD}/model_{kind}.pkl (plus_train 먼저)")
    from 이도겸.routesim import plus_train as PT
    D = pd.DataFrame([dict(seq=s, **st) for s, st in rows])
    return PT.predict(M, D, kind)


class _ForecastWorld:
    """느린 기준(mc)용: 배차 쪽 시뮬레이션은 실제 날씨 대신 예보로 돌린다(sim._W 를 잠깐 바꿈, 한 프로세스 안에서만)."""
    def __init__(self, day):
        self.site = day["site"]; self.F = sim.forecast(day["site"], day.get("fc_seed"))

    def __enter__(self):
        sim.weather(self.site); self.old = sim._W[self.site]; sim._W[self.site] = self.F

    def __exit__(self, *a):
        sim._W[self.site] = self.old


def mc_loss(cand, day, D, T, vehs, reps=8, seed=None, stat="mean"):
    """느린 기준: 후보 하나를 배차 쪽 난수(평가와 다른 씨드)·예보 날씨로 reps번 시뮬레이션한 평균 돈 손실(하루 합)."""
    import json
    from 이도겸.routesim import compare as CP
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    seed = int(os.environ.get("PLUS_MC_SEED", 987654)) if seed is None else seed     # 사후 점검용: 배차 쪽 씨드만 바꿔 보기(기본값은 고정 그대로)
    pl = plans(cand, day, D, T); n_veh = len(day["per_vehicle"])
    tot = []
    with _ForecastWorld(day):
        for r in range(reps):
            E = CP.day_events(day, n_veh, seed + 7919 * r + int(day.get("fc_seed", 0)) % 100000, scale)
            s = 0.0
            for v, plan in pl:
                ev = CP.trip_events(E, v, plan, scale, "P3+", cand.get("amb_fc"))      # 평가와 같게 R9(예보 외기로 판단)
                ev["_planner"] = True                                                   # 숨은 성능 저하 모름(검토 v3b-2)
                m, _, _ = CP.eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=bool(cand["ops"].get("trigger")))
                s += m["loss_won"]
            tot.append(s)
    if stat == "cvar75":                              # 변경 22(탐색): 나쁜 25%(8회 중 2회) 평균 — P3+cv
        k = max(int(np.ceil(0.25 * len(tot))), 1)
        return float(np.mean(np.sort(tot)[-k:])), float(np.mean(tot))
    return float(np.mean(tot))


TOPK = 3          # 혼합(hybrid): 딥러닝 예측 상위 3개만 시뮬레이션 반복으로 최종 확인(변경 13-2, 개발 비교에서 T3 딥러닝 고르기가 약해서)


def choose(day, D, T, depart0, vehs, rec_table, kind="hybrid", tl=3):
    """P3+: 후보를 만들고 예측 손실로 고른다. kind: hybrid(본 방식 — 딥러닝으로 상위 TOPK 추린 뒤 시뮬레이션 반복으로 확인) ·
    gru 딥러닝만 · gb 부스팅만 · mc 시뮬레이션 반복만(느린 기준). 반환 (고른 후보, 후보 요약 표)."""
    assert day.get("fc_seed") is not None, "예보 씨드 없음 — 배차 쪽이 실제 날씨를 보게 됨(검토 v3b)"
    cache = {}
    p1 = build(dict(route="P1", waits=False, sp=0.0, shift=False), day, D, T, depart0, vehs, rec_table, cache, tl)
    pl1 = plans(dict(p1, ops={}), day, D, T)
    km1 = sum(p["km"] for _, p in pl1); late1 = sum(plan_late(day, p) for _, p in pl1)
    rows, cands = [], []
    for sp in specs(day):
        c = build(sp, day, D, T, depart0, vehs, rec_table, cache, tl)
        pl = plans(c, day, D, T)
        km = sum(p["km"] for _, p in pl); late = sum(plan_late(day, p) for _, p in pl)
        if kind == "mc":
            pred = mc_loss(c, day, D, T, vehs)
        else:
            feats = [trip_features(day, p, vehs[v], sp, depart0, sim.veh_combo(vehs[v], day["type"])) for v, p in pl]
            pred = float(np.sum(predict_loss(feats, "gb" if kind == "gb" else "gru"))) if feats else 0.0
        cands.append(c); rows.append(dict(**sp, km=km, km_up=km / max(km1, 1e-9) - 1, late=late, pred_loss=pred))
    S = pd.DataFrame(rows)
    ok = S[(S.km_up <= 0.05 + 1e-9) & (S.late <= late1 + 5.0)]          # 변경 13-2: 계획상 늦음이 P1보다 5분 넘게 늘지 않게(정시 지키기)
    if ok.empty:
        ok = S
    if kind == "hybrid_cvar":                          # 변경 22(탐색): 같은 상위 TOPK·같은 반복, 고르는 값만 CVaR 75%(같으면 평균, 그다음 km)
        top = ok.sort_values(["pred_loss", "km"]).index[:TOPK]
        S["dl_loss"] = S.pred_loss; S["mc_mean"] = np.nan
        for i in top:
            cv, mu = mc_loss(cands[i], day, D, T, vehs, stat="cvar75")
            S.loc[i, "pred_loss"] = cv; S.loc[i, "mc_mean"] = mu
        j = int(S.loc[top].sort_values(["pred_loss", "mc_mean", "km"]).index[0])
        return cands[j], S.assign(chosen=lambda x: x.index == j)
    if kind == "hybrid":                               # 딥러닝 상위 TOPK → 시뮬레이션 반복(배차 쪽 난수·예보 날씨) 평균 손실로 다시 매김
        top = ok.sort_values(["pred_loss", "km"]).index[:TOPK]
        S["dl_loss"] = S.pred_loss
        for i in top:
            S.loc[i, "pred_loss"] = mc_loss(cands[i], day, D, T, vehs)
        ok = S.loc[top]
    j = int(ok.sort_values(["pred_loss", "km"]).index[0])
    return cands[j], S.assign(chosen=lambda x: x.index == j)
