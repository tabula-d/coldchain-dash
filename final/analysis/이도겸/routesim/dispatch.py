"""배차 정책 5종 (2026-11-29, 결정 G2·G4·G4-a, 사전 등록 H3·H5).

  P1 루티식      OR-Tools 다중 차량 + 시간창, 이동 시간 최소(루티 '업무시간 최소'와 같은 목적)
  P2 고정 비용    이동 시간 + α × Σ 정차 도착 시각(실은 뒤 오래 있을수록 품질 손실 — Stellingwerf 2021식, 온도 동역학 없음)
  P4a 현장 관행   권역 고정(출발지 기준 방위각으로 나눔, R1) + 가까운 곳부터 고정 순번(R1 대리) + 출발 고정(R2) + 시간창 대기(R4·R5)
  P4b 지침 준수   P4a + R8 정차 뒤 최소 회복 주행(가정 10분: 모자라면 문 닫고 시동 켠 채 대기) + R9 폭염(외기 ≥ 28℃) 예냉 확인
  P3 온도 위험 인지 P1 목적 + 회복 부족 벌점(회복표) + 냉각 여유가 작은 차량에 짧은 노선 + 운행 중 회복 대기
  P1D 루티식 + 문 한 번에 열고 닫기만(v2, 운영 규칙의 몫)
  P1T 루티식 + 출발 시각 조정만(v2)
  P3(v2) = 회복 벌점 배차 + 냉각 여유 배정 + 회복 대기 + 문 한 번에 + 출발 시각 조정 + 도착 전 예냉(설계 5절 표의 P3 전체)
  P1R 루티식 경로 그대로 + 회복 대기 규칙만(회복표, P3와 같은 규칙) — 효과가 경로에서 오나 규칙에서 오나 가르기(사전 등록 변경 6, 탐색)
반환: (이름, 차량별 순서, 차량별 대기(분) dict, 차량 배정 순서 또는 None) → orders.plan_route 로 계획을 만든다.
"""
import numpy as np
import pandas as pd

from 이도겸.routesim import orders as O, roads


def _vrptw(D, Tm, service, n_veh, cap, windows=None, extra_cost=None, time_limit=3, late_pen=50):
    """OR-Tools: 시간(분) 차원 + 정차 수 용량. extra_cost[i][j]를 호 비용에 더한다. 반환: 차량별 주문 번호 목록."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    n = len(service)
    man = pywrapcp.RoutingIndexManager(n + 1, n_veh, 0)
    rt = pywrapcp.RoutingModel(man)
    tt = np.rint(Tm).astype(int); sv = np.r_[0, np.rint(service).astype(int)]

    def time_cb(i, j):
        a, b = man.IndexToNode(i), man.IndexToNode(j)
        return int(tt[a, b] + sv[a])
    tcb = rt.RegisterTransitCallback(time_cb)
    if extra_cost is None:
        rt.SetArcCostEvaluatorOfAllVehicles(tcb)
    else:
        ec = np.rint(extra_cost).astype(int)

        def cost_cb(i, j):
            a, b = man.IndexToNode(i), man.IndexToNode(j)
            return int(tt[a, b] + sv[a] + ec[a, b])
        rt.SetArcCostEvaluatorOfAllVehicles(rt.RegisterTransitCallback(cost_cb))
    rt.AddDimension(tcb, 240, 24 * 60, True, "time")
    td = rt.GetDimensionOrDie("time")
    if windows is not None:
        for k, w in enumerate(windows):
            if w is not None:
                idx = man.NodeToIndex(k + 1)                 # 이른 도착은 금지(기다림), 늦은 도착은 분당 벌점(정시율로 보고)
                td.CumulVar(idx).SetMin(int(w[0])); td.SetCumulVarSoftUpperBound(idx, int(w[1]), late_pen)
    dcb = rt.RegisterUnaryTransitCallback(lambda i: 0 if man.IndexToNode(i) == 0 else 1)
    rt.AddDimensionWithVehicleCapacity(dcb, 0, [cap] * n_veh, True, "count")
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.solution_limit = 100 * time_limit            # 검토 4: 시간 대신 해 개수로 멈춰 재현되게(시간은 안전 상한)
    p.time_limit.seconds = 10 * time_limit
    sol = rt.SolveWithParameters(p)
    if sol is None:
        return None
    routes = []
    for v in range(n_veh):
        i = rt.Start(v); seq = []
        while not rt.IsEnd(i):
            node = man.IndexToNode(i)
            if node:
                seq.append(node - 1)
            i = sol.Value(rt.NextVar(i))
        routes.append(seq)
    return routes


OPTS = {"P3": dict(batch=True, precool=True, shift=True, trigger=True), "P1D": dict(batch=True), "P1T": dict(shift=True),
        "P4c": dict(batch=True, precool=True, heat=True, keep_on=True)}      # v3 개선 지침(변경 13): 4a + R9 + 문 한 번에 + 도착 전 예냉 + 난방 장착 차 자동 모드 + 추운 날 설정 +1(day_ops), 고정 대기 없음


def opts(name):
    """정책의 운영 옵션: batch(문 한 번에), precool(도착 전 예냉), shift(출발 시각 조정)."""
    o = dict(batch=False, precool=False, shift=False, trigger=False, heat=False, sp_raise=0.0, keep_on=False, leafy=False, alarm_fix=False)
    o.update(OPTS.get(name, {})); return o


COLD_SP_AMB = 3.0      # P4c 추운 날 기준: 예보 출발 외기 ≤ 3℃면 냉장 설정 +1℃(사전 등록 13-1 '추운 날 설정 조정', 가정 A)


def cold_day(day, depart):
    """예보 출발 외기 ≤ COLD_SP_AMB 인 냉장 운행일(배차 쪽 정보)."""
    if day["kind"] != "chilled":
        return False
    from 이도겸.routesim import sim as _sim
    return float(_sim.forecast(day["site"], day.get("fc_seed"))["T"].asof(depart.floor("h"))) <= COLD_SP_AMB


def day_ops(name, day, depart):
    """그날 정책 운영 설정: opts + P4c 추운 날 설정 +1℃·엽채 냉각기 앞 피하기(예보 기준)."""
    o = opts(name)
    if name == "P4c" and cold_day(day, depart):
        o["sp_raise"] = 1.0; o["leafy"] = True
    return o


def apply_ops(plan, op, day):
    """운영 설정 → 계획 표시(sim·채점이 읽음). 모든 정책 경로(compare·g5·plus)가 같이 쓴다."""
    plan["kind"] = day["kind"]; plan["heat_on"] = bool(op.get("heat")); plan["sp_raise"] = float(op.get("sp_raise", 0.0))
    plan["keep_on"] = bool(op.get("keep_on")); plan["leafy_pos"] = bool(op.get("leafy")) and day["kind"] == "chilled"; plan["alarm_fix"] = bool(op.get("alarm_fix"))
    return plan


def windows_min(day, depart):
    """주문 시간창(시) → 출발 기준 분. 없으면 None."""
    out = []
    for o in day["orders"]:
        if not o["window"]:
            out.append(None); continue
        open_at = depart.normalize() + pd.Timedelta(hours=o["window"][0]); close = depart.normalize() + pd.Timedelta(hours=o["window"][1])
        if open_at < depart - pd.Timedelta(hours=12):
            open_at += pd.Timedelta(days=1); close += pd.Timedelta(days=1)
        out.append(((open_at - depart).total_seconds() / 60.0, (close - depart).total_seconds() / 60.0))
    return out


def recovery_need(open_min, amb, kind, table):
    """문을 open_min분 연 뒤 범위 안으로 돌아오는 데 필요한 주행 분(회복표에서 가장 가까운 칸, 문 열 때 냉동기 끔 기준)."""
    t = table[table.kind == kind]
    r = t.iloc[((t.open_min - open_min).abs() + (t.amb - amb).abs() / 10).argsort()[:1]]
    return float(r.need_p90.iat[0])          # 90% 분위(느린 차량도 회복하게, 설계 5-1 — 정책 비교 실행 전에 정함)


def policy(name, day, D, T, depart, vehicles=None, rec_table=None, amb=20.0, alpha=0.3, min_gap=10.0, tl=3):
    """정책 이름 → [(차량 번호, 순서, 대기 dict)]. vehicles: 차량 행 목록(P3가 냉각 여유로 배정에 씀)."""
    n_veh = len(day["per_vehicle"]); n = len(day["orders"])
    from 이도겸.routesim import sim as _sim
    FC = _sim.forecast(day["site"], day.get("fc_seed"))             # v3(변경 13): 배차 쪽은 예보만 본다 — 넘겨받은 실제 외기 대신 예보 출발 외기
    if day.get("fc_seed") is not None:
        amb = float(FC["T"].asof(depart.floor("h")))
    cap = int(np.ceil(n / n_veh * 1.3))
    hour = depart.hour
    Tm = roads.travel_min(T, D, hour)
    svc = np.array([o["service"] for o in day["orders"]])
    win = windows_min(day, depart)
    has_win = any(w is not None for w in win)
    if name in ("P4a", "P4b", "P4c"):
        lat0, lon0 = O.PL.DEPOTS[day["depot"]]
        ang = np.array([np.arctan2(o["lat"] - lat0, o["lon"] - lon0) for o in day["orders"]])
        order = np.argsort(ang); groups = np.array_split(order, n_veh)
        routes = [O.nearest_seq(D, list(g)) for g in groups]
    elif name == "P2":
        ec = np.zeros_like(Tm)                       # Σ 도착 시각 ≈ 앞쪽 호를 남은 정차 수만큼 무겁게: 근사로 이동 시간 × α × 평균 남은 정차
        ec[:, 1:] = alpha * Tm[:, 1:] * (n / n_veh) / 2
        routes = _vrptw(D, Tm, svc, n_veh, cap, win if has_win else None, ec, time_limit=tl)
    elif name == "P3":
        ec = np.zeros_like(Tm)
        if rec_table is not None:
            for i in range(1, n + 1):                 # i에서 문을 연 뒤 j까지 주행이 회복에 모자라면 그만큼 벌점(분)
                need = recovery_need(sum(x[1] for x in day["orders"][i - 1]["opens"]), amb, day["kind"], rec_table)
                ec[i, 1:] = np.maximum(need - Tm[i, 1:], 0) * 2.0
        routes = _vrptw(D, Tm, svc, n_veh, cap, win if has_win else None, ec, time_limit=tl)
    else:  # P1, P1R, P1D, P1T
        routes = _vrptw(D, Tm, svc, n_veh, cap, win if has_win else None, time_limit=tl)
    if routes is None:                                # 풀이 실패 → 현장 관행으로 대신(기록)
        routes = policy("P4a", day, D, T, depart)[1]
        return "fallback", routes, [dict() for _ in routes], None
    waits = [dict() for _ in routes]
    if name in ("P4b", "P3", "P1R"):
        waits = recovery_waits(routes, day, Tm, depart, FC["T"], rec_table, fixed=min_gap if name == "P4b" else None)
    if name == "P3" and vehicles is not None:
        routes, waits, order_v = margin_assign(routes, waits, vehicles, Tm, amb)
        return name, routes, waits, order_v
    return name, routes, waits, None


HAZ_W = 3.0       # 위험 회피 경로의 벌점 무게: 기대 사고 지연(분) × 3 — 지연이 온도·시간창에 주는 피해를 시간 비용보다 무겁게 본다(가정 A)


def hazard_routes(day, D, T, depart, tl=3):
    """P3+ 후보 P1H(변경 13-2): P1 목적 + 구간 기대 사고 지연(분) 벌점 = HAZ_W × λ × km × 사고 배수 × (예보 영하면 결빙 배수) × 평균 지연(55분).
    배차 쪽 정보만(공공데이터 위험 배수, 예보 기온). 반환 (이름, 노선)."""
    from 이도겸.routesim import sim as _sim
    n_veh = len(day["per_vehicle"]); n = len(day["orders"])
    cap = int(np.ceil(n / n_veh * 1.3))
    Tm = roads.travel_min(T, D, depart.hour)
    svc = np.array([o["service"] for o in day["orders"]])
    win = windows_min(day, depart)
    rr = _sim.road_rates() or {}
    lam = rr.get("lam_inc", 0.0)
    H = day.get("haz", np.ones_like(D)); C = day.get("icy_C", np.zeros_like(D))
    FCw = _sim.forecast(day["site"], day.get("fc_seed"))
    cold = float(FCw["T"].asof(depart.floor("h"))) <= 0.0 and (float(FCw["wet24"].asof(depart.floor("h"))) > 0.5 if "wet24" in FCw else True)   # 예보: 영하 + 최근 비·눈
    icyf = 1.0 + (_sim.ASSUME["icy_mult"][0] * np.minimum(C, 3.0) if cold else 0.0)
    ec = HAZ_W * lam * (D / 1000.0) * H * icyf * 55.0
    np.fill_diagonal(ec, 0.0)
    routes = _vrptw(D, Tm, svc, n_veh, cap, win if any(w is not None for w in win) else None, ec, time_limit=tl)
    if routes is None:
        return "fallback", policy("P4a", day, D, T, depart)[1]
    return "P1H", routes


def recovery_waits(routes, day, Tm, depart, Wd, rec_table, fixed=None):
    """정차 뒤 다음 정차까지 주행이 회복에 모자라면 그만큼 대기(분). fixed 가 있으면 회복표 대신 고정 분(4b의 R8). Wd = 배차 쪽 기온(예보)."""
    waits = [dict() for _ in routes]
    for v, seq in enumerate(routes):
        prev = 0; t_est = 0.0
        for oid in seq:
            t_est += Tm[prev, oid + 1] + (day["orders"][prev - 1]["service"] if prev else 0.0)
            if prev:
                o = day["orders"][prev - 1]
                amb_t = float(Wd.asof((depart + pd.Timedelta(minutes=t_est)).floor("h")))      # 그 정차 무렵 외기(출발 외기 하나가 아님)
                need = fixed if fixed is not None else (recovery_need(sum(x[1] for x in o["opens"]), amb_t, day["kind"], rec_table) if rec_table is not None else 10.0)
                gap = Tm[prev, oid + 1]
                if gap < need:
                    waits[v][oid] = float(need - gap)
            prev = oid + 1
    return waits


def margin_assign(routes, waits, vehicles, Tm, amb):
    """냉각 여유가 작은 차량에 짧은 노선: 노선 길이 순과 여유 순을 맞춘다. 반환 (노선, 대기, 차량 순서)."""
    dur = [sum(Tm[a, b] for a, b in zip([0] + [s + 1 for s in r], [s + 1 for s in r])) for r in routes]
    order_r = np.argsort(dur)                     # 짧은 노선부터
    # 검토 5: 설계대로 '냉각 여유'(출발 외기에서 능력 ÷ 단열 부하)가 작은 차부터 — 절대 능력 Q 가 아님
    marg = [v.box.Q_rated * max(0.2, 1 - v.box.derate * (amb - 30.0)) / max(v.box.UA * max(amb - v.T_sp, 1.0), 1e-6) for v in vehicles]
    order_v = np.argsort(marg)
    return [routes[i] for i in order_r], [waits[i] for i in order_r], list(order_v)


def school_first(routes, day, D, Tm, depart, max_km_up=0.05):
    """v3 P3+ 후보: 노선마다 학교(검수형) 정차를 앞으로(원래 상대 순서 유지). 시간창 늦음이 늘거나 그 노선 km 가 5% 넘게 늘면 원래 순서."""
    win = windows_min(day, depart)

    def late_km(seq):
        t, prev, late, km = 0.0, 0, 0.0, 0.0
        for oid in seq:
            t += Tm[prev, oid + 1]; km += D[prev, oid + 1]
            w = win[oid]
            if w is not None:
                t = max(t, w[0]); late += max(t - w[1], 0.0)
            t += day["orders"][oid]["service"]; prev = oid + 1
        return late, km + D[prev, 0]
    out = []
    for seq in routes:
        sch = [o for o in seq if day["orders"][o].get("school")]
        if not sch or len(sch) == len(seq):
            out.append(seq); continue
        alt = sch + [o for o in seq if not day["orders"][o].get("school")]
        l0, k0 = late_km(seq); l1, k1 = late_km(alt)
        out.append(alt if (l1 <= l0 + 1e-9 and k1 <= k0 * (1 + max_km_up)) else seq)
    return out
