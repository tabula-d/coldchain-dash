"""routesim v2 불변 조건 검사 (2026-11-30). 고칠 때마다 돌린다. 실패하면 AssertionError 와 이유를 낸다.

검사: 시나리오(유형별 개발 난수 2개) × 정책 8개를 돌려
  1 값이 모두 유한하고 음수가 아님(℃·분, 손실, km, 업무 시간), 정시율 0~1
  2 시각: 실제 도착이 증가, 대기·정차 ≥ 0, 운행 끝 ≥ 마지막 도착, 기록 시작(실제 출발) ≥ 0
  3 적재율 0~1, 2회전 재상차 뒤 다시 오름
  4 공통 난수: 같은 차량·같은 주문의 사건이 정책 사이에 같음(P1 대 P1D), 재상차 정차(oid −1)엔 주차 사건 없음
  5 문 한 번에: 총 문 연 시간 = 원래 × batch_save
  6 도착 전 예냉: 설정 − 폭/2 가 하한 + 0.5 아래로 내려가지 않음
  7 같은 입력 두 번 → 같은 결과(재현)
  8 fleet(보정·검증 경로)도 돈다, 대리 모델 특징 모양(정차 11, 운행 값에 combo)
실행: python -m 이도겸.routesim.check_v2
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import compare as CP, dispatch as DP, fleet as FL, orders as O, sim
from 이도겸.routesim.surr_data import static_features, stop_features
from 이도겸.routesim import vehicles as VH
from 이도겸.routesim.vehicles import OUT

V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
SCALE = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
RT = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg); print("  ✗", msg, flush=True)


def scenario(t, k):
    rng = np.random.default_rng(500 + k)
    date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
    day = O.make_day(t, rng, date); nv = len(day["per_vehicle"])
    D, T = O.matrices(day)
    d0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
    vehs = [VH.draw_vehicle(V, day["kind"], t, rng) for _ in range(nv)]          # 변경 19
    amb = float(sim.weather(day["site"]).reindex([d0.floor("h")])["T"].iloc[0])
    E = CP.day_events(day, nv, int(rng.integers(1 << 30)), SCALE)
    return day, nv, D, T, d0, vehs, amb, E


def one(day, D, T, d0, vehs, amb, E, pn):
    op = DP.opts(pn); nv = len(vehs)
    dep = O.cool_depart(day, d0, D, T, nv) if op["shift"] else d0
    name, routes, waits, vorder = DP.policy(pn, day, D, T, dep, vehicles=vehs, rec_table=RT, amb=amb)
    res = []
    for i, (seq, w) in enumerate(zip(routes, waits)):
        if not seq:
            continue
        v = vorder[i] if vorder is not None else i
        plan = O.plan_route(day, seq, D, T, dep, w, batch_doors=op["batch"], precool=op["precool"])
        ev = CP.trip_events(E, v, plan, SCALE, pn, amb)
        m, rec, ev = CP.eval_trip(day, plan, vehs[v], ev, SCALE, E["veh"][v]["trip_seed"], trigger=op["trigger"])
        res.append((v, plan, ev, m, rec))
    return res


def extra_checks():
    """검토 v2 뒤 추가: 시간창 흡수, 재상차 적재율, 순서 다른 정책의 주문별 공통 난수, 두 경로 분포, 하역 정렬, 보정 파일."""
    print("추가 검사", flush=True)
    # A 시간창이 지연을 흡수: 깨끗한 사건(혼잡 1, 다른 지연 0)에 늦은 출발 L분 → 계획 대기 ≥ L 인 첫 시간창 정차는 계획대로 도착
    for k in range(4):
        day, nv, D, T, d0, vehs, amb, E = scenario("T2", 10 + k)
        res = one(day, D, T, d0, vehs, amb, E, "P1")
        for v, plan, ev, m, rec in res:
            js = [j for j, s in enumerate(plan["stops"]) if s.get("win_open") is not None]
            if not js:
                continue
            e = dict(ev); e.update(cong=1.0, jam=None, incident=None, breakdown=None, load_min=0.0, u_inc=2.0, u_jam=2.0,
                                   queue=np.zeros(len(plan["stops"])), extra=np.zeros(len(plan["stops"])))
            j0 = js[0]; w0 = plan["stops"][j0]["wait"] - plan["stops"][j0]["pw"]
            e["late_dep"] = 0.0; base = sim.timeline(plan, e)["arr"][j0]
            L = max(min(w0 - 1.0, 25.0), 0.0); e["late_dep"] = L
            got = sim.timeline(plan, e)["arr"][j0]
            if w0 > 1.0:
                check(abs(got - base) < 1e-6, f"시간창 흡수 실패: 계획 대기 {w0:.1f}분, 늦은 출발 {L:.1f}분인데 도착 {base:.1f} → {got:.1f}")
            L2 = w0 + 10.0; e["late_dep"] = L2
            got2 = sim.timeline(plan, e)["arr"][j0]
            check(abs(got2 - (base + 10.0)) < 1e-6 or w0 <= 0, f"시간창 넘는 지연: {base:.1f}+10 기대, {got2:.1f}")
            break
    # B 재상차 적재율: 2회전 운행을 하나 찾아 재상차 뒤 L0, 끝은 L0 × 0.15
    found = False
    for k in range(30):
        day, nv, D, T, d0, vehs, amb, E = scenario("T1", 20 + k)
        for v, plan, ev, m, rec in one(day, D, T, d0, vehs, amb, E, "P1"):
            if any(s.get("depot") for s in plan["stops"]):
                drv, load, *_ = sim.drivers_from_plan(plan, vehs[v].box, None, SCALE, dict(ev))
                L0 = ev["load_start"]; tl = ev["_tl"]; j = [s.get("depot") for s in plan["stops"]].index(True)
                kk = int((tl["arr"][j] + tl["q"][j] + tl["svc"][j]) * 6) + 2
                check(abs(load[min(kk, len(load) - 1)] - L0) < 1e-6, f"재상차 뒤 적재율 {load[kk]:.3f} ≠ L0 {L0:.3f}")
                check(abs(load[-1] - 0.15 * L0) < 0.02, f"끝 적재율 {load[-1]:.3f} ≠ 0.15·L0 {0.15 * L0:.3f}")
                found = True; break
        if found:
            break
    check(found, "2회전 운행을 찾지 못함(p_multi 확인)")
    # C 순서가 다른 정책끼리 주문별 사건 같음(P1 대 P4a, 같은 주문 번호)
    day, nv, D, T, d0, vehs, amb, E = scenario("T1", 3)
    a = {o: x for v, plan, ev, *_ in one(day, D, T, d0, vehs, amb, E, "P1") for o, x in zip([s["oid"] for s in plan["stops"]], ev["extra"])}
    b = {o: x for v, plan, ev, *_ in one(day, D, T, d0, vehs, amb, E, "P4a") for o, x in zip([s["oid"] for s in plan["stops"]], ev["extra"])}
    common = [o for o in a if o in b and o >= 0]
    check(len(common) > 0 and all(abs(a[o] - b[o]) < 1e-9 for o in common), "순서 다른 정책 사이 주문별 주차 사건 다름")
    # D 두 경로(fleet 의 sample_events 대 compare 의 trip_events) 분포: 문 배수·학교 표시
    v, plan, ev, m, rec = one(day, D, T, d0, vehs, amb, E, "P1")[0]
    ev2 = sim.sample_events(plan, np.random.default_rng(1), SCALE)
    check(abs(np.median(ev2["open_scale"][ev2["open_scale"] <= 1.0 + 1e-9]) - sim.A("open_scale", SCALE)) < 1e-9 if (ev2["open_scale"] <= 1.0 + 1e-9).any() else True,
          "fleet 경로 문 배수가 scale 과 다름")
    day2, *_ = scenario("T2", 1)
    plan2 = O.plan_route(day2, list(range(len(day2["orders"]))), *O.matrices(day2), day2["date"] + pd.Timedelta(hours=5))
    check([s["school"] for s in plan2["stops"]] == [bool(o["school"]) for o in day2["orders"]], "정차에 학교 표시가 안 넘어감")
    # E 하역 시각이 기록 안에 들어감(정렬)
    for v, plan, ev, m, rec in one(day, D, T, d0, vehs, amb, E, "P3"):
        tl = ev["_tl"]; off = ev.get("late_dep", 0.0)
        idx = [a_ - tl["origin_off"] + q + sv / 2 - off for a_, q, sv in zip(tl["arr"], tl["q"], tl["svc"])]
        check(all(0 <= x < len(rec) for x in idx), f"하역 시각이 기록 밖: {np.round(idx[:3], 1)} / {len(rec)}")
    # F 보정 파일이 이번 실행의 함께 보정(변경 12) 결과인지 — 보정 뒤에만 의미
    if os.environ.get("CHECK_CALIB"):
        hb = json.load(open(os.path.join(OUT, "calib_habit.json"), encoding="utf-8"))
        check(cal.get("stage") == "joint" and abs(cal["open_scale"] - hb["open_scale"]) < 1e-9 and abs(cal["door_scale"] - hb["door_scale"]) < 1e-9,
              f"calib_events.json 이 함께 보정 결과가 아님({cal.get('stage')}, {cal['open_scale']} / {hb.get('open_scale')})")
        check(abs(sim.ASSUME["p_habit_off"][0] - hb["p_habit_off"]) < 1e-9, f"sim.ASSUME p_habit_off 가 보정값과 다름")
        cl = json.load(open(os.path.join(OUT, "calib_length.json"), encoding="utf-8"))
        from 이도겸.routesim import orders as O_
        check(abs(O_.LEN_STOPS - cl["stops_mult"]) < 1e-9, "orders.LEN_STOPS 가 calib_length.json 과 다름")


def v3_checks():
    """변경 13(v3): 도로 노출·난방·예보 불변 조건."""
    print("v3 검사", flush=True)
    rr = sim.road_rates(); check(bool(rr) and rr["lam_inc"] > 0 and rr["lam_jam"] > 0, "calib_road.json 없음 또는 값 이상")
    day, nv, D, T, d0, vehs, amb, E = scenario("T1", 3)
    res = one(day, D, T, d0, vehs, amb, E, "P1")
    v, plan, ev, m, rec = res[0]
    # (가) 노출이 클수록 발생 확률이 크다, 같은 u 로 판정(공통 난수): 구간 km 를 2배로 하면 p 가 늘고, 발생은 줄지 않는다
    e = dict(ev); tl1 = sim.timeline(plan, e, sim.weather(plan["site"]))
    p2 = dict(plan, stops=[dict(s, leg_km=s.get("leg_km", 0) * 2) for s in plan["stops"]]); e2 = dict(ev)
    sim.timeline(p2, e2, sim.weather(plan["site"]))
    check(e2["_p_inc"] > e["_p_inc"] and (e2["_inc_on"] or not e["_inc_on"]), f"사고 노출 단조성: p {e['_p_inc']:.4f} → {e2['_p_inc']:.4f}")
    # (나) 눈 오는 시간은 사고 노출이 snow_crash_mult 배
    W = sim.weather(plan["site"]).copy(); Ws = W.copy(); Ws["snow"] = 1.0; Ws["precip"] = 1.0; W0 = W.copy(); W0["snow"] = 0.0; W0["precip"] = 0.0
    a, _ = sim.road_exposure(plan, Ws); b, _ = sim.road_exposure(plan, W0)
    check(abs(a.sum() - b.sum() * sim.ASSUME["snow_crash_mult"][0]) < 1e-6 * max(a.sum(), 1), "눈 배수 적용")
    # (다) u ≥ 1 이면 사고·정체 없음
    e3 = dict(ev, u_inc=2.0, u_jam=2.0); sim.timeline(plan, e3, sim.weather(plan["site"]))
    check(not e3["_inc_on"] and not e3["_jam_on"], "u ≥ 1 인데 사건 발생")
    # (라) 난방: 냉장 차량, 외기 −10℃ 고정, 난방 켬 → 참 공기 최저가 톱니 아래 끝 − 1.5℃ 위, 끔 → 더 낮다
    from 이도겸.routesim import thermal as TH
    vc = [x for x in vehs if x.kind == "chilled"]
    if vc:
        x = vc[0]; drv = TH.quiet_drivers(240, T_amb=-10.0)
        lo_t = float(x.T_sp) - float(x.band) / 2
        Ta_h, *_ = TH.simulate(x.box, drv, float(x.T_sp), float(x.band), heat_cap=x.box.Q_rated * 0.5)
        Ta_n, *_ = TH.simulate(x.box, drv, float(x.T_sp), float(x.band))
        check(Ta_h.min() > lo_t - 1.5 and Ta_n.min() < Ta_h.min(), f"난방: 켬 최저 {Ta_h.min():.2f}, 끔 {Ta_n.min():.2f}, 톱니 아래 {lo_t:.2f}")
        # (라-2) 검토 v3-1: 외기 20℃에서 예냉(설정 −1.5℃)만 하면 난방이 켜지지 않는다
        drw = TH.quiet_drivers(240, T_amb=20.0); hl = []
        TH.simulate(x.box, drw, float(x.T_sp), float(x.band), heat_cap=x.box.Q_rated * 0.5, sp_off=np.full(len(drw.t), -1.5), heat_out=hl)
        check(hl[0].mean() == 0.0, f"예냉 중 난방이 켜짐(비율 {hl[0].mean():.3f})")
    # (바) 검토 v3-2: 급식 노선은 설정 올림 뒤에도 상한 이하
    day2, nv2, D2, T2_, d02, vehs2, amb2, E2 = scenario("T2", 5)
    r2 = one(day2, D2, T2_, d02, vehs2, amb2, E2, "P1")
    for v_, plan_, *_ in r2:
        x2 = vehs2[v_]
        if x2.kind == "chilled":
            pp = dict(plan_, sp_raise=1.0, stops=[dict(s_, school=True) for s_ in plan_["stops"]])
            check(sim.eff_sp(x2, pp) <= max(float(x2.T_sp), sim.ASSUME["school_sp_cap"][0]) + 1e-9, "급식 노선 설정 올림이 상한을 넘음")
            check(sim.eff_sp(x2, dict(pp, sp_raise=0.0)) == float(x2.T_sp), "변경 19: 급식 상한이 차량 설정을 내림(이중 반영)")
            break
    # (바-2) 변경 19: 급식 냉장 묶음 — T2 냉장 차량은 묶음에서만, 묶음 몫 = s, 묶음 + 나머지 = 냉장 차량 전체(겹침 없음), 묶음 설정은 모두 0℃ 초과
    import json as _j
    Pp, Qq = VH._t2_pools(V); Cc = V[V.kind == "chilled"]; s_ = _j.load(open(VH.T2POOL, encoding="utf-8"))["s"]
    check(len(Pp) + len(Qq) == len(Cc) and not set(Pp.index) & set(Qq.index), "급식 묶음과 나머지가 냉장 전체로 나뉘지 않음")
    check(abs(len(Pp) / len(Cc) - s_) < 1.0 / len(Cc) + 1e-9 and (Pp.T_sp > 0).all() and Pp.T_sp.max() <= Qq[Qq.T_sp > 0].T_sp.min(), "급식 묶음 몫·설정 범위가 규칙과 다름")
    rr = np.random.default_rng(5)
    check(all(VH.draw_vehicle(V, "chilled", "T2", rr).name in set(Pp.index) for _ in range(50)) and all(VH.draw_vehicle(V, "chilled", "T1", rr).name in set(Qq.index) for _ in range(50)), "급식 냉장 차량이 묶음 밖에서 뽑힘")
    # (사) 변경 13-2: 대기 중 냉동기 유지 — keep_on 이면 대기 구간 unit_on 이 꺼지지 않는다 / 경보 ① 설정 바로잡기 — 출발 30분 뒤 sp_off = −설정 오류
    from 이도겸.routesim import thermal as TH2
    for v_, plan_, ev_, m_, rec_ in res:
        if (np.asarray(ev_["queue"]) > 0).any() or True:
            e1 = dict(ev_, queue=np.full(len(plan_["stops"]), 15.0), queue_off=np.ones(len(plan_["stops"]), bool), setpt_err=3.0, sensor_seed=1)
            box = vehs[v_].box
            d1, *_ = sim.drivers_from_plan(dict(plan_), box, np.random.default_rng(0), SCALE, dict(e1))
            d2, *_ = sim.drivers_from_plan(dict(plan_, keep_on=True, alarm_fix=True), box, np.random.default_rng(0), SCALE, dict(e1))
            check(d2.unit_on.sum() > d1.unit_on.sum(), "keep_on 인데 대기 중 냉동기가 꺼짐")
            k30 = int((e1["load_min"] + e1.get("late_dep", 0.0) + 31) * 60 / sim.DT)
            fixed = np.random.default_rng(1 + 7).random() < sim.ASSUME["p_alarm_fix"][0]
            check((abs(d2.sp_off[min(k30, len(d2.sp_off) - 1)] + 3.0) < 3.0 + 1e-9) if fixed else True, "경보 ① 설정 바로잡기 안 됨")
            check(abs(d1.sp_off[min(k30, len(d1.sp_off) - 1)]) < 3.0 - 1e-9 or d1.sp_off.min() > -3.0, "alarm_fix 없는데 설정이 바뀜")
            break
    # (아) 변경 13-2: 구간 사고 배수 — 범위 0.3~5, 대각 1, 계획 정차에 실렸고, 배수가 노출에 곱해진다
    from 이도겸.routesim import hazard as HZ
    check(abs(HZ.haz_leg(30, 2, 5.0) - 2.0) < 1e-9 and HZ.haz_leg(float("nan"), 30, 5.0) == 1.0 and abs(HZ.haz_leg(1, 3, 5.0) - 0.44) < 1e-9, "구간 배수 계산식")
    Ht = HZ.haz_from(np.array([[0, 30.0], [np.nan, 0]]), np.array([[0, 2.0], [30, 0]]), 5.0)
    check(abs(Ht[0, 1] - 2.0) < 1e-9 and Ht[1, 0] == 1.0, "구간 배수 행렬(긴 구간 1)")
    if HZ.available() and (sim.road_rates() or {}).get("rho_acc"):
        Hm = day["haz"]
        check(Hm.shape[0] == len(day["orders"]) + 1 and Hm.min() >= 0.3 - 1e-9 and Hm.max() <= 5 + 1e-9, f"사고 배수 범위 {Hm.min():.2f}~{Hm.max():.2f}")
        check(all("haz" in s_ for s_ in plan["stops"]) and "back" in plan, "계획 정차에 사고 배수 없음")
        p1 = dict(plan, stops=[dict(s_, haz=1.0) for s_ in plan["stops"]], back=dict(plan["back"], haz=1.0))
        p2 = dict(plan, stops=[dict(s_, haz=2.0) for s_ in plan["stops"]], back=dict(plan["back"], haz=2.0))
        W0 = sim.weather(plan["site"]).copy(); W0["snow"] = 0.0; W0["precip"] = 0.0; W0["T"] = 10.0
        a1, _ = sim.road_exposure(p1, W0); a2, _ = sim.road_exposure(p2, W0)
        check(abs(a2.sum() - 2 * a1.sum()) < 1e-6 * max(a1.sum(), 1), "사고 배수가 노출에 곱해지지 않음")
    # (자) 검토 v3b: 난방 장착과 겸용 차는 서로 다른 난수(독립), 예보는 습도·일사도 실제와 다름, 유형 씨드 간격이 확정 상한 n(1,000)보다 큼
    import pickle as _pk
    Vc = _pk.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); Vc = Vc[(Vc.ok == True) & (Vc.kind == "chilled")]
    hh = np.array([sim.veh_heat(v_)[0] for _, v_ in Vc.iterrows()]); cc = np.array([sim.veh_combo(v_, "T1") is not None for _, v_ in Vc.iterrows()])
    check(abs(cc[hh].mean() - cc[~hh].mean()) < 0.08, f"난방·겸용이 묶임 P(겸용|난방) {cc[hh].mean():.2f} 대 {cc[~hh].mean():.2f}")
    Fq = sim.forecast("seoul", 77); Wq = sim.weather("seoul")
    check(float((Fq.RH - Wq.RH).abs().mean()) > 1.0 and float((Fq.sol - Wq.sol).abs().mean()) > 1.0, "예보 습도·일사가 실제와 같음")
    offs = sorted(CP.TYPE_OFF.values()); check(min(b - a for a, b in zip(offs, offs[1:])) >= 1000, "유형 씨드 간격 < 1000")
    # (마) 예보: seed None 이면 실제와 같고, seed 가 있으면 기온 오차 표준편차가 fc_T_sd 근처
    W = sim.weather("seoul"); F = sim.forecast("seoul", 123)
    check(sim.forecast("seoul", None) is W, "예보 None ≠ 실제")
    d = (F["T"] - W["T"]).to_numpy(); sd = float(np.std(d))
    check(abs(sd - np.hypot(sim.ASSUME["fc_T_sd"][0], 0.5)) < 0.4, f"예보 오차 표준편차 {sd:.2f}")
    check(len(F) == len(W) and np.isfinite(F["T"]).all(), "예보 길이·값")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for t in ("T1", "T2", "T3", "T5", "T6"):
        for k in range(2):
            day, nv, D, T, d0, vehs, amb, E = scenario(t, k)
            print(f"{t}#{k} 차량 {nv} 주문 {len(day['orders'])} 출발 {d0}", flush=True)
            byp = {}
            for pn in CP.POLICIES:
                res = one(day, D, T, d0, vehs, amb, E, pn); byp[pn] = res
                for v, plan, ev, m, rec in res:
                    tag = f"{t}#{k} {pn} 차{v}"
                    for key in ("c1", "c2", "c1_true", "c2_true", "loss_won", "loss_won_true", "km", "work_min", "co2_kg", "late_min"):
                        check(np.isfinite(m[key]) and m[key] >= -1e-9, f"{tag}: {key} = {m[key]}")
                    if m["window_stops"]:
                        check(0 <= m["ontime_ok"] <= m["window_stops"], f"{tag}: 정시 수 범위")
                    tl = ev["_tl"]
                    for j, s in enumerate(plan["stops"]):          # 시간창 전에 하역하지 않음
                        if s.get("win_open") is not None:
                            check(tl["arr"][j] - tl["origin_off"] >= s["win_open"] - 1e-6, f"{tag}: 시간창 전에 도착 처리")
                    check(np.isfinite(m["delay_min"]), f"{tag}: 지연 값")
                    check(all(np.diff(tl["arr"]) > 0) if len(tl["arr"]) > 1 else True, f"{tag}: 도착 시각이 증가하지 않음 {np.round(tl['arr'][:6], 1)}")
                    check(min(tl["q"] + [0]) >= 0 and min(tl["svc"] + [0]) >= 0, f"{tag}: 대기·정차 음수")
                    check(tl["end"] >= (tl["arr"][-1] if tl["arr"] else 0), f"{tag}: 끝 < 마지막 도착")
                    check(len(rec) > 0, f"{tag}: 기록 없음")
                    _, load, _, _, _ = sim.drivers_from_plan(plan, vehs[v].box, None, SCALE, dict(ev))
                    check(load.min() >= 0 and load.max() <= 1, f"{tag}: 적재율 범위 {load.min():.2f}~{load.max():.2f}")
                    if any(s.get("depot") for s in plan["stops"]):
                        j = [s.get("depot") for s in plan["stops"]].index(True)
                        check(ev["extra"][j] == 0 and not ev["extra_opens"][j], f"{tag}: 재상차 정차에 주차 사건")
                    if plan.get("precool_before"):
                        drv, *_ = sim.drivers_from_plan(plan, type("B", (), dict(vars(vehs[v].box), sp_cal=float(vehs[v].T_sp), band_cal=float(vehs[v].band), lo_lim=float(vehs[v].lo)))(), None, SCALE, dict(ev))
                        lowest = float(vehs[v].T_sp) + drv.sp_off.min() - float(vehs[v].band) / 2
                        check(lowest >= float(vehs[v].lo) + 0.5 - 1e-6 or drv.sp_off.min() == 0, f"{tag}: 예냉이 하한 여유를 넘음 {lowest:.2f} < {vehs[v].lo + 0.5}")
            # 공통 난수: P1 대 P1D 같은 차량 사건
            for (v1, p1, e1, *_), (v2, p2, e2, *_) in zip(byp["P1"], byp["P1D"]):
                if v1 == v2:
                    for key in ("late_dep", "load_min", "habit_off", "off_on_door", "fail_frac", "cong", "trip_seed"):
                        check(e1.get(key) == e2.get(key), f"{t}#{k}: 공통 난수 깨짐 {key}")
                    if p1["stops"] and [s["oid"] for s in p1["stops"]] == [s["oid"] for s in p2["stops"]]:
                        check(np.allclose(e1["extra"], e2["extra"]), f"{t}#{k}: 같은 순서인데 주차 사건 다름")
                        o1 = sum(x[1] for s in p1["stops"] for x in s["opens"]); o2 = sum(x[1] for s in p2["stops"] for x in s["opens"])
                        multi = sum(1 for s in p1["stops"] if len(s["opens"]) > 1)
                        if multi:
                            check(abs(o2 - o1) < 1e-6 and any(s.get("batched") for s in p2["stops"]), f"{t}#{k}: 문 한 번에 계획(합친 총 시간 같음, 묶음 표시) {o1:.1f} → {o2:.1f}")
            # 재현
            r1 = one(day, D, T, d0, vehs, amb, E, "P3"); r2 = one(day, D, T, d0, vehs, amb, E, "P3")
            check([round(x[3]["c1"] + x[3]["c2"], 6) for x in r1] == [round(x[3]["c1"] + x[3]["c2"], 6) for x in r2], f"{t}#{k}: 같은 입력인데 결과 다름(재현 실패)")
            # 특징
            v, plan, ev, m, rec = byp["P1"][0]
            f = stop_features(day, plan, sim.weather(day["site"]))
            check(f.shape[1] == 11 and np.isfinite(f).all(), f"{t}#{k}: 정차 특징 모양·값 {f.shape}")
            sf = static_features(vehs[v], t, amb, {kk: 1.0 for kk in ["p_off_door", "p_habit_off", "idle_cap", "p_precool_fail", "precool_deficit", "defrost_interval_h", "defrost_min", "p_parking", "p_failure", "p_degraded", "evap_offset", "door_scale", "open_scale"]}, {}, sim.veh_combo(vehs[v], t))
            check("combo" in sf and all(np.isfinite(list(sf.values()))), f"{t}#{k}: 운행 값 특징")
    extra_checks()
    v3_checks()
    trips = FL.make_fleet(3, seed=7, V=V); out = FL.run_fleet(trips, scale=SCALE)
    check(len(out) > 0 and all(len(o["rec"]) > 0 for o in out), "fleet 경로 실패")
    print("\n결과:", "통과" if not fails else f"실패 {len(fails)}건")
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
