"""대시보드 '배차 시연'용 예시 시나리오 내보내기 (2026-11-30, 결정 N, 탐색).

새 시나리오(난수 11000~11499, surr_truth --prefix fresh 와 같은 뽑기)에서 유형마다 앞쪽 2개를 고른다(결과를 보고 고르지 않음).
시나리오마다 정책 6개(P1 루티식·P2·P4a·P4b·P3·P1R):
  - 차량별 경로(배송지 순서, 도착·대기·정차 분, km)와 도로 경로 모양(OSRM, 지도용)
  - 출발 전 예측: GRU 팀 ℃·분 예측, GRU 긴 이탈 확률(surr_risk), 시뮬레이터 10번 평균(정답, fresh 파일)
  - 운행 한 번(반복 1번 사건)의 1분 온도 기록(2분 간격으로 줄임), 정차·문 열림 표시용 시각
  - 차량 정보(칸, 허용 범위, 설정, 냉각 여유), 추천 정책(GRU 예측 ℃·분 최소)
배송지는 OSM 일반 분류 위치, 물류센터는 가정 위치(회사 데이터 아님).
실행: python -m 이도겸.routesim.dash_export → out/routesim/dash_demo.json
"""
import json
import os
import pickle
import sys
import urllib.request

import numpy as np
import pandas as pd
import torch

from 이도겸.routesim import compare as CP, dispatch as DP, fleet as FL, orders as O, places as PL, sim, surr_train as ST
from 이도겸.routesim.surr_data import TYPES, static_features, stop_features
from 이도겸.routesim.vehicles import OUT

POL = ("P1", "P2", "P4a", "P4b", "P3", "P1R", "P1D", "P1T")
NAMES = {"P1": "루티식(업무시간 최소)", "P2": "고정 벌점", "P4a": "현장 관행", "P4b": "지침 준수(10분 회복 대기·폭염 예냉 확인)",
         "P3": "온도 위험 인지(경로·배정·회복·문 한 번에·출발 시각·도착 전 예냉·운행 중 판단)", "P1R": "루티식 + 회복 규칙", "P1D": "루티식 + 문 한 번에", "P1T": "루티식 + 출발 시각 조정"}
TNAMES = {"T1": "외식 식자재", "T2": "급식", "T3": "프랜차이즈(장거리)", "T5": "새벽배송", "T6": "간선"}
OSRM = "http://localhost:5000"


def geometry(coords):
    """[(lat, lon), ...] → 도로 경로 [[lat, lon], ...] (OSRM). 실패하면 직선."""
    try:
        q = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
        with urllib.request.urlopen(f"{OSRM}/route/v1/driving/{q}?overview=simplified&geometries=geojson", timeout=20) as r:
            g = json.load(r)["routes"][0]["geometry"]["coordinates"]
        return [[round(y, 5), round(x, 5)] for x, y in g]
    except Exception:
        return [[round(a, 5), round(b, 5)] for a, b in coords]


def load_models():
    import __main__; __main__.Norm = ST.Norm
    MT = ""                                               # v2 모델(정책 8개 학습, 변경 11)
    nm = pickle.load(open(os.path.join(ST.SD, f"norm{MT}.pkl"), "rb")); rn = pickle.load(open(os.path.join(ST.SD, "risk_norm.pkl"), "rb"))
    nets, rnets = [], []
    for s in ST.SEEDS:
        n = ST.GRUNet().to(ST.DEV); n.load_state_dict(torch.load(os.path.join(ST.SD, f"gru{MT}_s{s}.pt"), map_location=ST.DEV)); nets.append(n)
        r = ST.GRUNet().to(ST.DEV); r.load_state_dict(torch.load(os.path.join(ST.SD, f"risk_gru_s{s}.pt"), map_location=ST.DEV)); rnets.append(r)
    return nm, nets, rn, rnets


def predict(df, nm, nets, rn, rnets):
    S, L, X = nm.tensors(df); cm = np.mean([ST.predict_gru(n, S, L, X) for n in nets], 0) * ST.YS
    S, L, X = rn.tensors(df); pr = np.mean([1 / (1 + np.exp(-ST.predict_gru(n, S, L, X))) for n in rnets], 0)
    return cm, pr


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    base = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": base["door_scale"], "open_scale": base["open_scale"]}
    sc_feat = {k: (base[k] if k in ("door_scale", "open_scale") else 1.0) for k in
               ["p_off_door", "p_habit_off", "idle_cap", "p_precool_fail", "precool_deficit", "defrost_interval_h", "defrost_min",
                "p_parking", "p_failure", "p_degraded", "evap_offset", "door_scale", "open_scale"]}
    rec_table = pd.read_csv(os.path.join(OUT, "recovery_table.csv")).query("unit_off == True")
    truth = pd.concat([pickle.load(open(os.path.join(ST.SD, f), "rb")) for f in os.listdir(ST.SD) if f.startswith("fresh_") and f.endswith(".pkl")])
    tmean = truth.groupby(["scen", "policy", "veh_i"]).cmin_mean.first()
    nm, nets, rn, rnets = load_models()
    w = np.array(list(FL.MIX.values())); want = {t: 2 for t in TYPES}; out = []
    for k in range(11000, 11500):
        if not any(want.values()):
            break
        rng = np.random.default_rng(k)
        t = TYPES[int(rng.choice(len(TYPES), p=w / w.sum()))]
        if want.get(t, 0) <= 0:
            continue
        date = pd.Timestamp("2025-12-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
        day = O.make_day(t, rng, date)                                  # surr_truth --prefix fresh 와 같은 뽑기 순서
        nv = len(day["per_vehicle"])
        D, T = O.matrices(day)
        depart0 = day["date"] + pd.Timedelta(hours=day["depart_h"])
        Vk = V[V.kind == day["kind"]]
        vehs = [Vk.iloc[int(rng.integers(len(Vk)))] for _ in range(nv)]
        Wt = sim.weather(day["site"]); amb0 = float(Wt["T"].asof(depart0))
        evs = [CP.day_events(day, nv, int(rng.integers(1 << 30)), scale) for _ in range(10)]
        E = evs[0]
        depot = PL.DEPOTS[day["depot"]]
        sc = dict(seed=k, type=t, type_name=TNAMES.get(t, t), kind=day["kind"], date=str(day["date"].date()), depart=str(depart0), amb=round(amb0, 1),
                  depot=dict(name=day["depot"], lat=depot[0], lon=depot[1]),
                  orders=[dict(oid=o["oid"], lat=round(o["lat"], 5), lon=round(o["lon"], 5), service=round(o["service"], 1),
                               open_min=round(sum(x[1] for x in o["opens"]), 1), window=o["window"], school=bool(o.get("school"))) for o in day["orders"]],
                  vehicles=[dict(i=i, lo=float(v.lo), hi=float(v.hi), T_sp=round(float(v.T_sp), 1), Q_kW=round(float(v.box.Q_rated), 2), size=sim.size_class(v.box),
                                 degraded=bool(sim.veh_deg(v) < 1.0), combo=bool(sim.veh_combo(v, t)),
                                 margin=round(float(v.box.Q_rated * sim.veh_deg(v) * max(0.2, 1 - v.box.derate * (amb0 - 30)) / max(v.box.UA * max(amb0 - v.T_sp, 1), 1e-6)), 2),
                                 events={kk: (vv if not isinstance(vv, float) else round(vv, 2)) for kk, vv in E["veh"][i].items()
                                         if kk in ("late_dep", "setpt_err", "overload", "precool_fail", "load_min", "shelter", "prestage", "habit_off", "off_on_door")})
                            for i, v in enumerate(vehs)], policies={})
        for pn in POL:
            op = DP.opts(pn)
            depart = O.cool_depart(day, depart0, D, T, nv) if op["shift"] else depart0
            name, routes, waits, vorder = DP.policy(pn, day, D, T, depart, vehicles=vehs, rec_table=rec_table, amb=amb0)
            vrows, feats = [], []
            for i, (seq, wt) in enumerate(zip(routes, waits)):
                if not seq:
                    continue
                v = vorder[i] if vorder is not None else i
                plan = O.plan_route(day, seq, D, T, depart, wt, batch_doors=op["batch"], precool=op["precool"])
                ev = CP.trip_events(E, v, plan, scale, pn, amb0)
                m, rec, ev = CP.eval_trip(day, plan, vehs[v], ev, scale, E["veh"][v]["trip_seed"], trigger=op["trigger"])
                tl = ev["_tl"]
                coords = [depot] + [((day["orders"][s_["oid"]]["lat"], day["orders"][s_["oid"]]["lon"]) if not s_.get("depot") else depot) for s_ in plan["stops"]] + [depot]
                feats.append(dict(seq=stop_features(day, plan, Wt), **static_features(vehs[v], t, amb0, sc_feat, base, sim.veh_combo(vehs[v], t))))
                vrows.append(dict(veh=int(v), seq=[int(o) for o in seq], geometry=geometry(coords), km=round(plan["km"], 1),
                                  stops=[dict(oid=int(s_["oid"]), depot=bool(s_.get("depot")), arrive=round(tl["arr"][j] - tl["origin_off"], 1), queue=round(tl["q"][j], 1),
                                              service=round(tl["svc"][j], 1), wait=round(s_.get("wait", 0.0), 1), post_wait=round(s_.get("post_wait", 0.0), 1),
                                              open_min=round(sum(x[1] for x in s_["opens"]), 1)) for j, s_ in enumerate(plan["stops"])],
                                  rec_offset_min=round(m.get("delay_min", 0) * 0 + float(ev.get("late_dep", 0.0)), 1), load_min=round(tl["origin_off"], 1),
                                  temp=[None if not np.isfinite(x) else round(float(x), 1) for x in rec[::2]],
                                  cmin_run=round(m["c1"] + m["c2"], 1), n_long_run=int(m["n_long"]), co2_kg=round(m["co2_kg"], 2), loss_won=round(m["loss_won"]),
                                  late_min=round(m["late_min"], 1), work_min=round(m["work_min"], 1),
                                  truth_cmin=round(float(tmean.get((k, pn, v), np.nan)), 1)))
            if feats:
                cm, pr = predict(pd.DataFrame(feats), nm, nets, rn, rnets)
                for r, c, p_ in zip(vrows, cm, pr):
                    r["pred_cmin"] = round(float(c), 1); r["risk_long"] = round(float(p_), 3)
            sc["policies"][pn] = dict(name=NAMES[pn], solved_as=name, vehicles=vrows, depart=str(depart),
                                      pred_cmin=round(sum(r.get("pred_cmin", 0) for r in vrows), 1),
                                      truth_cmin=round(sum(r["truth_cmin"] for r in vrows if np.isfinite(r["truth_cmin"])), 1),
                                      km=round(sum(r["km"] for r in vrows), 1), co2_kg=round(sum(r["co2_kg"] for r in vrows), 2),
                                      loss_won=round(sum(r["loss_won"] for r in vrows)), late_min=round(sum(r["late_min"] for r in vrows), 1),
                                      work_min=round(max([r["work_min"] for r in vrows] or [0]), 1))
        sc["recommended"] = min(sc["policies"], key=lambda p: sc["policies"][p]["pred_cmin"])
        out.append(sc); want[t] -= 1
        print(k, t, "추천", sc["recommended"], flush=True)
    json.dump(dict(made=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), model="GRU v2(정책 8개 학습) · 위험 확률 GRU 분류(v2)", note="시뮬레이터 예시(새 시나리오 11000~, 유형마다 앞쪽 2개). 배송지는 OSM 일반 위치, 물류센터는 가정 위치. ℃·분은 상대 비교용.",
                   policy_names=NAMES, scenarios=out), open(os.path.join(OUT, "dash_demo.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("저장", len(out), "시나리오")


if __name__ == "__main__":
    main()
