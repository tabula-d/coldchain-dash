"""v3 도로 사건 발생률 맞추기 (2026-11-30, 사전 등록 변경 13).

v3는 남의 사고·심한 정체를 경로 노출로 정한다: P(사고) = 1 − exp(−λ_i × Σ 구간 km × 날씨 배수), P(정체) = 1 − exp(−λ_j × Σ 도심 낮 주행 분).
λ는 '보정된 v2 운행 분포(calib_length 결과)에서의 평균 발생률이 v2 값과 같게' 정한다 — 평균 빈도는 그대로 두고 어느 운행에 몰리는지만 바꾼다.
  v2 평균: 사고 p_incident(0.03), 정체 p_jam × (출발 7~20시면 1, 아니면 0.3).
자료: fleet 계획(개발 난수 0~999 범위의 시드 11, calib_length 와 같은 표본)만 쓴다. 열 계산 없음. 실데이터 쓰지 않음.
실행: python -m 이도겸.routesim.calib_road → out/routesim/calib_road.json
"""
import json
import os
import pickle
import sys

import numpy as np
from scipy.optimize import brentq

from 이도겸.routesim import fleet as FL, sim
from 이도겸.routesim.vehicles import OUT


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    tr = FL.make_fleet(60, seed=11, V=V)
    # 변경 13-2: km당 사고 수 기준 ρ = 보정 표본이 실제로 달린 구간(복귀 포함)의 사고 수 합 ÷ 길이 합. 그 ρ로 구간 배수를 다시 매긴 뒤 λ를 맞춘다.
    from 이도겸.routesim import hazard as HZ
    legs = [s_ for t in tr for s_ in t["plan"]["stops"]] + [t["plan"].get("back", {}) for t in tr]
    ok_ = [x for x in legs if x and x.get("acc_ok")]                          # 15 km 넘는 구간(정보 없음)은 ρ 계산에서 뺀다
    nsum = sum(float(x["acc_n"]) for x in ok_); lsum = sum(float(x["acc_L"]) for x in ok_)
    rho = nsum / lsum if lsum > 0 and HZ.available() else None
    for x in legs:
        if rho and x and "acc_n" in x:
            x["haz"] = HZ.haz_leg(x["acc_n"], x["acc_L"], rho) if x.get("acc_ok") else 1.0
    EI, EJ, PJ = [], [], []
    for t in tr:
        p = t["plan"]
        ei, ej = sim.road_exposure(p, sim.weather(p["site"]))
        EI.append(ei.sum()); EJ.append(ej.sum())
        h = p["depart"].hour
        PJ.append(sim.ASSUME["p_jam"][0] * (1.0 if 7 <= h < 20 else 0.3))
    EI, EJ = np.array(EI), np.array(EJ)
    t_inc = sim.ASSUME["p_incident"][0]; t_jam = float(np.mean(PJ))
    lam_i = brentq(lambda l: np.mean(1 - np.exp(-l * EI)) - t_inc, 1e-9, 10)
    lam_j = brentq(lambda l: np.mean(1 - np.exp(-l * EJ)) - t_jam, 1e-9, 10)
    pi = 1 - np.exp(-lam_i * EI); pj = 1 - np.exp(-lam_j * EJ)
    out = dict(lam_inc=float(lam_i), lam_jam=float(lam_j), target_inc=t_inc, target_jam=t_jam, n_trips=len(EI), rho_acc=rho,
               legs_ok=len(ok_), legs_all=len([x for x in legs if x]),
               haz_q=[float(v) for v in np.quantile([x.get("haz", 1.0) for x in legs if x], [.1, .5, .9, .99])],
               exp_inc_med=float(np.median(EI)), exp_jam_med=float(np.median(EJ)),
               p_inc_q=[float(x) for x in np.quantile(pi, [.1, .5, .9, .99])], p_jam_q=[float(x) for x in np.quantile(pj, [.1, .5, .9, .99])])
    json.dump(out, open(os.path.join(OUT, "calib_road.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out)


if __name__ == "__main__":
    main()
