"""회복 시간 표 (2026-11-29, 결정 J⑥ · 사전 등록 H5 '최소 안전 주행 간격' 탐색 표, 정책 P3 벌점).

질문: 문을 X분 연 뒤, 문 닫고 달리면(냉동기 켜짐) 센서 기록이 허용 범위 안으로 돌아오는 데 몇 분이 걸리나.
방법: 보정된 차량(통과한 것) 표본마다 사건 없는 운행에 문 열림 한 번을 넣는다(출발 30분 뒤).
  문 연 시간은 '계획 분'이고, 실제 효과는 사건 보정 손잡이(문 유효 계수 × door_scale, 연 시간 × open_scale)를 sim과 똑같이 쓴다.
  문 여는 동안 냉동기: 끔(기본, 확률 0.65 근거 E) / 켬 둘 다 낸다.
  필요 분 = 문 닫은 뒤 기록이 상한 아래로 돌아와 3분 이어지는 첫 분(넘지 않았으면 0). 120분 안에 못 돌아오면 120 + 표시.
  문 없이도 그 외기에서 상한을 넘는 차량은 '문과 무관하게 못 지킴'으로 따로 세고 필요 분 통계에서 뺀다(냉각 여유 부족, margin 분석과 연결).
출력: out/routesim/recovery_table.csv (칸·외기·문 연 분·냉동기 → 필요 분 중앙·90% 분위·상한 넘은 비율)
실행: python -m 이도겸.routesim.recovery [--n 200]
"""
import argparse
import copy
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import thermal as TH
from 이도겸.routesim.vehicles import OUT

AMB = (10.0, 20.0, 30.0, 35.0)
OPEN = (1, 2, 4, 8, 15, 30)
T0 = 30          # 문 여는 시각(분)
AFTER = 120      # 문 닫은 뒤 지켜보는 시간(분)


def need_minutes(veh, amb, open_min, unit_off, scale, seed):
    box = copy.copy(veh.box)
    box.door_eff = float(np.clip(box.door_eff * scale["door_scale"], 0.01, 1.5))
    eff = open_min * scale["open_scale"]
    total = T0 + eff + AFTER
    drv = TH.quiet_drivers(total, T_amb=amb)
    k0, k1 = int(T0 * 6), int((T0 + eff) * 6)
    if open_min > 0:
        drv.door[k0:k1] = 1.0
    if unit_off:
        drv.unit_on[k0:k1] = 0.0
    Ta, _, on, _ = TH.simulate(box, drv, veh.T_sp, veh.band, T_a0=veh.T_sp, T_c0=veh.T_sp)
    rec, tm = TH.sensor(TH.probe_air(Ta, on, box), 10.0, np.random.default_rng(seed), noise=float(veh.noise), tau=veh.tau)
    close = int(np.ceil(T0 + eff))
    after = rec[close:]
    exceeded = bool((rec[T0:] > veh.hi).any())
    rise = float(np.max(rec[T0:close + 15]) - rec[T0 - 1])          # 기록에 보이는 오른 폭(변경 6 ①: 폭 기준 표)
    if not exceeded:
        return 0.0, False, rise
    ok = after <= veh.hi
    run = np.convolve(ok.astype(int), np.ones(3, int), "valid") == 3
    idx = np.flatnonzero(run)
    return (float(idx[0]) if len(idx) else float(AFTER)), True, rise


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--seed", type=int, default=800)   # 개발 난수 0~999
    a = ap.parse_args(argv)
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    rows, samp = [], []
    for kind in ("chilled", "frozen"):
        Vk = V[V.kind == kind].sample(min(a.n, (V.kind == kind).sum()), random_state=a.seed)
        hold = {amb: [not need_minutes(v, amb, 0, True, scale, a.seed + j)[1] for j, (_, v) in enumerate(Vk.iterrows())] for amb in AMB}
        for amb in AMB:
            for om in OPEN:
                for off in (True, False):
                    res = [need_minutes(v, amb, om, off, scale, a.seed + j) for j, (_, v) in enumerate(Vk.iterrows()) if hold[amb][j]]
                    if not res:
                        continue
                    need = np.array([r[0] for r in res]); exc = np.array([r[1] for r in res])
                    samp += [dict(kind=kind, amb=amb, open_min=om, unit_off=off, need=r[0], exceeded=r[1], rise=r[2]) for r in res]
                    rows.append(dict(kind=kind, amb=amb, open_min=om, unit_off=off, need_min=float(np.median(need)), need_p90=float(np.quantile(need, 0.9)),
                                     need_med_if_exceeded=float(np.median(need[exc])) if exc.any() else 0.0, exceed_share=float(exc.mean()),
                                     not_back_120=float((need >= AFTER).mean()), n=len(need), cannot_hold_share=1 - float(np.mean(hold[amb]))))
                    print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "recovery_table.csv"), index=False, encoding="utf-8-sig")
    print(R[R.unit_off].pivot_table(index=["kind", "open_min"], columns="amb", values="need_p90").to_string())
    S = pd.DataFrame(samp); S.to_csv(os.path.join(OUT, "recovery_samples.csv"), index=False, encoding="utf-8-sig")
    X = S[S.exceeded].copy()
    X["폭"] = pd.cut(X.rise, [0, 1, 2, 3, 5, 8, 99], labels=["~1", "1~2", "2~3", "3~5", "5~8", "8~"], right=False)
    TR = X.groupby(["kind", "amb", "폭"], observed=True).need.agg(중앙="median", p90=lambda v: v.quantile(.9), n="size").reset_index()
    TR.to_csv(os.path.join(OUT, "recovery_table_rise.csv"), index=False, encoding="utf-8-sig")       # 폭 기준 표(상한을 넘은 경우만)
    print(TR.pivot_table(index=["kind", "폭"], columns="amb", values="p90", observed=True).round(0).to_string())


if __name__ == "__main__":
    main()
