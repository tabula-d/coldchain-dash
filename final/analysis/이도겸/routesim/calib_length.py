"""v2 운행 길이 보정 (2026-11-30, 사전 등록 변경 11): 시나리오 운행 길이 분포를 위밋 실데이터(운행번호 0~80%)에 맞춘다.

손잡이 두 개(가정이던 값을 실데이터로 정함):
  stops_mult  정차 수 배수(T6 제외 모든 유형의 정차 수 중앙·범위에 곱함) — 후보 0.4·0.55·0.7·0.85·1.0
  long_share  장거리 유형(T3 프랜차이즈·T6 간선) 비중 — 후보 0.02·0.05·0.1·0.2·0.35(원래 가정 0.35)
목적: 시나리오 차량 운행 길이(사건 지연 포함, 실제 출발~기록 끝, 시간)와 실제 운행 길이의 KS 거리 최소. 패턴 검증(P1~P6)에 쓰지 않는 통계다.
격자마다 별도 프로세스(모듈을 읽을 때 값을 정하므로)로 fleet 계획만 만든다(열 시뮬레이션 없음). 개발 난수 0~999.
실행: python -m 이도겸.routesim.calib_length → out/routesim/calib_length.csv · .json
"""
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim.vehicles import OUT, ROOT, split_ids

SM = (0.25, 0.32, 0.4, 0.55, 0.7, 0.85, 1.0)      # 변경 12: 첫 실행의 해가 격자 경계(0.4·0.02)라 아래로 넓힘
LS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35)
HELPER = r'''
import sys, json, pickle, numpy as np
from 이도겸.routesim import fleet as FL, orders as O
import pandas as pd
V = pickle.load(open(sys.argv[1], "rb")); V = V[V.ok == True].reset_index(drop=True)
from 이도겸.routesim import sim
tr = FL.make_fleet(int(sys.argv[2]), seed=int(sys.argv[3]), V=V)
out = []
for t in tr:                                   # 실제 운행 길이(지연·대기 포함, 출발부터 기록 끝까지) — 열 계산 없이 시각만
    ev = sim.sample_events(t["plan"], np.random.default_rng(t["seed"]))
    tl = sim.timeline(t["plan"], ev, sim.weather(t["plan"]["site"]))
    out.append((tl["end"] - tl["origin_off"] - ev.get("late_dep", 0.0)) / 60.0)
print(json.dumps(out))
'''


def real_lengths():
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, _ = split_ids(L.vid.unique())
    g = L[L.vid.isin(np.r_[tr, va])].groupby("vid").t_min
    return ((g.max() - g.min()) / 60.0).to_numpy()


def ks(a, b):
    x = np.sort(np.r_[a, b])
    return float(np.max(np.abs(np.searchsorted(np.sort(a), x, "right") / len(a) - np.searchsorted(np.sort(b), x, "right") / len(b))))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    real = real_lengths()
    veh = os.path.join(OUT, "vehicle_calibrated.pkl")
    rows = []
    jobs = []
    grid = [(sm, ls) for sm in SM for ls in LS]
    done = []
    for i in range(0, len(grid), 16):                      # 한 번에 16개
        jobs = []
        for sm, ls in grid[i:i + 16]:
            env = dict(os.environ, ROUTESIM_LEN_STOPS=str(sm), ROUTESIM_LONG_SHARE=str(ls), PYTHONPATH=ROOT, PYTHONIOENCODING="utf-8")
            jobs.append((sm, ls, subprocess.Popen([sys.executable, "-c", HELPER, veh, "60", "11"], cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)))
        for sm, ls, p in jobs:
            done.append((sm, ls, p.communicate()[0]))
    for sm, ls, out in done:
        sim = np.array(json.loads(out.strip().splitlines()[-1]))
        rows.append(dict(stops_mult=sm, long_share=ls, ks=ks(sim, real), sim_med=float(np.median(sim)), sim_p90=float(np.quantile(sim, .9)),
                         sim_under2=float((sim < 2).mean()), n=len(sim)))
        print(rows[-1], flush=True)
    C = pd.DataFrame(rows).sort_values("ks")
    C.to_csv(os.path.join(OUT, "calib_length.csv"), index=False, encoding="utf-8-sig")
    best = C.iloc[0]
    json.dump(dict(stops_mult=float(best.stops_mult), long_share=float(best.long_share), ks=float(best.ks),
                   real_med=float(np.median(real)), real_p90=float(np.quantile(real, .9)), real_under2=float((real < 2).mean())),
              open(os.path.join(OUT, "calib_length.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("고른 값:", best.to_dict(), "| 실제 중앙", round(float(np.median(real)), 2), "90%", round(float(np.quantile(real, .9)), 2))


if __name__ == "__main__":
    main()
