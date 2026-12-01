"""사건 보정: 문 열림 같은 급상승의 모양을 실데이터 0~60%에 맞춘다 (2026-11-29, 설계 6절 '보정 대 검증 분리').

보정 통계(허용 범위와 무관한 모양 통계 — 검증 패턴 1~6에 쓰지 않음):
  급상승 = 1분 변화 ≥ 0.6 ℃/분이 시작되는 분(cycle_estimate가 문 급상승으로 보는 문턱과 같음)
  폭     = 시작 전 분 값에서 15분 안 최고값까지 오른 양(℃): 중앙값과 90% 분위
  빈도   = 시간당 급상승 수(보고만, 손잡이로 맞추지 않음 — 안 맞으면 유형 구성 문제)
  첫분몫 = 첫 1분 상승 ÷ 폭 (중앙값) — 센서 지연이 정하는 모양(수정 2, 회복 패턴 P4와 다른 통계)
손잡이(가정): door_scale(문 개방 유효 계수 배수) × open_scale(문 연 시간 배수) 격자.
목적: 냉장·냉동 각각 폭 중앙값·90% 분위의 로그 비 제곱합 최소.
실행: python -m 이도겸.routesim.calib_events → out/routesim/calib_events.csv, 고른 값은 calib_events.json
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import fleet as FL
from 이도겸.routesim.vehicles import OUT, ROOT, split_ids

OPEN_GRID = (0.4, 0.55, 0.7, 0.85, 1.0)     # 문 연 시간 배수 후보(1.0 = 국내 실측 문헌값)


def rises(T, with_first=False):
    T = np.asarray(T, float).copy()
    T[~np.isfinite(T) | (np.abs(T) >= 100)] = np.nan
    d1 = np.diff(T)
    on = np.r_[False, d1 >= 0.6]
    start = on & ~np.r_[False, on[:-1]]
    amps, first = [], []
    for i in np.flatnonzero(start):
        if i == 0 or not np.isfinite(T[i - 1]):
            continue
        seg = T[i:i + 15]
        if np.isfinite(seg).any():
            amps.append(np.nanmax(seg) - T[i - 1]); first.append((T[i] - T[i - 1]) / max(amps[-1], 1e-9))
    hours = np.isfinite(T).sum() / 60.0
    return (amps, hours, first) if with_first else (amps, hours)


def real_stats():
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, _, _ = split_ids(L.vid.unique())
    ok = R[R.vid.isin(tr) & R.cls.isin(["clean", "episodic"])][["vid", "ch", "kind"]]
    Lx = L.merge(ok, on=["vid", "ch", "kind"]).sort_values(["vid", "ch", "t_min"])
    Lx = Lx[~Lx.missing.astype(bool)]
    res = {}
    for kind, g0 in Lx.groupby("kind"):
        A, H, F = [], 0.0, []
        for _, g in g0.groupby(["vid", "ch"], sort=False):
            a, h, f = rises(g["T"].to_numpy()[20:], True)          # 예냉 20분 뺌(차량 표본과 같게)
            A += a; H += h; F += f
        A = np.array(A)
        res[kind] = dict(rate_h=len(A) / H, amp_med=float(np.median(A)), amp_p90=float(np.quantile(A, .9)), first_med=float(np.median(F)), n=len(A))
    return res


def sim_stats(out):
    res = {}
    for kind in ("chilled", "frozen"):
        A, H, F = [], 0.0, []
        for o in out:
            if o["kind"] != kind:
                continue
            a, h, f = rises(o["rec"][20:], True); A += a; H += h; F += f
        A = np.array(A)
        res[kind] = dict(rate_h=len(A) / max(H, 1e-9), first_med=float(np.median(F)) if F else np.nan, amp_med=float(np.median(A)) if len(A) else np.nan,
                         amp_p90=float(np.quantile(A, .9)) if len(A) else np.nan, n=len(A))
    return res


def main(veh="vehicle_calibrated.pkl", tag=""):
    sys.stdout.reconfigure(encoding="utf-8")
    V = pickle.load(open(os.path.join(OUT, veh), "rb")); V = V[V.ok == True].reset_index(drop=True)
    real = real_stats()
    print("실데이터 0~60%:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in real.items()}, flush=True)
    trips = FL.make_fleet(70, seed=0, V=V)                 # 개발 난수 0~999 안(사전 등록 0절)
    rows = []
    for ds in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3):   # v2 보정 수정(변경 12): 폭 모양은 문 효과×문 연 시간 곱만 알려 주므로(능선) 문 연 시간마다 맞는 문 효과를 고르고,
        for os_ in OPEN_GRID:                              # 문 연 시간은 calib_habit 에서 학습 구간 이탈 횟수로 고른다. 1.0 = 문헌(박명수 2017) 값
            st = sim_stats(FL.run_fleet(trips, scale={"door_scale": ds, "open_scale": os_}))
            obj = sum(np.log(st[k]["amp_med"] / real[k]["amp_med"]) ** 2 + np.log(st[k]["amp_p90"] / real[k]["amp_p90"]) ** 2 for k in real)
            obj_f = sum(np.log(st[k]["first_med"] / real[k]["first_med"]) ** 2 for k in real)      # 수정 2: 센서 지연 고르기에만 씀
            rows.append(dict(door_scale=ds, open_scale=os_, obj=obj, obj_first=obj_f, obj_all=obj + obj_f, **{f"{k}_{m}": st[k][m] for k in st for m in ("rate_h", "amp_med", "amp_p90", "first_med")}))
            print(rows[-1], flush=True)
    C = pd.DataFrame(rows).sort_values("obj")
    C.to_csv(os.path.join(OUT, f"calib_events{tag}.csv"), index=False, encoding="utf-8-sig")
    best = C.iloc[0]
    ridge = {f"{o:g}": float(C[C.open_scale == o].iloc[0].door_scale) for o in OPEN_GRID}
    json.dump(dict(door_scale=float(best.door_scale), open_scale=float(best.open_scale), obj=float(best.obj), obj_first=float(best.obj_first), ridge=ridge, stage="amp", real=real, n_trips=len(trips)),
              open(os.path.join(OUT, f"calib_events{tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("고른 값:", best.to_dict())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--veh", default="vehicle_calibrated.pkl"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); main(a.veh, a.tag)
