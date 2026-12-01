"""실측 차량(칸) 특성 표본 — 경로·배차 시뮬레이터의 차량을 실데이터에서 가져온다 (2026-11-29, 설계 3절).

실데이터 학습 구간(운행번호 정렬 0~60%)의 '이탈 없음·가끔 이탈' 채널 운행마다:
  d     켜짐 비율(= 부하/능력),  r  꺼짐 상승 속도 ℃/분(= 부하/열용량)   ← synth.generate.cycle_estimate(검증된 톱니 구간 추정)
  amp   톱니 폭(℃): 예냉 뒤 30분 창마다 (90% 분위 − 10% 분위)의 중앙값 → 켜짐/꺼짐 온도조절 폭
  T_med 운영 중앙 온도(설정점 대리), lo·hi 허용 범위, noise 1분 차분의 MAD(센서 흔들림 크기)
봉인(80~100%)과 검증(60~80%) 운행은 쓰지 않는다.
실행: python -m 이도겸.routesim.vehicles   → out/routesim/vehicle_pool.csv
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.synth.generate import cycle_estimate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "out", "routesim")
POOL = os.path.join(OUT, "vehicle_pool.csv")


def split_ids(ids):
    ids = np.sort(np.asarray(ids)); n = len(ids)
    return ids[: int(n * .6)], ids[int(n * .6): int(n * .8)], ids[int(n * .8):]


def tooth_amp(T, win=30):
    vals = []
    for s in range(0, len(T) - win, win):
        w = T[s:s + win]
        w = w[np.isfinite(w)]
        if len(w) >= win * 0.8:
            vals.append(np.quantile(w, .9) - np.quantile(w, .1))
    return float(np.median(vals)) if vals else np.nan


def quiet_median(T, rise=0.6, after=15):
    """보완 1(설계 6-2): 문 급상승(≥0.6 ℃/분) 시작 1분 전 ~ 15분 뒤를 뺀 중앙 온도 = 설정점 대리.
    운행 전체 중앙값은 문 열림으로 오른 온도가 섞여 있어, 시뮬레이터가 문을 또 얹으면 문 효과가 두 번 들어간다."""
    T = np.asarray(T, float)
    d1 = np.r_[0.0, np.diff(T)]
    on = d1 >= rise
    st = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    keep = np.ones(len(T), bool)
    for i in st:
        keep[max(i - 1, 0):i + after] = False
    return float(np.median(T[keep])) if keep.sum() >= 30 else float(np.median(T))


def build_pool(skip_min=20):
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, _, _ = split_ids(L.vid.unique())
    ok = R[R.vid.isin(tr) & R.cls.isin(["clean", "episodic"])][["vid", "ch", "cls", "kind", "lower", "upper", "T_med"]]
    keys = {(int(a), int(b)): r for a, b, r in zip(ok.vid, ok.ch, ok.itertuples())}
    Lx = L[L.vid.isin(ok.vid.unique()) & L["T"].notna() & (L["T"].abs() < 100) & ~L.missing.astype(bool)]
    rows = []
    for (v, ch), g in Lx.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False):
        r = keys.get((int(v), int(ch)))
        if r is None:
            continue
        T = g["T"].to_numpy(float)[skip_min:]
        if len(T) < 50:
            continue
        val = cycle_estimate(T)
        if val is None:
            continue
        d1 = np.diff(T)
        rows.append(dict(vid=int(v), ch=int(ch), cls=r.cls, kind=r.kind, lo=r.lower, hi=r.upper, T_med=quiet_median(T), T_med_run=r.T_med,
                         d=val[0], r=val[1], amp=tooth_amp(T), noise=float(np.median(np.abs(d1 - np.median(d1)))),
                         dur_min=float(g.t_min.max() - g.t_min.min())))
    P = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    P.to_csv(POOL, index=False, encoding="utf-8-sig")
    return P


def load_pool():
    return pd.read_csv(POOL, encoding="utf-8-sig") if os.path.exists(POOL) else build_pool()


def sample(pool, kind, rng, clean_only=True):
    p = pool[(pool.kind == kind) & ((pool.cls == "clean") | (not clean_only))]
    return p.iloc[int(rng.integers(len(p)))]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    P = build_pool()
    print(len(P), "채널 운행")
    print(P.groupby(["kind", "cls"])[["d", "r", "amp", "noise", "T_med"]].median().round(3).to_string())
    print(P.groupby("kind")[["d", "r", "amp"]].quantile([.1, .9]).round(3).to_string())


# ---- 변경 19(v4): 급식(T2) 냉장 차량 배정 — 급식 설정 상한의 이중 반영(모순) 고침 ----
T2POOL = os.path.join(OUT, "calib_t2pool.json")
_POOLS = {}


def _t2_pools(V):
    """(급식 묶음, 나머지 묶음). 급식 묶음 = 냉장 차량 중 설정 0℃ 초과에서 가장 낮은 쪽부터 s 몫(s = 패턴용 운행 혼합의 냉장 차량 중 T2 몫,
    calib_t2pool.json). 다른 유형은 나머지에서 고르게 뽑아 전체 분포가 차량 표본과 같다."""
    C = V[V.kind == "chilled"]
    key = (len(V), len(C), round(float(C.T_sp.sum()), 6))
    if key not in _POOLS:
        if not os.path.exists(T2POOL):
            raise RuntimeError("calib_t2pool.json 없음 — python -m 이도겸.routesim.calib_t2pool 먼저(변경 19)")
        s = json.load(open(T2POOL, encoding="utf-8"))["s"]
        pos = C[C.T_sp > 0].sort_values("T_sp", kind="stable")     # 감사 A-33: 3.9℃ 동률 차량은 원래 순서(안정 정렬)로 묶음에 나뉜다 — 재현은 같음
        idx = pos.index[: int(round(s * len(C)))]
        _POOLS[key] = (C.loc[idx], C.drop(idx))
    return _POOLS[key]


_QPOOLS = {}


def _q_pools(V, q):
    """변경 20 배정 민감도: 급식 묶음 = 냉장 중 설정 0℃ 초과 하위 q 몫(q ≥ 1이면 냉장 전체). 다른 유형은 묶음 차량에 무게 1 − s/q,
    나머지 1로 뽑아 전체 분포 = 차량 표본(급식 몫 s). → (묶음, 냉장 전체, 다른 유형 무게)"""
    C = V[V.kind == "chilled"]
    key = (len(V), len(C), round(float(C.T_sp.sum()), 6), q)
    if key not in _QPOOLS:
        s = json.load(open(T2POOL, encoding="utf-8"))["s"]
        if q < s:
            raise ValueError("ROUTESIM_T2POOL_Q 는 s 이상")
        pos = C[C.T_sp > 0].sort_values("T_sp", kind="stable")     # 감사 A-33: 3.9℃ 동률 차량은 원래 순서(안정 정렬)로 묶음에 나뉜다 — 재현은 같음
        idx = C.index if q >= 1 else pos.index[: int(round(q * len(C)))]
        w = np.where(C.index.isin(idx), 1.0 - s / q, 1.0)
        _QPOOLS[key] = (C.loc[idx], C, w / w.sum())
    return _QPOOLS[key]


def draw_vehicle(V, kind, t, rng):
    """운행 하나에 쓸 차량 한 대(난수 한 번). 냉동은 전체에서, 냉장은 T2면 급식 묶음·아니면 나머지 묶음에서.
    ROUTESIM_T2POOL_Q 가 있으면 변경 20 배정 민감도 경로(기본 경로와 난수 쓰임이 다름 — 민감도 비교 전용)."""
    if kind != "chilled":
        Vk = V[V.kind == kind]
        return Vk.iloc[int(rng.integers(len(Vk)))]
    qv = os.environ.get("ROUTESIM_T2POOL_Q")
    if qv:
        P, C, w = _q_pools(V, float(qv))
        return P.iloc[int(rng.integers(len(P)))] if t == "T2" else C.iloc[int(rng.choice(len(C), p=w))]
    P, Q = _t2_pools(V)
    X = P if t == "T2" else Q
    return X.iloc[int(rng.integers(len(X)))]
