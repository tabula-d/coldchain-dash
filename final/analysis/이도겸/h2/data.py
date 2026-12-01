"""H2 데이터: 실데이터·가상데이터를 같은 정의의 1분 격자 입력과 will_out_30 정답으로 바꾼다.

정답: 이도겸/synth/labels.py 의 minute_labels(실 = from_real, 가상 = v2.7 minute_labels.csv). 기록값 기준.
입력(1분 격자, 운행·채널별, 모두 그 시각까지의 값 = 인과적):
  0 상한까지 여유/5  1 하한까지 여유/5  2 1분 변화(±3 자름)  3 범위 밖 여부  4 빈 값 표시(그 분에 유효 기록 없음)
  5 칸 종류(냉동=1)  6 앞쪽 빈칸 표시(운행 시작 전 패딩 = 1)
  온도는 앞 값으로 최대 15분까지만 채운다(그 이상 비면 여유·변화 = 0, 빈 값 표시 = 1).
정답 위치: 기록이 있는 분 중 will_out_30 이 정의된 분(지금 범위 안). 같은 분에 기록이 둘 이상이면 마지막 기록.

나누기: 실데이터 운행번호(L.vid)를 정렬해 0~60% 학습, 60~80% 검증, 80~100% 봉인.
봉인 구간은 build_real("봉인") 으로만 만들고, run.py 의 --sealed 에서만 부른다.
"""
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.synth.labels import from_real

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKL = os.path.join(ROOT, "out", "real_raw_L_runs.pkl")
SYN = os.path.join(ROOT, "out", "v27_splits")
CACHE = os.path.join(ROOT, "이도겸", "data", "h2", "_cache")
FFILL_MAX = 15          # 앞 값 채우기 한도(분)
C_IN = 7                # 입력 채널 수(패딩 표시 포함)


def split_ids(L):
    """운행번호 정렬 → 학습 0~60%, 검증 60~80%, 봉인 80~100%."""
    ids = np.sort(L.vid.unique()); n = len(ids)
    a, b = int(n * .6), int(n * .8)
    return {"학습": ids[:a], "검증": ids[a:b], "봉인": ids[b:]}


def to_grid(D):
    """분 단위 정답 표 D(trip, ch, kind, t_min, T, lower, upper, will_out_30) → 격자 묶음(dict).

    반환 키: X (격자 행 × 6 입력, 패딩 전), gstart(격자 행마다 그룹 시작 위치), new(그룹 첫 행),
             lab_pos(정답 행의 격자 위치), y(정답), trip(정답 행의 운행번호)
    """
    D = D[["trip", "ch", "kind", "t_min", "T", "lower", "upper", "will_out_30"]].copy()
    D = D.sort_values(["trip", "ch", "t_min"], kind="stable").reset_index(drop=True)
    key = D.trip.to_numpy(np.int64) * 10 + D.ch.to_numpy(np.int64)
    # 그룹 안 분 번호(첫 기록 = 0)
    first_t = pd.Series(D.t_min.to_numpy()).groupby(key).transform("min").to_numpy()
    mi = np.floor(D.t_min.to_numpy() - first_t + 1e-6).astype(np.int64)
    D["key"], D["mi"] = key, mi
    D = D.drop_duplicates(["key", "mi"], keep="last").reset_index(drop=True)   # 같은 분 = 마지막 기록
    key, mi = D.key.to_numpy(), D.mi.to_numpy()
    # 그룹별 격자 길이와 시작 위치
    gk, gfirst = np.unique(key, return_index=True)
    glen = D.groupby("key", sort=True).mi.max().to_numpy() + 1
    goff = np.r_[0, np.cumsum(glen)[:-1]]
    gidx = np.searchsorted(gk, key)
    pos = goff[gidx] + mi
    N = int(glen.sum())
    grp = np.repeat(np.arange(len(gk)), glen)
    T = np.full(N, np.nan); lo = np.full(N, np.nan); up = np.full(N, np.nan)
    Tv = D["T"].to_numpy(float); Tv = np.where(np.abs(Tv) < 100, Tv, np.nan)       # labels.py 와 같은 이상값 처리
    T[pos] = Tv; lo[pos] = D.lower.to_numpy(float); up[pos] = D.upper.to_numpy(float)
    frozen = np.repeat((D.kind.to_numpy()[gfirst] == "frozen").astype(np.float32), glen)
    s = lambda a: pd.Series(a).groupby(grp)
    Tf = s(T).ffill(limit=FFILL_MAX).to_numpy()
    lo = s(lo).ffill().to_numpy(); up = s(up).ffill().to_numpy()       # 허용 범위는 지난 값 유지(인과적)
    new = np.zeros(N, bool); new[goff] = True
    prev = np.r_[np.nan, Tf[:-1]]; prev[new] = np.nan
    d1 = np.clip(np.nan_to_num(Tf - prev), -3, 3)
    m_up = np.nan_to_num((up - Tf) / 5.0); m_lo = np.nan_to_num((Tf - lo) / 5.0)
    out = np.isfinite(Tf) & ((Tf > up) | (Tf < lo))
    miss = ~np.isfinite(T)
    X = np.clip(np.stack([m_up, m_lo, d1, out, miss, frozen], 1), -20, 20).astype(np.float32)
    y = D.will_out_30.to_numpy(float)
    ok = np.isfinite(y)
    return dict(X=X, new=new, lab_pos=pos[ok], y=y[ok].astype(np.float32), trip=D.trip.to_numpy()[ok],
                n_groups=len(gk))


def _cached(name, fn):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, name + ".pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    G = fn()
    pickle.dump(G, open(f, "wb"), protocol=4)
    return G


def _load_L():
    return pickle.load(open(PKL, "rb"))[1]


def build_real(part):
    """part ∈ {'학습','검증','봉인'}. 봉인은 캐시하지 않는다(한 번만 연다)."""
    def make():
        L = _load_L()
        ids = split_ids(L)[part]
        return to_grid(from_real(L[L.vid.isin(ids)]))
    if part == "봉인":
        return make()
    return _cached(f"real_{part}", make)


def build_synth(split):
    """split ∈ {'train','val'} — v2.7 real-rate minute_labels.csv."""
    def make():
        D = pd.read_csv(os.path.join(SYN, split, "real-rate", "minute_labels.csv"),
                        usecols=["trip", "ch", "kind", "t_min", "T", "lower", "upper", "will_out_30"])
        return to_grid(D)
    return _cached(f"synth_{split}", make)
