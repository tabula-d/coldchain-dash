"""경보 체계 실험 공통: 실데이터 읽기, 운행번호 순 나눔, 1안 격자·사건, 인과 특징, 경보 채점 (2026-11-29).

나눔(결정 M): 원본 CSV의 운행번호를 정렬해 앞 60% = 학습, 60~80% = 검증, 80~100% = 봉인.
  봉인 구간은 run.py --sealed 로만 연다(모든 문턱·예산·모델은 학습·검증에서 정한 값을 그대로 쓴다).
긴 이탈 정의·채점 = 이도겸/risk/long_exc.py(1안). 이 파일은 그 함수를 그대로 부르고 바꾸지 않는다.
경보 채점(모든 방식에 똑같이):
  포착   긴 이탈(예냉 제외) 시작 LEAD(10)분 전 ~ 긴 이탈 확정 직전(시작 + D − 1분) 사이에 같은 채널 경보가 있으면 포착
  리드   긴 이탈 확정 시각(시작 + D − 1) − 첫 경보 시각(분). 1안 B의 이득(D − k)과 같은 눈금, 시작 전 경보면 D − 1보다 크다
  ℃·분 덮음  예냉 밖 이탈 사건마다, 그 사건에 경보(시작 10분 전 ~ 사건 끝)가 난 뒤에 쌓인 ℃·분 / 전체 ℃·분 (= 조치로 줄일 수 있었던 몫)
  10시간당 경보  경보 수 / 운행 시간(운행마다 첫~마지막 기록, 실데이터에는 차량 ID가 없어 운행 = 차량) × 10
"""
import os
import pickle
import re

import numpy as np
import pandas as pd

from 이도겸.risk import long_exc as le

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw", "temperature_3months.csv")
PKL = os.path.join(ROOT, "out", "real_raw_L_runs.pkl")          # coldeye.real.data(read_raw·to_long·channel_runs) 결과 캐시
OUT = os.path.join(ROOT, "이도겸", "data", "alarm")
CACHE = os.path.join(OUT, "_cache")
PARTS = ("학습", "검증", "봉인")
PRECOOL_CAP = {"chilled": 30, "frozen": 50}                      # coldeye.real.data.PRECOOL_CAP_MIN 과 같은 값: 이만큼 지나면 예냉이 안 끝나도 감시 시작


def load():
    """(raw, L, R). 캐시가 있으면 읽고, 없으면 원본 CSV에서 coldeye.real.data 함수로 만든다(같은 결과)."""
    if os.path.exists(PKL):
        return pickle.load(open(PKL, "rb"))
    from coldeye.real.data import channel_runs, read_raw, to_long
    raw = read_raw(RAW)
    L = to_long(raw)
    return raw, L, channel_runs(L)


def split_ids(raw, L=None):
    """운행번호 정렬 60/80/100. L을 주면 기록(L)이 있는 운행만으로 나눈다 — h2·routesim과 같은 경계(봉인 전 통일, 사전 등록 변경 5)."""
    ids = np.sort(raw.trip.unique())
    if L is not None:
        ids = ids[np.isin(ids, L.vid.unique())]
    n = len(ids)
    a, b = int(n * .6), int(n * .8)
    return {"학습": ids[:a], "검증": ids[a:b], "봉인": ids[b:]}


def trip_hours(L, ids):
    x = L[L.vid.isin(ids)].groupby("vid").t_min.agg(lambda s: s.max() - s.min()).clip(lower=1.0)
    return float(x.sum() / 60.0)


def le_input(L, ids):
    X = L[L.vid.isin(ids)].rename(columns={"vid": "trip"})
    return X.assign(T=X["T"].where(~X.missing.astype(bool) & ~X.sensor_err.astype(bool)))


def grid_part(L, ids, part):
    """1안 사건 표 E와 격자 G(나눔 하나). _cache에 저장."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"le_{part}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    E, G = le.build(le_input(L, ids))
    G = add_features(G)
    pickle.dump((E, G), open(f, "wb"))
    return E, G


# ---------------------------------------------------------------- 인과 특징(지금까지의 기록만)
def _gstart(key):
    """연속한 같은 키 묶음의 시작 위치(행마다)."""
    new = np.r_[True, key[1:] != key[:-1]]
    return np.maximum.accumulate(np.where(new, np.arange(len(key)), 0))


def _roll_sum(x, w, gs):
    """같은 채널 안에서 지금 포함 w분 합(격자는 1분 간격이라 행 = 분)."""
    cs = np.r_[0.0, np.cumsum(x)]
    i = np.arange(len(x))
    lo = np.maximum(i - w + 1, gs)
    return cs[i + 1] - cs[lo]


def _shift(x, k, gs, fill=np.nan):
    i = np.arange(len(x))
    j = i - k
    return np.where(j >= gs, x[np.clip(j, 0, None)], fill)


FEATS_A = ["T", "m_up", "m_lo", "s5", "s10", "s30", "sd15", "rise10", "elapsed", "n_exc", "since_exc", "out_frac", "out60", "dev60", "frozen"]


def add_features(G):
    G = G.reset_index(drop=True)
    key = (G.trip.to_numpy().astype(np.int64) * 10 + G.ch.to_numpy().astype(np.int64))
    gs = _gstart(key)
    m = G.m.to_numpy(float)
    T = G["T"].to_numpy(float); lo = G.lo.to_numpy(float); hi = G.hi.to_numpy(float)
    obs = G.obs.to_numpy(bool); out = G.out.to_numpy(bool); inr = obs & ~out
    dev = np.where(obs, np.maximum.reduce([lo - np.nan_to_num(T, nan=0), np.zeros(len(T)), np.nan_to_num(T, nan=0) - hi]), 0.0)
    dev = np.where(obs, dev, 0.0)
    G["dev"] = dev
    Tf = pd.Series(T).groupby(key).ffill(limit=15).to_numpy()
    G["Tf"] = Tf
    G["m_up"] = hi - Tf; G["m_lo"] = Tf - lo
    for w in (5, 10, 30):
        G[f"s{w}"] = (Tf - _shift(Tf, w, gs)) / w
    s = pd.Series(Tf)
    d1 = pd.Series(Tf - _shift(Tf, 1, gs))
    G["sd15"] = d1.groupby(key).rolling(15, min_periods=5).std().reset_index(level=0, drop=True).sort_index().to_numpy()
    G["rise10"] = Tf - s.groupby(key).rolling(10, min_periods=3).min().reset_index(level=0, drop=True).sort_index().to_numpy()
    m0 = m[gs]
    G["elapsed"] = m - m0
    prev_out = _shift(out.astype(float), 1, gs, 0.0).astype(bool)
    start = out & ~prev_out
    G["n_exc"] = pd.Series(start.astype(int)).groupby(key).cumsum().to_numpy()
    last_out = pd.Series(np.where(out, m, np.nan)).groupby(key).ffill().to_numpy()
    G["since_exc"] = np.where(np.isfinite(last_out), m - last_out, 999.0)
    cnt = np.arange(len(m)) - gs + 1
    G["out_frac"] = pd.Series(out.astype(int)).groupby(key).cumsum().to_numpy() / cnt
    G["out60"] = _roll_sum(out.astype(float), 60, gs)
    G["dev60"] = _roll_sum(dev, 60, gs)
    G["frozen"] = (G.kind == "frozen").astype(float).to_numpy()
    # 안정 칸(결정 J ②): 직전 60분(지금 분 제외) 범위 밖 기록 5분 이하이고 이탈 시작 1번 이하
    out60p = _shift(G.out60.to_numpy(), 1, gs, 0.0)
    st60p = _shift(_roll_sum(start.astype(float), 60, gs), 1, gs, 0.0)
    G["stable"] = (out60p <= 5) & (st60p <= 1)
    G["xstart"] = start
    # 감시 시작(인과): 범위 안 5분 연속을 처음 채운 분부터, 또는 예냉 상한 시간(냉장 30·냉동 50분)이 지난 뒤
    run5 = _roll_sum(inr.astype(float), 5, gs) >= 5
    done = pd.Series(run5.astype(int)).groupby(key).cummax().to_numpy().astype(bool)
    cap = np.where(G.kind.to_numpy() == "frozen", PRECOOL_CAP["frozen"], PRECOOL_CAP["chilled"])
    G["active"] = done | (G.elapsed.to_numpy() >= cap)
    G["key"] = key
    return G


# ---------------------------------------------------------------- 사건별 전체 구간·℃·분
def event_minutes(E, G):
    """사건마다 격자 행 범위와 ℃·분. E에 열(i0, i1 = G 행 위치, dev 합)을 붙인다."""
    first = G.groupby(["trip", "ch"], sort=False).apply(lambda g: (g.index[0], g.m.iat[0]), include_groups=False)
    f0 = pd.DataFrame(first.tolist(), index=first.index, columns=["i_first", "m_first"])
    X = E.join(f0, on=["trip", "ch"])
    X["i0"] = (X.i_first + X.start_m - X.m_first).astype(int)
    X["i1"] = (X.i_first + X.end_m - X.m_first).astype(int)
    cs = np.r_[0.0, np.cumsum(G.dev.to_numpy())]
    X["cmin"] = cs[X.i1.to_numpy() + 1] - cs[X.i0.to_numpy()]
    return X.drop(columns=["i_first", "m_first"])


# ---------------------------------------------------------------- 경보 채점
def score(alerts, E, G, hours, lead=le.LEAD):
    """alerts: DataFrame(trip, ch, t[격자 분]). 반환 dict(10시간당 경보, 긴 이탈 포착률(냉장·냉동), 리드 중앙, ℃·분 덮음 …)."""
    X = E[~E.precool].copy()
    if "cmin" not in X:
        X = event_minutes(X, G)
    dev = G.dev.to_numpy()
    cs = np.r_[0.0, np.cumsum(dev)]
    al = alerts.groupby(["trip", "ch"]).t.apply(lambda s: np.sort(np.asarray(s, float))).to_dict() if len(alerts) else {}
    cap, ld, covered, rel = [], [], np.zeros(len(X)), set()
    cap2 = []
    for j, r in enumerate(X.itertuples()):
        ts = al.get((r.trip, r.ch))
        if ts is None:
            cap.append(False); ld.append(np.nan); cap2.append(False); continue
        if r.long:
            w = ts[(ts >= r.start_m - lead) & (ts <= r.start_m + r.D - 1)]
            cap.append(len(w) > 0); ld.append(r.start_m + r.D - 1 - w.min() if len(w) else np.nan)
            # 사전 등록 H1 정의(2026-11-29): 시작 10분 전 ~ 시작 뒤 D/2분(냉장 15·냉동 30) 안에 경보
            cap2.append(bool(((ts >= r.start_m - lead) & (ts <= r.start_m + r.D // 2)).any()))
        else:
            cap.append(False); ld.append(np.nan); cap2.append(False)
        w2 = ts[(ts >= r.start_m - lead) & (ts <= r.end_m)]
        if len(w2):
            a = int(max(w2.min(), r.start_m) - r.start_m)
            covered[j] = cs[r.i1 + 1] - cs[min(r.i0 + a, r.i1 + 1)]
    X["cap"] = cap; X["lead"] = ld; X["cov"] = covered; X["cap2"] = cap2
    lg = X[X.long]
    n_al = int(alerts.primary.astype(bool).sum()) if "primary" in alerts else int(len(alerts))   # 변경 9: 차량 단위 알림은 1건으로
    res = dict(경보수=n_al, 경보_10h=10 * n_al / hours, 긴이탈=int(len(lg)),
               포착률=float(lg.cap.mean()) if len(lg) else np.nan,
               포착률_등록=float(lg.cap2.mean()) if len(lg) else np.nan,
               리드_중앙=float(lg.lead.median()) if lg.cap.any() else np.nan,
               평균이득=float(np.where(lg.cap, lg.lead, 0).mean()) if len(lg) else np.nan,
               )
    res["℃분_덮음"] = float(X["cov"].sum() / max(X.cmin.sum(), 1e-9))
    for k, nm in (("chilled", "냉장"), ("frozen", "냉동")):
        x = lg[lg.kind == k]
        res[f"포착률_{nm}"] = float(x.cap.mean()) if len(x) else np.nan
        res[f"리드중앙_{nm}"] = float(x.lead.median()) if x.cap.any() else np.nan
    # 경보 중 긴 이탈과 이어진 비율(그 경보 뒤 LEAD분 안에 시작했거나 경보 시각에 진행 중인 긴 이탈)
    if n_al:
        if "primary" in alerts:
            al = alerts[alerts.primary.astype(bool)].groupby(["trip", "ch"]).t.apply(lambda s: np.sort(np.asarray(s, float))).to_dict()
        Lg = lg.set_index(["trip", "ch"])[["start_m", "end_m"]]
        hit = 0
        for (tr, ch), ts in al.items():
            if (tr, ch) not in Lg.index:
                continue
            ev = Lg.loc[[(tr, ch)]]
            s, e = ev.start_m.to_numpy(), ev.end_m.to_numpy()
            hit += int(sum(((t >= s - lead) & (t <= e)).any() for t in ts))
        res["긴이탈_관련경보_비율"] = hit / n_al
    return res, X
