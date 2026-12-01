"""실행: SYNTH_WORK=<작업 폴더> python 이도겸/synth/real_signatures.py [가상 폴더 이름 ...]
실데이터로 잴 수 있는 지표의 상한·값(학습 구간). 같은 규칙을 가상(v2.7 real-rate)에도 돌려 비교한다.
A 냉각 상실: 운행 중간(시작 40분 뒤~끝 30분 전)에 범위 밖으로 나가 끝까지 안 돌아오고 출발 수준보다 3℃(냉동 5℃) 높음
  운행 끝 상승: 마지막 30분 안에 나가 끝까지(하역·운행 종료 처리 추정)
B 정지 뒤 회복: 서서히 시작(첫 2분 0.5℃ 미만)해 10~90분 동안 2℃(냉동 3℃) 넘게 오르고, 그 뒤 30분 안에 절반 넘게 다시 내려옴
  (정차 중 냉동기 끔·성능 저하 회복·긴 하역의 공통 흔적 → '정차 중 끔' 빈도의 상한)
C 칸막이 과냉: 냉장 채널의 하한 밖 기록 비율, 두 칸 차량 대 한 칸 차량
"""
import sys, pickle, numpy as np, pandas as pd
from 이도겸.synth import realism as rz
import os
S = os.environ.get("SYNTH_WORK", ".")   # real_raw_L_runs.pkl은 S/out/, 가상 폴더는 S/out/iter/<이름>/


def per_channel(t, y, lo, up, kind):
    thr = 3.0 if kind == "chilled" else 5.0
    r = dict(hours=(t[-1] - t[0]) / 60, lost_mid=False, lost_end=False, rec=0, low_frac=float(np.mean(y < lo)))
    if len(y) < 90 or t[-1] < 90:
        return r
    b = (t >= 10) & (t < 40)
    base = float(np.median(y[b])) if b.any() else y[0]
    if base <= up:
        inside = np.flatnonzero(y <= up)
        last_in = t[inside[-1]] if len(inside) else t[0]
        if t[-1] - last_in >= 5 and y[-5:].mean() - base >= thr:
            r["lost_mid"] = bool(40 <= last_in <= t[-1] - 30)
            r["lost_end"] = bool(last_in > t[-1] - 30)
    thr2 = 2.0 if kind == "chilled" else 3.0
    i, n = 0, len(y)
    while i < n - 12:
        if y[min(i + 2, n - 1)] - y[i] >= 0.5:
            i += 1; continue
        w = np.flatnonzero((t > t[i] + 10) & (t <= t[i] + 90))
        if not len(w):
            break
        k = w[np.argmax(y[w])]
        rise = y[k] - y[i]
        if rise >= thr2 and np.all(np.diff(y[i:k + 1]) > -0.6):
            a = np.flatnonzero((t > t[k]) & (t <= t[k] + 30) & (y <= y[i] + 0.5 * rise))
            if len(a):
                r["rec"] += 1; i = a[0]; continue
            i = k
        i += 1
    return r


def run_long(G, tcol, Tcol, key):
    rows = []
    for k, g in G.sort_values(list(key) + [tcol]).groupby(list(key), sort=False):
        t = g[tcol].to_numpy(float); y = g[Tcol].to_numpy(float); ok = np.isfinite(y) & (np.abs(y) < 100)
        if ok.sum() < 30:
            continue
        r = per_channel(t[ok], y[ok], float(g.lo.iat[0]), float(g.hi.iat[0]), g.kind.iat[0])
        rows.append(dict(trip=k[0], ch=k[1], kind=g.kind.iat[0], **r))
    return pd.DataFrame(rows)


def summ(D, two, name):
    D = D.assign(two=D.trip.map(two).fillna(False))
    out = D.groupby("kind").agg(채널운행=("trip", "size"), 중간냉각상실=("lost_mid", "mean"), 끝상승=("lost_end", "mean"),
                                회복형상승_시간당=("rec", "sum"), 시간=("hours", "sum"))
    out["회복형상승_시간당"] = out["회복형상승_시간당"] / out["시간"]
    lowc = D[D.kind == "chilled"].groupby("two").low_frac.mean()
    print(f"[{name}]\n", out.drop(columns="시간").round(4).to_string(), "\n  냉장 하한 밖 기록 비율: 한 칸", round(lowc.get(False, np.nan), 4),
          "두 칸", round(lowc.get(True, np.nan), 4), flush=True)


raw, L, runs = pickle.load(open(S + r"\out\real_raw_L_runs.pkl", "rb"))
rd = raw.rename(columns={"dur_s": "dur", "t_s": "el", "label1": "u1", "T1": "t1", "lower1": "lo1", "upper1": "hi1",
                         "label2": "u2", "T2": "t2", "lower2": "lo2", "upper2": "hi2"})[rz.COLS]
ids = np.sort(rd.trip.unique()); c6 = ids[int(len(ids) * .6)]
for name, X in (("실데이터 학습 구간", rz.long(rd[rd.trip < c6])),) + tuple((d, rz.long(rz.read(S + rf"\out\iter\{d}\synthetic_trips.csv"))) for d in sys.argv[1:]):
    X = X.copy(); X["kind"] = X.usage.map(rz.KIND); X["t_min"] = X.el / 60
    two = X.groupby("trip").kind.nunique().eq(2)
    summ(run_long(X, "t_min", "t", ("trip", "ch")), two, name)
