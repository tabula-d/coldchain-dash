"""사건 단위 사실감 — 가상 사건의 온도 모양이 실데이터에 '있는 모양'인가 (2026-11-28, v2.7).

운행 전체 단위의 판별 AUC는 사건이 드문 데이터에서 사건 모양의 문제를 가린다. 그래서 사건 구간만 떼어 본다.
1) 같은 탐지기를 실데이터(검증 구간, 생성에 안 씀)와 가상데이터에 돌린다: 문 열림 탐지기(짧은 열 유입·지속 상승, 이도겸/door/detect.py)
   + 서서히 시작하는 상승(20분 동안 거의 안 내려가며 1℃(냉동 1.5℃) 이상).
2) 탐지 시작 15분 전 ~ 45분 뒤(61개 1분 점)의 온도를 시작 직전 값 기준으로 뺀 궤적으로 만든다(칸 종류별).
3) 실데이터 궤적을 반으로 나눠 실데이터끼리 가장 가까운 거리의 95% 지점을 문턱으로 정하고,
   가상 궤적 중 가장 가까운 실데이터 궤적까지 거리가 그 문턱 안인 비율 = '범위안'(실데이터끼리는 95%).
   95% 문턱은 느슨해서 거의 모든 유형이 0.9를 넘는다 → 중앙값 문턱의 '가까움'(실데이터끼리 50%)을 함께 본다.
4) 가상 궤적은 시작 시각이 걸친 정답 사건 유형으로 묶는다(배경 이탈·사건 없음 포함).
낮은 유형은 실데이터에 그런 모양이 드물다(만든 사건 모양을 의심). 원인을 모르는 실데이터 전체와 비교하므로 '있다/드물다'만 말한다.
실행: python -m 이도겸.synth.event_coverage --cache <real_raw_L_runs.pkl> --synth <가상 폴더> [<가상 폴더> ...] [--out <csv>]
"""
import argparse
import pickle

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from 이도겸.door.detect import detect
from 이도겸.synth import realism as rz

PRE, POST = 15, 45
PRIORITY = ["failure", "unit_off_stop", "tamper_unit_off", "degradation", "idle_stop", "precool", "overcool", "defrost", "door_open",
            "sensor_drift", "bg_episode"]


def _gradual(t, T, kind):
    thr = 1.5 if kind == "frozen" else 1.0
    out, i, n = [], 0, len(T)
    while i < n - 3:
        j, mx = i, T[i]
        while j + 1 < n and t[j + 1] - t[j] <= 3 and T[j + 1] >= mx - 0.3:
            j += 1; mx = max(mx, T[j])
        if t[j] - t[i] >= 20 and mx - T[i] >= thr:
            out.append(t[i]); i = j + 1
        else:
            i += 1
    return out


def windows(G):
    """G: long(vid, ch, kind, t_min, T). 반환: 궤적 배열, 메타 표."""
    X, M = [], []
    grid = np.arange(-PRE, POST + 1, 1.0)
    for (v, ch), g in G.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False):
        t = g.t_min.to_numpy(float); T = g["T"].to_numpy(float); ok = np.isfinite(T) & (np.abs(T) < 100)
        t, T = t[ok], T[ok]
        if len(T) < 70:
            continue
        kind = g.kind.iat[0]
        ons = [e["onset"] for e in detect(t, T, kind)] + _gradual(t, T, kind)
        ons = sorted(ons); keep = []
        for o in ons:
            if not keep or o - keep[-1] > 5:
                keep.append(o)
        for o in keep:
            w = (t >= o - PRE - 0.5) & (t <= o + POST + 0.5)
            if w.sum() < 0.8 * len(grid) or t[0] > o - PRE or t[-1] < o + POST:
                continue
            y = np.interp(o + grid, t[w], T[w])
            b = np.interp(o - 1, t, T)
            X.append(y - b); M.append(dict(vid=v, ch=ch, kind=kind, onset=o))
    return np.array(X), pd.DataFrame(M)


def label_src(M, E):
    E = E[~E.type.isin(["data_gap", "gap_backfill", "sensor_error"])].copy()
    E["chn"] = pd.to_numeric(E.ch, errors="coerce")
    eg = {k: g for k, g in E.groupby(["trip", "chn"])}
    src = []
    for r in M.itertuples():
        g = eg.get((r.vid, float(r.ch)))
        lab = "사건 없음(배경)"
        if g is not None:
            m = g[(g.onset_min - 10 <= r.onset) & (g.end_min + 5 >= r.onset)]
            if len(m):
                ty = set(m.type)
                lab = next((p for p in PRIORITY if p in ty), m.type.iat[0])
        src.append(lab)
    return src


def coverage(Xr, Mr, Xs, Ms, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for kind in ("chilled", "frozen"):
        r = np.flatnonzero(Mr.kind.values == kind)
        if len(r) < 40:
            continue
        r = rng.permutation(r); a, b = r[: len(r) // 2], r[len(r) // 2:]
        nn = NearestNeighbors(n_neighbors=1).fit(Xr[b])
        dr = nn.kneighbors(Xr[a])[0][:, 0]
        thr, thr50 = float(np.quantile(dr, 0.95)), float(np.quantile(dr, 0.50))
        rows.append(dict(kind=kind, 묶음="실데이터(나머지 절반)", 궤적=len(a), 범위안=0.95, 가까움=0.50,
                         상승중앙_30분=round(float(np.median(Xr[a][:, PRE + 30])), 2)))
        s = Ms.kind.values == kind
        d = nn.kneighbors(Xs[s])[0][:, 0] if s.any() else np.array([])
        for src, idx in Ms[s].groupby("src").groups.items():
            pos = np.flatnonzero(Ms.index[s].isin(idx))
            if len(pos) >= 10:
                rows.append(dict(kind=kind, 묶음=src, 궤적=len(pos), 범위안=round(float(np.mean(d[pos] <= thr)), 3),
                                 가까움=round(float(np.mean(d[pos] <= thr50)), 3),
                                 상승중앙_30분=round(float(np.median(Xs[s][pos][:, PRE + 30])), 2)))
    return pd.DataFrame(rows)


def main(argv=None):
    from 이도겸.sealguard import require_open; require_open("synth/event_coverage.py")   # 사전 등록 변경 25
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--synth", nargs="+", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    raw, L, runs = pickle.load(open(a.cache, "rb"))
    ids = np.sort(L.vid.unique()); c6, c8 = ids[int(len(ids) * .6)], ids[int(len(ids) * .8)]
    Lv = L[(L.vid >= c6) & (L.vid < c8) & ~L.missing.astype(bool)][["vid", "ch", "kind", "t_min", "T"]]
    Xr, Mr = windows(Lv)
    outs = []
    for d in a.synth:
        X = rz.long(rz.read(f"{d}/synthetic_trips.csv")); X["kind"] = X.usage.map(rz.KIND); X["t_min"] = X.el / 60
        X = X.rename(columns={"trip": "vid", "t": "T"})[["vid", "ch", "kind", "t_min", "T"]]
        Xs, Ms = windows(X)
        Ms["src"] = label_src(Ms, pd.read_csv(f"{d}/events.csv"))
        c = coverage(Xr, Mr, Xs, Ms); c.insert(0, "가상", d.replace("\\", "/").rstrip("/").split("/")[-1])
        outs.append(c)
        print(c.to_string(index=False), flush=True)
    if a.out:
        pd.concat(outs).to_csv(a.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
