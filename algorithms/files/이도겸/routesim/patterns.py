"""패턴 검증 (2026-11-29, 설계 6절 · 사전 등록 H3 전제).

보정에 쓰지 않은 실데이터 패턴을 시뮬레이터가 재현하는지 본다. 비교 대상은 '이탈 없음·가끔 이탈' 칸 운행(차량 표본과 같은 칸).
실데이터 기준은 검증 구간(운행번호 60~80%), 참고로 학습 구간(0~60%)도 낸다. 운행 단위 부트스트랩 95% 구간.
통과: 시뮬레이터 값이 검증 구간 95% 구간 안, 또는 비율이 ±30% 안.
  P1 운행 길이별 '긴 이탈이 있는 칸' 비율의 기울기: (4~6 h 비율) ÷ (2~3 h 비율)
  P2 칸 100시간당 긴 이탈·짧은 이탈(1안 정의, 예냉 제외, 길이 모름 제외)
  P3 냉장 짧은 이탈 중 하한 아래 비율
  P4 급상승(≥0.6 ℃/분) 뒤 절반 회복 시간 중앙값(분)
  P5 냉장 출발 30분의 시간당 새 이탈 ÷ 그 뒤 시간당 새 이탈
  P6 운행 중 이탈 구간 손실(℃·분) 상위 10% 몫
  P7 냉장 칸 중 기록이 한 번이라도 −0.3℃(엽채 동결점, 손실 경로 D) 아래로 내려간 칸 비율 — 사전 등록 변경 18(봉인 열기 전, 사후)에서 추가.
     정의는 대시보드 동결 점검(dash/server.py cold_stats)과 같게 기록 전체(예냉 포함)의 최저값으로 본다.
실행: python -m 이도겸.routesim.patterns [--days 150] → out/routesim/patterns.csv
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.risk import long_exc as le
from 이도겸.routesim import fleet as FL
from 이도겸.routesim.calib_events import rises
from 이도겸.routesim.vehicles import OUT, ROOT, split_ids

FREEZE_C = -0.3      # 엽채 동결점(loss/evidence_model.py 경로 D, dash/server.py FREEZE_C 와 같음)


def channel_metrics(rec, lo, hi):
    """한 채널 기록(1분) → 패턴 계산용 값."""
    rec = np.asarray(rec, float).copy(); rec[np.abs(rec) >= 100] = np.nan
    m = np.arange(len(rec))
    ev, info = le.channel(m, rec, lo, hi)
    E = [x for x in ev if not x["precool"]]
    hours = np.isfinite(rec).sum() / 60.0
    n_long = sum(x["long"] for x in E)
    shorts = [x for x in E if not x["long"] and not x["censored"]]
    below = sum(not x["dir_hi"] for x in shorts)
    # 새 이탈 시작(예냉 밖): 출발 30분 안 / 그 뒤
    st = np.array([x["s"] for x in E])
    early = int((st < 30).sum()); later = int((st >= 30).sum())
    # 운행 중 이탈 구간 손실(앞뒤에 범위 안 측정이 있는 구간)
    dev = np.where(np.isfinite(rec), np.maximum.reduce([lo - rec, np.zeros_like(rec), rec - hi]), 0.0)
    inr = np.isfinite(rec) & (rec >= lo) & (rec <= hi)
    first_in = np.argmax(inr) if inr.any() else len(rec); last_in = len(rec) - 1 - np.argmax(inr[::-1]) if inr.any() else -1
    seg_loss = [float(dev[x["s"]:x["e"] + 1].sum()) for x in ev if x["s"] > first_in and x["e"] < last_in]
    # 급상승 뒤 절반 회복
    rec_f = pd.Series(rec).ffill().to_numpy()
    halves = []
    d1 = np.diff(rec_f); on = np.r_[False, d1 >= 0.6]; sstart = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    for i in sstart:
        if i < 1:
            continue
        base = rec_f[i - 1]; seg = rec_f[i:i + 15]
        if not len(seg):
            continue
        pk = int(np.argmax(seg)); peak = seg[pk]
        if peak - base < 1.0:
            continue
        after = rec_f[i + pk:i + pk + 60]
        k = np.flatnonzero(after <= base + (peak - base) / 2)
        if len(k):
            halves.append(float(k[0]))
    below03 = bool(np.isfinite(rec).any() and np.nanmin(rec) < FREEZE_C)
    return dict(hours=hours, dur_h=len(rec) / 60.0, below03=below03, n_long=n_long, n_short=len(shorts), short_below=below,
                early=early, later=later, early_h=min(len(rec), 30) / 60.0, later_h=max(len(rec) - 30, 0) / 60.0,
                seg_loss=seg_loss, halves=halves)


def summarize(M, kind):
    """채널 지표 목록 → 패턴 값."""
    X = [m for m in M if m["kind"] == kind]
    if not X:
        return {}
    dur = np.array([m["dur_h"] for m in X]); has = np.array([m["n_long"] > 0 for m in X])
    b23, b46 = (dur >= 2) & (dur < 3), (dur >= 4) & (dur < 6)
    H = sum(m["hours"] for m in X)
    shorts = sum(m["n_short"] for m in X); below = sum(m["short_below"] for m in X)
    seg = np.sort(np.concatenate([np.array(m["seg_loss"]) for m in X if m["seg_loss"]] or [np.zeros(1)]))[::-1]
    top = seg[: max(int(len(seg) * 0.1), 1)].sum() / max(seg.sum(), 1e-9)
    halves = np.concatenate([np.array(m["halves"]) for m in X if m["halves"]] or [np.array([np.nan])])
    early = sum(m["early"] for m in X) / max(sum(m["early_h"] for m in X), 1e-9)
    later = sum(m["later"] for m in X) / max(sum(m["later_h"] for m in X), 1e-9)
    return dict(P1_slope=(has[b46].mean() / max(has[b23].mean(), 1e-9)) if b46.any() and b23.any() else np.nan,
                P2_long_100h=100 * sum(m["n_long"] for m in X) / H, P2_short_100h=100 * shorts / H,
                P3_below=below / max(shorts, 1), P4_half_min=float(np.nanmedian(halves)),
                P5_early_ratio=early / max(later, 1e-9), P6_top10=top, P7_freeze03=float(np.mean([m["below03"] for m in X])), n_ch=len(X))


def real_metrics(part):
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, se = split_ids(L.vid.unique())          # 봉인 구간은 --sealed 로만(사전 등록 변경 4: 최종 패턴 판정, 한 번)
    ids = {"학습": tr, "검증": va, "봉인": se}[part]
    ok = R[R.vid.isin(ids) & R.cls.isin(["clean", "episodic"])][["vid", "ch", "kind", "lower", "upper"]]
    Lx = L.merge(ok[["vid", "ch", "kind"]], on=["vid", "ch", "kind"]).sort_values(["vid", "ch", "t_min"])
    lim = ok.set_index(["vid", "ch"])
    M = []
    for (v, ch), g in Lx.groupby(["vid", "ch"], sort=False):
        t = np.round(g.t_min.to_numpy()).astype(int); T = g["T"].where(~g.missing.astype(bool)).to_numpy(float)
        grid = np.full(t.max() - t.min() + 1, np.nan); grid[t - t.min()] = T
        r = lim.loc[(v, ch)]
        M.append(dict(kind=g.kind.iat[0], trip=int(v), **channel_metrics(grid, r.lower, r.upper)))
    return M


def boot_ci(M, kind, key, n=2000, seed=0):                       # 감사 5-23: 4절과 같게 2,000회(봉인 열기 전 고침, 전에는 300)
    rng = np.random.default_rng(seed)
    X = [m for m in M if m["kind"] == kind]
    trips = np.array(sorted({m["trip"] for m in X})); by = {}
    for m in X:
        by.setdefault(m["trip"], []).append(m)
    vals = []
    for _ in range(n):
        pick = rng.choice(trips, len(trips), replace=True)
        vals.append(summarize([m for t in pick for m in by[t]], kind).get(key, np.nan))
    return np.nanquantile(vals, [0.025, 0.975])


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=150); ap.add_argument("--seed", type=int, default=500); ap.add_argument("--tag", default="")
    ap.add_argument("--sealed", action="store_true", help="봉인 구간(80~100%)으로 판정 — 코드 커밋 뒤 한 번만")
    a = ap.parse_args(argv)
    if a.sealed and not os.path.exists(os.path.join(ROOT, "이도겸", "data", "봉인_열기기록.json")):   # 감사 5-24: 봉인 구간은 open_sealed 로만
        raise SystemExit("봉인 열기 기록이 없다 — 봉인 구간은 python -m 이도겸.open_sealed 로만 연다")
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    trips = FL.make_fleet(a.days, seed=a.seed, V=V)
    out = FL.run_fleet(trips, scale=scale)
    Ms = [dict(kind=o["kind"], trip=i, **channel_metrics(o["rec"], o["lo"], o["hi"])) for i, o in enumerate(out)]
    Mv, Mt = real_metrics("봉인" if a.sealed else "검증"), real_metrics("학습")
    judge = "봉인" if a.sealed else "검증"
    rows = []
    for kind in ("chilled", "frozen"):
        s, v, t = summarize(Ms, kind), summarize(Mv, kind), summarize(Mt, kind)
        for key in [k for k in s if k.startswith("P")]:
            if kind == "frozen" and key in ("P3_below", "P5_early_ratio", "P7_freeze03"):
                continue                                       # 냉장 패턴
            lo_, hi_ = boot_ci(Mv, kind, key)
            slo, shi = boot_ci(Ms, kind, key, n=200)                 # 시뮬레이터 값의 흔들림(마지막 확인용, 판정에는 안 씀)
            ok = (lo_ <= s[key] <= hi_) or (abs(s[key] / v[key] - 1) <= 0.30 if v[key] else False)
            rows.append(dict(칸=kind, 패턴=key, 시뮬레이터=s[key], 판정구간=judge, 실데이터_판정=v[key], 판정_95구간_하=lo_, 판정_95구간_상=hi_, 실데이터_학습=t[key], 시뮬_95구간_하=slo, 시뮬_95구간_상=shi, 통과=bool(ok)))
    P = pd.DataFrame(rows)
    P.to_csv(os.path.join(OUT, f"patterns{a.tag}.csv"), index=False, encoding="utf-8-sig")
    print(P.round(3).to_string(index=False))
    print("시뮬레이터 운행", len(out), "| 손잡이", scale)


if __name__ == "__main__":
    main()
