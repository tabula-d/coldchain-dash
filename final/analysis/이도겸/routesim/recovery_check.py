"""회복 시간: '온도가 오른 폭(℃)' 기준 표 + 실데이터 직접 비교 (2026-11-30, 사전 등록 변경 6 ①②).

왜: 시뮬레이터에서 문 계수와 문 연 시간은 곱만 정해진다(설계 6-2). '문 X분'은 흔들리지만, 기록에 보이는 '오른 폭'은 정해진다.
    회사는 문 센서 없이 온도 기록만으로 이 표를 쓸 수 있다.
같은 추출 규칙을 실데이터와 시뮬레이터 운행 기록에 똑같이 쓴다.
  급상승 = 1분 변화 ≥ 0.6 ℃/분이 시작되는 분(패턴·사건 보정과 같은 문턱). 직전 분 값 = 시작 온도.
  오른 폭 = 시작 뒤 15분 안 최고값 − 시작 온도. 최고값이 상한을 넘은 급상승만 센다.
  회복 분 = 최고값 시각부터 기록이 상한 아래로 돌아와 3분 이어지기까지. 그 전에 다음 급상승이 오면 '중단'(빼고 비율만 보고),
           기록이 끝나면 '끝남'(빼고 비율만 보고).
실데이터: 운행번호 0~80%(학습·검증), '이탈 없음·가끔 이탈' 칸. 실데이터에는 날짜가 없어 외기별로 나누지 못한다 →
          시뮬레이터도 실데이터 기간(8~11월) 날씨로 돌린 운행(fleet, 안 쓴 난수 2100)과 비교한다.
출력: out/routesim/recovery_by_rise.csv (칸 × 오른 폭 구간 × 출처: 중앙·90% 분위·수·중단 비율)
실행: python -m 이도겸.routesim.recovery_check
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import fleet as FL
from 이도겸.routesim.vehicles import OUT, ROOT, split_ids

BINS = [0, 1, 2, 3, 5, 8, 99]
LABELS = ["~1", "1~2", "2~3", "3~5", "5~8", "8~"]


def extract(rec, hi):
    rec = np.asarray(rec, float).copy(); rec[np.abs(rec) >= 100] = np.nan
    rf = pd.Series(rec).ffill().to_numpy()
    d1 = np.diff(rf); on = np.r_[False, d1 >= 0.6]
    st = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    out = []
    for n_, i in enumerate(st):
        if i < 21 or not np.isfinite(rf[i - 1]):
            continue
        seg = rf[i:i + 15]; pk = int(np.nanargmax(seg)); peak = seg[pk]
        if not peak > hi:
            continue
        t0 = i + pk
        nxt = st[n_ + 1] if n_ + 1 < len(st) else len(rf)
        ok = rf[t0:] <= hi
        run = np.flatnonzero(np.convolve(ok.astype(int), np.ones(3, int), "valid") == 3)
        if len(run) and t0 + run[0] < nxt:
            status, need = "회복", float(run[0])
        elif nxt < len(rf) and (not len(run) or t0 + run[0] >= nxt):
            status, need = "중단", np.nan
        else:
            status, need = "끝남", np.nan
        out.append(dict(rise=peak - rf[i - 1], need=need, status=status))
    return out


def table(rows, src):
    D = pd.DataFrame(rows)
    D["폭"] = pd.cut(D.rise, BINS, labels=LABELS, right=False)
    g = D.groupby(["kind", "폭"], observed=True)
    T = g.apply(lambda x: pd.Series(dict(n=len(x), 회복_수=int((x.status == "회복").sum()),
                                         중앙=x.need.median(), p90=x.need.quantile(.9),
                                         중단_비율=(x.status == "중단").mean(), 끝남_비율=(x.status == "끝남").mean())), include_groups=False)
    return T.reset_index().assign(출처=src)


def real_rows():
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, _ = split_ids(L.vid.unique())                  # 봉인 구간은 쓰지 않음
    ids = np.r_[tr, va]
    ok = R[R.vid.isin(ids) & R.cls.isin(["clean", "episodic"])][["vid", "ch", "kind", "lower", "upper"]]
    Lx = L.merge(ok[["vid", "ch", "kind"]], on=["vid", "ch", "kind"]).sort_values(["vid", "ch", "t_min"])
    lim = ok.set_index(["vid", "ch"])
    rows = []
    for (v, ch), g in Lx.groupby(["vid", "ch"], sort=False):
        t = np.round(g.t_min.to_numpy()).astype(int); T = g["T"].where(~g.missing.astype(bool)).to_numpy(float)
        grid = np.full(t.max() - t.min() + 1, np.nan); grid[t - t.min()] = T
        rows += [dict(kind=g.kind.iat[0], **x) for x in extract(grid, lim.loc[(v, ch)].upper)]
    return rows


def sim_rows(days=300, seed=2100):
    V = pickle.load(open(os.path.join(OUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(OUT, "calib_events.json"), encoding="utf-8"))
    out = FL.run_fleet(FL.make_fleet(days, seed=seed, V=V), scale={"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]})
    rows = []
    for o in out:
        rows += [dict(kind=o["kind"], **x) for x in extract(o["rec"], o["hi"])]
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    T = pd.concat([table(real_rows(), "실데이터 0~80%"), table(sim_rows(), "시뮬레이터(8~11월 날씨)")])
    T.to_csv(os.path.join(OUT, "recovery_by_rise.csv"), index=False, encoding="utf-8-sig")
    W = T.pivot_table(index=["kind", "폭"], columns="출처", values=["중앙", "p90", "회복_수", "중단_비율"], observed=True)
    print(W.round(2).to_string())


if __name__ == "__main__":
    main()
