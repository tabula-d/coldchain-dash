"""실데이터 팀 손실 정의(손실정의_종합보고서_2026-11-29, 최종판)를 원본 CSV에 그대로 다시 구현한다 (2026-11-29).

정의(보고서 4장):
  대상       용도가 '미사용'이 아닌 채널의 공기 온도 측정. 냉장·냉동은 원자료 용도 열 그대로
  미측정     온도상태 '이상' 행, 온도 빈칸 → 벗어난 양 0
  벗어난 양  max(최저허용 − 온도, 0, 온도 − 최고허용) [℃], 측정 1개 = 1분. 경계값은 범위 안
  분류(채널 운행 안, 측정마다)
    ① 운행 중 손실        이전(자신 포함)과 이후(자신 포함) 모두에 범위 안 측정이 있음
    ② 운행 종료 직전 손실  이전에는 범위 안 측정이 있고 이후에는 없음
    시작 전 이탈(손실 아님)  이후에만 범위 안 측정이 있음
    내내 범위 밖(손실 아님)  그 채널 운행에 범위 안 측정이 하나도 없음
  운행 손실 = ① + ②
실행: python -m 이도겸.loss.team_def   → 보고서 숫자와 대조
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw", "temperature_3months.csv")
CATS = ["① 운행 중 손실", "② 운행 종료 직전 손실", "시작 전 이탈", "내내 범위 밖"]
# 보고서 1쪽 표(℃·분)
REPORT = {"냉장": {"① 운행 중 손실": 166945, "② 운행 종료 직전 손실": 180622, "시작 전 이탈": 93717, "내내 범위 밖": 672804, "합계": 1114088},
          "냉동": {"① 운행 중 손실": 248669, "② 운행 종료 직전 손실": 286703, "시작 전 이탈": 124424, "내내 범위 밖": 2349343, "합계": 3009139}}


def load_long(path=RAW):
    X = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    X = X.rename(columns={c: re.search(r"\(([^)]+)\)$", c).group(1) for c in X.columns if re.search(r"\(([^)]+)\)$", c)})
    X = X.reset_index().rename(columns={"index": "row"})
    bad = X.temp_status.astype(str).eq("이상")
    parts = []
    for c in (1, 2):
        x = pd.DataFrame(dict(row=X.row, trip=X.trip_id, el=X.elapsed_sec, ch=c, usage=X[f"ch{c}_usage"], T=X[f"ch{c}_temp"],
                              lo=X[f"ch{c}_min_temp"], hi=X[f"ch{c}_max_temp"]))
        x.loc[bad, "T"] = np.nan
        parts.append(x[x.usage.isin(["냉장", "냉동"])])
    return pd.concat(parts, ignore_index=True).sort_values(["trip", "ch", "el", "row"], kind="stable").reset_index(drop=True)


def classify(L):
    """측정마다 벗어난 양(dev)과 분류(cat)."""
    T, lo, hi = L["T"].to_numpy(float), L.lo.to_numpy(float), L.hi.to_numpy(float)
    meas = np.isfinite(T)
    dev = np.where(meas, np.maximum.reduce([lo - T, np.zeros_like(T), T - hi]), 0.0)
    dev = np.nan_to_num(dev)
    inr = meas & (T >= lo) & (T <= hi)
    key = (L.trip.astype(str) + "_" + L.ch.astype(str)).to_numpy()
    g = pd.Series(inr.astype(int))
    grp = pd.Series(key)
    before = g.groupby(grp).cumsum().to_numpy() > 0                       # 자신 포함 이전에 범위 안
    after = g[::-1].groupby(grp[::-1]).cumsum()[::-1].to_numpy() > 0      # 자신 포함 이후에 범위 안
    anyin = g.groupby(grp).transform("max").to_numpy() > 0
    cat = np.where(~anyin, CATS[3], np.where(before & after, CATS[0], np.where(before, CATS[1], CATS[2])))
    return L.assign(dev=dev, cat=cat, inr=inr, meas=meas)


def summary(C):
    t = C[C.dev > 0].groupby(["usage", "cat"]).dev.sum().unstack().reindex(columns=CATS).fillna(0)
    t["합계"] = t.sum(1)
    return t


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    C = classify(load_long())
    S = summary(C)
    print("채널 운행:", C.groupby(["trip", "ch"]).ngroups, "| 측정:", C.groupby("usage").meas.sum().to_dict())
    for u in ("냉장", "냉동"):
        for c in CATS + ["합계"]:
            mine, rep = S.loc[u, c], REPORT[u][c]
            print(f"{u} {c:12s} 우리 {mine:12,.0f}  보고서 {rep:12,}  차이 {mine - rep:+,.0f}")
    return C


if __name__ == "__main__":
    main()
