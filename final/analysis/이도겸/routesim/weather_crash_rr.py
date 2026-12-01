"""변경 15 R4: 비·눈 오는 시간의 사고율 배수를 실제 자료로 추정 (2026-11-30, 탐색 — 시뮬레이터 값은 바꾸지 않음).

자료: 생활안전지도 사고 기록 2024(data_public/safemap_accidents_2024.csv, 날짜·시각·위치), Open-Meteo 2024 시간별 날씨(거점 4곳: 서울·이천·대전·부산).
방법: 거점마다 반경 25 km 안 사고를 시간별로 센다. 시간을 '눈'(적설 > 0.1 cm), '비'(강수 > 0.5 mm, 눈 아님), '마름'(강수 0)으로 나누고(그 사이는 뺌),
     층 = 거점 × 월 × (평일/주말) × 시각(0~23). 층마다 젖은 시간·마른 시간의 사고 수와 시간 수로 Mantel-Haenszel 비율비(사고율 비)를 낸다.
     95% 구간은 날짜 단위 부트스트랩(1,000회).
한계: 사고 기록은 '다발구역' 서비스의 건별 기록이라 전체 사고의 부분집합일 수 있다. 날씨는 거점 한 점 값(반경 안 차이 무시). 교통량이 비 오는 날 줄어드는 효과는 분리하지 못한다(사고율 비 = 시간당 사고 수 비).
실행: python -m 이도겸.routesim.weather_crash_rr <날씨 json 폴더> → out/routesim/weather_crash_rr.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim.vehicles import OUT, ROOT

SITES = {"seoul": (37.5665, 126.978), "icheon": (37.272, 127.435), "daejeon": (36.35, 127.385), "busan": (35.18, 129.075)}
R_KM = 25.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    wdir = sys.argv[1]
    A = pd.read_csv(os.path.join(ROOT, "data_public", "safemap_accidents_2024.csv"), dtype={"date": str})
    A = A[A.date.str.startswith("2024")].copy()
    A["ts"] = pd.to_datetime(A.date, format="%Y%m%d", errors="coerce") + pd.to_timedelta(pd.to_numeric(A.hour, errors="coerce"), unit="h")
    A = A.dropna(subset=["ts"])
    rows = []
    for site, (la, lo) in SITES.items():
        h = json.load(open(os.path.join(wdir, f"{site}.json"), encoding="utf-8"))["hourly"]
        W = pd.DataFrame(dict(ts=pd.to_datetime(h["time"]), p=h["precipitation"], s=h["snowfall"], T=h["temperature_2m"])).fillna(0.0)
        dkm = np.hypot((A.lat - la) * 110.57, (A.lon - lo) * 111.32 * np.cos(np.radians(la)))
        cnt = A[dkm <= R_KM].groupby("ts").size()
        W["n"] = cnt.reindex(W.ts).fillna(0).to_numpy()
        W["state"] = np.where(W.s > 0.1, "snow", np.where(W.p > 0.5, "rain", np.where(W.p <= 0.0, "dry", "x")))
        W["site"] = site
        rows.append(W)
    W = pd.concat(rows, ignore_index=True)
    W = W[W.state != "x"]
    W["stratum"] = W.site + "|" + W.ts.dt.month.astype(str) + "|" + (W.ts.dt.dayofweek >= 5).astype(str) + "|" + W.ts.dt.hour.astype(str)
    W["day"] = W.ts.dt.date

    def mh(df, wet):
        num = den = 0.0
        for _, g in df[df.state.isin([wet, "dry"])].groupby("stratum"):
            t1 = (g.state == wet).sum(); t0 = (g.state == "dry").sum()
            if t1 == 0 or t0 == 0:
                continue
            a = g.n[g.state == wet].sum(); b = g.n[g.state == "dry"].sum(); T = t1 + t0
            num += a * t0 / T; den += b * t1 / T
        return num / den if den > 0 else np.nan

    out = {}
    days = W.day.unique(); rng = np.random.default_rng(0)
    by_day = {d: g for d, g in W.groupby("day")}
    for wet in ("rain", "snow"):
        est = mh(W, wet)
        bs = []
        for _ in range(1000):
            pick = rng.choice(days, len(days), replace=True)
            bs.append(mh(pd.concat([by_day[d] for d in pick], ignore_index=True), wet))
        out[wet] = dict(rate_ratio=float(est), ci95=[float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))],
                        wet_hours=int((W.state == wet).sum()), wet_accidents=int(W.n[W.state == wet].sum()))
    out["dry_hours"] = int((W.state == "dry").sum()); out["accidents_in_radius"] = int(W.n.sum())
    json.dump(out, open(os.path.join(OUT, "weather_crash_rr.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
