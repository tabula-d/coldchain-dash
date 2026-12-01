"""데이터 입력부: 외기(Open-Meteo), 도로 거리(OSRM), 콜드아이 CSV.

Open-Meteo와 OSRM 공개 서버는 키 없이 쓸 수 있다(2026-11-19 확인).
기상청 ASOS는 공공데이터포털 서비스 키가 있어야 한다.
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from coldeye.core.excursion import out_flag, sensor_error

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "cache")


def _get_json(url, cache_name):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, cache_name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with urllib.request.urlopen(url, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def openmeteo_hourly(date, lat=37.57, lon=126.98):
    """해당 날짜 시간별 기온(℃) → 시각(시, 소수 가능) 함수. 과거 날짜는 archive API를 쓴다."""
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat}&longitude={lon}&start_date={date}&end_date={date}"
           "&hourly=temperature_2m&timezone=Asia%2FSeoul")
    temps = np.array(_get_json(url, f"om_{date}_{lat}_{lon}.json")["hourly"]["temperature_2m"], float)
    hours = np.arange(len(temps))
    return lambda h: float(np.interp(h, hours, temps))


def osrm_distance_km(lon1, lat1, lon2, lat2):
    """OSRM 공개 서버의 자동차 경로 거리(km)와 시간(분)."""
    url = f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=false"
    r = _get_json(url, f"osrm_{lon1}_{lat1}_{lon2}_{lat2}.json")["routes"][0]
    return r["distance"] / 1000, r["duration"] / 60


def openmeteo_hourly_at(date, lat, lon, grid=0.25):
    """차량 위치별 외기(특허 966의 'GPS 위치 → 기상 정보', 반영요청 C 4절). 위치를 grid도로 반올림해 캐시한다."""
    return openmeteo_hourly(date, round(round(lat / grid) * grid, 2), round(round(lon / grid) * grid, 2))


# 콜드아이 운행 기록 → 엔진 입력 형식. 회신(2026-11-12) 5-2의 항목명을 기준으로 한다.
# 속도 칸은 실제 데이터에 없다(종합 조사 2.4절) — 정차는 위경도로 검출한다(features.detect_stops).
COLDEYE_COLUMNS = {
    "운행ID": "vid", "측정시각": "ts", "서버수신시각": "recv_ts", "인덱스": "idx",
    "채널1온도": "T1", "채널2온도": "T2", "채널1최저": "lower1", "채널1최고": "upper1",
    "채널2최저": "lower2", "채널2최고": "upper2", "채널1용도": "kind1", "채널2용도": "kind2",
    "링커연결": "linker", "도착여부": "arrived", "위도": "lat", "경도": "lon", "속도": "speed",
    "운행상태": "status", "그룹": "group",
}
SENTINELS = (-8888.88,)        # 화면 오류값 예시(부록 p.121~124). 범위 규칙(-300 미만)으로도 '이상'이 된다
# 앱 버전 경계(반영요청 C 2.4, 앱 업데이트 내역). 2026-08-21(2.1.9) 이후가 가장 깨끗한 구간
APP_ERAS = [("2025-04-09", "1.1.2 이전: 채널별 기준·경보 이력 없을 수 있음"), ("2025-06-11", "1.1.2~1.2: BLE 결측 많음"),
            ("2026-08-02", "1.3~2.1.3"), ("2026-08-12", "2.1.4~2.1.6: 근무시간 알림"),
            ("2026-08-21", "2.1.7~2.1.8"), ("9999-12-31", "2.1.9 이후: 가장 깨끗한 구간")]


def app_era(ts):
    ts = pd.to_datetime(ts)
    out = np.full(len(ts), APP_ERAS[-1][1], object)
    for bound, name in reversed(APP_ERAS):
        out[ts < pd.Timestamp(bound)] = name
    return out


def kind_from_range(lower, upper):
    """채널 용도 라벨은 기사가 언제든 바꾸므로(변경 이력 없음) 판정은 범위로 한다: 상한 -10℃ 이하면 냉동."""
    return np.where(np.asarray(upper, float) <= -10, "frozen", "chilled")


def load_coldeye_csv(path):
    """콜드아이 원본 CSV(채널이 열로 나뉜 형식, 파일 또는 폴더)를 채널별 행(long) 형식으로 바꾸고 정제한다(반영요청 C 2.1).
    - 미사용 채널(용도 '미사용' 또는 값이 늘 0.0℃) 제외
    - 센티널(-8888.88 등)·-300 미만·100 초과는 '센서 이상'(이탈 아님)
    - 판정용 용도(kind)는 범위로 정하고, 라벨과 범위가 맞지 않으면 label_mismatch로 표시
    - 두 채널 값이 늘 같으면 ch_identical로 표시(온도지표 2채널 평균 = 1채널 평균 현상)
    - 서버 수신 시각이 없으면 측정 시각 순서로 도착했다고 본다(실제보다 낙관적)
    - 속도 칸이 없으면 stopped는 비워 두고, features.compute가 위경도로 정차를 검출한다
    - 측정 날짜로 앱 버전 구간(app_era)을 붙인다"""
    files = [os.path.join(path, f) for f in sorted(os.listdir(path)) if f.lower().endswith(".csv")]         if os.path.isdir(path) else [path]
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).rename(columns=COLDEYE_COLUMNS)
    raw["ts"] = pd.to_datetime(raw["ts"])
    raw = raw.sort_values(["vid", "ts"]).reset_index(drop=True)
    t0 = raw.groupby("vid")["ts"].transform("min")
    raw["t_min"] = (raw["ts"] - t0).dt.total_seconds() / 60
    if "idx" not in raw:
        raw["idx"] = raw.groupby("vid").cumcount() + 1
    raw["step"] = raw["idx"]
    raw["arrival_min"] = ((pd.to_datetime(raw["recv_ts"]) - t0).dt.total_seconds() / 60
                          if "recv_ts" in raw else raw["t_min"])
    has_speed = "speed" in raw and raw["speed"].notna().any()
    raw["stopped"] = (raw["speed"].fillna(0) < 3) if has_speed else False
    if not has_speed:
        raw["speed"] = np.nan
    for c, default in (("status", "운행중"), ("arrived", False), ("lat", np.nan), ("lon", np.nan), ("group", "전체")):
        if c not in raw:
            raw[c] = default
    raw["arrived"] = raw["arrived"].astype(str).isin(["True", "true", "1", "Y", "예", "도착"])
    raw["app_era"] = app_era(raw["ts"])
    for ch in (1, 2):
        if f"T{ch}" in raw:
            raw[f"T{ch}"] = raw[f"T{ch}"].replace(list(SENTINELS), -9999.0)
    rows = []
    for ch in (1, 2):
        if f"T{ch}" not in raw:
            continue
        d = raw[raw[f"kind{ch}"].astype(str) != "미사용"].copy()
        zero = d.groupby("vid")[f"T{ch}"].transform(lambda x: (x == 0.0).all())
        d = d[~zero]                                                    # 늘 0.0℃ = 미사용 채널
        if not len(d):
            continue
        d["ch"] = ch
        d["T"] = d[f"T{ch}"]
        d["lower"], d["upper"] = d[f"lower{ch}"], d[f"upper{ch}"]
        d["label"] = d[f"kind{ch}"].astype(str)
        d["kind"] = kind_from_range(d.lower.values, d.upper.values)
        d["label_mismatch"] = d.label.str.contains("냉동").values != (d.kind.values == "frozen")
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    if {"T1", "T2"} <= set(raw.columns):
        same = raw.groupby("vid").apply(lambda g: bool(np.allclose(g.T1, g.T2, equal_nan=True)), include_groups=False)
        d["ch_identical"] = d.vid.map(same).fillna(False)
    d["sensor_err"] = sensor_error(d["T"].values)          # 회사 정의 '이상'(이탈과 별도)
    d["out"] = out_flag(d["T"].values, d.lower.values, d.upper.values)
    for c, default in (("Ta", np.nan), ("dist_km", 0.0), ("product", None), ("profile", "unknown"), ("cause", ""),
                       ("item", None)):
        if c not in d:
            d[c] = default
    d["product"] = d["product"].fillna(pd.Series(np.where(d.kind == "frozen", "냉동", "냉장 일반"), index=d.index))
    return d


def to_coldeye_csv(d, path, base="2026-09-01 05:00:00", sentinel_p=0.0005, seed=0):
    """시뮬레이터 결과를 콜드아이 원본 형식(채널이 열로 나뉜 CSV)으로 쓴다. 속도 칸은 넣지 않는다(실제와 같게).
    1구획 차량은 채널 2를 '미사용' 0.0℃로 둔다. 시험용으로 센티널 값을 아주 가끔 섞는다."""
    rng = np.random.default_rng(seed)
    o = d[d.arrival_min.notna()]
    t0 = pd.Timestamp(base)
    w = o.pivot_table(index=["vid", "idx"], columns="ch", values=["T", "lower", "upper", "label"], aggfunc="first")
    meta = o[o.ch == 1].set_index(["vid", "idx"])[["t_min", "arrival_min", "lat", "lon", "arrived", "status", "linker",
                                                   "group"]]
    out = pd.DataFrame(index=meta.index)
    out["측정시각"] = t0 + pd.to_timedelta(meta.t_min, unit="min")
    out["서버수신시각"] = t0 + pd.to_timedelta(meta.arrival_min, unit="min")
    for ch in (1, 2):
        has = ("T", ch) in w.columns
        out[f"채널{ch}온도"] = w[("T", ch)].reindex(out.index) if has else 0.0
        out[f"채널{ch}최저"] = w[("lower", ch)].reindex(out.index) if has else 0.0
        out[f"채널{ch}최고"] = w[("upper", ch)].reindex(out.index) if has else 0.0
        out[f"채널{ch}용도"] = w[("label", ch)].reindex(out.index).fillna("미사용") if has else "미사용"
        if has:
            miss = out[f"채널{ch}온도"].isna()
            out.loc[miss, f"채널{ch}온도"] = 0.0; out.loc[miss, f"채널{ch}용도"] = "미사용"
    bad = rng.random(len(out)) < sentinel_p
    out.loc[bad, "채널1온도"] = SENTINELS[0]
    out["링커연결"] = meta.linker; out["도착여부"] = meta.arrived; out["위도"] = meta.lat; out["경도"] = meta.lon
    out["운행상태"] = meta.status; out["그룹"] = meta.group
    out = out.reset_index().rename(columns={"vid": "운행ID", "idx": "인덱스"})
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out
