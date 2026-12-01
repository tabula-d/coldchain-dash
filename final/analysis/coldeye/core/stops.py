"""GPS 좌표로 속도와 정차를 검출한다 (반영요청 C 1.1, 종합 조사 8.4절).

실제 콜드아이 데이터에는 속도 칸이 없다(회신 항목·매뉴얼 운행 기록 화면 모두 없음, 종합 조사 2.4절).
그래서 위경도와 측정 시각으로 속도를 계산하고, 정차는 반경 R 안에 T분 이상 머문 구간(stay-point,
Li et al. 2008)으로 묶는다. '대리점 도착' 체크(기사 수동 이벤트, 도착정보를 등록한 고객만)는 보조 신호로 쓴다.
- GPS 튐: 앞 점에서 순간속도 150km/h를 넘는 점은 버린다.
- 속도: 점 사이 거리 ÷ 시간을 60초 창 중앙값으로(불규칙 간격 대응).
- 위치가 '대략적'일 수 있다(앱 Play 데이터 안전 섹션 신고). R을 바꿔 민감도를 본다.
시작값 R = 50m, T = 2분(보고서 8.4: θ_dist 50~100m, θ_time 120~180초, 도심 멀티패스 때문에 50m 아래로 내리지 않음).
"""
import numpy as np
import pandas as pd

EARTH_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def clean_jumps(t_min, lat, lon, vmax_kmh=150.0):
    """앞의 정상 점에서 순간속도가 vmax를 넘는 점을 NaN으로(튐 제거)."""
    lat = np.asarray(lat, float).copy(); lon = np.asarray(lon, float).copy(); t = np.asarray(t_min, float)
    last = None
    for k in range(len(t)):
        if not np.isfinite(lat[k]):
            continue
        if last is not None:
            dt_h = max(t[k] - t[last], 1e-6) / 60
            if haversine_m(lat[last], lon[last], lat[k], lon[k]) / 1000 / dt_h > vmax_kmh:
                lat[k] = lon[k] = np.nan
                continue
        last = k
    return lat, lon


def speed_kmh(t_min, lat, lon, window_s=60):
    """점 사이 속도를 window_s초 창 중앙값으로."""
    t = np.asarray(t_min, float); ok = np.isfinite(lat)
    v = np.full(len(t), np.nan)
    idx = np.flatnonzero(ok)
    if len(idx) > 1:
        d = haversine_m(lat[idx[:-1]], lon[idx[:-1]], lat[idx[1:]], lon[idx[1:]])
        dt_h = np.maximum(np.diff(t[idx]), 1e-6) / 60
        v[idx[1:]] = d / 1000 / dt_h
    s = pd.Series(v, index=pd.to_timedelta(t, unit="min"))
    return s.rolling(f"{window_s}s", min_periods=1).median().values


def stay_points(t_min, lat, lon, radius_m=50.0, min_dur_min=2.0):
    """기준점에서 radius_m 안에 min_dur_min분 이상 머문 구간을 정차로(순차 알고리즘). 반환: 정차 여부 배열."""
    t = np.asarray(t_min, float); n = len(t); stop = np.zeros(n, bool)
    i = 0
    while i < n:
        if not np.isfinite(lat[i]):
            i += 1; continue
        j = i + 1; last_in = i
        while j < n:
            if np.isfinite(lat[j]):
                if haversine_m(lat[i], lon[i], lat[j], lon[j]) > radius_m:
                    break
                last_in = j
            j += 1
        if t[last_in] - t[i] >= min_dur_min:
            stop[i:last_in + 1] = True
            i = last_in + 1
        else:
            i += 1
    return stop


def detect(t_min, lat, lon, arrived=None, radius_m=50.0, min_dur_min=2.0, slow_kmh=4.0):
    """정차·속도 검출. arrived(대리점 도착 체크)가 있으면 체크 전후 2분 안의 느린 구간도 정차로 본다.
    반환: (정차 여부, 속도 km/h)."""
    lat, lon = clean_jumps(t_min, lat, lon)
    v = speed_kmh(t_min, lat, lon)
    st = stay_points(t_min, lat, lon, radius_m, min_dur_min)
    if arrived is not None and np.any(arrived):
        t = np.asarray(t_min, float)
        for ta in t[np.asarray(arrived, bool)]:
            near = (t >= ta - 2) & (t <= ta + 2) & (np.nan_to_num(v, nan=0.0) < slow_kmh)
            st |= near
    v = np.where(st, 0.0, v)
    return st, v
