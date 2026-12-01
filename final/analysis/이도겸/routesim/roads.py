"""이동 시간·거리 (2026-11-29, 결정 G3).

OSRM(로컬 Docker, 한국 OSM 도로, 승용차 프로필)의 거리·시간 표에 두 가지를 덧씌운다.
  화물차 계수   승용차 시간 × TRUCK(기본 1.15): 1톤 화물차 고속도로 제한 등(가정, 민감도 1.05~1.3)
  시간대 혼잡   도심 구간 비율만큼 시간대 배수: 서울 평균 통행속도(조사 W, TOPIS 요약) 출근(07~09시) 22.8 km/h,
               퇴근(17~19시) 19.9 km/h, 낮 약 24 km/h, 야간(22~06시) 약 32 km/h(가정) → 야간 기준 배수로 환산
               거리가 20 km 넘는 구간은 고속도로 비중이 커서 혼잡 영향을 절반만 준다(가정)
OSRM이 꺼져 있으면 오류를 낸다(docker start osrm-kr).
"""
import json
import urllib.request

import numpy as np

OSRM = "http://127.0.0.1:5000"
TRUCK = 1.15
NIGHT_KMH = 32.0
HOUR_KMH = {h: (22.8 if 7 <= h < 9 else 19.9 if 18 <= h < 20 else 32.0 if (h >= 22 or h < 6) else 23.0) for h in range(24)}   # v2: 조사 W 1.1(퇴근 18~20시, 낮 22~24)


def table(coords):
    """coords: [(lat, lon), ...] → (거리 m, 시간 s) 행렬(승용차, 막힘 없음)."""
    s = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in coords)
    url = f"{OSRM}/table/v1/driving/{s}?annotations=distance,duration"
    with urllib.request.urlopen(url, timeout=120) as r:
        j = json.loads(r.read().decode())
    if j.get("code") != "Ok":
        raise RuntimeError(j)
    return np.array(j["distances"], float), np.array(j["durations"], float)


def congestion(hour, dist_m):
    """시간대·구간 거리별 배수(야간 = 1)."""
    f = NIGHT_KMH / HOUR_KMH[int(hour) % 24]
    w = np.where(np.asarray(dist_m) > 20000, 0.5, 1.0)
    return 1 + (f - 1) * w


def travel_min(dur_s, dist_m, hour, truck=TRUCK):
    return dur_s / 60.0 * truck * congestion(hour, dist_m)
