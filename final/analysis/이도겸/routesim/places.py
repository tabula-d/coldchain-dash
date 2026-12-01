"""배송지 후보 위치 — OpenStreetMap(Overpass) 공개 위치를 일반 분류로만 가져온다 (2026-11-29, 결정 G1).

고객사 이름은 검색에 쓰지 않는다. 위치는 '그 유형의 배송지가 실제로 놓일 만한 곳'의 분포를 주는 용도이고,
어느 위치가 실제 고객인지는 주장하지 않는다. 결과는 out/routesim/places_<유형>.csv 에 캐시한다.
물류센터(출발지)는 공개된 물류단지 일대의 대략 좌표(가정)를 쓴다.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

from 이도겸.routesim.vehicles import OUT

OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter", "https://lz4.overpass-api.de/api/interpreter"]
# (남, 서, 북, 동)
BBOX = {"seoul": (37.42, 126.76, 37.70, 127.18), "metro": (37.20, 126.70, 37.75, 127.35),
        "daejeon": (36.25, 127.28, 36.48, 127.52), "busan": (35.05, 128.90, 35.30, 129.20)}
QUERIES = {
    "T1": [("metro", 'node["amenity"="restaurant"]')],
    "T2": [("seoul", 'nwr["amenity"="school"]'), ("seoul", 'nwr["amenity"="kindergarten"]'), ("seoul", 'nwr["social_facility"="nursing_home"]')],
    "T3": [("daejeon", 'node["shop"="bakery"]'), ("daejeon", 'node["amenity"="fast_food"]'), ("busan", 'node["shop"="bakery"]'), ("busan", 'node["amenity"="fast_food"]')],
    "T5": [("seoul", 'way["building"="apartments"]')],
}
# 물류센터(가정): 공개 물류단지 일대 대략 좌표
DEPOTS = {"icheon": (37.235, 127.470), "yongin": (37.240, 127.210), "daejeon": (36.425, 127.395), "busan": (35.105, 128.900)}


def overpass(q, bbox):
    s, w, n, e = bbox
    body = f'[out:json][timeout:120];({q}({s},{w},{n},{e}););out center;'
    last = None
    for attempt in range(6):                       # 공개 서버가 바쁘면 502·504 → 다른 서버로, 간격을 늘려 다시
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": body}).encode(), headers={"User-Agent": "coldchain-routesim/0.1"})
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode())["elements"]
        except Exception as e:                     # noqa: BLE001
            last = e; time.sleep(10 * (attempt + 1))
    raise last


def fetch(kind):
    path = os.path.join(OUT, f"places_{kind}.csv")
    if os.path.exists(path):
        return pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for region, q in QUERIES[kind]:
        for el in overpass(q, BBOX[region]):
            lat = el.get("lat") or el.get("center", {}).get("lat"); lon = el.get("lon") or el.get("center", {}).get("lon")
            if lat and lon:
                rows.append(dict(region=region, cat=q.split('"')[1] + "=" + q.split('"')[3], lat=lat, lon=lon))
        time.sleep(5)
    df = pd.DataFrame(rows).drop_duplicates(["lat", "lon"])
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for k in QUERIES:
        d = fetch(k)
        print(k, len(d), d.groupby(["region", "cat"]).size().to_dict(), flush=True)
