"""공공데이터 내려받기: 도로 사고 위험 지점 (2026-11-30, 사전 등록 변경 13-2).

1) 행정안전부 생활안전지도 '교통사고다발구역'(safemap IF_0093, 한국도로교통공단 자료): 2024년 사고 건별 위치·형태(차대차·차대사람·차량단독)·법규위반·사상자.
   좌표는 EPSG:3857(m) → 경위도로 바꿔 저장.
1-2) 행정안전부 생활안전지도 '상습결빙구간'(IF_0103): 도로 관리기관이 지정한 결빙 구간(노선명·구분·위험 정도·좌표).
2) 한국도로교통공단 '결빙 교통사고 다발지역'(공공데이터포털 B552061/frequentzoneFreezing): 시군구·연도별 다발 지점(중심 경위도, 발생 건수).
   시군구 목록은 1)의 사고 기록에서 시나리오 지역(물류센터 주변 약 60 km) 안의 시군구 코드로 만든다. 연도 2021~2023.
키는 환경 변수로만 받는다(SAFEMAP_KEY, DATAGOKR_KEY) — 저장소·로그에 남기지 않는다.
실행: SAFEMAP_KEY=... DATAGOKR_KEY=... python -m 이도겸.routesim.hazard_fetch → data_public/safemap_accidents_2024.csv, koroad_freezing.csv
"""
import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

from 이도겸.routesim import places as PL
from 이도겸.routesim.vehicles import ROOT

OUTD = os.path.join(ROOT, "data_public")
SAFEMAP = "https://www.safemap.go.kr/openapi2/IF_0093"
SAFEMAP_ICY = "https://www.safemap.go.kr/openapi2/IF_0103"      # 상습결빙구간(행정안전부 생활안전지도, 도로 관리기관 지정)
FREEZE = "https://apis.data.go.kr/B552061/frequentzoneFreezing/getRestFrequentzoneFreezing"
BOX_DEG = 0.6          # 물류센터 주변 ±0.6°(약 60 km)


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:                       # 키가 들어 있는 주소는 출력하지 않는다
            last = type(e).__name__
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"요청 실패({last})")


def merc_to_ll(x, y):
    lon = x / 6378137.0 * 180.0 / math.pi
    lat = (2 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2) * 180.0 / math.pi
    return lon, lat


def fetch_accidents(key):
    rows, page, total = [], 1, None
    while True:
        J = get(f"{SAFEMAP}?serviceKey={urllib.parse.quote(key, safe='')}&pageNo={page}&numOfRows=1000&returnType=json")
        if J["header"]["resultCode"] != "00":
            raise RuntimeError(f"생활안전지도 오류 {J['header']['resultCode']} {J['header']['resultMsg']}")
        b = J["body"]; total = int(b.get("totalCount", 0)); it = b["items"].get("item", []) if b.get("items") else []
        for x in it:
            try:
                lon, lat = merc_to_ll(float(x["x"]), float(x["y"]))
            except (TypeError, ValueError):
                continue
            rows.append(dict(lon=lon, lat=lat, sido=x.get("ctprvn_cd"), sgg=x.get("sgg_cd"), date=x.get("occu_date"), hour=x.get("occu_tm"),
                             dow=x.get("occu_day"), sev=x.get("lclas"), kind=x.get("sclas"), viol=x.get("violt_cn"),
                             death=x.get("death"), heavy=x.get("swpsn"), light=x.get("sinjpsn"), report=x.get("injpsn")))
        print(f"사고 기록 {page}쪽, 누적 {len(rows)}/{total}", flush=True)
        if page * 1000 >= total or not it:
            break
        page += 1
    return pd.DataFrame(rows)


def fetch_icy_sections(key):
    rows, page = [], 1
    while True:
        J = get(f"{SAFEMAP_ICY}?serviceKey={urllib.parse.quote(key, safe='')}&pageNo={page}&numOfRows=1000&returnType=json")
        if J["header"]["resultCode"] != "00":
            raise RuntimeError(f"생활안전지도(상습결빙) 오류 {J['header']['resultCode']} {J['header']['resultMsg']}")
        b = J["body"]; total = int(b.get("totalCount", 0)); it = b["items"].get("item", []) if b.get("items") else []
        for x in it:
            try:
                xv, yv = float(x["x"]), float(x["y"])
            except (TypeError, ValueError, KeyError):
                continue
            lon, lat = merc_to_ll(xv, yv) if abs(xv) > 1000 else (xv, yv)          # 좌표계: 미터(EPSG:3857)면 바꾸고, 경위도면 그대로
            rows.append(dict(lon=lon, lat=lat, org=x.get("org"), area=x.get("area_name"), road=x.get("road_name"), division=x.get("division"),
                             degree=x.get("degree"), kind=x.get("type")))
        print(f"상습결빙 {page}쪽, 누적 {len(rows)}/{total}", flush=True)
        if page * 1000 >= total or not it:
            break
        page += 1
    return pd.DataFrame(rows)


def region_sgg(A):
    keep = set()
    for lat0, lon0 in PL.DEPOTS.values():
        m = (A.lat.between(lat0 - BOX_DEG, lat0 + BOX_DEG)) & (A.lon.between(lon0 - BOX_DEG * 1.2, lon0 + BOX_DEG * 1.2))
        keep |= set(A.loc[m, "sgg"].dropna().astype(str))
    return sorted(k for k in keep if len(k) == 5)


def fetch_freezing(key, sggs, years=(2021, 2022, 2023)):
    rows, calls = [], 0
    for y in years:
        for s in sggs:
            J = get(f"{FREEZE}?serviceKey={urllib.parse.quote(key, safe='')}&searchYearCd={y}&siDo={s[:2]}&guGun={s[2:]}&type=json&numOfRows=100&pageNo=1")
            calls += 1
            if J.get("resultCode") not in ("00", "03"):
                raise RuntimeError(f"결빙 API 오류 {J.get('resultCode')} {J.get('resultMsg')}")
            it = J.get("items", {}).get("item", []) if isinstance(J.get("items"), dict) else []
            for x in it:
                rows.append(dict(year=y, sgg=s, name=x.get("spot_nm"), lon=float(x["lo_crd"]), lat=float(x["la_crd"]), cnt=int(x.get("occrrnc_cnt", 0)),
                                 casualty=int(x.get("caslt_cnt", 0))))
        print(f"결빙 {y}년 끝, 호출 {calls}, 지점 {len(rows)}", flush=True)
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUTD, exist_ok=True)
    ks, kd = os.environ.get("SAFEMAP_KEY"), os.environ.get("DATAGOKR_KEY")
    pa = os.path.join(OUTD, "safemap_accidents_2024.csv")
    if not os.path.exists(pa):
        if not ks:
            raise SystemExit("SAFEMAP_KEY 환경 변수가 없습니다")
        fetch_accidents(ks).to_csv(pa, index=False, encoding="utf-8-sig")
    A = pd.read_csv(pa, dtype={"sgg": str, "sido": str})
    print("사고 기록", len(A), "| 형태", A.kind.value_counts().to_dict())
    pi = os.path.join(OUTD, "safemap_icy_sections.csv")
    if not os.path.exists(pi) and ks:
        fetch_icy_sections(ks).to_csv(pi, index=False, encoding="utf-8-sig")
    if os.path.exists(pi):
        I = pd.read_csv(pi); print("상습결빙구간", len(I), "| 좌표 범위", round(I.lon.min(), 2), round(I.lon.max(), 2), round(I.lat.min(), 2), round(I.lat.max(), 2))
    pf = os.path.join(OUTD, "koroad_freezing.csv")
    if not os.path.exists(pf) and kd:
        sggs = region_sgg(A); print("결빙 조회 시군구", len(sggs))
        fetch_freezing(kd, sggs).to_csv(pf, index=False, encoding="utf-8-sig")
    if os.path.exists(pf):
        F = pd.read_csv(pf); print("결빙 다발 지점(연도 합)", len(F), "| 고유 지점", F[["lon", "lat"]].round(4).drop_duplicates().shape[0])


if __name__ == "__main__":
    main()
