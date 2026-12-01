"""가상데이터의 외기(기온·습도·일사). 공식 API를 먼저 쓰고, 키가 없으면 키 없는 공개 API로 대신한다.

우선순위(get_hourly(source='auto')):
  1) 기상청 API허브 ASOS 시간자료 (환경변수 KMA_APIHUB_KEY)   https://apihub.kma.go.kr  (kma_sfctm3.php)
  2) 공공데이터포털 기상청 지상(종관, ASOS) 시간자료 (환경변수 DATA_GO_KR_KEY)  apis.data.go.kr/1360000/AsosHourlyInfoService
  3) Open-Meteo Historical Weather API (키 불필요, ERA5 재분석 기반 — 기상청 관측값이 아님)
2026-11-27: API허브 키 발급·'종관기상관측 시간자료(기간)' 활용신청 완료 → 환경변수 KMA_APIHUB_KEY가 있으면 1)을 쓴다.
활용신청 전에는 403('활용신청이 필요한 API'), 키가 틀리면 401. 출처는 결과 표의 source 열에 남는다.

위밋 데이터에는 날짜·위치가 없다(11-24 회의). 그래서 외기는 실제 운행과 짝짓지 않고, 물류 거점 몇 곳의
1년치 시간별 관측에서 날짜·시각을 뽑아 '그날 그 시각에 출발했다면'의 외기로 쓴다(통합 보고서 9.2 L1).
"""
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from coldeye.paths import REPO

CACHE = REPO / "cache"
# 물류 거점(ASOS 지점 번호, 위경도). 이천은 수도권 물류단지 밀집 지역.
SITES = {"서울": (108, 37.571, 126.966), "이천": (203, 37.264, 127.484),
         "대전": (133, 36.372, 127.372), "부산": (159, 35.105, 129.032)}
DEFAULT_START, DEFAULT_END = "2025-12-01", "2026-11-25"
SOLAR_DONOR = {"이천": "서울"}          # 일사 미관측 지점 → 가장 가까운 일사 관측 지점


def _fetch(url, cache_name, as_text=False):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / cache_name
    if p.exists():
        return p.read_text(encoding="utf-8") if as_text else json.loads(p.read_text(encoding="utf-8"))
    with urllib.request.urlopen(url, timeout=60) as r:
        body = r.read().decode("utf-8", errors="replace")
    if as_text and body.lstrip().startswith("{"):          # API허브 오류(JSON)는 캐시하지 않는다
        raise RuntimeError(f"기상청 API 오류: {body[:200]}")
    p.write_text(body, encoding="utf-8")
    return body if as_text else json.loads(body)


def openmeteo_year(site, start=DEFAULT_START, end=DEFAULT_END):
    _, lat, lon = SITES[site]
    url = ("https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(dict(
        latitude=lat, longitude=lon, start_date=start, end_date=end,
        hourly="temperature_2m,relative_humidity_2m,shortwave_radiation", timezone="Asia/Seoul")))
    h = _fetch(url, f"om_year_{site}_{start}_{end}.json")["hourly"]
    return pd.DataFrame(dict(time=pd.to_datetime(h["time"]), T=h["temperature_2m"], RH=h["relative_humidity_2m"],
                             solar=h["shortwave_radiation"], site=site, source="Open-Meteo(ERA5)"))


def kma_apihub_year(site, key, start=DEFAULT_START, end=DEFAULT_END):
    """기상청 API허브 ASOS 시간자료(kma_sfctm3, 한 번에 31일까지). 응답은 공백 구분 텍스트(#으로 시작하는 줄은 설명).
    열 순서는 명세(specs/01-surface-obs/01-asos/01-surface-obs-data/02-hourly-data-period.yml)와 2026-11-27 실제 응답으로 확인:
    TA 기온 = 12번째(0부터 11), HM 습도 = 14번째(13). SI 일사(MJ/m², 1시간)는 앞쪽 WW·CT 칸에 공백이 섞일 수 있어
    뒤에서 12번째로 읽는다(SI 뒤 11칸: ST_GD TS TE_005 TE_01 TE_02 TE_03 ST_SEA WH BF IR IX).
    결측은 -9(습도·일사) 또는 -99(기온) — 기온은 영하 9도가 있을 수 있어 -99 이하만 결측으로 본다."""
    stn = SITES[site][0]
    frames = []
    for s, e in _month_ranges(start, end):
        url = ("https://apihub.kma.go.kr/api/typ01/url/kma_sfctm3.php?" + urllib.parse.urlencode(dict(
            tm1=s.strftime("%Y%m%d0000"), tm2=e.strftime("%Y%m%d2300"), stn=stn, help=0, authKey=key)))
        txt = _fetch(url, f"kma_{stn}_{s:%Y%m}.txt", as_text=True)
        rows = [ln.split() for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]
        for r in rows:
            if len(r) < 24 or not r[0].isdigit():
                continue
            ta, hm, si = _num(r[11]), _num(r[13], lo=0), _num(r[-12], lo=0)
            frames.append(dict(time=pd.to_datetime(r[0], format="%Y%m%d%H%M"), T=ta, RH=hm, solar=si * 1e6 / 3600))
    df = pd.DataFrame(frames)
    df["site"] = site; df["source"] = "기상청 API허브 ASOS"
    return df


def datagokr_year(site, key, start=DEFAULT_START, end=DEFAULT_END):
    """공공데이터포털 '기상청_지상(종관, ASOS) 시간자료 조회서비스'. ta 기온, hm 습도, icsr 일사(MJ/m², 1시간 합)."""
    stn = SITES[site][0]
    out = []
    for s, e in _month_ranges(start, end):
        page = 1
        while True:
            q = dict(serviceKey=key, pageNo=page, numOfRows=999, dataType="JSON", dataCd="ASOS", dateCd="HR",
                     startDt=s.strftime("%Y%m%d"), startHh="00", endDt=e.strftime("%Y%m%d"), endHh="23", stnIds=stn)
            url = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList?" + urllib.parse.urlencode(q, safe="%")
            js = _fetch(url, f"dgk_{stn}_{s:%Y%m}_{page}.json")
            body = js["response"]["body"]
            items = body["items"]["item"] if body.get("items") else []
            for it in items:
                out.append(dict(time=pd.to_datetime(it["tm"]), T=_num(it.get("ta")), RH=_num(it.get("hm")),
                                solar=_num(it.get("icsr")) * 1e6 / 3600))
            if page * 999 >= int(body.get("totalCount", 0)):
                break
            page += 1
    df = pd.DataFrame(out)
    df["site"] = site; df["source"] = "공공데이터포털 기상청 ASOS"
    return df


def _num(x, lo=-99.0):
    """숫자로 바꾸고 결측 표시를 NaN으로. lo 이하(기본 -99, 습도·일사는 0 미만)는 결측."""
    try:
        v = float(x)
        return np.nan if (v <= -99 or v < lo) else v
    except (TypeError, ValueError):
        return np.nan


def _month_ranges(start, end):
    s = pd.Timestamp(start)
    while s <= pd.Timestamp(end):
        e = min(s + pd.offsets.MonthEnd(0), pd.Timestamp(end))
        yield s, e
        s = e + pd.Timedelta(days=1)


def get_hourly(source="auto", sites=tuple(SITES), start=DEFAULT_START, end=DEFAULT_END):
    """거점별 1년치 시간별 외기(time, T, RH, solar[W/m²], site, source). 결측은 시간 보간, 일사 결측(야간)은 0."""
    k1, k2 = os.environ.get("KMA_APIHUB_KEY"), os.environ.get("DATA_GO_KR_KEY")
    frames = []
    for site in sites:
        if source in ("auto", "kma") and k1:
            df = kma_apihub_year(site, k1, start, end)
        elif source in ("auto", "datagokr") and k2:
            df = datagokr_year(site, k2, start, end)
        elif source in ("auto", "openmeteo"):
            df = openmeteo_year(site, start, end)
        else:
            raise RuntimeError(f"{source} 키가 없습니다(KMA_APIHUB_KEY / DATA_GO_KR_KEY)")
        df = df.sort_values("time").reset_index(drop=True)
        df[["T", "RH"]] = df[["T", "RH"]].interpolate(limit_direction="both")
        df["solar"] = df.solar.clip(lower=0)
        frames.append(df)
    W = pd.concat(frames, ignore_index=True)
    # 일사를 관측하지 않는 지점(예: 이천 203)은 가장 가까운 일사 관측 지점 값을 쓰고 출처에 남긴다
    for site, donor in SOLAR_DONOR.items():
        m = W.site == site
        if m.any() and W.loc[m, "solar"].fillna(0).max() == 0 and (W.site == donor).any():
            d = W[W.site == donor].set_index("time").solar
            W.loc[m, "solar"] = d.reindex(W.loc[m, "time"]).values
            W.loc[m, "source"] = W.loc[m, "source"] + f" (일사는 {donor} 값)"
    W["solar"] = W.solar.fillna(0)
    return W


def trip_drivers(W, site, start_time, dur_s, dt=10.0):
    """출발 시각부터 dur_s초 동안 dt초 간격의 외기·습도·일사(시간값 선형 보간)."""
    w = W[W.site == site]
    t0 = (w.time - pd.Timestamp(start_time)).dt.total_seconds().values
    t = np.arange(0, dur_s + dt, dt)
    return (np.interp(t, t0, w["T"].values), np.interp(t, t0, w.RH.values), np.interp(t, t0, w.solar.values))


# ───────────── 해외 외기 시나리오(열대 스트레스 시험, 2026-11-27) ─────────────
# 위밋의 해외 확장(싱가포르·대만·베트남 법인, 더벨 2025-10-01 등)에 맞춰, 한국 실데이터로 학습한 엔진이 열대·아열대 외기에서도
# 버티는지 보는 '스트레스 시험'용. 배경 운행은 한국 기록 그대로라 해외 데이터가 아니다(외기가 만드는 사건 편차만 바뀜).
# 관측소 공식 자료 대신 Open-Meteo ERA5 재분석(키 불필요)을 쓰고, 시각은 현지 시간(출발 시각대가 현지 기준이 되도록).
OVERSEAS = {"싱가포르": (1.352, 103.820, "Asia/Singapore"), "호치민": (10.823, 106.630, "Asia/Ho_Chi_Minh"),
            "하노이": (21.028, 105.854, "Asia/Bangkok"), "타이베이": (25.033, 121.565, "Asia/Taipei")}


def get_overseas(sites=tuple(OVERSEAS), start=DEFAULT_START, end=DEFAULT_END):
    frames = []
    for site in sites:
        lat, lon, tz = OVERSEAS[site]
        url = ("https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(dict(
            latitude=lat, longitude=lon, start_date=start, end_date=end,
            hourly="temperature_2m,relative_humidity_2m,shortwave_radiation", timezone=tz)))
        h = _fetch(url, f"om_year_{site}_{start}_{end}.json")["hourly"]
        df = pd.DataFrame(dict(time=pd.to_datetime(h["time"]), T=h["temperature_2m"], RH=h["relative_humidity_2m"],
                               solar=h["shortwave_radiation"], site=site, source="Open-Meteo(ERA5, 해외 시나리오)"))
        df[["T", "RH"]] = df[["T", "RH"]].interpolate(limit_direction="both")
        df["solar"] = df.solar.clip(lower=0).fillna(0)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
