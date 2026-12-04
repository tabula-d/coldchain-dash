"""유형별 하루 주문과 운행 계획 (2026-11-29, 설계 4절, 결정 G-0b).

유형 값은 조사 F 0-2 표(정차·정차 시간·문 열림·출발 시각), 조사 W(사건), 조사 X(상차·예냉)에서 왔다. 등급 E = 근거, A = 가정.
make_day(type, rng, date) → 하루치 시나리오(출발지, 차량 수, 주문 목록). 주문 = 배송지 위치·정차 시간·문 열림 계획·시간창·하역 비율.
plan_route(day, order_ids, seq, depart, vehicle) → sim.run_trip 이 받는 계획(도착 분, 정차, 대기, km).
"""
import numpy as np
import pandas as pd

from 이도겸.routesim import places as PL, roads

PL.DEPOTS.setdefault("seoul", (37.493, 127.110))      # 급식 근거리 출발지(가정: 서울 동남권 도매시장 일대)

TYPES = {
    # stops: (최소, 최대, 중앙) 차량당 정차, service: 정차 시간(분) 범위, opens: 정차당 문 열림 횟수, open_min: 1회 문 열림(분),
    # depart: 출발 시각 후보(시), window: 시간창, site: 날씨 거점, depot, region 필터, kinds: 칸 구성 비율
    "T1": dict(stops=(4, 25, 10), service=(5, 15), opens=(1, 2), open_min=(1.0, 4.0), depart=list(range(21, 24)) + list(range(0, 7)),
               window=None, site="seoul", depot=["icheon", "yongin", "seoul"], region=None, kinds={"chilled": 0.8, "frozen": 0.2}, grade="E(F 0-2 표), 문 열림 길이 A",
               open_real=True, fleet=(3, 8), shop_window=((0.07, (0.0, 6.0)), (0.37, (5.0, 8.0)), (1.0, (0.0, 9.5))), multi=True, shift=(-2, -1, 1)),
               # 조사 AA: 마감 '다음날 오전 중'(E), 30%는 5~8시만(A, 0.1~0.5), 상가 06시 진입 제한 7%(A), 2회전 15%(A), 출발 −2~+1 h     # v2: 차량 3~8대(A), 식당 입고 30%는 5~8시·나머지 9:30 전(A), 정차 12곳 넘으면 2회전(A), 근거리 출발지 추가
    "T2": dict(stops=(3, 8, 5), service=(15, 25), opens=(1, 2), open_min=(2.0, 8.0), depart=[5, 6], window=(6.0, 8.5), site="seoul",   # 시간창: 검수 08:00~08:30 몰림(조사 D)·늦어도 08:30, 이른 쪽 06:00은 가정 A(7:30 시작이면 차량당 5곳×30분이 안 들어감)
               depot=["seoul", "icheon"], region=None, kinds={"chilled": 0.85, "frozen": 0.15}, grade="E(F, 검수 20분 원문), 문 열림 길이 A",
               open_real=True, open_mult=1.2, fleet=(2, 5), shift=(-0.5, 0.5)),     # 급식은 검수 동안 더 길게(× 1.2, 가정 A)            # 급식: 입회 검수 시각에 묶임 ±0.5 h(조사 AA 7)
    "T3": dict(stops=(3, 20, 10), service=(5, 15), opens=(2, 2), open_min=(2.0, 6.0), depart=[16, 18, 20, 22, 23, 3, 4, 12, 14],
               window=None, site=None, depot=["icheon"], region=["daejeon", "busan"], kinds={"chilled": 0.35, "frozen": 0.65},
               grade="E(F: 16~24시 55%·03~05시 20%·낮 25%, 피박스 회수 2회), 냉동 비중 A", open_real=True, fleet=(2, 6), shift=(-2, -1, 1, 2)),
    "T5": dict(stops=(25, 45, 35), service=(4, 6), opens=(1, 1), open_min=(1.0, 1.5), depart=[23, 0, 1], window=None, site="seoul",
               depot=["yongin"], region=None, kinds={"chilled": 0.9, "frozen": 0.1}, grade="E(F: 시간당 8~10·한 집 4~6분·문 1~1.5분)", fleet=(3, 6), shift=(0.5,)),
    "T6": dict(stops=(1, 3, 2), service=(20, 60), opens=(1, 1), open_min=(15.0, 45.0), depart=[22, 23, 0, 1, 2], window=None, site=None,
               depot=["icheon"], region=["daejeon", "busan"], kinds={"chilled": 0.5, "frozen": 0.5}, grade="E(F·D: 1~3착, 하역 20~60분, 대기 1~8 h)", fleet=(2, 4), shift=(-2, -1, 1, 2)),
}
_PLACES = {}
# 배송 구조 흔들기(사전 등록 변경 8): 환경 변수 ROUTESIM_STRUCT="stops=1.5,service=0.5" 로 정차 수·정차 시간 배수. 기본 1배.
import os as _os
STRUCT = {"stops": 1.0, "service": 1.0}
for _kv in filter(None, _os.environ.get("ROUTESIM_STRUCT", "").split(",")):
    _k, _v = _kv.split("="); STRUCT[_k.strip()] = float(_v)
# v2 운행 길이 보정(calib_length.py, 실데이터 0~80% 운행 길이 분포에 맞춘 정차 수 배수). 환경 변수 ROUTESIM_LEN_STOPS 가 있으면 그 값(보정 격자용).
LEN_STOPS = 1.0
_cl = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "out", "routesim", "calib_length.json")
if _os.environ.get("ROUTESIM_LEN_STOPS"):
    LEN_STOPS = float(_os.environ["ROUTESIM_LEN_STOPS"])
elif _os.path.exists(_cl):
    import json as _json
    LEN_STOPS = float(_json.load(open(_cl, encoding="utf-8"))["stops_mult"])
OPEN_REAL = {"chilled": (7.39, 6.16), "frozen": (6.90, 5.77)}     # 정차당 문 열림 평균·표준편차(분, 박명수 2017, 조사 E 0장)
REALOAD_MIN = (20.0, 60.0)      # 2회전 재상차 시간(분, 도크 문 열림, 조사 AA 3·D: 상차 20분~2시간)


def places(t):
    key = "T3" if t == "T6" else t
    if key not in _PLACES:
        _PLACES[key] = PL.fetch(key)
    return _PLACES[key]


def peak_season(date):
    """성수기(조사 W20): 설·추석 전 2주, 12월 15~31일. 2026년 설 2/17, 추석 9/25(양력)."""
    d = pd.Timestamp(date)
    for h in (pd.Timestamp("2026-02-17"), pd.Timestamp("2026-09-25")):
        if pd.Timedelta(days=0) <= h - d <= pd.Timedelta(days=14):
            return True
    return d.month == 12 and d.day >= 15


def school_day(date):
    """급식(T2)은 학기 중 평일만(설계 4절 '방학 달력'). 방학(1~2월, 7월 21일~8월 19일, 12월 27일~)과 주말은 가까운 다음 학기 평일로 옮긴다.
    난수를 더 뽑지 않는 결정적 변환이라 공통 난수 순서는 그대로다. 방학 날짜는 서울 초중고 평균 학사 일정 근사(가정)."""
    d = pd.Timestamp(date)
    if d.month in (1, 2):
        d = pd.Timestamp(year=d.year, month=3, day=2) + pd.Timedelta(days=(d.dayofyear % 28))
    elif (d.month == 7 and d.day >= 21) or (d.month == 8 and d.day < 20):
        d = pd.Timestamp(year=d.year, month=8, day=20) + pd.Timedelta(days=(d.dayofyear % 21))
    elif d.month == 12 and d.day >= 27:
        d = pd.Timestamp(year=d.year, month=12, day=1) + pd.Timedelta(days=(d.day % 20))
    while d.dayofweek >= 5:
        d += pd.Timedelta(days=1)
    return d


def make_day(t, rng, date, n_veh=None):
    """하루 시나리오: 차량 n_veh대 몫의 주문(None이면 유형별 차량 대수 범위에서 뽑음, v2). 배송지는 그 유형의 OSM 위치에서 출발지 가까운 권역으로 뽑는다."""
    P = TYPES[t]
    n_veh_draw = int(rng.integers(P["fleet"][0], P["fleet"][1] + 1))
    n_veh_draw = max(1, int(round(n_veh_draw * float(_os.environ.get("ROUTESIM_FLEET", "1")))))     # 확인 실행: 실제 센터 규모(조사 AA 1)
    n_veh = n_veh_draw if n_veh is None else n_veh
    depot = P["depot"][int(rng.integers(len(P["depot"])))]
    pl = places(t)
    if P["region"]:
        reg = P["region"][int(rng.integers(len(P["region"])))]
        pl = pl[pl.region == reg]
    site = P["site"] or reg
    kind_hint = "chilled" if rng.random() < P["kinds"]["chilled"] else "frozen"
    lo, hi, med = P["stops"]
    sm = STRUCT["stops"] * (1.0 if t in ("T6",) else LEN_STOPS) * (1.12 if peak_season(date) else 1.0)   # 성수기 정차 × 1.1~1.15(W20)
    per = [max(1, int(np.clip(rng.lognormal(np.log(med * sm), 0.4), max(1, round(lo * sm)), max(1, round(hi * sm))))) for _ in range(n_veh)]
    n = sum(per)
    # 권역: 무작위 중심점 주변(반경 약 8 km)에서 뽑아 한 차가 도는 범위를 현실적으로
    c = pl.iloc[int(rng.integers(len(pl)))]
    dd = np.hypot((pl.lat - c.lat) * 111, (pl.lon - c.lon) * 88)
    cand = pl[dd < 8] if (dd < 8).sum() >= n else pl.iloc[np.argsort(dd.to_numpy())[:max(n, 5)]]
    pick = cand.sample(n, replace=len(cand) < n, random_state=int(rng.integers(1 << 30)))
    orders = []
    for k, (_, r) in enumerate(pick.iterrows()):
        svc = float(rng.uniform(*P["service"])) * STRUCT["service"]
        u_long, m_long = rng.random(), rng.uniform(1.5, 2.0)
        if t == "T3" and u_long < 0.2:                 # 매장 안 입고 긴 꼬리(조사 W8·F): 정차의 20%에서 × 1.5~2
            svc *= m_long
        n_open = int(rng.integers(P["opens"][0], P["opens"][1] + 1))
        z, u_open = rng.standard_normal(), rng.uniform(*P["open_min"])
        if P.get("open_real"):                           # v2: 정차당 총 문 열림 = 국내 실측 로그정규(박명수 2017: 냉장 7.39±6.16, 냉동 6.90±5.77분, 조사 E)
            mu, sd = OPEN_REAL[kind_hint]
            s2 = np.log(1 + (sd / mu) ** 2)
            tot_open = float(np.clip(np.exp(np.log(mu) - s2 / 2 + np.sqrt(s2) * z) * P.get("open_mult", 1.0), 0.5, svc * 0.9))
        else:
            tot_open = float(u_open) * n_open
        opens = []
        for q in range(n_open):
            ol = tot_open * (0.6 if (n_open == 2 and q == 0) else (0.4 if n_open == 2 else 1.0))
            o0 = 0.5 if q == 0 else max(svc - ol - 0.5, 1.0)
            opens.append((o0, ol, 1.0 if rng.random() < 0.7 else 0.5))        # 후문 70%·측문 30%(가정)
        uw = rng.random()
        win = P["window"]
        if P.get("shop_window"):                       # v2 식당 입고 시간대
            for share, w in P["shop_window"]:
                if uw < share:
                    win = w; break
        orders.append(dict(oid=k, lat=r.lat, lon=r.lon, service=svc, opens=opens,
                           window=win, school=(t == "T2" and str(r.get("cat", "")).startswith("amenity=school"))))
    kind = kind_hint
    if t == "T2":
        date = school_day(date)
    dep_h = P["depart"][int(rng.integers(len(P["depart"])))]
    if P.get("shop_window") and not (2 <= dep_h <= 6):   # v2: 밤 출발 식자재는 무인 입고(열쇠 보관·냉장고 직입고, 조사 E) → 시간창 없음
        for o in orders:
            o["window"] = None
    day = dict(type=t, depot=depot, site=site, date=pd.Timestamp(date), per_vehicle=per, orders=orders, kind=kind,
               depart_h=dep_h, reload_min=float(rng.uniform(*REALOAD_MIN)), multi_u=rng.random(len(orders)).tolist())
    # v3(변경 13): 배차 쪽 예보 난수 — 난수열을 더 쓰지 않도록 그날 값에서 정한다(같은 시나리오 = 같은 예보, 정책 사이 같음)
    import zlib
    day["fc_seed"] = zlib.crc32(f"{t}|{site}|{pd.Timestamp(date).date()}|{dep_h}|{len(orders)}|{orders[0]['lat'] if orders else 0:.6f}".encode())
    return day


def matrices(day):
    coords = [PL.DEPOTS[day["depot"]]] + [(o["lat"], o["lon"]) for o in day["orders"]]
    D, T = roads.table(coords)
    # 변경 13-2: 구간별 사고 위험 배수·결빙 지점 수(공공데이터, hazard). 자료가 없으면 1·0
    from 이도겸.routesim import hazard as HZ, sim as _sim
    N, Lk, C = HZ.arc_counts(coords)
    rho = (_sim.road_rates() or {}).get("rho_acc")
    day["acc_N"], day["acc_L"], day["icy_C"] = N, Lk, C
    if HZ.available() and rho:
        day["haz"] = HZ.haz_from(N, Lk, rho)
    else:
        day["haz"] = np.ones_like(N)
    return D, T


def _haz(day, a, b):
    """구간 a→b(행렬 번호)의 사고 배수·결빙 지점 수·원자료(사고 수, 길이)."""
    if "haz" not in day:
        return dict(haz=1.0, icy=0.0, acc_n=0.0, acc_L=0.0)
    n_ = float(day["acc_N"][a, b])
    return dict(haz=float(day["haz"][a, b]), icy=float(day["icy_C"][a, b]), acc_n=n_, acc_L=float(day["acc_L"][a, b]), acc_ok=bool(np.isfinite(n_)))


def plan_route(day, seq, D, T, depart, waits=None, unload_total=0.85, batch_doors=False, precool=False):
    """seq: 주문 번호 순서. 거리·시간 행렬(0 = 출발지). 시간창이 있으면 이르면 기다린다(시동 켜 둠).
    v2: batch_doors = 정차 중 여러 번 열 문을 한 번에(같은 총 시간), precool = 도착 15분 전 예냉,
        정차가 그 유형의 multi_min 을 넘으면 절반 뒤 물류센터로 돌아와 재상차(도크 문 열림)하고 2회전."""
    stops, t, km, prev = [], 0.0, 0.0, 0
    # 2회전(조사 AA 3): 그 노선 첫 주문의 난수로 정함(정책이 같은 주문을 첫 정차로 두면 같은 결정) — 확률 p_multi, 정차 4곳 이상
    from 이도겸.routesim import sim as _sim
    multi = TYPES.get(day["type"], {}).get("multi") and len(seq) >= 4 and day.get("multi_u") and day["multi_u"][seq[0]] < _sim.A("p_multi")
    split = len(seq) // 2 if multi else None
    wave_n = [split, len(seq) - split] if split else [len(seq)]
    for j, oid in enumerate(seq):
        if split is not None and j == split:          # 2회전: 물류센터 복귀 → 재상차(도크, 문 반쯤 열림 정도 0.4)
            hour = (depart + pd.Timedelta(minutes=t)).hour
            t += float(roads.travel_min(T[prev, 0], D[prev, 0], hour)); km += D[prev, 0] / 1000.0
            rl = day.get("reload_min", 30.0)
            stops.append(dict(arrive=t, service=rl, opens=[(0.5, rl * 0.6, 0.4)], unload=-unload_total, wait=0.0, oid=-1, depot=True, leg_km=D[prev, 0] / 1000.0, **_haz(day, prev, 0)))
            t += rl; prev = 0
        o = day["orders"][oid]
        wv = wave_n[0] if (split is None or j < split) else wave_n[1]
        hour = (depart + pd.Timedelta(minutes=t)).hour
        t += float(roads.travel_min(T[prev, oid + 1], D[prev, oid + 1], hour)); km += D[prev, oid + 1] / 1000.0
        leg_km = D[prev, oid + 1] / 1000.0; hz = _haz(day, prev, oid + 1)
        wait = (waits or {}).get(oid, 0.0)
        pw = wait                                          # 정책 대기(회복 대기, P4b·P3·P1R)
        win_open = None
        if o["window"]:
            arr_h = (depart + pd.Timedelta(minutes=t))
            open_at = arr_h.normalize() + pd.Timedelta(hours=o["window"][0])
            if open_at < arr_h - pd.Timedelta(hours=12):
                open_at += pd.Timedelta(days=1)
            early = (open_at - arr_h).total_seconds() / 60.0
            win_open = t + early                           # 시간창 여는 시각(출발 기준 분) — 실제로 일찍 오면 그때까지 기다린다(sim.timeline)
            wait = max(wait, early) if early > 0 else wait
        t += wait
        op = o["opens"]
        batched = False
        if batch_doors and len(op) > 1:                # 한 번에 열고 닫기: 한 번으로 합침. 총 연 시간 × batch_save 는 sim 에서(가정 흔들기 반영)
            op = [(0.5, float(sum(x[1] for x in op)), max(x[2] for x in op))]; batched = True
        stops.append(dict(arrive=t, service=o["service"], opens=op, unload=unload_total / max(wv, 1), wait=wait, pw=pw, oid=oid, win_open=win_open,
                          school=bool(o.get("school")), batched=batched, leg_km=leg_km, **hz))
        t += o["service"]
        prev = oid + 1
    t_back = float(roads.travel_min(T[prev, 0], D[prev, 0], (depart + pd.Timedelta(minutes=t)).hour))
    # 열 기록은 마지막 정차 뒤 30분까지(빈 차 복귀는 손실 아님), km·업무 시간은 복귀 전체(검토 29)
    return dict(depart=depart, stops=stops, end=t + min(t_back, 30.0), end_work=t + t_back, site=day["site"], type=day["type"],
                precool_before=10.0 if precool else 0.0, km=km + D[prev, 0] / 1000.0, back=_haz(day, prev, 0))


def cool_depart(day, depart, D, T, n_veh):
    """v2 출발 시각 조정: 유형이 허용하면(shift) 출발을 −2~+2시간 중, 예상 운행 시간 동안 외기 평균이 가장 낮은 때로 옮긴다(같으면 그대로)."""
    opts = TYPES[day["type"]].get("shift") or ()
    if not opts:
        return depart
    from 이도겸.routesim import sim
    W = sim.forecast(day["site"], day.get("fc_seed"))["T"]          # v3: 배차 쪽은 예보만 본다
    n = len(day["orders"]); est = (np.mean(T[0, 1:]) / 60.0 * 1.3 + np.mean([o["service"] for o in day["orders"]])) * n / max(n_veh, 1)
    best, bt = depart, np.inf
    for dh in (0,) + tuple(opts):
        d = depart + pd.Timedelta(hours=dh)
        ts = pd.date_range(d.floor("h"), d + pd.Timedelta(minutes=est), freq="h")
        v = float(W.reindex(ts).mean())
        if v < bt - 0.3:                               # 0.3℃ 넘게 시원할 때만 옮김
            best, bt = d, v
    return best


def nearest_seq(D, ids):
    """현장 관행 대리(R1 고정 코스): 출발지에서 가장 가까운 곳부터 차례로(가정 — 실제 고정 순번을 대신)."""
    left, seq, cur = list(ids), [], 0
    while left:
        nxt = min(left, key=lambda o: D[cur, o + 1]); seq.append(nxt); left.remove(nxt); cur = nxt + 1
    return seq
