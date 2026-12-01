"""냉동·냉장 탑차 시뮬레이터 (정답이 있는 시험 데이터).

채널마다 공기·화물 2-노드 열 모델:
  dTair = ins*(Ta-Tair)/tau_w + door_k*door*(Ta-Tair)/tau_d + (Tcargo-Tair)/tau_ac - on*cool + heat
  dTcargo = (Tair-Tcargo)/tau_ca,   cool = min(q*q_scale*cap, (Tair-Tsp)/tau_c)
ins·q_scale·door_k는 차량마다 다르다(단열 노후, 냉동기 능력, 문 개방 열 유입).
정차 중 시동을 끄면 냉동기도 멈춘다(국내 소형 탑차는 엔진 직결식이 기본, 종합 조사 7.1).

가정값과 근거(조사 A, 반영요청 B·C, 2026-11-20)
- 사건 기저율: config.SIM_SCENARIOS. "real"(냉동기 고장 0.2%/차량·운행, 예냉 불량 7.5% 등)과
  탐지 성능을 재기 위해 사건을 늘린 "enriched"(조사 A 0절).
- 고객 구성(C 2.3): 식자재·단체급식(다중배송) 61%, 3PL·운송사(간선) 22%, 프랜차이즈 2%, 나머지 15%는 편의점형으로
  가정. 매뉴얼 실데이터 예시가 냉동 위주라 1구획 차량의 70%를 냉동으로 둔다.
- 운행 = 기사의 하루 근무(C 1.2): 근무 8~12시간 + 중간 휴식 30~60분(운행 상태 '휴식중', 수집은 계속).
  5%는 운행 종료를 잊어 근무 뒤 2~4시간 주차(시동 끔)가 같은 운행으로 이어진다.
- 정차 중 시동 끔: 차량 75%는 정차의 0~10%, 25%는 30~70%(혼합분포, 추정).
- 정차 패턴(조사 A 5.3): 다중배송 8~20정차·문 개방 lognormal(평균 7분, SD 6분, 전북 실측), 편의점 10~15정차·
  1회 3~5분·하루 2편, 프랜차이즈 8~14정차, 간선 2~5정차·체류 11~17분.
- 제상(조사 A 5.1, B 2번): 국산형 = 냉동기 가동시간 누적 3시간(일부 1.5~2.5시간)마다 {1, 2, 10}분 핫가스,
  수입형 = 1~8시간마다 약 5분. 시동 끈 정차 중에는 주기 시계가 멈춘다. 착상이 쌓일수록 냉동 능력 저하(제상 직전
  -20~30%), 문을 2분 넘게 열거나 1시간에 3회 이상 배달하면 착상 1.5배. 정차와 겹친 제상은 원인 라벨 '모호'(E6).
  제상 상승 크기(heat)는 근거가 없어 예전 값 — 실데이터로 보정할 대상.
- 예냉 부족(B 3번): 출발 공기온도 = 설정 + 8~14℃, 원인 라벨은 출발 후 30분(E4). 냉각 속도 약 1~2℃/분으로
  국내 1톤 탑차 측정(부하 시 상온→0℃ 15분, 약 1.7℃/분)과 같은 수준.
- 설정 오류(E5): 냉동 채널 설정 0~5℃, 냉장 채널 설정 -6~-3℃. 라벨·범위 불일치(C 2.1): 냉동 화물인데 범위가
  -10~5℃('냉장' 라벨)로 잡힌 차량. 운행 중 채널 용도(라벨) 변경도 넣는다 — 엔진은 라벨 대신 범위로 판단한다.
- 같은 칸 2프로브(C 2.1): 1구획 차량의 30%는 채널 2가 같은 칸의 다른 위치 센서(문 쪽, 더 따뜻하고 문 영향 큼).
- 기록 조작(E9): 기록값이 평탄(SD 0.02℃), 실제로는 정차 중 냉각기를 자주 끈다. 실제 온도는 T_true.
- 결측 두 종류(C 1.3, 회신·책자 p.71·85~87·부록 p.202~206):
  앱 종료(app_off) = 온도·위치 모두 영구 결측. BLE 단절 = 메모리 링커면 링커에 저장 → 재연결 때 index 순서로 일괄
  전송(용량을 넘으면 FIFO로 앞부분 삭제, 용량 30~120분 가정), 구형 링커면 영구 결측. 일부 링커는 시계가 어긋나
  재전송 기록의 측정 시각이 ±2분 틀린다(재연결 때 보정). 겹치면 실시간 값을 우선한다.
- 수신 간격(C 1.4): 물리는 10초 간격으로 풀고, 기록은 차량별로 0~20%(정차 중 +20%p)를 빠뜨리고 측정 시각에
  ±2초 지터를 준다. 실제 실효 간격(3~7초)보다 성기다 — 계산량 때문. 특징은 시간 기준이라 간격에 묶이지 않는다.
- GPS(C 1.1): 지역 거점에서 출발해 속도·방향으로 움직이는 궤적 + 잡음 8m + 가끔 튐. 실제 데이터에 속도 칸이 없으므로
  엔진은 stops.detect로 정차를 검출해 쓴다(진짜 정차는 stopped_true).
- 지역별 외기(C 4절, 966): 수도권·영남·호남. 실제 기온을 쓰면 지역 좌표로 Open-Meteo를 받는다.
- 등록 업무시간(C 1.5): 차량 등록의 업무시간(앱 v2.1.4부터 근무시간에만 알림). 실제 근무보다 짧을 수 있다.
- 기록계 센서 위치(조사 A 5.2): 70%는 냉각기 흡기구(냉기를 직접 받는 곳). 냉동기가 돌면 토출 냉기를 많이 보므로
  문 개방 상승이 작게, 제상·시동 끔 상승은 크게 보인다. 이탈 판정은 이 기록계 값(T_true, 조작 전), 제품 손실은
  적재함 공기(T_box)로 본다 — 기록계가 적재물 최악값을 과소평가하는 효과가 평가에 남는다.
- 가상 제품온도(B 6번): 적재함 공기를 1차 지연(냉장 2h·냉동 2.5h)으로 거른 Tp_true와 유통기한 초과 소모 dF_true.
"""
import numpy as np
import pandas as pd

from coldeye.config import SIM_SCENARIOS
from coldeye.core.excursion import out_flag
from coldeye.loss.product import CHILLED_ITEMS, ITEMS, TAU_MIN, excess_consumption, initial_product_temp, product_temp

DT = 10 / 60  # 분 (물리 계산 간격)
LOGN_MU, LOGN_SIG = 1.6705, 0.742   # 문 개방 lognormal: 평균 7분, SD 6분
PROFILES = ("multidrop", "linehaul", "convenience", "franchise")
PROFILE_P = (0.61, 0.22, 0.15, 0.02)
GROUP = {"multidrop": "식자재·급식", "linehaul": "3PL·운송", "convenience": "편의점형(기타)", "franchise": "프랜차이즈"}
REGIONS = {"수도권": (37.55, 126.98, 0.0), "영남": (35.18, 129.08, 1.5), "호남": (35.16, 126.85, 1.0)}
# tau_d: 문 개방 때 적재함 공기가 외기 쪽으로 가는 시간상수(분). 냉동은 커튼 등으로 느리다고 보고 6분 —
# 매뉴얼 예시(이탈 기록 비율 0~20%, 냉동 차량 평균 -17.7~-24℃)에 맞춘 보정값(근거 약함)
SPEC = {"frozen": dict(tsp=-22.0, lower=-99.0, upper=-18.0, q=0.7, tau_d=6.0),
        "chilled": dict(tsp=3.0, lower=0.0, upper=10.0, q=0.9, tau_d=3.0)}
SENSOR_W = 0.75   # 흡기구 센서가 토출 냉기를 보는 비중(보정값, 근거 약함)


def make_fleet(n=200, seed=0, dates=None, scenario="enriched"):
    """dates: 운행 날짜 목록(있으면 차량마다 하나씩 배정). scenario: config.SIM_SCENARIOS 키."""
    sc = SIM_SCENARIOS[scenario]
    rng = np.random.default_rng(seed)
    U = lambda a, b: rng.uniform(a, b, n)
    B = lambda p: rng.random(n) < p
    v = pd.DataFrame({"vid": np.arange(n)})
    v["scenario"] = scenario
    v["dual"] = B(0.4)
    v["kind1"] = np.where(v.dual, "frozen", np.where(B(0.7), "frozen", "chilled"))
    v["probe2"] = ~v.dual & B(0.3)                       # 같은 칸 2프로브
    v["profile"] = rng.choice(PROFILES, n, p=PROFILE_P)
    v["region"] = rng.choice(list(REGIONS), n, p=[0.6, 0.25, 0.15])
    high = B(0.25)
    v["p_engine_off"] = np.where(high, U(0.3, 0.7), U(0.0, 0.1))
    v["fail_ch"] = np.where(B(sc["p_fail"]), rng.choice([1, 2, 3], n), 0)
    v["precool_bad"] = B(sc["p_precool"])
    v["setting_err"] = B(sc["p_setting_err"])
    v["label_mismatch"] = B(0.03) & ~v.setting_err
    v["label_change"] = B(0.03)
    v["tamper"] = B(sc["p_tamper"])
    v["app_off"] = B(sc["p_app_off"])
    v["gappy"] = B(0.4)
    v["memory_linker"] = B(0.5)
    v["mem_cap_min"] = U(30, 120)
    v["clock_skew"] = np.where(B(0.1), U(-2, 2), 0.0)
    v["p_drop"] = U(0.0, 0.2)
    v["arrival_reg"] = B(0.3)                            # 도착정보를 등록한 고객(대리점 도착 체크가 있음)
    v["amb_offset"] = rng.normal(0, 1.5, n)
    v["start_hour"] = rng.choice([4.0, 5.0, 6.0, 8.0], n)
    v["work_h"] = U(8, 12)
    v["rest_min"] = U(30, 60)
    v["forgot_end"] = B(0.05)
    v["forgot_h"] = U(2, 4)
    v["reg_work_h"] = U(8, 10)                           # 차량 등록의 업무시간 길이(앱 근무시간 알림 기준)
    v["ins"] = U(0.6, 1.6)
    v["q_scale"] = U(0.75, 1.25)
    v["door_k"] = U(0.6, 1.4)
    v["date"] = rng.choice(list(dates), n) if dates else ""
    dom = B(0.8)
    v["fridge"] = np.where(dom, "국산형", "수입형")
    v["defrost_every_h"] = np.where(dom, np.where(B(0.6), 3.0, U(1.5, 2.5)), U(1.0, 8.0))
    v["defrost_min"] = np.where(dom, rng.choice([1.0, 2.0, 10.0], n, p=[0.4, 0.2, 0.4]), 5.0)
    v["frost_loss"] = U(0.2, 0.3)
    v["item_chilled"] = rng.choice(CHILLED_ITEMS, n)
    v["sensor_intake"] = B(0.7)          # 기록계 센서가 냉각기 흡기구(냉기를 직접 받는 곳)에 있음(조사 A 5.2, 비율은 추정)
    return v


def _channels(r):
    """(채널, 실제 용도, 같은 칸 다른 위치 프로브 여부)."""
    chs = [(1, r.kind1, False)]
    if r.dual:
        chs.append((2, "chilled", False))
    elif r.probe2:
        chs.append((2, r.kind1, True))
    return chs


def _schedule(r, S, rng):
    """정차·문 개방·시동·속도·운행 상태·도착 체크·결측 일정."""
    stopped = np.zeros(S, bool); door = np.zeros(S); on = np.ones(S); speed = np.zeros(S)
    cause = np.full(S, "", object); ble = np.zeros(S, bool); app = np.zeros(S, bool)
    arrived = np.zeros(S, bool); status = np.full(S, "운행중", object); door_len = []
    steps = lambda m: max(int(m / DT), 1)
    S_work = S
    rest_at = int(S * rng.uniform(0.3, 0.5)); rest_len = steps(r.rest_min); rest_done = False

    def stop(t, dur_min, door_min, delivery=True):
        d = steps(dur_min)
        if t + d >= S_work:
            return None
        stopped[t:t + d] = True; cause[t:t + d] = "door"
        dl = min(steps(door_min), d - 1)
        door[t + 1:t + 1 + dl] = 1.0; door_len.append((t, door_min))
        if rng.random() < (0.8 if r.tamper else r.p_engine_off):
            on[t:t + d] = 0.0; cause[t:t + d] = "engine_off"
        if r.gappy and rng.random() < 0.35:
            ble[t:t + d] = True
        if delivery and r.arrival_reg:
            arrived[min(t + steps(rng.uniform(0, 1)), S - 1)] = True
        return t + d

    def drive(t, dur_min, spd):
        nonlocal rest_done
        if not rest_done and t >= rest_at:                       # 중간 휴식(운행 상태 '휴식중')
            rest_done = True
            e = min(t + rest_len, S_work)
            stopped[t:e] = True; status[t:e] = "휴식중"; cause[t:e] = "rest"
            if rng.random() < 0.5:
                on[t:e] = 0.0
            t = e
        g = steps(dur_min)
        speed[t:t + g] = spd
        if rng.random() < 0.2:
            speed[t:t + g // 3] = rng.uniform(3, 15)
        return t + g

    lognorm = lambda: float(np.clip(rng.lognormal(LOGN_MU, LOGN_SIG), 0.5, 30))
    t = steps(rng.uniform(5, 20)); speed[:t] = 30
    if r.profile == "multidrop":
        for _ in range(rng.integers(8, 21)):
            dm = lognorm(); t = stop(t, dm + rng.uniform(1, 4), dm)
            if t is None: break
            t = drive(t, rng.uniform(8, 20), rng.uniform(20, 50))
    elif r.profile == "convenience":
        for _ in range(2):                                       # 하루 2편
            for _ in range(rng.integers(10, 16)):
                dm = rng.uniform(3, 5); t = stop(t, dm + rng.uniform(0.5, 2), dm)
                if t is None: break
                t = drive(t, rng.uniform(1, 3), rng.uniform(15, 35))
            if t is None: break
            t = drive(t, rng.uniform(40, 80), rng.uniform(30, 60))   # 센터 복귀·재상차 이동
    elif r.profile == "franchise":
        for _ in range(rng.integers(8, 15)):
            sm = rng.uniform(10, 20); t = stop(t, sm, min(lognorm(), sm - 1))
            if t is None: break
            t = drive(t, rng.uniform(15, 35), rng.uniform(30, 60))
    else:
        for _ in range(rng.integers(2, 6)):
            sm = rng.uniform(11, 17); t = stop(t, sm, min(lognorm(), sm - 1))
            if t is None: break
            t = drive(t, rng.uniform(45, 90), rng.uniform(60, 90))
    end = S_work if t is None else min(drive(t, rng.uniform(20, 60), 40.0), S_work)   # 마지막 정차 뒤 복귀
    speed[end:] = 0.0
    if r.app_off:                                                # 앱 꺼짐: 20~60분 영구 결측 1~2회
        for _ in range(rng.integers(1, 3)):
            a = int(rng.uniform(60, max(end * DT - 60, 61)) / DT); app[a:a + int(rng.uniform(20, 60) / DT)] = True
    return stopped, door, on, speed, cause, ble, app, arrived, status, door_len, max(end, int(60 / DT))


def _defrost(r, S, on, door_len):
    """제상 일정과 착상에 따른 냉동 능력 배수. 반환: (제상 중 여부, 능력 배수)."""
    fast = np.zeros(S, bool)
    starts = np.array([t for t, _ in door_len], int)
    hour = int(60 / DT)
    for t, dm in door_len:
        if dm > 2:
            fast[t:t + hour] = True
    for t in starts:
        if np.sum((starts > t - hour) & (starts <= t)) >= 3:
            fast[t:t + hour] = True
    every = r.defrost_every_h * 60; dur = max(int(r.defrost_min / DT), 1)
    dfr = np.zeros(S, bool); frost = np.zeros(S); clock = 0.0; left = 0
    for s in range(S):
        if left > 0:
            dfr[s] = True; left -= 1
            continue
        clock += DT * on[s] * (1.5 if fast[s] else 1.0)          # 시동 끈 정차 중에는 시계가 멈춘다
        frost[s] = min(clock / every, 1.0)
        if clock >= every:
            left, clock = dur, 0.0
    return dfr, 1.0 - r.frost_loss * frost


def _track(r, speed, S, rng, gps_noise_m, coarse_deg):
    """GPS 궤적: 거점에서 출발, 속도와 천천히 바뀌는 방향으로 이동. 잡음 + 가끔 튐 + 해상도 반올림."""
    lat0, lon0, _ = REGIONS[r.region]
    head = np.cumsum(rng.normal(0, 0.15, S)) + rng.uniform(0, 2 * np.pi)
    step_m = speed * 1000 / 60 * DT
    north = np.cumsum(step_m * np.cos(head)); east = np.cumsum(step_m * np.sin(head))
    lat = lat0 + north / 111_000; lon = lon0 + east / (111_000 * np.cos(np.radians(lat0)))
    lat = lat + rng.normal(0, gps_noise_m, S) / 111_000; lon = lon + rng.normal(0, gps_noise_m, S) / 88_000
    jump = rng.random(S) < 0.002
    lat[jump] += rng.uniform(-0.02, 0.02, jump.sum()); lon[jump] += rng.uniform(-0.02, 0.02, jump.sum())
    if coarse_deg:
        lat = np.round(lat / coarse_deg) * coarse_deg; lon = np.round(lon / coarse_deg) * coarse_deg
    return lat, lon


def simulate(v, ambient=None, seed=0, gps_noise_m=8.0, coarse_deg=0.0):
    """ambient: 시각(시) → 외기 함수, {날짜: 함수}, 또는 {(날짜, 지역): 함수}. None이면 일교차 사인 곡선 + 지역 차이."""
    rng = np.random.default_rng(seed + 1)
    out = []
    for r in v.itertuples(index=False):
        reg_off = REGIONS[r.region][2]
        default = lambda h, o=reg_off: 18 + o + 7 * np.sin((h - 9) / 24 * 2 * np.pi)
        if isinstance(ambient, dict):
            amb = ambient.get((r.date, r.region)) or ambient.get(r.date) or default
        else:
            amb = ambient or default
        S_max = int(r.work_h * 60 / DT)                                # 근무 상한(8~12시간)
        stopped, door, on, speed, cause, ble, app, arrived, status, door_len, S_work = _schedule(r, S_max, rng)
        S = S_work + (int(r.forgot_h * 60 / DT) if r.forgot_end else 0)
        if S > S_max:                                                   # 운행 종료를 잊은 차량: 배열을 늘림
            pad = S - S_max
            stopped, door, on, speed, cause, ble, app, arrived, status = (
                np.r_[x, np.full(pad, f, dtype=getattr(x, "dtype", None))] for x, f in
                ((stopped, True), (door, 0.0), (on, 0.0), (speed, 0.0), (cause, ""), (ble, False), (app, False),
                 (arrived, False), (status, "운행중")))
        else:
            stopped, door, on, speed, cause, ble, app, arrived, status = (
                x[:S] for x in (stopped, door, on, speed, cause, ble, app, arrived, status))
        door_len = [(t, m) for t, m in door_len if t < S]
        if S > S_work:                                                  # 운행 종료를 잊음: 주차(시동 끔), 같은 운행으로 수집
            stopped[S_work:] = True; on[S_work:] = 0.0; cause[S_work:] = "parked"; status[S_work:] = "운행중"
        dfr, cap_frost = _defrost(r, S, on, door_len)
        heat = np.where(dfr, 0.4, 0.0); on = np.where(dfr, 0.0, on)
        cause = np.where(dfr & stopped, "ambiguous", np.where(dfr & (cause == ""), "defrost", cause))
        hour = r.start_hour + np.arange(S) * DT / 60
        Ta = np.array([amb(h) for h in hour]) + r.amb_offset
        Ta_day = float(np.mean([amb(h) for h in range(24)])) + r.amb_offset
        f0 = int(rng.uniform(60, 400) / DT); ramp = int(rng.uniform(60, 120) / DT)
        lat, lon = _track(r, speed, S, rng, gps_noise_m, coarse_deg)
        t_true = np.arange(S) * DT
        # ---- 도착 시각(서버 수신): 실시간이면 측정 시각, BLE 단절은 메모리 링커면 재연결 때, 앱 꺼짐은 영구 결측 ----
        arrival = t_true.copy(); t_rec = t_true + rng.uniform(-2, 2, S) / 60      # 측정 시각 지터 ±2초
        backfill = np.zeros(S, bool)
        if ble.any():
            idx = np.flatnonzero(ble)
            for b in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if r.memory_linker:
                    arrival[b] = t_true[min(b[-1] + 1, S - 1)]; backfill[b] = True
                    lost = len(b) - int(r.mem_cap_min / DT)          # 용량 초과분은 FIFO로 앞부분 삭제
                    if lost > 0:
                        arrival[b[:lost]] = np.nan; backfill[b[:lost]] = False
                    if r.clock_skew:                                 # 링커 시계 오차(재전송 기록만, 재연결 때 보정)
                        t_rec[b] += r.clock_skew
                        clash = (t_rec[b] > t_true[b[-1]] + DT / 2) | (t_rec[b] < t_true[b[0]] - DT / 2)
                        arrival[b[clash]] = np.nan; backfill[b[clash]] = False   # 실시간 기록과 겹치면 실시간 우선
                else:
                    arrival[b] = np.nan
        arrival[app] = np.nan; backfill[app] = False
        drop = rng.random(S) < (r.p_drop + 0.2 * stopped)            # 수신 간격 불규칙(성긴 기록)
        arrival[drop & ~backfill] = np.nan
        lat = np.where(app, np.nan, lat); lon = np.where(app, np.nan, lon)
        dist = np.cumsum(speed * DT / 60)
        reg_end = r.reg_work_h * 60
        chs = _channels(r)
        for ch, kind, probe in chs:
            sp = SPEC[kind]; tsp = sp["tsp"]; lower, upper = sp["lower"], sp["upper"]
            label = "냉동" if kind == "frozen" else "냉장"
            cap = cap_frost.copy(); c = cause.copy(); dk = door_k = r.door_k * (1.3 if probe else 1.0)
            if r.fail_ch in (ch, 3):
                cap[f0:f0 + ramp] *= np.linspace(1, 0, ramp)[: max(0, min(ramp, S - f0))]; cap[f0 + ramp:] = 0.0
                c[f0:] = np.where(np.isin(c[f0:], ["", "defrost"]), "failure", c[f0:])
            if r.setting_err and ch == 1:
                tsp = rng.uniform(0, 5) if kind == "frozen" else rng.uniform(-6, -3)
                c = np.where(c == "", "setting", c)
            if r.label_mismatch and ch == 1 and kind == "frozen":   # 냉동 화물인데 범위가 -10~5℃('냉장' 라벨)
                lower, upper, label = -10.0, 5.0, "냉장"
                c = np.where(c == "", "setting", c)
            Tair = tsp + (rng.uniform(8, 14) if r.precool_bad else rng.uniform(-0.5, 1))
            Tc = sp["tsp"] + rng.uniform(-0.5, 0.5)
            A = np.empty(S); Asen = np.empty(S)
            w = SENSOR_W if r.sensor_intake else 0.0
            for s in range(S):
                cool = min(sp["q"] * r.q_scale * cap[s], max(Tair - tsp, 0) / 3.0)
                dA = (r.ins * (Ta[s] - Tair) / 360 + dk * door[s] * (Ta[s] - Tair) / sp["tau_d"] + (Tc - Tair) / 6.0
                      - on[s] * cool + heat[s])
                Tc += (Tair - Tc) / 1500 * DT; Tair += dA * DT; A[s] = Tair
                # 흡기구 센서: 냉동기가 돌면 토출 냉기(설정 - 2℃ 쪽)를 많이 본다. 멈추거나 제상이면 적재함 공기 + 제상열
                supply = Tair - on[s] * cap[s] * max(Tair - (tsp - 2.0), 0) + 3.0 * heat[s]
                Asen[s] = w * supply + (1 - w) * Tair
            if probe:
                off_p = rng.uniform(0.5, 2.5); A = A + off_p; Asen = A.copy()   # 문 쪽 프로브: 적재함 공기를 그대로 봄
            if r.precool_bad:
                c[: int(30 / DT)] = np.where(c[: int(30 / DT)] == "", "precool", c[: int(30 / DT)])
            labels = np.full(S, label, object)
            if r.label_change and ch == 1:                              # 기사가 운행 중 채널 용도를 바꿈(범위는 그대로)
                labels[int(rng.uniform(0.3, 0.7) * S):] = "냉장" if label == "냉동" else "냉동"
            T_true = Asen + rng.normal(0, 0.1, S)                      # 조작 없는 기록계 값(이탈 판정의 정답)
            T_obs = (sp["tsp"] + 0.5 + rng.normal(0, 0.02, S)) if r.tamper else T_true
            item = r.item_chilled if kind == "chilled" else "냉동식품"
            base = initial_product_temp(sp["lower"], sp["upper"])
            Tp = product_temp(t_true, A, TAU_MIN[kind], base)
            out.append(pd.DataFrame({
                "vid": r.vid, "ch": ch, "kind": kind, "label": labels, "probe2": probe, "profile": r.profile,
                "group": GROUP[r.profile], "region": r.region, "item": item, "product": ITEMS[item][3],
                "tsp": sp["tsp"], "lower": lower, "upper": upper,
                "step": np.arange(S), "idx": np.arange(S) + 1, "t_min": t_rec, "t_true": t_true, "hour": hour,
                "T": T_obs, "T_true": T_true, "T_box": A, "Tp_true": Tp, "dF_true": excess_consumption(t_true, Tp, item, base),
                "Ta": Ta, "Ta_day": Ta_day, "stopped_true": stopped, "stopped": stopped, "speed": speed,
                "lat": lat, "lon": lon, "arrived": arrived, "status": status,
                "dist_km": dist, "linker": ~ble, "app_on": ~app, "backfill": backfill,
                "arrival_min": arrival, "cause": c, "work_reg_min": reg_end, "forgot_end": bool(r.forgot_end),
                "setting_err": bool((r.setting_err or r.label_mismatch) and ch == 1), "tamper": bool(r.tamper),
                "fridge": r.fridge}))
    d = pd.concat(out, ignore_index=True)
    d["out"] = out_flag(d["T"].values, d.lower.values, d.upper.values)              # 회사가 보는 이탈(기록값)
    d["out_true"] = out_flag(d["T_true"].values, d.lower.values, d.upper.values)    # 실제 이탈(평가 정답)
    return d
