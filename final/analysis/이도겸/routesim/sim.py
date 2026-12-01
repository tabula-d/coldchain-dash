"""운행 하나 시뮬레이션: 경로 계획 → 열 물리 → 센서 1분 기록 → 채점 (2026-11-29, 설계 2·3·6절).

계획(plan): dict
  depart: 출발 시각(datetime), stops: [dict(arrive=분, service=분, opens=[(시작 오프셋 분, 길이 분, 정도)], unload=비율, wait=분(정차 전 대기))]
  end: 운행 끝(분), kind: 칸 종류, site: 날씨 거점
사건과 습관(조사 W·D·Y, 가정은 G5에서 0.5~2배로 흔든다) — ASSUME 사전 하나로 모아 둔다.
채점: 팀 손실 정의(① 운행 중 ℃·분, ② 종료 직전 ℃·분), 1안 긴 이탈(30/60분, 5분 병합, 예냉 제외), 최대 초과, 연료·CO₂.
"""
import copy
import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from 이도겸.routesim import thermal as TH
from 이도겸.risk import long_exc as le
from 이도겸.synth import physics as ph

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DT = 10.0
CO2_PER_L = 2.62          # 경유 kg CO2/L
# 근거 등급: E = 근거 있음(출처 노트), A = 가정(G5에서 0.5~2배)
ASSUME = {
    "p_off_door": (0.65, "E", "문 열 때 냉동기 끄기 확률(0.5~0.8 범위 중앙, 제조사 권장 절차, 조사 D)"),
    "p_habit_off": (0.0, "C", "문 닫힌 정차까지 끄는 기사 비율(조사 D 추정 0.25 → 보완 1(나)에서 학습 구간 이탈 횟수로 보정, calib_habit)"),
    "idle_cap": (0.65, "E", "공회전 능력 배수(0.55~0.75, Carrier 성능표, v2.5)"),
    "p_precool_fail": (0.11, "E", "예냉 불량 확률(0.075~0.15, GCCA, 조사 X)"),
    "precool_deficit": (5.0, "A", "예냉 불량 때 출발 공기 온도 초과(℃)"),
    "defrost_interval_h": (2.5, "E", "제상 간격 중앙(1~4 h, 조사 D 0장·W17; 습도 85% 이상이면 × 0.6, v2)"),
    "defrost_min": (3.0, "E", "제상 길이 기준(분, 실제는 1~5분 균일 × 이 값/3, 조사 D 0장, v2 — 전 8분)"),
    "p_parking": (0.15, "A", "정차당 주차 곤란(T1 25%, 기타 5~15%, 조사 W)"),
    "p_failure": (0.003, "A", "운행당 냉동기 완전 고장(0.2~0.7%, 조사 W)"),
    "p_degraded": (0.10, "A", "성능 저하 차량 비율(5~15%), 능력 ×0.7~0.9"),
    "p_probe_evap": (0.6, "A", "냉장 칸 센서가 냉각기 쪽인 차량 비율(가정 목록, 위밋 확인 필요). 수정 3부터 차량 보정에서 정함 → G5에서는 다시 보정해 흔든다"),
    "evap_offset": (2.0, "E", "배송 후반 냉각기 쪽 과냉 크기 중앙(℃, 1~3, 조사 Y 박명수 2017 −1.64 ℃)"),
    "door_scale": (1.0, "A", "문 개방 유효 계수 배수(사건 보정 손잡이, calib_events)"),
    "open_scale": (1.0, "C", "문 연 시간 배수 — 기준 분포는 국내 실측(박명수 2017), 배수는 학습 구간 이탈 횟수로 보정(변경 12, calib_events.json)"),
    "derate_scale": (1.0, "A", "외기 1℃당 냉동기 능력 감소율 배수(차량 값 0.01~0.02 × 이 배수). 8~11월 보정이라 여름은 외삽 — G5에서 흔듦(변경 6)"),
    "p_combo": (1.0, "E", "겸용 차 비율 배수(유형별 기준: 식자재 0.4·급식 0.2·프랜차이즈 0.6, 1톤 공고 칸막이 명시 30~35%·화주별 차이, 조사 AA 4a·D·F)"),
    "combo_share": (0.3, "E", "다른 칸이 냉각 중일 때 이 칸이 잃는 능력 몫(0.2~0.5, 다온도 트럭 사양서 능력표 계산, 조사 AA 4b)"),
    "precool_drop": (1.5, "A", "도착 전 예냉(제안 정책, 국내 관행 아님): 도착 10분 전 설정을 낮추는 폭(℃, 냉동 2배, 하한 여유 안에서만, 조사 AA 5)"),
    "batch_save": (0.85, "A", "문 한 번에 열고 닫기의 총 연 시간 배수(0.70~0.95, 조사 AA 6 — Cenex 2021 간접)"),
    "p_multi": (0.15, "A", "2회전 운행 비율(물량 초과·지선, 0.1~0.2, 조사 AA 3)"),
    "p_park_off": (0.2, "A", "주차 곤란 정차에서 엔진 끔(냉동기도 꺼짐, 조사 W 1.3, v2)"),
    "p_recv_delay": (0.15, "A", "무인 입고 지연(T1, 5~20분, 절반 냉동기 끔, 조사 W5, v2)"),
    "p_inspect_queue": (0.3, "E", "급식 검수 대기줄(T2 학교, 10~30분, 조사 W6·D, v2)"),
    "p_dock_wait": (0.15, "E", "간선 도크 대기(T6, 로그정규 중앙 90분, 조사 W10·D, v2)"),
    "p_long_open": (0.4, "A", "문 오래 열어 둠 습관: 정차 비율(문 × 1.5~2, 조사 W21 30~50%, v2)"),
    "p_breakdown": (0.005, "A", "차량 고장 정지 1~3 h(조사 W13, v2)"),
    "p_incident": (0.03, "A", "남의 사고·공사·우회 지연 +20~90분(조사 W2·W19, v2)"),
    "cong_scale": (1.0, "A", "혼잡 배수 중앙(운행별 로그정규 90분위 1.3, 조사 W1, v2)"),
    "p_jam": (0.10, "E", "심한 정체 +10~40분(낮 10%·밤 3%, 조사 W1, v2)"),
    "p_late_dep": (0.15, "E", "늦은 출발 15~45분(조사 W22, v2)"),
    "p_setpt_err": (0.01, "A", "설정 오류: 설정 +2~5℃(조사 W22, v2)"),
    "p_overload": (0.05, "A", "과적으로 냉기 순환 막힘: 능력 × 0.7~0.9(조사 W22, v2)"),
    "load_scale": (1.0, "E", "상차 시간 배수(유형별 삼각분포, 조사 X D.2·D 0장, v2)"),
    "p_shelter": (0.6, "A", "상차 도크 셸터(문 효과 0.3~0.5) 비율(조사 X D.3, v2)"),
    "p_prestage": (0.2, "A", "상온 사전 적치(화물 출발 온도 +2~5℃) 비율(조사 X D.1·E, v2)"),
    "p_ac_share": (0.5, "A", "운전석 에어컨과 압축기 공유 차량(한낮·30℃ 이상 능력 −5~15%, 조사 W14, v2)"),
    "p_sensor_gap": (0.02, "A", "센서 공백 시간당 횟수(5~30분, 설계 2절 ⑤, v2)"),
    "refrig_leak_ratio": (0.4, "E", "냉매 누설 CO₂ ÷ 연료 CO₂(0.2~0.7, 조사 Z, v2)"),
    "fuel_drive_l_km": (0.11, "A", "1톤 주행 연료(L/km)"),
    "fuel_unit_l_h": (0.5, "E", "냉동기 가동 연료(직결식 0.5 L/h, 조사 Z)"),
    "fuel_idle_l_h": (1.1, "A", "정차 공회전 연료(0.8~1.5 L/h, 조사 Y)"),
    # v3(사전 등록 변경 13) — 도로 사건 노출, 난방, 배차 쪽 예보
    "snow_crash_mult": (1.84, "E", "눈 올 때 사고율 배수(Qiu & Nixon 2008 메타분석, 사고율 +84%) — 남의 사고 노출에 곱함"),
    "icy_mult": (1.0, "A", "영하(구간 시각 ≤ 0℃) + 최근 24시간 비·눈 0.5 mm 넘을 때 결빙 지점(도로교통공단 결빙 다발지 + 행정안전부 상습결빙구간) 하나를 지나면 사고 노출 증가 몫(지점 3개까지), 크기는 가정(변경 13-2)"),
    "p_queue_off": (0.5, "A", "검수·입고·도크 대기 중 냉동기를 끄는 비율(조사 W5·W6 '절반') — 대기 중 켜 두기 수단의 효과가 이 값에 달려 있어 G5로 흔든다(변경 13-2)"),
    "rain_crash_mult": (1.5, "A", "비 올 때 사고율 배수(같은 메타분석: 강수 때 사고율 증가, 눈보다 작음 — 정확한 값 미확인이라 가정)"),
    "p_heat_equip": (0.3, "A", "냉장 차량 중 난방(히팅) 기능 장착 비율(국내 소형 냉동탑차 선택 사양, 보급 통계 없음)"),
    "p_heat_auto": (0.5, "A", "장착 차량 중 평소 자동(냉방+난방) 모드로 두는 비율 — 나머지는 냉방만"),
    "heat_frac": (0.5, "A", "난방 능력 ÷ 냉방 정격 능력(핫가스·전기 히터, 소형 유닛)"),
    "fc_T_sd": (1.5, "A", "배차 쪽이 쓰는 다음 날 기온 예보 오차 표준편차(℃, 날마다 하나 + 시간마다 0.5)"),
    "fc_precip_hit": (0.8, "A", "강수(비·눈)가 있는 날 예보에 잡힐 확률(날마다). 잡혀도 시각은 ±2시간 어긋날 수 있다(검토 v3-5)"),
    "fc_precip_fa": (0.1, "A", "강수 없는 날 헛예보 확률(그날 임의 3시간에 비 1 mm/h, 기온 ≤ 0℃면 눈, 검토 v3-5)"),
    "p_alarm_fix": (0.8, "A", "제안 경보 ①(출발 30분 설정 점검 알림)이 설정 오류를 잡아 기사가 바로잡을 확률 — 경보 체계(H1)와 배차를 잇는 고리(변경 13-2)"),
    "leafy_off_evap": (1.0, "A", "엽채를 냉각기 토출구 앞에서 떨어뜨려 실을 때 엽채가 겪는 온도 상승(℃) — So 2021 0.5톤 탑차 위치 차이 > 3℃의 일부(변경 13-2)"),
    "rescue_detect_min": (20.0, "A", "냉동기 고장 뒤 경보 ③(누적 ℃·분)이 울리기까지(분) — 운행 중 대응 탐색(P*rt)"),
    "rescue_arrive_min": (60.0, "A", "경보 뒤 대체 차량이 도착해 환적을 시작하기까지(분). 환적은 15분 문 열림, 그 뒤 냉각 정상"),
    "p_rest_off": (0.5, "A", "법정 휴게(2시간 연속 운전 뒤 15분 이상, 화물자동차 운수사업법 시행규칙 제21조) 중 시동을 꺼 냉동기가 멈추는 비율 — 휴게 길이 15~30분(가정), 변경 14"),
    "school_sp_cap": (3.0, "A", "급식(검수형, 학교가 절반 넘는 노선) 냉장 차량 설정 상한(℃) — 검수 한계(육류·생선 5℃)보다 낮게 운영한다고 봄. 실데이터 차량 설정 중앙 5.3℃를 그대로 쓰면 학교 노선 운행의 30%가 반품되는 비현실 결과(변경 13-2)"),
}

REST_EVERY = 120.0    # 법정: 2시간 연속 운전 뒤 휴게(변경 14)
ROAD_V3 = True        # v3: 남의 사고·심한 정체를 경로 노출(주행 km·날씨·도심 낮 주행 시간)로 정한다(사전 등록 변경 13)
_ROAD = None


def road_rates():
    """calib_road.json: 노출 1단위당 발생률(평균 운행에서 v2의 평균 발생률과 같게 맞춘 값). 없으면 None(→ v2 방식)."""
    global _ROAD
    if _ROAD is None:
        p = os.path.join(ROOT, "out", "routesim", "calib_road.json")
        if not os.path.exists(p) and ROAD_V3 and not os.environ.get("ROUTESIM_ALLOW_NO_ROAD"):
            raise RuntimeError("calib_road.json 없음 — v3 사고·정체가 0이 됨(검토 v3b). calib_road 를 먼저 돌리거나 ROUTESIM_ALLOW_NO_ROAD=1")
        _ROAD = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    return _ROAD or None


def road_exposure(plan, W=None, snow_m=None, rain_m=None, icy_m=None):
    """계획 → (사고 노출 = Σ 구간 km × 날씨 배수, 구간별 누적 몫), (정체 노출 = Σ 도심 낮 주행 분, 구간별 누적 몫). 계획 시각 기준."""
    ei, ej, prev_end = [], [], 0.0
    legs = [(max(s["arrive"] - s.get("wait", 0.0) - prev_e, 0.0), s.get("leg_km"), s["arrive"] - s.get("wait", 0.0), s.get("haz", 1.0), s.get("icy", 0.0))
            for s, prev_e in zip(plan["stops"], [0.0] + [x["arrive"] + x["service"] for x in plan["stops"][:-1]])]
    if plan["stops"]:                                  # 검토 v3-8: 빈 차 복귀 구간도 노출(사고는 업무 시간만 늘림, 화물 온도와 무관)
        last = plan["stops"][-1]; t0 = last["arrive"] + last["service"]
        t_back = max(float(plan.get("end_work", t0)) - t0, 0.0)
        km_back = max(float(plan.get("km", 0.0)) - sum(float(s.get("leg_km", 0.0)) for s in plan["stops"]), 0.0)
        bk_ = plan.get("back") or {}
        legs.append((t_back, km_back, t0 + t_back, bk_.get("haz", 1.0), bk_.get("icy", 0.0)))
    for leg, lkm, t_end, hz, icy in legs:
        km = float(lkm if lkm is not None else leg * 0.5)
        tt = plan["depart"] + pd.Timedelta(minutes=t_end - leg / 2)          # 검토 v3-8: 주행 구간의 가운데(대기 제외)
        wx = 1.0
        if W is not None and "precip" in W:
            rows = W["snow"].asof(tt.floor("h")); rowp = W["precip"].asof(tt.floor("h"))
            sm = ASSUME["snow_crash_mult"][0] if snow_m is None else snow_m; rm = ASSUME["rain_crash_mult"][0] if rain_m is None else rain_m
            wx = sm if rows > 0.1 else (rm if rowp > 0.5 else 1.0)
            wet = float(W["wet24"].asof(tt.floor("h"))) > 0.5 if "wet24" in W else True
            if icy > 0 and wet and float(W["T"].asof(tt.floor("h"))) <= 0.0:   # 변경 13-2: 영하 + 최근 24시간 비·눈(물기) 때 결빙 지점을 지나면
                wx *= 1.0 + (ASSUME["icy_mult"][0] if icy_m is None else icy_m) * min(icy, 3.0)
        h = tt.hour
        ei.append(km * wx * hz)                                               # 변경 13-2: 구간 사고 배수(공공데이터)
        ej.append(leg * (0.5 if km > 20 else 1.0) * (1.0 if 7 <= h < 20 else 0.3))
    return np.array(ei), np.array(ej)


def veh_heat(veh, scale=None):
    """난방 장착·평소 자동 모드(차량에 고정, 차량 번호로 정한 난수 — veh_deg 와 같은 방식). 반환 (장착, 평소 켬)."""
    if getattr(veh, "kind", "chilled") != "chilled":
        return False, False
    r = np.random.default_rng(int(getattr(veh, "i", 0)) * 7907 + 911)      # 검토 v3b-1: 겸용 차(veh_combo)와 다른 씨드 — 같은 씨드면 난방 차 = 겸용 차로 묶였음
    u1, u2 = r.random(), r.random()
    eq = u1 < A("p_heat_equip", scale)
    return bool(eq), bool(eq and u2 < A("p_heat_auto", scale))


def eff_sp(veh, plan, scale=None):
    """운행에 쓰는 설정 온도(사건 전): 차량 설정 + 정책 설정 올림(냉장만), 급식(검수형, 학교가 절반 넘는 T2 노선) 냉장 차량은
    올림 뒤에도 max(차량 설정, school_sp_cap) 이하(변경 13-2 → 변경 19: 차량 설정 자체는 내리지 않음). 배차 쪽도 안다."""
    if getattr(veh, "kind", "") != "chilled":
        return float(veh.T_sp)
    sp0 = float(veh.T_sp) + float(plan.get("sp_raise", 0.0))
    if plan.get("type") == "T2":
        st = [s for s in plan["stops"] if not s.get("depot")]
        if st and np.mean([bool(s.get("school")) for s in st]) >= 0.5:      # compare.eval_trip 의 검수형 판정과 같은 규칙
            sp0 = min(sp0, max(float(veh.T_sp), A("school_sp_cap", scale)))     # 변경 19: 상한은 정책 올림에만(차량 설정을 내리지 않음)
    return sp0


_FC = {}


def forecast(site, fc_seed):
    """배차 쪽이 보는 날씨 = 실제 + 예보 오차(기온: 날마다 하나 N(0, fc_T_sd) + 시간마다 N(0, 0.5)), 강수는 날마다 fc_precip_hit 확률로만 잡힘.
    fc_seed 가 None 이면 실제 날씨(v2와 같음)."""
    W = weather(site)
    if fc_seed is None:
        return W
    key = (site, int(fc_seed))
    if key not in _FC:
        r = np.random.default_rng(int(fc_seed))
        days = W.index.normalize()
        ud = pd.Index(days.unique())
        dT = pd.Series(r.normal(0, ASSUME["fc_T_sd"][0], len(ud)), index=ud)
        hit = pd.Series(r.random(len(ud)) < ASSUME["fc_precip_hit"][0], index=ud)
        F = W.copy()
        F["T"] = W["T"].to_numpy() + dT.reindex(days).to_numpy() + r.normal(0, 0.5, len(W))
        if "precip" in F:                          # 검토 v3-5: 잡힌 날은 시각을 날마다 −2~+2시간 밀고, 안 잡힌 날은 0, 마른 날은 헛예보
            m = hit.reindex(days).to_numpy()
            lag = pd.Series(r.integers(-2, 3, len(ud)), index=ud).reindex(days).to_numpy()
            fa = pd.Series(r.random(len(ud)) < ASSUME["fc_precip_fa"][0], index=ud)
            fa_h = pd.Series(r.integers(0, 22, len(ud)), index=ud)
            idx = np.arange(len(W))
            src = np.clip(idx - lag, 0, len(W) - 1)
            wet = W["precip"].groupby(days).transform("max").to_numpy() > 0.1
            for c in ("precip", "rain", "snow"):
                F[c] = np.where(m, W[c].to_numpy()[src], 0.0)
            hrs = W.index.hour.to_numpy()
            fam = (~wet) & fa.reindex(days).to_numpy() & (hrs >= fa_h.reindex(days).to_numpy()) & (hrs < fa_h.reindex(days).to_numpy() + 3)
            cold = F["T"].to_numpy() <= 0
            F["precip"] = np.where(fam, 1.0, F["precip"]); F["rain"] = np.where(fam & ~cold, 1.0, F["rain"]); F["snow"] = np.where(fam & cold, 0.7, F["snow"])
            F["wet24"] = (F["precip"] + F["snow"]).rolling(24, min_periods=1).sum()       # 예보 기준 결빙 조건
        # 검토 v3b-2: 습도·일사도 예보 오차(날마다 습도 ±10%p, 일사 × 0.7~1.3 — 구름 예보 오차, 가정 A)
        F["RH"] = np.clip(W["RH"].to_numpy() + pd.Series(r.normal(0, 10, len(ud)), index=ud).reindex(days).to_numpy(), 5, 100)
        F["sol"] = np.clip(W["sol"].to_numpy() * pd.Series(r.uniform(0.7, 1.3, len(ud)), index=ud).reindex(days).to_numpy(), 0, None)
        if len(_FC) > 64:
            _FC.clear()
        _FC[key] = F
    return _FC[key]


for _kv in filter(None, os.environ.get("ROUTESIM_ASSUME", "").split(",")):      # 보정 격자용: ROUTESIM_ASSUME="evap_offset=1.5,p_rest_off=0.5"
    _k, _v = _kv.split("="); ASSUME[_k] = (float(_v),) + tuple(ASSUME[_k][1:])


def A(key, scale=None):
    v = ASSUME[key][0] * (scale.get(key, 1.0) if scale else 1.0)
    if (key.startswith("p_") and key != "p_combo") or key in ("idle_cap", "batch_save"):     # 검토 6: 확률은 1, 공회전 능력은 주행 능력(1)을 넘지 않게. p_combo 는 배수(확률 상한은 쓰는 곳에서 min(…, 1)) — 변경 23
        v = min(v, 1.0)                                      # 변경 21: batch_save(묶어 열기의 연 시간 배수)도 1 이하 — 1 넘으면 '묶으면 더 오래 연다'(정의상 불가)
    return v


_W = {}


def weather(site):
    if site not in _W:
        fn = {"seoul": "서울", "icheon": "이천", "daejeon": "대전", "busan": "부산"}[site]
        h = json.load(open(os.path.join(ROOT, "cache", f"om_year_{fn}_2025-12-01_2026-11-25.json"), encoding="utf-8"))["hourly"]
        W = pd.DataFrame(dict(T=h["temperature_2m"], RH=h["relative_humidity_2m"], sol=h["shortwave_radiation"]),
                         index=pd.to_datetime(h["time"])).astype(float).interpolate()
        pf = os.path.join(ROOT, "cache", f"om_precip_{fn}_2025-12-01_2026-11-25.json")
        if os.path.exists(pf):                         # 강수(mm)·비(mm)·눈(cm) 시간값: 있으면 붙이고 빈 곳은 0
            p = json.load(open(pf, encoding="utf-8"))["hourly"]
            P = pd.DataFrame(dict(precip=p["precipitation"], rain=p["rain"], snow=p["snowfall"]),
                             index=pd.to_datetime(p["time"])).astype(float)
            W = W.join(P.reindex(W.index)).fillna({"precip": 0.0, "rain": 0.0, "snow": 0.0})
            W["wet24"] = (W["precip"] + W["snow"]).rolling(24, min_periods=1).sum()        # 최근 24시간 비·눈(결빙 조건, 변경 13-2)
        _W[site] = W
    return _W[site]


def veh_deg(veh, scale=None):
    """성능 저하는 차량 표본에 고정(조사 W12, 검토 11): 차량 번호로 정한 난수. 반환 능력 배수(저하 아니면 1)."""
    r = np.random.default_rng(int(getattr(veh, "i", 0)) * 7919 + 17)
    u, m = r.random(), r.uniform(0.7, 0.9)
    return float(m) if u < A("p_degraded", scale) else 1.0


def size_class(box):
    """보정 능력으로 추정한 차 크기(조사 X B.4): 냉동기 능력 ≤ 3 kW 1톤, ≤ 5 kW 2.5톤, 그 위 5톤."""
    q = box.Q_rated * (1.0 if box.kind == "chilled" else 1.6)
    return "1t" if q <= 3.0 else ("2.5t" if q <= 5.0 else "5t")


SIZE = {"1t": dict(fuel=1.0, payload=1.0), "2.5t": dict(fuel=1.36, payload=2.3), "5t": dict(fuel=1.82, payload=4.5)}   # 연료·적재 배수(1톤 대비, 가정 A — 조사 근거 대기)


def timeline(plan, ev, W=None):
    """계획 + 사건 → 실제 시각(분, 기록 시작 = 상차 시작 기준). 반환 dict(origin_off, arr, q, svc, legs_extra, end, breakdown_win)."""
    off = float(ev.get("load_min", 0.0))                         # 상차(출발 전, 문 연 채)
    shift = float(ev.get("late_dep", 0.0))                       # 늦은 출발
    arr, qs, svcs, prev_end, waits_act = [], [], [], 0.0, []
    bk = ev.get("breakdown"); inc = ev.get("incident"); jam = ev.get("jam")
    n = len(plan["stops"]); bwin = None
    # 변경 14: 법정 휴게 — 15분 넘게 쉬지 않고 2시간 운전하면 그 구간 중간에 15~30분 휴게, 시동 끔은 차량별 고정 난수(정책 사이 같음)
    rr_ = np.random.default_rng(int(ev.get("sensor_seed", 0)) + 13); ru = rr_.random((40, 2))
    rests, drive_cont, ri = [], 0.0, 0
    inc_leg = int(inc[0] * n) if inc else -1; jam_leg = int(jam[0] * n) if jam else -1
    rr = road_rates() if ROAD_V3 else None
    if rr and "u_inc" in ev and n:                                 # v3: 노출 → 발생 확률, 같은 u 로 판정, 위치는 노출 누적 몫으로
        ei, ej = road_exposure(plan, W, ev.get("_snow_m"), ev.get("_rain_m"), ev.get("_icy_m"))
        sc_inc = ev.get("_p_incident_mult", 1.0); sc_jam = ev.get("_p_jam_mult", 1.0)
        p_i = 1 - np.exp(-rr["lam_inc"] * sc_inc * ei.sum()); p_j = 1 - np.exp(-rr["lam_jam"] * sc_jam * ej.sum())
        if ev.get("_force_inc") is not None:               # 운행 중 재배차 뒤: 사건은 같은 물리 구간(같은 구간 번호)에서 난다
            inc = (None, ev["inc_dur"]); inc_leg = int(ev["_force_inc"])
        elif ev["u_inc"] < p_i and ei.sum() > 0:
            inc = (None, ev["inc_dur"]); inc_leg = int(np.searchsorted(np.cumsum(ei) / ei.sum(), ev["inc_pos"], side="right").clip(max=len(ei) - 1))
        if ev.get("_force_jam") is not None:
            jam = (None, ev["jam_dur"]); jam_leg = int(ev["_force_jam"])
        elif ev["u_jam"] < p_j and ej.sum() > 0:
            jam = (None, ev["jam_dur"]); jam_leg = int(np.searchsorted(np.cumsum(ej) / ej.sum(), ev["jam_pos"], side="right").clip(max=len(ej) - 1))
        ev["_p_inc"], ev["_p_jam"] = float(p_i), float(p_j)
        ev["_inc_on"], ev["_jam_on"] = bool(inc), bool(jam)
    for j, s in enumerate(plan["stops"]):
        leg = max(s["arrive"] - s.get("wait", 0.0) - prev_end, 0.0)
        extra = leg * (ev.get("cong", 1.0) - 1.0)
        tt = plan["depart"] + pd.Timedelta(minutes=s["arrive"] + shift)
        if W is not None and "precip" in W:                        # 비·눈 감속(W18): 속도 × 0.85(비) / 0.75(호우 ≥ 5 mm/h) / 0.65(눈)
            rowp = W["precip"].asof(tt.floor("h")); rows = W["snow"].asof(tt.floor("h"))
            f = 0.65 if rows > 0.1 else (0.75 if rowp >= 5 else (0.85 if rowp > 0.5 else 1.0))
            extra += leg * (1 / f - 1)
            rain_svc = 0.15 if (rowp > 0.5 or rows > 0.1) else 0.0
        else:
            rain_svc = 0.0
        legi = int(j)
        if jam and jam_leg == legi:
            extra += jam[1]
        if inc and inc_leg == legi:
            extra += inc[1]
        drive_leg = leg + extra                                       # 이 구간 실제 운전 분(혼잡·날씨·사고·정체 포함, 고장 정지 제외)
        if bk and int(bk[0] * n) == legi:
            bwin = (off + s["arrive"] - s.get("wait", 0.0) - leg / 2 + shift, bk[1]); extra += bk[1]
        nrest = int((drive_cont + drive_leg) // REST_EVERY) if drive_leg > 0 else 0
        for r_ in range(nrest):
            dur = 15.0 + 15.0 * ru[ri % 40, 0]; offr = bool(ru[ri % 40, 1] < A("p_rest_off", ev.get("_scale"))) and not plan.get("keep_on"); ri += 1
            rests.append((off + s["arrive"] - s.get("wait", 0.0) - leg / 2 + shift + extra, dur, offr)); extra += dur
        drive_cont = drive_cont + drive_leg - nrest * REST_EVERY
        shift += extra
        # 실제 도착 = (대기 없는 도착 + 지연) + 정책 대기, 시간창 전이면 열 때까지 기다림(계획의 시간창 대기는 지연이 흡수)
        raw = s["arrive"] - s.get("wait", 0.0) + shift
        a_rel = raw + s.get("pw", 0.0)
        if s.get("win_open") is not None and a_rel < s["win_open"]:
            a_rel = s["win_open"]
        waits_act.append(a_rel - raw)
        shift = a_rel - s["arrive"]
        a0 = off + a_rel
        q = float(ev["queue"][j]) if "queue" in ev else 0.0
        sv = s["service"] * (1 + rain_svc) + float(ev["extra"][j])
        arr.append(a0); qs.append(q); svcs.append(sv)
        shift += q + s["service"] * rain_svc + float(ev["extra"][j]) + float(s.get("post_wait", 0.0))
        if q + sv >= 15.0:                                            # 15분 넘게 멈추면 연속 운전이 끊긴다
            drive_cont = 0.0
        prev_end = s["arrive"] + s["service"]
    ret = (inc[1] if (inc and inc_leg == n) else 0.0) + (jam[1] if (jam and jam_leg == n) else 0.0)     # 복귀 구간 사고·정체: 업무 시간만
    dis = [(l, d) for l, d in ((inc_leg if inc else -1, inc[1] if inc else 0.0), (jam_leg if jam else -1, jam[1] if jam else 0.0),
                               (int(bk[0] * n) if bk else -1, bk[1] if bk else 0.0)) if 0 <= l < n]
    return dict(origin_off=off, arr=arr, q=qs, svc=svcs, wait=waits_act, end=off + plan["end"] + shift, breakdown_win=bwin, shift_total=shift, ret_delay=ret,
                inc_leg=inc_leg if inc else None, jam_leg=jam_leg if jam else None, disrupt=min(dis) if dis else None, rests=rests)


def drivers_from_plan(plan, box, rng, scale=None, ev=None):
    """10초 격자의 입력 배열과 사건 기록. ev: 미리 뽑은 사건(공통 난수용). 기록 시작 = 상차 시작(출발 − 상차 분)."""
    ev = ev if ev is not None else sample_events(plan, rng, scale)
    W = weather(plan["site"])
    tl = timeline(plan, ev, W)
    end = tl["end"]
    n = int(end * 60 / DT) + 1
    t_min = np.arange(n) * DT / 60.0
    times = plan["depart"] - pd.Timedelta(minutes=tl["origin_off"]) + pd.to_timedelta(t_min, unit="m")
    w = W.reindex(W.index.union(times)).interpolate(method="time").reindex(times)
    door = np.zeros(n); unit_on = np.ones(n); cap = np.ones(n); heat = np.zeros(n); reset = np.zeros(n, bool)
    stopped = np.zeros(n, bool); idling = np.zeros(n, bool)
    L0 = float(ev.get("load_start", 1.0))
    load = np.full(n, L0)
    sp_off = np.zeros(n)
    I = lambda m: int(np.clip(m * 60 / DT, 0, n - 1))
    # 상차: 문 연 채(셸터면 효과 0.3~0.5), 공회전, 냉동기 켬(조사 X D.2)
    k1 = I(tl["origin_off"])
    door[:k1] = ev.get("shelter_f", 0.4) if ev.get("shelter") else 1.0
    stopped[:k1] = True; idling[:k1] = True
    kl = I(tl["origin_off"] + ev.get("late_dep", 0.0))           # 늦은 출발: 문 닫고 공회전
    stopped[k1:kl] = True; idling[k1:kl] = True
    combo = ev.get("combo")
    other_on = np.zeros(n)
    def other_stop(s):
        return s["oid"] >= 0 and ((int(s["oid"]) * 2654435761 + int(combo["seed"])) % 2 == 0)     # 주문마다 고정(정책 순서와 무관)
    if combo:                                                    # 겸용 차: 다른 칸의 냉각 수요(주기 + 그 칸 문 열림 정차)
        other_on = (((t_min + combo["phase"]) % 20.0) / 20.0 < combo["duty"]).astype(float)
    unit_off_any = np.zeros(n, bool)
    for j, s in enumerate(plan["stops"]):
        a0 = tl["arr"][j]; q = tl["q"][j]; sv = tl["svc"][j]
        i0, iq, i1 = I(a0), I(a0 + q), I(a0 + q + sv)
        stopped[i0:i1] = True
        if q > 0:                                               # 대기줄·무인 입고·도크 대기(문 닫힘)
            idling[i0:iq] = True
            if ev["queue_off"][j] and not plan.get("keep_on"):     # 변경 13-2: 대기 중 냉동기 유지(냉동·냉장차는 공회전 제한 제외 — 환경부·서울시)
                unit_on[i0:iq] = 0.0; unit_off_any[i0:iq] = True
        habit_off = ev["habit_off"] or bool(ev["park_off"][j])
        idling[iq:i1] = not habit_off
        if plan.get("precool_before") and not s.get("depot"):    # 도착 전 예냉(하한 여유 안에서)
            room = max(0.0, getattr(box, "sp_cal", 0.0) - getattr(box, "band_cal", 0.0) / 2 - getattr(box, "lo_lim", -99.0) - 0.5)
            sp_off[I(max(a0 - plan["precool_before"], 0)):i0] = -min(A("precool_drop", scale) * (2.0 if box.kind == "frozen" else 1.0), room)
        if combo and other_stop(s):
            other_on[iq:i1] = 1.0
        bs = A("batch_save", scale) if s.get("batched") else 1.0
        opens = [(o0, ol * bs, dg) for o0, ol, dg in s["opens"]] + list(ev["extra_opens"][j])
        for o0, olen, deg in opens:
            k0, kk = I(a0 + q + o0), I(a0 + q + o0 + olen * ev["open_scale"][j])
            door[k0:kk] = np.maximum(door[k0:kk], deg)
            if ev["off_on_door"]:
                unit_on[k0:kk] = 0.0; unit_off_any[k0:kk] = True
        if habit_off:
            unit_on[iq:i1] = 0.0; unit_off_any[iq:i1] = True
        un = s.get("unload", 0.0)
        if un > 0:
            load[i1:] = load[i1:] - un * L0                      # 총 85% 하역(15% 남음: 회수 박스·반품)
        elif un < 0:
            load[i1:] = L0                                       # 재상차: 다시 출발 적재로
        wa = tl["wait"][j]
        if wa > 0:                                               # 정차 전 대기(정책 회복 대기·시간창): 문 닫고 시동 켜 둠
            idling[I(a0 - wa):i0] = True; stopped[I(a0 - wa):i0] = True
        if s.get("post_wait", 0) > 0:                            # 운행 중 판단 대기(P3, 센서 보고): 정차 뒤 문 닫고 공회전
            idling[i1:I(a0 + q + sv + s["post_wait"])] = True; stopped[i1:I(a0 + q + sv + s["post_wait"])] = True
    for r0, rl, roff in tl.get("rests", []):                        # 변경 14: 휴게 — 문 닫고 정차, 시동 끄면 냉동기도 멈춤
        k0r, k1r = I(r0), I(r0 + rl)
        stopped[k0r:k1r] = True
        if roff:
            unit_on[k0r:k1r] = 0.0; unit_off_any[k0r:k1r] = True
        else:
            idling[k0r:k1r] = True
    cap[idling] = A("idle_cap", scale)
    cap *= ev.get("deg_mult", 1.0) * ev.get("overload", 1.0)
    hrs = times.hour.to_numpy()
    if ev.get("ac_share"):                                       # 운전석 에어컨과 압축기 공유: 한낮(09~17시)·외기 ≥ 30℃ 주행 중 능력 ↓(W14)
        hot = (w["T"].to_numpy() >= 30) & (hrs >= 9) & (hrs < 17) & ~stopped
        cap[hot] *= 1 - ev.get("ac_loss", 0.1)
    if tl["breakdown_win"]:                                      # 차량 고장: 정지, 직결식이라 냉동기도 꺼짐(W13)
        b0, bl = tl["breakdown_win"]
        stopped[I(b0):I(b0 + bl)] = True; unit_on[I(b0):I(b0 + bl)] = 0.0; unit_off_any[I(b0):I(b0 + bl)] = True
    fail_at = None
    if ev.get("fail_frac") is not None:                          # 냉동기 완전 고장(W11): 절반은 '끈 뒤 재시동 실패'
        if ev.get("fail_restart") and unit_off_any.any():
            offs = np.flatnonzero(np.diff(unit_off_any.astype(int)) == -1)     # 끈 구간이 끝나는 곳(다시 켜야 하는 때)
            if len(offs):
                fail_at = offs[min(int(ev["fail_frac"] * len(offs)), len(offs) - 1)] + 1
        if fail_at is None:
            fail_at = I(tl["origin_off"] + ev["fail_frac"] * (end - tl["origin_off"]))
        unit_pre = unit_on.copy()
        unit_on[fail_at:] = 0.0
        if plan.get("rescue"):                                     # 운행 중 대응(탐색): 경보 ③ → 대체 차량 → 환적 15분(문 열림, 냉각 없음) → 냉각 정상
            r0 = fail_at + I(A("rescue_detect_min", scale) + A("rescue_arrive_min", scale)); r1 = r0 + I(15.0)
            if r0 < n:
                door[r0:min(r1, n)] = np.maximum(door[r0:min(r1, n)], 1.0); stopped[r0:min(r1, n)] = True
                unit_on[min(r1, n):] = unit_pre[min(r1, n):]; ev["_rescued"] = True       # 대체 차량은 원래 운영 패턴(문 열 때 끄기 등)대로
    k = ev["defrost_first"]                                      # 제상(조사 D 0장: 간격 1~4 h, 1~5분, 습할 때 잦음)
    while k < end:
        rh = float(w["RH"].iat[I(k)]) if len(w) else 60.0
        k0, kk = I(k), I(k + ev.get("defrost_len", A("defrost_min", scale)))
        unit_on[k0:kk] = 0.0; heat[k0:kk] = 0.35 * box.Q_rated; reset[min(kk, n - 1)] = True
        k += ev["defrost_every"] * (0.6 if rh >= 85 else 1.0)
    sol = w["sol"].to_numpy() * np.where(stopped & (hrs >= 9) & (hrs < 17), 1.2, 1.0)   # 일사: 낮 정차 중 더 받음(W15, 검토 13)
    drv = ph.Drivers(t=np.arange(n) * DT, T_amb=w["T"].to_numpy(), RH=w["RH"].to_numpy(), solar=sol,
                     door=door, unit_on=unit_on, cap_mult=cap, heat_kw=heat, part_ua=np.zeros(n), T_other=np.zeros(n), defrost_reset=reset)
    if combo:
        if box.kind == "chilled":                                # 냉동 칸 우선: 냉장 칸은 냉동 칸이 냉각할 때 능력 일부를 잃는다
            drv.cap_mult = drv.cap_mult * (1.0 - min(A("combo_share", scale), 0.9) * other_on)
            drv.T_other = np.full(n, -18.0)
        else:
            drv.T_other = np.full(n, 3.0)
        drv.part_ua = np.full(n, combo["part_ua"])
    se = float(ev.get("setpt_err", 0.0))
    if plan.get("alarm_fix") and se > 0 and np.random.default_rng(int(ev["sensor_seed"]) + 7).random() < A("p_alarm_fix", scale):
        sp_off[I(tl["origin_off"] + ev.get("late_dep", 0.0) + 30.0):] -= se       # 변경 13-2: 경보 ①로 출발 30분에 설정 오류를 바로잡음
    drv.sp_off = sp_off
    ev["_tl"] = tl
    return drv, np.clip(load, 0.0, 1.0), stopped, idling, ev


def sample_events(plan, rng, scale=None):
    """운행 하나의 사건(보정·검증용 fleet). 정책 비교는 compare.day_events → events.trip_from 을 쓴다(같은 분포)."""
    from 이도겸.routesim import events as EV
    m = len(plan["stops"])
    t = plan.get("type", "T1")
    od = EV.order_draws(rng, max(m, 1), t, np.array([bool(s.get("school")) for s in plan["stops"]] or [False]), scale)
    from 이도겸.routesim import orders as _O
    vd = EV.vehicle_draws(rng, t, plan["depart"].month, scale, plan["depart"].hour, _O.peak_season(plan["depart"]))
    oids = [j if not s.get("depot") else -1 for j, s in enumerate(plan["stops"])]
    return EV.trip_from(od, vd, oids, plan, None, scale)


COMBO_TYPE = {"T1": 0.4, "T2": 0.2, "T3": 0.6}       # 겸용 차 비율(조사 AA 4a). 새벽배송·간선은 자료 없음 → 0


def veh_combo(veh, t, scale=None):
    """겸용 차 여부와 값은 차량 표본에 고정(차량 번호·유형으로 정한 난수, 검토 v2-7). 아니면 None."""
    r = np.random.default_rng(int(getattr(veh, "i", 0)) * 104729 + 31)
    u, duty, ph0, pua, sd = r.random(), r.uniform(0.35, 0.7), r.uniform(0, 20), r.uniform(0.0035, 0.008), int(r.integers(1 << 30))
    if u < min(COMBO_TYPE.get(t, 0.0) * A("p_combo", scale), 1.0):
        return dict(duty=float(duty), phase=float(ph0), part_ua=float(pua), seed=sd)
    return None


def combo_draw(rng, t, m, scale=None):
    """v2 겸용 차 사건(늘 같은 개수를 뽑고 조건으로 고름). 칸막이 누설 3.5~8 W/K(조사 AA 4c)."""
    u, duty, ph0, pua = rng.random(), rng.uniform(0.35, 0.7), rng.uniform(0, 20), rng.uniform(0.0035, 0.008)
    other = rng.random(max(m, 1)) < 0.5                # 정차 절반에서 다른 칸 품목도 내림(가정)
    if u < min(COMBO_TYPE.get(t, 0.0) * A("p_combo", scale), 1.0):
        return dict(duty=float(duty), phase=float(ph0), part_ua=float(pua), other_stops=[bool(x) for x in other])
    return None


def team_cmin(T, lo, hi):
    """팀 정의(한 채널): ① 운행 중, ② 종료 직전, 시작 전, 내내 범위 밖 ℃·분."""
    T = np.asarray(T, float)
    meas = np.isfinite(T)
    dev = np.where(meas, np.maximum.reduce([lo - T, np.zeros_like(T), T - hi]), 0.0)
    inr = meas & (T >= lo) & (T <= hi)
    if not inr.any():
        return dict(c1=0.0, c2=0.0, pre=0.0, allout=float(dev.sum()))
    before = np.cumsum(inr) > 0; after = np.cumsum(inr[::-1])[::-1] > 0
    return dict(c1=float(dev[before & after].sum()), c2=float(dev[before & ~after].sum()), pre=float(dev[~before].sum()), allout=0.0)


def score(rec, lo, hi):
    m = np.arange(len(rec))
    ev, info = le.channel(m, rec, lo, hi)
    E = [x for x in ev if not x["precool"]]
    out = team_cmin(rec, lo, hi)
    out.update(n_long=sum(x["long"] for x in E), n_short=sum((not x["long"]) and (not x["censored"]) for x in E),
               max_excess=float(np.nanmax(np.maximum(rec - hi, lo - rec))) if np.isfinite(rec).any() else np.nan)
    return out


def run_trip(veh, plan, rng=None, scale=None, ev=None, k_load=0.6, trigger=False):
    """veh: 보정된 차량 행(vehicle_calibrated.pkl, ok=True). 반환 (채점 dict, 1분 기록, 사건).
    trigger=True(P3 운행 중 판단, 결정 D①): 정차를 떠날 때 센서 기록이 상한 − 1℃ 위면 문 닫고 공회전으로 기다린 뒤 떠난다(최대 15분, 한 번 다시 계산)."""
    rng = rng or np.random.default_rng(0)
    box = copy.copy(veh.box); box.k_load = k_load
    box.door_eff = float(np.clip(box.door_eff * A("door_scale", scale), 0.01, 1.5))
    box.derate = box.derate * A("derate_scale", scale)
    box.lo_lim, box.sp_cal, box.band_cal = float(veh.lo), float(veh.T_sp), float(veh.band)
    ev = ev if ev is not None else sample_events(plan, rng, scale)
    ev = dict(ev); ev["combo"] = veh_combo(veh, plan.get("type", "T1"), scale); ev["_scale"] = scale
    # 검토 v3b-2: 배차 쪽 시뮬레이션(_planner)은 차량의 숨은 성능 저하를 모른다 → 기대값(저하 비율 × 평균 0.8배)
    ev["deg_mult"] = (1.0 - A("p_degraded", scale) * 0.2) if ev.get("_planner") else veh_deg(veh, scale)
    sp0 = eff_sp(veh, plan, scale); box.sp_cal = sp0                    # v3: 급식 노선 설정 상한(예냉 여유 계산도 이 값)
    T_sp = sp0 + float(ev.get("setpt_err", 0.0))
    h_eq, h_auto = veh_heat(veh, scale)                     # v3: 난방 장착 차는 평소 자동 모드면 늘, 정책이 켜라고 하면(heat_on) 켠다
    heat_cap = box.Q_rated * A("heat_frac", scale) if (h_eq and (h_auto or plan.get("heat_on"))) else 0.0
    for it in range(2 if trigger else 1):
        drv, load, stopped, idling, ev = drivers_from_plan(plan, box, rng, scale, ev)
        T0 = T_sp + (A("precool_deficit", scale) * np.random.default_rng(ev["sensor_seed"] + 3).uniform(0.6, 1.6) if ev["precool_fail"] else 0.0)
        Tc0 = T_sp + ((2.0 + 3.0 * ev.get("prestage_dT", 0.5)) if ev.get("prestage") else 0.0)     # 상온 사전 적치 → 화물 출발 온도 ↑(조사 X D.1)
        hl = []
        Ta, Tc, on, F = TH.simulate(box, drv, T_sp, veh.band, load_frac=load, T_a0=T0, T_c0=Tc0, dt=DT, sp_off=getattr(drv, "sp_off", None), heat_cap=heat_cap, heat_out=hl)
        rec, tm = TH.sensor(TH.probe_air(Ta, on, box), DT, np.random.default_rng(ev["sensor_seed"]), noise=float(veh.noise), tau=veh.tau)
        if getattr(box, "s_probe", 0.0) > 0:          # 수정 1(가): 후반 냉각기 쪽 과냉(판단도 이 값을 본다)
            ov = A("evap_offset", scale) * np.random.default_rng(ev["sensor_seed"] + 1).uniform(0.5, 1.5)
            L1 = load[(np.arange(len(rec)) * int(60 / DT)).clip(max=len(load) - 1)]
            rec = np.round(rec - ov * (1 - L1), 1)
        if not trigger or it == 1:
            break
        tl = ev["_tl"]; changed = False; stops = []
        for j, s in enumerate(plan["stops"]):
            s = dict(s)
            k = int(tl["arr"][j] + tl["q"][j] + tl["svc"][j])
            if 0 <= k < len(rec) and np.isfinite(rec[k]) and rec[k] > veh.hi - 1.0:
                after = rec[k:k + 16]; ok = np.flatnonzero(after <= veh.hi - 1.0)
                s["post_wait"] = float(ok[0]) if len(ok) else 15.0; changed = True
            stops.append(s)
        if not changed:
            break
        plan = dict(plan, stops=stops)
    if ev.get("gap_rate", 0) > 0:                 # 센서 공백(설계 2절 ⑤): 시간당 gap_rate 번, 5~30분
        gr = np.random.default_rng(ev["gap_seed"]); hours = len(rec) / 60.0
        for _ in range(gr.poisson(ev["gap_rate"] * hours)):
            g0 = int(gr.integers(0, max(len(rec) - 1, 1))); rec[g0:g0 + int(gr.uniform(5, 30))] = np.nan
    tl = ev["_tl"]
    k_dep = int(round(tl["origin_off"] + ev.get("late_dep", 0.0)))          # 실제 출발 분(상차 + 늦은 출발 뒤)
    ta1 = Ta[(np.arange(len(rec)) * int(60 / DT)).clip(max=len(Ta) - 1)][k_dep:]
    rec = rec[k_dep:]
    sc = score(rec, veh.lo, veh.hi)
    tr = team_cmin(ta1, veh.lo, veh.hi)                   # 참 공기 온도 기준(센서 편향 없음, 검토 38)
    sc.update(c1_true=tr["c1"], c2_true=tr["c2"])
    hours = (len(on) - 1) * DT / 3600.0
    sc["end_min"] = hours * 60.0 - tl["origin_off"]; sc["delay_min"] = float(tl["shift_total"]) + float(tl.get("ret_delay", 0.0)); sc["load_min"] = float(tl["origin_off"])
    sc["arr_min"] = [a - tl["origin_off"] for a in tl["arr"]]                 # 계획 출발 기준 분
    sc["rec_offset_min"] = k_dep - tl["origin_off"]                          # rec[0] 의 계획 출발 기준 분(= 늦은 출발 분)
    sc["post_wait_total"] = float(sum(s.get("post_wait", 0.0) for s in plan["stops"]))
    sc["wait_total"] = float(sum(tl["wait"])) + sc["post_wait_total"]
    sc["combo"] = ev["combo"] is not None
    sc["true_air_1min"] = ta1
    sz = size_class(box); sc["size"] = sz
    unit_h = (on | hl[0]).mean() * hours                  # 난방도 냉동기 가동(연료)으로 센다
    sc["heat_h"] = float(hl[0].mean() * hours); sc["heat_active"] = bool(heat_cap > 0)
    km = plan.get("km", np.nan)
    sc.update(km=km, unit_h=unit_h, idle_h=idling.mean() * hours,
              fuel_l=(km if np.isfinite(km) else 0) * A("fuel_drive_l_km", scale) * SIZE[sz]["fuel"] + unit_h * A("fuel_unit_l_h", scale) + idling.mean() * hours * A("fuel_idle_l_h", scale))
    sc["co2_kg"] = sc["fuel_l"] * CO2_PER_L
    sc["refrig_co2_kg"] = sc["co2_kg"] * A("refrig_leak_ratio", scale)                    # 냉매 누설(조사 Z: 연료 CO₂의 0.2~0.7배)
    return sc, rec, ev
