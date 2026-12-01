"""v2 사건 모듈 (2026-11-30, 조사 W 22개 사건 · 조사 X 센터 단계 · 결정 D, 사전 등록 변경 11).

모든 뽑기는 조건과 상관없이 늘 같은 개수를 뽑고 결과만 조건으로 고른다(공통 난수, 설계 6-3 검토 3).
주문 단위(정책이 순서를 바꿔도 같은 주문엔 같은 사건): 주차 곤란(+문 열림, 엔진 끔), 무인 입고 지연(T1), 검수 대기줄(T2 학교),
  도크 대기(T6), 문 오래 열어 둠 습관, 하역 지연(비·눈은 날씨로).
차량 단위: 문 열 때 끔·정차마다 끔 습관, 냉동기 완전 고장(무작위·끈 뒤 재시동 실패, 계절 배수), 차량 고장(정지), 남의 사고·공사 지연,
  혼잡 배수·심한 정체, 늦은 출발, 설정 오류, 과적, 예냉 불량, 상차(시간·셸터·사전 적치), 제상, 센서 공백, 공유 압축기(에어컨).
값과 근거 등급은 sim.ASSUME 에 있다(E = 근거, A = 가정, G5 에서 0.5~2배).
"""
import numpy as np

from 이도겸.routesim import sim

LOAD_MIN = {"T1": (20, 40, 90), "T2": (20, 30, 60), "T3": (40, 60, 120), "T5": (30, 45, 60), "T6": (30, 60, 90)}   # 상차 분(삼각: 최소·최빈·최대, 조사 X D.2·D 0장)
PARK_TYPE = {"T1": 0.25, "T2": 0.05, "T3": 0.15, "T5": 0.15, "T6": 0.05}                                          # 주차 곤란(조사 W 1.3)


def order_draws(rng, n, t, school, scale=None):
    """주문 n개의 사건. school: 주문별 학교 여부(bool 배열)."""
    u = rng.random((n, 9)); g = rng.uniform(size=(n, 6))
    p_park = PARK_TYPE.get(t, 0.15) * sim.A("p_parking", scale) / 0.15
    park = u[:, 0] < min(p_park, 1.0)
    d = dict(
        park=park,
        park_min=np.where(park, 3 + 7 * g[:, 0], 0.0),                                        # +3~10분
        park_open=[[(float(3 * g[i, 1]), float(0.5 + 1.5 * g[i, 2]), 1.0)] + ([(float(3 + 3 * g[i, 3]), float(0.5 + 1.5 * g[i, 4]), 1.0)] if u[i, 1] < 0.5 else [])
                   if park[i] else [] for i in range(n)],                                      # 문 +1~2회(W 1.3)
        park_off=park & (u[:, 2] < sim.A("p_park_off", scale)),                               # 엔진 끔 → 그 정차 동안 냉동기 끔
        queue=np.zeros(n), queue_off=np.zeros(n, bool))
    # 무인 입고 지연(T1, W5): 5~20분, 절반은 냉동기 끔
    recv = (t == "T1") & (u[:, 3] < sim.A("p_recv_delay", scale))
    d["queue"] += np.where(recv, 5 + 15 * g[:, 5], 0.0)
    d["queue_off"] |= recv & (u[:, 4] < sim.A("p_queue_off", scale))
    # 검수 대기줄(T2 학교, W6): 30%, 10~30분, 절반 냉동기 끔
    qq = np.asarray(school, bool) & (u[:, 5] < sim.A("p_inspect_queue", scale))
    d["queue"] += np.where(qq, 10 + 20 * rng.random(n), 0.0)
    d["queue_off"] |= qq & (u[:, 4] < sim.A("p_queue_off", scale))
    # 도크 대기(T6, W10): 15%, 로그정규 중앙 90분, 공회전 켬, 30%는 끔
    dk = (t == "T6") & (u[:, 6] < sim.A("p_dock_wait", scale))
    d["queue"] += np.where(dk, np.clip(rng.lognormal(np.log(90), 0.6, n), 20, 480), 0.0)
    d["queue_off"] |= dk & (u[:, 7] < 0.3 * sim.A("p_queue_off", scale) / sim.ASSUME["p_queue_off"][0])   # 도크 30%(W10), G5 흔들기는 같은 비율로(검토 v3b-6)
    # 문 오래 열어 둠 습관(W21): 정차의 일부에서 문 × 1.5~2
    lo_ = u[:, 8] < sim.A("p_long_open", scale)
    d["open_mult"] = np.where(lo_, 1.5 + 0.5 * rng.random(n), 1.0)
    return d


def vehicle_draws(rng, t, month, scale=None, hour=12, peak=False):
    """차량 한 대의 운행 사건(t = 유형, month = 출발 달, hour = 출발 시)."""
    u = rng.random(24); g = rng.uniform(size=12)
    season_fail = 1.5 if month in (6, 7, 8) else 1.0                                             # 여름 고장 × 1.5(W11)
    fail = u[0] < sim.A("p_failure", scale) * season_fail
    restart = u[1] < (0.5 * (2.0 if month in (12, 1, 2) else 1.0) / (1 + 0.5 * (2.0 if month in (12, 1, 2) else 1.0) - 0.5))  # 고장의 절반은 '끈 뒤 재시동 실패', 겨울엔 그 몫 ↑
    lm = LOAD_MIN.get(t, (20, 40, 90))
    v = dict(
        off_on_door=bool(u[2] < sim.A("p_off_door", scale)), habit_off=bool(u[3] < sim.A("p_habit_off", scale)),
        fail_frac=float(g[0]) if fail else None, fail_restart=bool(fail and restart),
        breakdown=(float(g[1]), float(60 + 120 * g[2])) if u[4] < sim.A("p_breakdown", scale) else None,          # 차량 고장 1~3 h 정지(W13)
        incident=None if sim.ROAD_V3 else ((float(g[3]), float(20 + 70 * g[4])) if u[5] < sim.A("p_incident", scale) else None),   # 남의 사고·공사 +20~90분(W2·W19)
        cong=float(np.exp(0.205 * rng.standard_normal())) * sim.A("cong_scale", scale),                         # 혼잡 배수(로그정규, 90분위 1.3, W1)
        jam=None if sim.ROAD_V3 else ((float(g[5]), float(10 + 30 * g[6])) if u[6] < sim.A("p_jam", scale) * (1.0 if 7 <= hour < 20 else 0.3) else None),   # 심한 정체 +10~40분(낮 10%·밤 3%, W1)
        # v3(변경 13): 사고·정체 발생은 경로 노출로 sim.timeline 에서 정한다. 같은 균등 난수 u 를 쓰고 문턱만 노출에 따라 달라진다(공통 난수 유지)
        u_inc=float(u[5]), inc_pos=float(g[3]), inc_dur=float(20 + 70 * g[4]), u_jam=float(u[6]), jam_pos=float(g[5]), jam_dur=float(10 + 30 * g[6]),
        late_dep=float(15 + 30 * g[7]) if u[7] < min(sim.A("p_late_dep", scale) * (2.0 if peak else 1.0), 1.0) else 0.0,   # 늦은 출발(W22), 성수기 × 2(W20)
        setpt_err=float(2 + 3 * g[8]) if u[8] < sim.A("p_setpt_err", scale) else 0.0,                            # 설정 오류(W22)
        overload=float(0.7 + 0.2 * g[9]) if u[9] < sim.A("p_overload", scale) else 1.0,                          # 과적: 순환 막힘(W22)
        precool_fail=bool(u[10] < sim.A("p_precool_fail", scale)),
        load_min=float(rng.triangular(*lm)) * sim.A("load_scale", scale) * (1.5 if peak else 1.0),               # 상차(문 연 채, 조사 X D.2), 성수기 × 1.5(W20)
        shelter=bool(u[11] < sim.A("p_shelter", scale)), shelter_f=float(0.3 + 0.2 * g[10]),                   # 도크 셸터면 문 효과 0.3~0.5
        prestage=bool(u[12] < sim.A("p_prestage", scale)), prestage_dT=float(g[11]),                             # 상온 사전 적치 → 화물 출발 온도 ↑
        defrost_every=float(np.clip(rng.lognormal(np.log(sim.A("defrost_interval_h", scale) * 60), 0.4), 60, 240)),
        defrost_len=float(rng.uniform(1, 5)) * sim.A("defrost_min", scale) / 3.0,                               # 1~5분(조사 D 0장)
        defrost_first=float(rng.uniform(10, 120)),
        ac_share=bool(u[13] < sim.A("p_ac_share", scale)), ac_loss=float(rng.uniform(0.05, 0.15)),             # 운전석 에어컨과 압축기 공유(W14)
        gap_rate=float(sim.A("p_sensor_gap", scale)), gap_seed=int(rng.integers(1 << 30)),
        load_start=float(rng.triangular(0.4, 0.58, 0.9)),                                                        # 출발 적재율(소형 화물차 평균 58%, evidence_model 7·조사 Y 2.3)
        sensor_seed=int(rng.integers(1 << 30)), trip_seed=int(rng.integers(1 << 30)))
    return v


def trip_from(order_d, veh_d, oids, plan, combo=None, scale=None):
    """주문·차량 사건 → 운행 사건 dict(정차 순서대로). oids 에서 −1 은 물류센터 재상차(사건 없음)."""
    def pick(key, default):
        return [order_d[key][o] if o >= 0 else default for o in oids]
    e = dict(veh_d)
    e.update(combo=combo,
             extra=np.array(pick("park_min", 0.0), float),
             extra_opens=pick("park_open", []),
             park_off=np.array(pick("park_off", False), bool),
             queue=np.array(pick("queue", 0.0), float), queue_off=np.array(pick("queue_off", False), bool),
             open_scale=np.array(pick("open_mult", 1.0), float) * sim.A("open_scale", scale),
             fail_at=None,
             _p_incident_mult=sim.A("p_incident", scale) / sim.ASSUME["p_incident"][0],      # v3: G5 흔들기를 노출 발생률에 반영
             _p_jam_mult=sim.A("p_jam", scale) / sim.ASSUME["p_jam"][0],
             _snow_m=sim.A("snow_crash_mult", scale), _rain_m=sim.A("rain_crash_mult", scale), _icy_m=sim.A("icy_mult", scale))
    return e
