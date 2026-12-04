"""탑차 적재함 열수지 모델(가상데이터 생성기의 '사건 차분 신호' 부분).

실제 운행 기록(배경)에는 정상 사이클링·센서 흔들림이 이미 들어 있다. 이 모듈은 사건이 없을 때 0이고,
사건(문 개방·제상·냉동기 정지·고장·성능 저하·예냉 부족·칸막이 냉기 누설)이 있을 때만 생기는
공기온도 편차 θ(t) = T_air(t) - T_sp 를 만든다. 생성기는 이 편차를 1분으로 줄여 배경에 더한다.

모델(2절점 집중 열용량, 통합 보고서 9.2·9.3, reefer_physics.md, korean_field_equipment.md):
    C_a dT_a/dt = UA (T_sol - T_a) + Q_door + G_ac (T_c - T_a) + Q_heat + Q_part - Q_unit
    C_c dT_c/dt = G_ac (T_a - T_c)
    Q_unit = clip(UA (T_sol - T_sp) + K (T_a - T_sp), 0, Q_avail)       # 정상 부하 + 비례 제어, 용량 상한
    Q_avail = Q_rated × 외기 감쇠 × 용량 배수(고장·저하) × (1 - κ F) × 가동 여부(정지·제상이면 0)
    Q_door  = ṁ c_p (T_amb - T_a) × 습도 계수,   ṁ = ṁ_ref √(|T_amb - T_a| / ΔT_ref) × 문 계수
    Q_part  = UA_p (T_other - T_a)              # 2칸 차량 칸막이 누설(냉장 칸 과냉)
    F(성에) += 문 개방 잠열 몫, 제상 때 0
센서 값 = T_sp + g (θ_a 의 1차 지연, 시간상수 τ_s). g는 프로브 위치(문 쪽이면 크고 화물 쪽이면 작음)로 정하는 잠재 파라미터.

모든 값은 '보정을 시작할 값'이다(통합 보고서 9.3). 단위: 열용량 kJ/K, 전열 W/K(코드 안에서 kW/K로 바꿈), 열량 kW.
"""
from dataclasses import dataclass, field

import numpy as np

CP_AIR = 1.006                     # kJ/(kg·K)
M_REF = {"chilled": 0.64, "frozen": 0.91}     # kg/s, 1톤 후문 30℃ 외기 기준(Gosney–Olama 계산, reefer_physics)
DT_REF = {"chilled": 27.0, "frozen": 48.0}    # 위 기준의 내외 온도차(℃)
DOOR_EFF_MED = 0.3                             # 문 개방 유효 계수 중앙값(보정 손잡이, generate.calibrate가 바꿀 수 있음)


@dataclass
class Box:
    """차량(운행) 하나의 열 파라미터. sample_box로 뽑는다."""
    kind: str                       # 'chilled' / 'frozen' (이 채널이 속한 칸)
    C_a: float                      # 공기·내벽 유효 열용량 kJ/K
    C_c: float                      # 화물 열용량 kJ/K
    G_ac: float                     # 화물-공기 결합 kW/K
    UA: float                       # 박스 전열 kW/K
    Q_rated: float                  # 이 칸 냉동 능력 kW(30℃ 외기 기준)
    K: float                        # 제어 이득 kW/K
    derate: float                   # 외기 1℃ 상승당 능력 감소율(30℃ 기준)
    kappa: float                    # 성에 1단위당 능력 감소율
    solar_gain: float               # 일사 800 W/m²일 때 sol-air 가산 온도(℃)
    curtain: bool                   # 문 커튼 유무(침기 ×0.5)
    door_eff: float = 0.3           # 문 개방 유효 계수: 반쯤 연 문·빠른 하역·화물이 막는 개구부. 실데이터 이탈 분포로 보정(9.5)
    C_w: float = 0.0                # (v2.3) 내벽·내장재 열용량 kJ/K. 0이면 2절점(v1~v2.2)
    G_aw: float = 0.0               # (v2.3) 공기-내벽 결합 kW/K
    cap_temp_k: float = 0.0         # (v2.7) 칸 온도가 설정보다 1℃ 높을 때 능력 증가율(냉동 칸, 증발 온도 효과). 0이면 v2.6 이하와 같음


def sample_box(kind, rng, load=None, aged=None, g_ac_w_k=(20.0, 60.0), aging_v25=False):
    """1톤급 탑차 한 칸의 파라미터(통합 보고서 9.2 L3·L5). 냉동 능력은 냉장의 0.42~0.56배(국산·수입 6개 기종 계산).
    g_ac_w_k = 공기-화물·내벽 결합(W/K) 범위. v1·v2는 20~60이었다. v2.1은 100~400이다: 화물 겉면적 약 20 m², 내벽 약 30 m², 대류 2~8 W/m²K.
    20~60이면 문을 닫은 뒤 차가운 화물·벽이 공기를 식히는 효과가 거의 없어, 냉동 3분 개방 뒤 절반 회복에 6~7분이 걸렸다.
    실데이터 상승 사건은 대부분 2분 안에 절반 회복하고, 실측(조사 A)도 '닫은 직후 2분 급락 뒤 긴 꼬리'다."""
    load = rng.uniform(0.3, 1.0) if load is None else load
    aged = rng.uniform(0, 9) if aged is None else aged              # 단열 노후 연수(연 3~5% 악화)
    q_chilled = rng.uniform(2.0, 3.0)
    q = q_chilled if kind == "chilled" else q_chilled * rng.uniform(0.42, 0.56)
    ua0, g_age = rng.uniform(9, 12), rng.uniform(0.03, 0.05)
    if aging_v25:
        # v2.5 차량 노후(2차 조사): 1톤 트럭의 49.6%가 10년 이상(전자신문 2026-10, 2022년 말 36.5%) → 나이 분포를 0~18년, 절반이 10년 이상으로.
        #  단열 K값은 0~12년에 평균 최대 65% 오르고 12~18년에는 5% 정도(Cemafroid, 초록) → 12년까지 30~65%(같은 난수 g를 옮겨 씀, 가정), 그 뒤 +5%.
        q = aged / 9.0
        aged = q / 0.504 * 10.0 if q < 0.504 else 10.0 + (q - 0.504) / 0.496 * 8.0
        f12 = 0.30 + (g_age - 0.03) / 0.02 * 0.35
        ua = ua0 * (1 + f12 * min(aged, 12.0) / 12.0 + 0.05 * max(aged - 12.0, 0.0) / 6.0) / 1000.0
    else:
        ua = ua0 * (1 + g_age) ** aged / 1000.0
    return Box(kind=kind, C_a=rng.uniform(30, 80), C_c=(2450 if kind == "chilled" else 1400) * load,
               G_ac=rng.uniform(*g_ac_w_k) / 1000.0, UA=ua, Q_rated=q, K=q / 2.0,
               derate=rng.uniform(0.01, 0.02), kappa=rng.uniform(0.02, 0.06),
               solar_gain=rng.uniform(3, 6), curtain=bool(rng.random() < 0.3),
               door_eff=float(np.clip(rng.lognormal(np.log(DOOR_EFF_MED), 0.5), 0.03, 1.0)))


@dataclass
class Drivers:
    """시간축(초)과 시간별 입력. 모든 배열 길이 = len(t)."""
    t: np.ndarray                   # 초, 0부터 dt 간격
    T_amb: np.ndarray               # 외기 ℃
    RH: np.ndarray                  # 상대습도 %
    solar: np.ndarray               # 일사 W/m²
    door: np.ndarray                # 문 열림 정도 0~1(0 닫힘, 1 후문 전개, 0.5 측문 등)
    unit_on: np.ndarray             # 냉동기 가동 가능(정지·제상·고장 완전이면 0)
    cap_mult: np.ndarray            # 용량 배수(성능 저하)
    heat_kw: np.ndarray             # 제상 히터 등 내부 발열 kW
    part_ua: np.ndarray             # 칸막이 누설 kW/K (0이면 없음)
    T_other: np.ndarray             # 칸막이 건너편 칸 온도 ℃
    defrost_reset: np.ndarray = field(default=None)   # 이 시점에 성에 F를 0으로(bool)


def simulate(box, drv, T_sp, T_a0=None, T_c0=None, dt=10.0, return_q=False):
    """적재함 공기·화물 온도(절대값)를 dt초 간격으로 계산한다. 반환: T_a, T_c, F(성에)."""
    n = len(drv.t)
    T_a = np.empty(n); T_c = np.empty(n); F = np.empty(n); Qx = np.empty(n)      # Qx = 냉동기 냉각량 − 정상 부하(kW)
    a = T_sp if T_a0 is None else T_a0
    c = T_sp if T_c0 is None else T_c0
    w = a                                                          # (v2.3) 내벽 절점: 처음에는 공기와 같은 온도
    three = box.C_w > 0
    f = 0.0
    m_ref, dt_ref = M_REF[box.kind], DT_REF[box.kind]
    door_k = (0.5 if box.curtain else 1.0) * box.door_eff
    for k in range(n):
        T_a[k] = a; T_c[k] = c; F[k] = f
        if drv.defrost_reset is not None and drv.defrost_reset[k]:
            f = 0.0
        amb = drv.T_amb[k]
        sol = amb + box.solar_gain * min(drv.solar[k], 1000.0) / 800.0
        q_leak = box.UA * (sol - (w if three else a))                 # 3절점: 바깥 열은 벽을 거쳐 들어온다
        q_door = 0.0
        if drv.door[k] > 0:
            m = m_ref * np.sqrt(max(abs(amb - a), 0.1) / dt_ref) * drv.door[k] * door_k
            q_door = m * CP_AIR * (amb - a)
            # 잠열 몫: 공기온도를 올리지 않고 증발기 성에가 된다(습할수록 큼, 냉장 약 56%·냉동 약 48% at RH 70~85%)
            latent = max(q_door, 0) * np.clip((drv.RH[k] - 30) / 100.0, 0, 0.6)
            f += latent * dt / 3600.0                              # kWh 단위 성에 지표
        q_part = drv.part_ua[k] * (drv.T_other[k] - a)
        avail = box.Q_rated * max(0.2, 1 - box.derate * (amb - 30.0)) * drv.cap_mult[k] * max(0.3, 1 - box.kappa * f) * drv.unit_on[k]
        if box.cap_temp_k:
            avail *= min(2.0, max(1.0, 1 + box.cap_temp_k * (a - T_sp)))
        q_unit = min(max(box.UA * (sol - T_sp) + box.K * (a - T_sp), 0.0), avail)
        Qx[k] = q_unit - min(max(box.UA * (sol - T_sp), 0.0), avail)
        q_ac = box.G_ac * (c - a)
        if three:
            q_aw = box.G_aw * (w - a)
            a = a + dt * (q_aw + q_door + q_ac + drv.heat_kw[k] + q_part - q_unit) / box.C_a
            w = w + dt * (q_leak - q_aw) / box.C_w
        else:
            a = a + dt * (q_leak + q_door + q_ac + drv.heat_kw[k] + q_part - q_unit) / box.C_a
        c = c + dt * (-q_ac) / box.C_c
    if return_q:
        return T_a, T_c, F, Qx
    return T_a, T_c, F


def discharge_mix(T_a, Qx, w_d, m_fan):
    """(v2.3) 냉각기 근처 센서가 보는 공기: 적재함 공기와 냉각기 토출 공기의 혼합.
    토출 공기 = 적재함 공기 − 냉각량/(팬 유량·비열). 정상 부하 몫은 빼서(Qx) 평소 수준은 바꾸지 않는다.
    냉동기가 세게 돌면(문 닫은 직후) 센서가 빨리 내려가고, 꺼지면(Qx<0) 적재함 공기 그대로가 아니라 정상 부하만큼 따뜻하게 보인다."""
    return T_a - w_d * Qx / (m_fan * CP_AIR)


def probe(theta, gain, tau_s_min, dt=10.0, start_zero=False):
    """센서가 보는 편차: 공기 편차 θ의 1차 지연(시간상수 τ_s분) × 위치 이득.
    v2: 필터 시작값 = θ(0). v1은 0에서 시작해서, 출발부터 다른 온도(예냉 부족·설정 문제)가 몇 분에 걸쳐 0에서 차올랐다
    (예: 운영대 불일치가 -20℃에서 출발해 5분 만에 +2℃가 됨, 따뜻한 출발이 약해짐)."""
    out = np.empty(len(theta)); y = 0.0 if (start_zero or not len(theta)) else float(theta[0])
    a = 1 - np.exp(-dt / (tau_s_min * 60.0))
    for k, x in enumerate(theta):
        y += (x - y) * a
        out[k] = gain * y
    return out


def to_minutes(t_s, x, rule="first", step=60.0):
    """dt초 신호를 1분 대표값으로 줄인다(위밋의 1분 축약 규칙을 모르므로 첫 값·평균·최댓값을 시나리오로 둔다)."""
    m = np.floor(np.asarray(t_s) / step).astype(int)
    n = m.max() + 1 if len(m) else 0
    if rule == "first":
        idx = np.r_[0, np.flatnonzero(np.diff(m)) + 1]
        out = np.full(n, np.nan); out[m[idx]] = x[idx]
    elif rule == "mean":
        s = np.bincount(m, weights=x, minlength=n); c = np.bincount(m, minlength=n)
        out = s / np.maximum(c, 1)
    elif rule == "max":
        out = np.full(n, -np.inf); np.maximum.at(out, m, x)
    else:
        raise ValueError(rule)
    return out
