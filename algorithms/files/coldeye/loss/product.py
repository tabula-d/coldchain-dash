"""가상 제품온도와 유통기한 소모 — 손실 판정의 기준 (반영요청 B 6번, 조사 A 4절).

공기온도는 제품온도가 아니다(종합 조사 7.3절: 문 개방 전후 화물 표면 상승은 냉장 약 0.55℃·냉동 약 1.18℃).
그래서 공기온도를 1차 지연으로 걸러 '가상 제품온도'를 만들고 손실은 이 값으로 계산한다.
  dTp/dt = (T_air - Tp) / tau
tau(시간상수)는 1톤 탑차 박스 실측이 없어 추정값이다(조사 A 4.1: 10~20kg 케이스 냉장 2h·냉동 2.5h, 민감도 ×0.5~×2).

유통기한 소모 F = ∫ 1/SL(Tp) dt,  SL(T) = SL_ref × Q10^(-(T - T_ref)/10)   (조사 A 4.2 표)
손실 판정은 '설정온도에 있었다면'보다 더 쓴 유통기한(dF)으로 한다.
  냉장: dF < 5% 손실 없음, 5~10% 부분 손실(할인율), > 10% 또는 5℃ 초과 누적 4시간 이상 전손
        (Kreyenschmidt 신호등, FDA Food Code TPHC 4시간 — 조사 A 4.3)
  냉동: 제품온도 -15℃ 초과 경고, -10℃ 초과 부분 손실, -5℃ 초과 전손(EU 89/108, IIR, CSIRO — 조사 A 4.2)
"""
import numpy as np

# 품목: (기준온도 ℃, 기준온도 유통기한 h, Q10, 법정 범위 범주(config.PRODUCTS 키))
ITEMS = {
    "가금육": (4.0, 156.0, 4.7, "분쇄육·가금육"),          # Albrecht et al. 2019 (확인)
    "진공 적색육": (2.0, 696.0, 3.5, "식육"),              # Mack et al. 2014 (확인)
    "우유": (5.0, 720.0, 6.0, "냉장 일반"),                # Ziyaina et al. 2018 (초록 확인)
    "엽채류": (5.0, 336.0, 2.5, "냉장 일반"),              # UC Davis·FAO/Kader (2차)
    "조리식품": (3.0, 264.0, 3.5, "냉장 일반"),            # DOST 2021 (2차)
    "냉동식품": (None, None, None, "냉동"),
}
CHILLED_ITEMS = ["가금육", "진공 적색육", "우유", "엽채류", "조리식품"]
TAU_MIN = {"chilled": 120.0, "frozen": 150.0}            # 조사 A 4.1 제안값(추정)
NOMINAL_SP = {"chilled": 5.0, "frozen": -22.0}           # 범위로 정한 기준(냉장 0~10 중앙, 냉동 상한 -18 - 4). '설정온도에 있었다면'의 기준
FROZEN_WARN, FROZEN_PARTIAL, FROZEN_TOTAL = -15.0, -10.0, -5.0
DF_PARTIAL, DF_TOTAL, TPHC_C, TPHC_H = 0.05, 0.10, 5.0, 4.0


def initial_product_temp(lower, upper):
    """실제 데이터에는 설정온도가 없으므로 제품 초기온도를 범위로 정한다: 냉장은 범위 중앙, 냉동은 상한 - 4℃."""
    return (lower + upper) / 2 if upper - lower < 30 else upper - 4.0


def product_temp(t, T, tau_min, T0):
    """측정 시각 t(분, 오름차순)와 공기온도 T로 가상 제품온도. 간격이 불규칙해도 되도록 정확한 이산화를 쓴다."""
    t = np.asarray(t, float); T = np.asarray(T, float)
    out = np.empty(len(t)); tp = float(T0)
    for k in range(len(t)):
        if k:
            a = 1 - np.exp(-max(t[k] - t[k - 1], 0) / tau_min)
            tp += (T[k - 1] - tp) * a
        out[k] = tp
    return out


def rate_per_h(item, T):
    """유통기한 소모 속도(1/시간)."""
    T_ref, sl, q10, _ = ITEMS[item]
    return q10 ** ((np.asarray(T, float) - T_ref) / 10.0) / sl


def excess_consumption(t, Tp, item, base_T):
    """누적 초과 소모 dF(t) = ∫ [1/SL(Tp) - 1/SL(base_T)] dt (분 단위 t). 냉동 품목은 0."""
    if ITEMS[item][0] is None:
        return np.zeros(len(t))
    dt_h = np.r_[0, np.diff(np.asarray(t, float))] / 60
    return np.cumsum((rate_per_h(item, Tp) - rate_per_h(item, base_T)) * dt_h)


def tphc_threshold(base_T):
    """4시간 규칙의 온도: 5℃. 단, 기준(범위로 정한 설정 대리값)이 5℃ 근처면 정상 운송도 걸리므로 기준 + 2℃(팀 가정)."""
    return max(TPHC_C, base_T + 2.0)


def hours_above(t, Tp, c):
    dt_h = np.r_[0, np.diff(np.asarray(t, float))] / 60
    return np.cumsum((np.asarray(Tp) > c) * dt_h)


def loss_fraction(kind, dF=0.0, tp_max=-99.0, h_above5=0.0, discount=0.2):
    """노출 → 손실 비율(0, 할인율, 1)과 판정 등급."""
    if kind == "frozen":
        if tp_max > FROZEN_TOTAL:
            return 1.0, "전손(냉동 -5℃ 초과)"
        if tp_max > FROZEN_PARTIAL:
            return discount, "부분 손실(냉동 -10℃ 초과)"
        return 0.0, ("경고(냉동 -15℃ 초과)" if tp_max > FROZEN_WARN else "손실 없음")
    if dF > DF_TOTAL or h_above5 >= TPHC_H:
        return 1.0, "전손(유통기한 10% 초과 소모 또는 5℃ 초과 4시간)"
    if dF > DF_PARTIAL:
        return discount, "부분 손실(유통기한 5~10% 소모)"
    return 0.0, "손실 없음"


def project_exposure(kind, item, tp_now, T_air, remain_min, tau_min, base_T, step=1.0):
    """2차 통지 때 앞으로의 노출 예측: 공기온도가 지금 값으로 remain_min분 이어진 뒤 설정온도로 돌아간다고 보고,
    그 뒤 제품온도가 다시 내려올 때까지(3τ, 최대 6시간) 가상 제품온도·추가 소모를 계산한다(팀 가정)."""
    tail = min(3 * tau_min, 360.0)
    n1 = max(int(remain_min / step), 0); n2 = int(tail / step)
    air = np.r_[np.full(n1, T_air), np.full(n2, base_T)]
    t = np.arange(len(air) + 1) * step
    Tp = product_temp(t, np.r_[air, base_T], tau_min, tp_now)
    dF = float(excess_consumption(t, Tp, item, base_T)[-1]) if kind == "chilled" else 0.0
    h5 = float(hours_above(t, Tp, tphc_threshold(base_T))[-1]) if kind == "chilled" else 0.0
    return dict(dF=dF, tp_max=float(Tp.max()), h_above5=h5)
