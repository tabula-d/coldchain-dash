"""예측 이탈 시간과 손실비용 (968 청구항 8).

청구항 8은 손실비용의 입력만 정한다: 예측된 온도 이탈 시간, 제품 단가, 제품별 허용 보관 시간 초과율, 운송 거리.
식은 특허에 없으므로 아래 식은 팀 가정이다.
  손실 = 가액 × min(1, 손실률 × 허용 시간 초과 시간) + 거리 × km당 재배송 비용 × [전량 손실이면 1]
"""
import numpy as np


def drifting(r):
    """주행 중 서서히 오르는 중인가(냉동기 이상 의심). 15분 기울기만 보면 정차 중 튄 온도가 주행하며
    내려가는 중일 때도 참이 되므로(15분 전보다는 높음), 최근 5분도 오르고 있어야 한다."""
    return (r.stopped < 0.5 and np.isfinite(r.s15) and r.s15 > 0.02
            and np.isfinite(r.s5) and r.s5 > 0.02)


def predicted_excursion_min(r, already_out_min=0.0, default_stop_left=8.0, cap=240.0, past=None):
    """지금부터 범위로 돌아오기까지의 예상 이탈 시간(분) + 이미 이탈한 시간.
    - 아직 범위 안: 상한까지 남은 시간(여유 ÷ 상승 속도) 뒤 이탈이 시작된다고 보고 회복까지를 더한다.
    - 정차 중: 남은 정차 시간(기본값 가정) 동안은 회복이 없다고 본다.
    - 회복 속도: 차량 냉각 성능 추정치(cool_rate, ℃/분), 없으면 0.3℃/분 가정.
    """
    if past is not None and len(past) >= 2 and already_out_min > 0:
        # 968 S232: 같은 차량·채널의 과거 이탈이 실제로 얼마나 이어졌는지(중앙값)로 남은 시간을 추정
        return min(max(float(np.median(past)), already_out_min + 1.0), cap)
    rise = max(r.s5, 0.0) if np.isfinite(r.s5) else 0.0
    cool = r.cool_rate if np.isfinite(r.cool_rate) and r.cool_rate > 0.02 else 0.6
    over = max(-r.margin_up, 0.0)                    # 상한을 넘은 정도(℃)
    if r.stopped >= 0.5:
        stop_left = max(default_stop_left - r.stop_elapsed, 0)
        over += rise * stop_left
        return min(already_out_min + stop_left + over / cool, cap)
    if over == 0 and drifting(r):                    # 주행 중 서서히 상승 → 냉각이 못 따라감
        return cap
    return min(already_out_min + over / cool, cap)


def loss_cost(pred_min, kind, cfg, distance_km=0.0, value_mult=1.0, rate=None):
    """기본 가정식. 손실률 기본값 0.5/시간은 968 설명 [600]의 백신 예시(허용 보관 시간 1시간 초과마다 50%)."""
    allowed = cfg.allowed_min[kind]
    over_h = max(pred_min - allowed, 0) / 60
    frac = min(1.0, (cfg.loss_rate_per_hour_over if rate is None else rate) * over_h)
    value = cfg.unit_value_krw[kind] * value_mult * frac
    redelivery = distance_km * cfg.cost_per_km_krw if frac >= 1.0 else 0.0
    return dict(pred_min=round(pred_min, 1), allowed_min=allowed, over_rate=round(over_h * 60 / allowed, 2),
                loss_frac=round(frac, 2), loss_krw=round(value + redelivery))


def loss_scenarios(kind, item, tp_now, T_air, remain_min, cfg, distance_km=0.0, base_T=None):
    """2차 통지의 손실 추정(반영요청 B 6번, 조사 A 4절). 회사 제안대로 가정 단가로 하한·기본·상한을 낸다.
    공기온도가 지금 값으로 remain_min분 더 이어진다고 보고 가상 제품온도와 유통기한 초과 소모를 예측해
    product.loss_fraction으로 판정한다. 제품 시간상수 τ는 실측이 없어 ×0.5~×2(cfg.tau_mults)로 계산하고,
    하한은 그중 가장 작은 손실·낮은 할인율·재배송 없음, 상한은 가장 큰 손실·높은 할인율·재배송 포함(config.loss_scenarios).
    base_T: '설정온도에 있었다면'의 기준(실제 데이터에 설정온도가 없어 범위로 정한 값)."""
    from coldeye.loss.product import NOMINAL_SP, TAU_MIN, loss_fraction, project_exposure
    base_T = NOMINAL_SP[kind] if base_T is None else base_T
    ex = {m: project_exposure(kind, item, tp_now, T_air, remain_min, TAU_MIN[kind] * m, base_T) for m in cfg.tau_mults}
    out = {}
    for name, (pick, disc, redeliver) in cfg.loss_scenarios.items():
        cand = []
        for m, e in ex.items():
            frac, grade = loss_fraction(kind, e["dF"], e["tp_max"], e["h_above5"], disc)
            krw = cfg.unit_value_krw[kind] * frac
            if frac >= 1.0 and redeliver:
                krw += cfg.redelivery_base_krw + distance_km * cfg.cost_per_km_krw
            cand.append((krw, m, frac, grade, e))
        cand.sort(key=lambda x: x[0])
        krw, m, frac, grade, e = cand[0] if pick == "min" else cand[-1] if pick == "max" else             next(c for c in cand if c[1] == 1.0)
        out[name] = dict(loss_krw=round(krw), loss_frac=frac, grade=grade, dF=round(e["dF"], 4),
                         tp_max=round(e["tp_max"], 1), tau_mult=m)
    return out


class DurationTable:
    """2차 통지 때 쓰는 예측 이탈 시간: 학습 데이터에서 '중대 사건'(cfg.act_def)들의 지속시간 분포.
    2차는 '중대 사건이 될 확률이 높다'는 판단이므로, 예측 이탈 시간도 그런 사건들 중
    지금까지 이어진 시간(elapsed)보다 긴 것의 중앙값으로 둔다(968 설명 [600]의 '2차 임계치를 넘는 시간' 예측).
    사건 정의는 excursion.segments(evaluate.events)."""

    def fit(self, ev, cfg):
        self.d = {k: np.sort(g.dur.values) for k, g in ev[ev.act].groupby("kind")}   # 중대 사건(cfg.act_def)
        return self

    def predict(self, kind, elapsed):
        x = self.d.get(kind)
        lo = elapsed + 1.0
        if x is None or not len(x):
            return None
        rest = x[x >= lo]
        return float(np.median(rest)) if len(rest) else float(max(x[-1], lo))
