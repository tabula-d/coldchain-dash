"""특허 968 청구항 1의 대응 흐름 + 특허 966 규칙 + 경보 관리(이탈 사건 판정 엔진)를 상태기계로 구현한다.

채널 하나(차량 × 채널)의 기록을 '서버가 받은 순서'대로 넣는다.
  정상 ──(이탈 시작 확률 ≥ 1차 임계, 또는 이탈 확정)──▶ 1차: 원인 추정 + 기사에게 시나리오 제시
    1차 ── 기사 미수락 ─▶ 감시 주기 단축(968 청구항 1)
    1차 ──(1차 임계 아래 + 히스테리시스로 N번 연속)──▶ 복귀: 감시 종료, 결과 저장(청구항 7)
    1차 ──(중대 사건 확률 ≥ 2차 임계, 냉각 부족(물리 추정), 또는 하한 이탈)──▶ 2차: 손실(하한·기본·상한) + 관리자
  966: 연속 N개 기록으로 이탈 확정(청구항 6 재측정 평균의 변형), 기준 시간 안 이탈 표시(청구항 1 응용),
       품목 허용 온도 위험 표시(청구항 4·5)

경보 관리(반영요청 B 4·5번, 종합 조사 8.3·8.5절, ISA-18.2/EEMUA 191 원칙). 상태기계는 그대로 두고 '알림을 실제로
보낼지'만 거른다. 거른 것은 '리포트' 기록으로 남긴다(억제는 기록 삭제가 아니다).
  - E1 정차 중 상승: 문 개방·시동 끔 추정 1차 안내는 정차당 1회(cfg.stop_alert="once") 또는 리포트만("report")
  - E6 제상 추정(주행 중): 1차 안내를 리포트로
  - 사건 내 재알림 제한: 같은 이탈 사건에서 복귀 후 다시 1차에 들어가도 새 안내를 보내지 않는다
  - 히스테리시스: 복귀는 T < 상한 - h 일 때만(경계 근처 반복 진동 방지)
  - E5 설정 오류: 최근 60분 거의 전부 이탈인데 기울기·변동이 작으면 관리자에게 1회, 이후 이 채널 경보 억제
  - E7 데이터 공백: 서버가 gap_alert_min분 동안 기록을 못 받으면 공백 경보 1건. 공백 직후 첫 판정의 이탈은
    1차 안내 대신 공백 경보에 표시
  - E9 부자연스러운 평탄: 60분 표준편차가 거의 0인데 정차가 있었으면 '검토 필요' 리포트(경보 아님)
  - 우선순위: E8·E2·E3 높음, E5·E7 중간, E4 낮음, E1·E6·E9 리포트
  - 기사 수락률은 그 채널 안내의 정밀도(PPV)에 연동하고, 오경보가 연달아 쌓이면 '무시'(조사 A 2절)

같은 시각에 한꺼번에 도착한 기록 묶음(메모리 링커의 재전송)은 측정 시각 순서로 상태만 갱신하고,
판정은 묶음의 가장 최근 기록으로 한 번 한다(특허 963 [469·472]: 측정 시각 기준 정렬·분석).
묶음 안에서 이미 시작하고 끝난 이탈은 실시간 알림이 아니라 '지난 이탈(늦은 도착)' 기록으로 남긴다.
이탈 사건의 정의는 excursion.py(평가·특징과 같은 규칙).
"""
import numpy as np

from coldeye.engine.cause import infer_cause, rank_scenarios
from coldeye.config import PRODUCTS
from coldeye.core.excursion import Tracker
from coldeye.loss.loss import drifting, loss_scenarios, predicted_excursion_min
from coldeye.loss.product import ITEMS, initial_product_temp

LATE_MIN = 0.5   # 측정보다 이만큼(분) 넘게 늦게 도착하면 '늦은 기록'
STOP_CAUSES = {"문 개방", "시동 끔(냉동기 정지)", "정차 중 열유입"}
FAST_RISE = "급상승(문 개방·제상 추정)"   # cfg.gps=False일 때 '제상' 규칙 대신 쓰는 원인 이름
PRIORITY = {"E8": "높음", "E2": "높음", "E3": "높음", "E3(사전)": "높음", "E5": "중간", "E7": "중간", "E4": "낮음"}


def band_mismatch(med, kind):
    """최근 온도 중앙값이 범위와 다른 온도대인가: 상온(12℃ 이상), 냉동 범위인데 -3℃ 이상, 냉장 범위인데 -10℃ 이하.
    경계는 real.channel_runs의 운영 온도대(band)와 같다."""
    if not np.isfinite(med):
        return False
    return med >= 12 or (kind == "frozen" and med >= -3) or (kind == "chilled" and med <= -10)


def _g(r, name, default=np.nan):
    v = getattr(r, name, default)
    return default if v is None else v


def run_channel(rows, cfg, history, rng, durations=None):
    """rows: 서버 도착 순서(같으면 측정 순서)로 정렬된 특징 기록. 반환: 알림·리포트 이벤트 목록."""
    ev = []
    state, interval, last_eval, low = "정상", cfg.interval_normal_min, -1e9, 0
    cause, scen = None, []
    streak, last_safe_t, rapid, rapid_on = 0, -1e9, False, None
    streak_t0, conf_done = None, False                           # cfg.confirm_min(분 단위 확정)용
    second_on = None                                             # 2차를 보낸 사건의 시작 시각(새 사건 재통지용)
    precool_sent, peak_on, ev_peak = False, None, 0.0            # 예냉 안내 1회, 진행 중 사건의 최대 초과폭(℃)
    trk = Tracker(cfg.merge_gap_min, getattr(cfg, "bridge_gaps", False))
    kind = rows.kind.iat[0]
    item = rows["item"].iat[0] if "item" in rows.columns else None
    item = item if item in ITEMS else ("냉동식품" if kind == "frozen" else "조리식품")  # 품목 미지정: Q10 3.5 가정
    p_lo, p_hi = PRODUCTS.get(rows["product"].iat[0], (-99, 99))
    h = cfg.hyst_frozen_c if kind == "frozen" else cfg.hyst_c
    has_p2 = "p2" in rows.columns
    recs = list(rows.itertuples(index=False)); arr = rows.arrival_min.values; n = len(recs)
    last, new_out, batch_t0 = None, False, None
    alerted_stops, alerted_event, reported_stops = set(), None, set()
    pend, n_true, n_false, consec_false = [], 0, 0, 0          # 기사 안내 정밀도 추적
    e5_done, e9_done, suppressed, e5_T = False, False, False, np.nan
    prev_arr, gap_flag = None, None
    for i, r in enumerate(recs):
        # ---- E7 공백: 서버가 gap_alert_min분 넘게 아무것도 못 받았는가 ----
        if prev_arr is not None and arr[i] - prev_arr > cfg.gap_alert_min and arr[i] != prev_arr:
            gap_flag = dict(vid=r.vid, ch=r.ch, kind=kind, t_meas=r.t_min, t_alert=prev_arr + cfg.gap_alert_min,
                            level="E7 공백", type="E7", priority=PRIORITY["E7"], gap_min=round(arr[i] - prev_arr, 1),
                            backfilled=bool(arr[i] > r.t_min + LATE_MIN), out_after_gap=False)
            ev.append(gap_flag)
        prev_arr = arr[i]
        # ---- 기록 하나씩: 상태 갱신(측정 시각 순서) ----
        if batch_t0 is None:
            batch_t0 = r.t_min
        if cfg.sensor_err_low <= r.T <= cfg.sensor_err_high:          # 센서 이상값은 판정에서 제외
            ended = trk.update(r.t_min, r.out)
            if trk.on != peak_on:                                       # 사건이 바뀌면 최대 초과폭을 새로 잰다
                peak_on, ev_peak = trk.on, 0.0
            if r.out:
                ev_peak = max(ev_peak, r.T - r.upper, r.lower - r.T)
            if ended is not None and ended[0] >= batch_t0 and r.arrival_min > ended[1] + LATE_MIN:
                dur = ended[1] - ended[0]                               # 묶음 안에서 시작하고 끝난 이탈
                ev.append(dict(vid=r.vid, ch=r.ch, kind=kind, t_meas=ended[0], t_alert=r.arrival_min,
                               level="지난 이탈(늦은 도착)", dur=round(dur, 1)))
            if r.out:
                streak += 1
                streak_t0 = r.t_min if streak == 1 else streak_t0
            else:
                streak = 0
            just = (streak == cfg.confirm_n) if cfg.confirm_min is None else \
                (streak > 0 and not conf_done and r.t_min - streak_t0 >= cfg.confirm_min)
            conf_done = streak > 0 and (conf_done or just)
            if just:
                new_out = True
                if rapid_on != trk.on:                                  # 966 청구항 1 응용: 기준 시간 안 이탈
                    rapid, rapid_on = (trk.on - last_safe_t) <= cfg.rapid_min, trk.on
            if not r.out and r.margin_up > 2 and r.margin_lo > 2:
                last_safe_t = r.t_min
            for p in pend[:]:                                          # 안내 뒤 10분 안에 실제 이탈했는가
                if r.out and r.t_min <= p + 10:
                    pend.remove(p); n_true += 1; consec_false = 0
                elif r.t_min > p + 10:
                    pend.remove(p); n_false += 1; consec_false += 1
            last = r
        if i + 1 < n and arr[i + 1] == arr[i]:
            continue                                                     # 같은 묶음이 더 남음
        # ---- 묶음 끝: 가장 최근 기록으로 판정 ----
        r, batch_t0 = last, None
        if r is None:
            continue
        now = arr[i]
        confirmed = streak >= cfg.confirm_n if cfg.confirm_min is None else conf_done
        if gap_flag is not None and gap_flag["t_alert"] <= now:
            gap_flag["out_after_gap"] = bool(r.out)
        if now - last_eval < interval and not new_out:
            gap_flag = None if gap_flag is not None and now > gap_flag["t_alert"] + cfg.gap_alert_min else gap_flag
            continue
        last_eval, new_out = now, False
        stopped = _g(r, "stopped", 0.0) >= 0.5
        base = dict(vid=r.vid, ch=r.ch, kind=kind, t_meas=r.t_min, t_alert=now, T=round(r.T, 1), rapid=rapid,
                    product_risk=bool(r.T > p_hi + cfg.product_margin_c or r.T < p_lo - cfg.product_margin_c))
        # ---- 판정 엔진: E9(평탄)·E5(설정 오류) ----
        if not e9_done and r.t_min >= cfg.e9_window_min and _g(r, "sd60", 9) < cfg.e9_sd_c \
                and _g(r, "stop_frac60", 0) > 0.05:
            e9_done = True
            ev.append(dict(base, level="E9 검토 필요(리포트)", type="E9"))
        if not e5_done:
            # E5a 범위 설정 오류(30분): 안정적으로 제어되는데 운영 온도대가 범위와 아예 다름(실데이터 mode_mismatch·no_cooling)
            fast = (cfg.e5_fast_min is not None and r.t_min >= cfg.e5_fast_min
                    and _g(r, "out_frac30", 0) >= cfg.e5_out_frac and _g(r, "sd30", 9) <= cfg.e5_sd_c
                    and abs(_g(r, "s30", 9)) <= cfg.e5_slope_c and band_mismatch(_g(r, "med30"), kind))
            # E5b 한계 근접 운영(60분): 거의 전부 이탈인데 평평함(설정온도가 범위보다 높거나 한계에 붙음)
            slow = (r.t_min >= cfg.e5_window_min and _g(r, "out_frac60", 0) >= cfg.e5_out_frac
                    and _g(r, "sd60", 9) <= cfg.e5_sd_c and abs(_g(r, "s60", 9)) <= cfg.e5_slope_c)
            held = cfg.e5_block_hold_min is not None and _g(r, "ok_hold", 0.0) >= cfg.e5_block_hold_min
            warmed = cfg.e5_block_rise_c is not None and _g(r, "rise_from_min", 0.0) > cfg.e5_block_rise_c
            if (fast or slow) and (held or warmed):
                # 이번 운행에서 범위를 유지하던 채널이 다른 온도대·한계 위에 정착: 설정 오류가 아니라 냉각 이상 의심.
                # E5를 보내지 않고(억제도 안 함) 보통 감시를 이어 간다. 한 번만 리포트로 남긴다
                e5_done = True
                ev.append(dict(base, level="E5 보류(리포트)", type="E5",
                               why="운행 중 범위 유지 이력 → 냉각 이상 의심" if held else "운행 최저점에서 크게 상승 → 냉각 이상 의심",
                               ok_hold=round(float(_g(r, "ok_hold", 0.0)), 1),
                               rise_from_min=round(float(_g(r, "rise_from_min", 0.0)), 1)))
            elif fast or slow:
                e5_done = suppressed = True; e5_T = r.T
                ev.append(dict(base, level="E5 설정 오류", type="E5", priority=PRIORITY["E5"],
                               sub="E5a 범위 설정 오류" if fast else "E5b 한계 근접 운영",
                               message="설정(범위·설정온도) 확인, 맞다면 냉각기 점검"))   # 온도만으로는 그 시점에 냉각 이상과 완전히 못 가른다
        if suppressed:
            # E5 뒤 억제는 '그 상태가 이어지는 동안'만: 온도가 E5 때보다 e5_release_c 넘게 움직이거나 범위로 돌아오면 해제
            # (실데이터에서 E5 뒤 실제 상승이 묻히는 경우가 있었다, docs/결과/실데이터_엔진_2026-11-24.md)
            moved = cfg.e5_release_c is not None and abs(r.T - e5_T) > cfg.e5_release_c
            back = not r.out and r.lower + h < r.T < r.upper - h
            if not (moved or back):
                continue
            suppressed = False
            ev.append(dict(base, level="E5 억제 해제(리포트)", why="온도 변화" if moved else "범위 복귀"))
        p = 1.0 if confirmed else r.p
        base["p"] = round(float(p), 3)
        if state == "정상":
            if p >= cfg.theta1:
                rule = infer_cause(r)
                if rapid and stopped:
                    rule = "정차 중 열유입"
                if not cfg.gps and rule == "제상":                       # 정차를 모르면 문 개방과 제상을 못 가른다
                    rule = FAST_RISE
                learned = getattr(r, "cause_pred", None)               # 학습형 원인 모델 결과(있으면 우선)
                cause = learned if isinstance(learned, str) else rule
                scen = rank_scenarios(cause, history)
                state, low = "1차", 0
                # 알림을 실제로 보낼지(경보 관리)
                stop_id = round(r.t_min - _g(r, "stop_elapsed", 0.0), 2) if stopped else None
                why = None
                if gap_flag is not None and r.out:
                    why = "E7 공백 직후(공백 경보에 표시)"
                elif stopped and cause in STOP_CAUSES:
                    if cfg.stop_alert == "report" or (cfg.stop_alert == "once" and stop_id in alerted_stops):
                        why = "E1 정차 중 상승"
                elif not stopped and cause == "제상":
                    why = "E6 제상 추정"
                elif cause == FAST_RISE:
                    why = "E1/E6 급상승(GPS 없음)"
                elif getattr(r, "status", "운행중") == "휴식중":
                    why = "휴식 중(관리자 기준만)"            # 반영요청 C 1.2: 휴식 중 이탈은 기사 안내 없이 2차만
                if why is None and trk.on is not None and trk.on == alerted_event:
                    why = "같은 사건 재진입"
                # 출발 직후 예냉 구간: 기사에게 '예냉 확인' 1회만, 이후 이 구간 이탈은 묶음(관리자 판정은 그대로)
                pre = cfg.precool_min.get(kind) if cfg.precool_min else None
                if why is None and pre is not None and r.t_min < pre and r.T > r.upper:
                    if cfg.precool_driver == "report":
                        why = "예냉 구간(리포트, 못 들어오면 관리자 2차)"
                    elif precool_sent:
                        why = "예냉 구간(안내 1회 후 묶음)"
                    else:
                        precool_sent = True; cause = "예냉 확인(출발 직후)"; scen = rank_scenarios("예냉 부족", history)
                # 경계 진동: 한계를 조금(chatter_c 미만)만 넘고 오르지 않는 이탈은 리포트로
                chat = cfg.chatter_c.get(kind) if cfg.chatter_c else None
                if why is None and chat is not None and ev_peak < chat and _g(r, "s5", 0.0) <= 0:
                    why = "경계 진동(폭 작음·상승 없음)"
                if why is None:
                    ppv = (n_true + 1) / (n_true + n_false + 2)
                    p_acc = 0.0 if consec_false >= cfg.ignore_after_false else min(cfg.accept_cap,
                                                                                    cfg.accept_a + cfg.accept_b * ppv)
                    accepted = bool(rng.random() < p_acc)
                    interval = cfg.interval_normal_min if accepted else cfg.interval_short_min
                    if stop_id is not None:
                        alerted_stops.add(stop_id)
                    alerted_event = trk.on
                    pend.append(r.t_min)
                    ev.append(dict(base, level="1차(기사)", cause=cause, cause_rule=rule, scenarios=scen[:3],
                                   accepted=accepted, p_accept=round(p_acc, 2)))
                else:
                    key = (why, stop_id if why.startswith("E1") else round(r.t_min))
                    if key not in reported_stops:
                        reported_stops.add(key)
                        ev.append(dict(base, level="1차(리포트)", why=why, cause=cause, cause_rule=rule))
            gap_flag = None
            continue
        gap_flag = None
        # 1차 또는 2차 상태: 복귀(히스테리시스)
        if p < cfg.theta1 and not r.out and r.T < r.upper - h and r.T > r.lower + h:
            low += 1
            if low >= cfg.recover_evals:
                if scen:
                    history.record(cause, scen[0], success=(state == "1차"))
                ev.append(dict(base, level="복귀", cause=cause))
                state, interval, low = "정상", cfg.interval_normal_min, 0
            continue
        low = 0
        # 2차 상태에서 앞 사건이 끝나고(merge_gap 넘게 범위 안) 새 이탈 사건이 시작되면 2차 조건을 다시 본다.
        # 복귀(히스테리시스)를 못 한 채 한계 근처에 머물던 채널의 다음 장기 이탈이 통지 없이 지나가던 문제(실데이터) 대응.
        # 2차가 이탈 전(E3 사전)에 나갔으면 그 뒤 처음 시작한 사건은 같은 사건으로 본다
        if state == "2차" and second_on == "pending" and trk.on is not None:
            second_on = trk.on
        renotify = (state == "2차" and cfg.renotify_new_event and trk.on is not None
                    and second_on != "pending" and trk.on != second_on)
        if state == "1차" or renotify:
            already = trk.elapsed(r.t_min)
            pred = predicted_excursion_min(r, already, past=trk.closed)
            phys = (cfg.gps and not stopped and _g(r, "tinf_margin", 9) < -0.5 and _g(r, "margin_up", 9) < 2
                    and np.isfinite(_g(r, "tau_hat")))                 # 냉각이 한계 아래로 못 내림(조사 A 3.1 ①). GPS 없으면 끔
            if has_p2:                                                   # 968: 2차 임계(확률)
                second = r.p2 >= cfg.theta2
            else:                                                        # 2차 확률 모델이 없을 때의 예전 규칙
                long_enough = confirmed and already >= cfg.min_out_before_2nd_min
                second = (long_enough or drifting(r)) and pred >= cfg.allowed_min[kind]
            is_low = confirmed and r.T < r.lower
            if second or phys or is_low:
                state = "2차"
                second_on = trk.on if trk.on is not None else "pending"
                if has_p2 and durations is not None:                     # 2차 판단과 같은 기준의 예측 이탈 시간
                    pred = durations.predict(kind, already) or pred
                rule2 = infer_cause(r)
                rule2 = FAST_RISE if not cfg.gps and rule2 == "제상" else rule2
                learned2 = getattr(r, "cause_pred", None)
                cause2 = learned2 if isinstance(learned2, str) else rule2
                if is_low:
                    typ = "E8"
                elif cause2 == "예냉 부족" and r.t_min < 30:
                    typ = "E4"
                elif not r.out:
                    typ = "E3(사전)"
                elif trk.on is not None and _g(r, "stop_frac15", 0) > 0 and cause2 in STOP_CAUSES:
                    typ = "E2"
                else:
                    typ = "E3"
                tp_now = _g(r, "tp_hat", r.T)
                rng_loss = loss_scenarios(kind, item, tp_now, r.T, max(pred - already, 0), cfg, _g(r, "dist_km", 0.0),
                                          initial_product_temp(r.lower, r.upper))
                ev.append(dict(base, level="2차(관리자)", type=typ, renotify=bool(renotify), priority=PRIORITY[typ], cause=cause2,
                               cause_first=cause, cause_rule=rule2, by_phys=bool(phys and not second),
                               p2=round(float(r.p2), 3) if has_p2 else None, pred_min=round(pred, 1),
                               loss=rng_loss["기본"], loss_range={k: v["loss_krw"] for k, v in rng_loss.items()}))
    return ev


def run(F, cfg, seed=0, durations=None):
    """F: 특징과 확률 p(·p2)가 붙은 전체 기록. durations: loss.DurationTable(없으면 규칙식 예측 이탈 시간).
    반환: (알림·리포트 목록, 시나리오 이력)."""
    from coldeye.engine.cause import ScenarioHistory
    rng = np.random.default_rng(seed); hist = ScenarioHistory(); alerts = []
    order = ["arrival_min", "idx"] if "idx" in F else ["arrival_min", "t_min"]    # 재전송은 링커 index 순서
    for _, g in F.sort_values(order).groupby(["vid", "ch"], sort=False):
        alerts += run_channel(g, cfg, hist, rng, durations)
    return alerts, hist
