"""현행 규칙(비교 기준)과 사건 단위 평가."""
import numpy as np
import pandas as pd

from coldeye.core.excursion import segments


def current_rule(d, cfg, per="vehicle", late_alert=True):
    """현행 콜드아이 규칙: 이탈 기록이 서버에 도착하면 즉시 알림, 이후 재알림 제한.
    per='vehicle': 같은 차량 20분(회신), per='channel': 같은 채널 10분(책자 p.34).
    late_alert: 끊겼다가 한꺼번에 늦게 도착한 기록에도 알림이 나가는지. 회사 자료에 없어 두 경우를 다 본다.
    센서 이상값(-300℃ 미만·100℃ 초과)은 out이 아니므로 알림 대상이 아니다(회사 정의: '이상'은 별도 관리)."""
    obs = d[d.arrival_min.notna() & d.out]
    if not late_alert:
        obs = obs[obs.arrival_min <= obs.t_min + 0.5]
    obs = obs.sort_values("arrival_min")
    key = ["vid"] if per == "vehicle" else ["vid", "ch"]
    gap = cfg.realert_vehicle_min if per == "vehicle" else cfg.realert_channel_min
    rows = []
    for k, g in obs.groupby(key):
        last = -1e9
        for t_alert, t_meas, ch in zip(g.arrival_min.values, g.t_min.values, g.ch.values):
            if t_alert - last >= gap:
                rows.append((g.vid.iat[0], ch, t_meas, t_alert)); last = t_alert
    return pd.DataFrame(rows, columns=["vid", "ch", "t_meas", "t_alert"])


def events(d, cfg):
    """실제 온도(결측 포함 전체, 시뮬레이터면 T_true)에서 이탈 사건을 만든다(정의는 excursion.segments).
    '대응 필요(중대)' 정의는 cfg.act_def로 고른다. 두 정의를 모두 열로 남긴다.
      act_v1: 이탈 시작부터 허용 시간(냉장 20·냉동 30분, 팀 가정)을 넘김 또는 하한 이탈 (예전)
      act_v2: 종합 조사 8.3절의 중대 사건 (반영요청 B 1번)
        - 하한 아래로 떨어짐(E8)
        - 정차 중 시작한 이탈: 주행을 다시 시작한 뒤 냉장 30분·냉동 60분 안에 범위로 돌아오지 않음(E1 → E2)
        - 주행 중 시작한 이탈: 10분 넘게 이어짐, 또는 한계를 2℃ 넘게 벗어남
          (2℃ 기준을 정차 중 문 개방 상승에 쓰면 모든 하역이 중대가 되므로 주행 중 이탈에만 쓴다 — 팀 해석)
        - 누적 열노출: 가상 제품온도 기준 유통기한 초과 소모가 사건 동안(종료 후 60분까지) 5% 이상 늘거나,
          냉동 가상 제품온도가 -10℃를 넘음(부분 손실 시작, product.py)
    loss_true: 기본 시나리오의 실제 손실액(가상 제품온도 기준) — 2차 통지의 손실 추정을 채점할 때 쓴다."""
    from coldeye.loss.product import hours_above, initial_product_temp, loss_fraction, tphc_threshold
    Tcol = "T_true" if "T_true" in d else "T"
    ocol = "out_true" if "out_true" in d else "out"
    tcol = "t_true" if "t_true" in d else "t_min"
    scol = "stopped_true" if "stopped_true" in d else "stopped"
    # 가상 제품온도: 시뮬레이터는 실제 공기온도로 만든 값(Tp_true), 실데이터는 관측 온도로 만든 추정값(Tp_est)
    pcol, fcol = ("Tp_true", "dF_true") if "Tp_true" in d else ("Tp_est", "dF_est")
    rows = []
    for (vid, ch), g in d.sort_values(tcol).groupby(["vid", "ch"]):
        t = g[tcol].values; T = g[Tcol].values
        st = g[scol].values.astype(bool) if scol in g else np.zeros(len(g), bool)   # 실데이터: 정차 정보 없음
        kind = g.kind.iat[0]; lower, upper = g.lower.iat[0], g.upper.iat[0]
        has_p = pcol in g
        if has_p:
            Tp = g[pcol].values; dF = g[fcol].values
            h5 = hours_above(t, Tp, tphc_threshold(initial_product_temp(g.lower.iat[0], g.upper.iat[0])))
        causes = g.cause.values if "cause" in g else np.full(len(g), "", object)
        # 끝 잘림(실데이터): 마지막 유효 기록까지 이어진 사건인데 운행시간이 그보다 10분 넘게 남음 = 결말 모름
        cut_end = bool("dur_min" in g and g.dur_min.iat[0] - t[-1] > 10)
        for a, b in segments(t, g[ocol].values, cfg.merge_gap_min, getattr(cfg, "bridge_gaps", False)):
            on, off = t[a], t[b]
            censored = cut_end and b == len(t) - 1
            win = causes[(t >= on - 10) & (t <= on + 2)]
            win = [c for c in win if c]
            low = bool((T[a:b + 1] < lower).any())
            dt0 = t[1] - t[0] if len(t) > 1 else 1.0                     # 기록이 하나뿐인 채널(실데이터에 있음)
            stop_start = bool(st[max(a - int(2 / max(dt0, 1e-9)), 0):a + 1].any())
            mv = np.flatnonzero(~st[a:b + 1])
            resume = t[a + mv[0]] if len(mv) else None
            exceed = float(np.max(np.maximum(T[a:b + 1] - upper, lower - T[a:b + 1])))
            dur = off - on
            act_v1 = bool(dur > cfg.allowed_min[kind] or low)
            if stop_start:
                timing = resume is not None and off - resume > cfg.grace_resume_min[kind]
            else:
                timing = dur > cfg.moving_excursion_min or exceed > cfg.exceed_c
            expo, dF_inc, tp_max, loss_true = False, np.nan, np.nan, np.nan
            if has_p:
                j = min(np.searchsorted(t, off + 60, side="right"), len(t)) - 1
                dF_inc = float(dF[j] - (dF[a - 1] if a else 0.0)); tp_max = float(Tp[a:j + 1].max())
                h_inc = float(h5[j] - (h5[a - 1] if a else 0.0))
                expo = (dF_inc >= cfg.product_dF_act) if kind == "chilled" else (tp_max > cfg.frozen_product_act_c)
                frac, _ = loss_fraction(kind, dF_inc, tp_max, h_inc, cfg.loss_scenarios["기본"][1])   # 실제 τ 기준
                loss_true = frac * cfg.unit_value_krw[kind]
            act_v2 = bool(low or timing or expo)
            reason = ("하한" if low else "") or ("회복 실패" if timing and stop_start else "") or                      ("주행 중 장기·대폭" if timing else "") or ("제품 노출" if expo else "")
            # v3: 온도만(정차 정보 없이). 시작부터 유예 시간 넘게 미복귀, 하한을 low_act_c 넘게 벗어남, 제품 노출
            below = np.flatnonzero(T[a:b + 1] < lower - cfg.low_act_c)
            low3 = bool(len(below) and t[a + below[-1]] - t[a + below[0]] >= cfg.low_act_min)
            long3 = dur > cfg.grace_resume_min[kind]
            act_v3 = bool(low3 or long3 or expo)
            reason3 = ("하한" if low3 else "") or ("장기 미복귀" if long3 else "") or ("제품 노출" if expo else "")
            act = {"v1": act_v1, "v2": act_v2, "v3": act_v3}[cfg.act_def]
            rows.append(dict(vid=vid, ch=ch, kind=kind, on=on, off=off, dur=dur,
                             cause=max(set(win), key=win.count) if win else "unknown", low=low,
                             stop_start=stop_start, resume=resume, exceed=exceed, dF_inc=dF_inc, tp_max=tp_max,
                             loss_true=loss_true, act_v1=act_v1, act_v2=act_v2, act_v3=act_v3, censored=censored,
                             act_reason=reason3 if cfg.act_def == "v3" else reason, act=act))
    return pd.DataFrame(rows)


def in_work_hours(al, d):
    """앱 v2.1.4(2026-08-02)부터 알림은 등록 업무시간에만 나간다(반영요청 C 1.5). 업무시간 안 알림만 남긴다."""
    if not len(al) or "work_reg_min" not in d:
        return al
    end = d.groupby("vid").work_reg_min.first()
    return al[al.t_alert.values <= end.reindex(al.vid.values).values]


def release_count(d):
    """현행 토스트의 '해제'(범위로 돌아오는 순간) 건수: 서버 도착 순서로 이탈 → 정상이 바뀐 횟수."""
    n = 0
    for _, g in d[d.arrival_min.notna()].sort_values("arrival_min").groupby(["vid", "ch"]):
        o = g.out.values.astype(int); n += int(np.sum(np.diff(o) == -1))
    return n


def assign_alerts(ev, al, before=30.0, same_channel=True):
    """알림 하나를 사건 하나에만 대응시킨다. 반환: 알림마다 사건 번호(ev의 위치, 없으면 -1).
    - 알림 시각이 어떤 사건 [시작, 종료 + 1분] 안이면 그 사건(겹치면 가장 늦게 시작한 사건)
    - 아니면 알림 뒤에 처음 시작하는 사건이 before분 안에 시작할 때만 그 사건('미리 알림')
    이렇게 하면 앞 사건 때문에 울린 알림이 뒤 사건의 '미리 알림'으로 중복해서 세어지지 않는다."""
    res = np.full(len(al), -1)
    if not len(al) or not len(ev): return res
    cols = ["vid", "ch"] if same_channel else ["vid"]
    evr = ev.reset_index(drop=True)
    groups = {tuple(np.atleast_1d(k)): (g.index.values, g.on.values, g.off.values) for k, g in evr.groupby(cols)}
    t_al = al.t_alert.values
    keys = list(zip(*(al[c].values for c in cols)))
    for i, (k, a) in enumerate(zip(keys, t_al)):
        g = groups.get(tuple(k))
        if g is None: continue
        ix, on, off = g
        inside = (on <= a) & (a <= off + 1)
        if inside.any():
            res[i] = ix[inside][np.argmax(on[inside])]
            continue
        nxt = on > a
        if nxt.any():
            j = np.argmin(np.where(nxt, on, np.inf))
            if on[j] - a <= before:
                res[i] = ix[j]
    return res


def first_alert(ev, al, before=30.0, same_channel=True):
    """사건마다 (대응된 첫 알림 시각 - 사건 시작)(분). 알림이 없으면 NaN, 음수면 이탈 전에 알림.
    ev는 전체 사건이어야 한다(일부만 넘기면 다른 사건의 알림이 잘못 대응될 수 있다)."""
    res = np.full(len(ev), np.nan)
    asg = assign_alerts(ev, al, before, same_channel)
    on = ev.on.values
    for j, a in zip(asg, al.t_alert.values):
        if j >= 0 and not (a - on[j] >= res[j]):
            res[j] = a - on[j]
    return res


def summarize(name, ev, al, hours, before=30.0, same_channel=True):
    """모든 방식을 같은 규칙(같은 before)으로 센다. ev는 전체 사건."""
    lead = first_alert(ev, al, before, same_channel)
    act = ev.act.values
    asg = assign_alerts(ev, al, before, same_channel)
    la, lt = lead[act], lead[~act]
    return dict(방식=name, 알림_10시간당_대당=round(len(al) / hours * 10, 2),
                대응필요_포착=f"{np.isfinite(la).mean():.0%}",
                포착_지연_중앙값_분=round(float(np.nanmedian(la)), 1) if np.isfinite(la).any() else None,
                이탈전_포착=f"{(la < 0).mean():.0%}",
                일시상승에_알림=f"{np.isfinite(lt).mean():.0%}",
                사건없는_알림=f"{(asg < 0).mean():.0%}" if len(al) else "-")


def alert_truth(al, ev, before=30.0):
    """알림마다 대응된 사건의 원인 정답(assign_alerts와 같은 규칙, 같은 채널). 대응된 사건이 없으면 None."""
    asg = assign_alerts(ev, al, before, same_channel=True)
    cause = ev.cause.values
    return [cause[j] if j >= 0 else None for j in asg]


def act_labels(F, ev, horizon_min):
    """2차 확률 모델 정답: 기록이 '대응 필요' 사건의 [시작 - 지평, 종료] 안이면 1, 아니면 0."""
    y = np.zeros(len(F), int)
    pos = {k: (np.flatnonzero((F.vid.values == k[0]) & (F.ch.values == k[1])))
           for k in ev.loc[ev.act, ["vid", "ch"]].drop_duplicates().itertuples(index=False, name=None)}
    t = F.t_min.values
    for e in ev[ev.act].itertuples():
        ix = pos[(e.vid, e.ch)]
        y[ix[(t[ix] >= e.on - horizon_min) & (t[ix] <= e.off)]] = 1
    return y
