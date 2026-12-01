"""전체 흐름 실행: 시뮬레이터 → 특징(GPS 정차 검출) → 단계별 확률 모델(보정) → 968 상태기계 + 경보 관리 → 현행 규칙과 비교.

평가는 두 갈래다(조사 A 0·3.3절).
  - 탐지 성능(재현율·선행시간·원인 정확도): 사건을 늘린 시나리오(enriched)로 잰다.
  - 알림 수·관제 부담: 근거 있는 기저율 시나리오(real)로 다시 돌려 잰다.
데이터: 학습(enriched) → 검증(enriched, 확률 보정·1차 임계 선택) → 시험(enriched) / 실기저율(real).

예) python -m coldeye.sim.demo
    python -m coldeye.sim.demo --sweep               # 2차 임계값 리포트, 정차 안내 정책 비교
    python -m coldeye.sim.demo --act-def v1          # 예전 '대응 필요' 정의로 학습·평가
    python -m coldeye.sim.demo --weather 2026-08-01  # 지역 좌표별 Open-Meteo 실제 외기
"""
import argparse
import sys

import numpy as np
import pandas as pd

from coldeye.engine.cause import AMBIGUOUS, SIM_TO_CAUSE, cause_accuracy, coarse
from coldeye.config import Config
from coldeye.core.evaluate import (act_labels, alert_truth, assign_alerts, current_rule, events, in_work_hours, release_count,
                       summarize)
from coldeye.core.features import BASE
from coldeye.engine.model import brier, ece, pr_auc, pr_auc_at_prevalence, precision_at_prevalence, roc_auc
from coldeye.engine.monitor import run
from coldeye.engine.pipeline import score, sim_data, train_on_sim
from coldeye.engine.report import side_by_side
from coldeye.sim.sim import REGIONS


def _report_cause(label, al, ev, learned, before=30.0):
    """알림 시점 원인 정확도: 규칙 vs 학습형. 정차와 겹친 제상(모호)은 채점에서 뺀다."""
    if not len(al): return
    truth = pd.Series(alert_truth(al, ev, before), index=al.index)
    tc_all = truth.map(lambda x: SIM_TO_CAUSE.get(x, "외기·기타") if x is not None else None)
    amb = tc_all == AMBIGUOUS; hit = truth.notna() & ~amb
    if not hit.any(): return
    tc = tc_all[hit]
    _, rule_c, rule_rec = cause_accuracy(tc.map(coarse), al.cause_rule[hit])
    line = f"[원인 정확도: {label}, 실제 이탈과 이어진 {hit.sum()}건(모호 {amb.sum()}건 제외)] 규칙 {rule_c:.0%}"
    if learned:
        _, crs, rec = cause_accuracy(tc.map(coarse), al.cause[hit].map(coarse))
        fine2, _, _ = cause_accuracy(tc, al.cause[hit])
        print(line + f" → 학습형 {crs:.0%} (문 개방/시동 끔 구분까지 {fine2:.0%})")
        print("  원인별 재현율(규칙 → 학습형):", {k: f"{rule_rec.get(k, 0):.0%} → {rec[k]:.0%}"
                                          for k in sorted(rec, key=lambda k: -(tc.map(coarse) == k).sum())})
    else:
        print(line)


def _levels(A):
    keys = ("drv", "mgr", "rep", "e5", "e7", "e9", "late")
    if not len(A):
        return {k: A for k in keys}
    lv = A.level
    return dict(drv=A[lv == "1차(기사)"], mgr=A[lv == "2차(관리자)"], rep=A[lv == "1차(리포트)"],
                e5=A[lv == "E5 설정 오류"], e7=A[lv == "E7 공백"], e9=A[lv.str.startswith("E9")],
                late=A[lv == "지난 이탈(늦은 도착)"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-val", type=int, default=75)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--n-real", type=int, default=150)
    ap.add_argument("--weather", default=None, help="YYYY-MM-DD: 지역 좌표별 Open-Meteo 과거 기온")
    ap.add_argument("--season", action="store_true", help="차량마다 최근 12개월(매월 15일) 중 하루, 지역별 Open-Meteo 기온")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--theta1", type=float, default=None, help="1차 임계값. 없으면 검증 데이터에서 알림 예산으로 고른다")
    ap.add_argument("--theta2", type=float, default=None, help="2차 임계값(중대 사건 확률, 기본은 config)")
    ap.add_argument("--model", default="auto", choices=["auto", "gb", "lr"])
    ap.add_argument("--cause", default="learned", choices=["learned", "rule"])
    ap.add_argument("--act-def", default=None, choices=["v1", "v2"], help="'대응 필요' 정의(기본 config: v2)")
    ap.add_argument("--stop-alert", default=None, choices=["once", "report", "all"], help="정차 중 1차 안내 정책")
    ap.add_argument("--fig", default=None, help="원인별 온도 패턴 그림 저장 경로(.png)")
    ap.add_argument("--sweep", action="store_true", help="2차 임계값 리포트와 정차 안내 정책 비교")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = Config()
    for k in ("theta2", "act_def", "stop_alert"):
        if getattr(a, k) is not None:
            setattr(cfg, k, getattr(a, k))

    amb, dates = None, None
    if a.weather or a.season:
        from coldeye.core.sources import openmeteo_hourly
        dates = [a.weather] if a.weather else \
            [f"{y}-{m:02d}-15" for y, m in [(2025, 11), (2025, 12)] + [(2026, k) for k in range(1, 11)]]
        amb = {(dt, reg): openmeteo_hourly(dt, la, lo) for dt in dates for reg, (la, lo, _) in REGIONS.items()}
        print("[외기] Open-Meteo 지역별 하루 평균(첫 날짜):",
              {reg: round(float(np.mean([amb[(dates[0], reg)](h) for h in range(24)])), 1) for reg in REGIONS})
    d_tr, F_tr = sim_data(a.n_train, a.seed, cfg, "enriched", dates, amb)
    d_va, F_va = sim_data(a.n_val, a.seed + 50, cfg, "enriched", dates, amb)
    d_te, F_te = sim_data(a.n_test, a.seed + 100, cfg, "enriched", dates, amb)
    d_re, F_re = sim_data(a.n_real, a.seed + 200, cfg, "real", dates, amb)
    hours = lambda d: d.groupby("vid").t_true.max().sum() / 60
    for name, d in (("시험(사건 늘림)", d_te), ("실기저율", d_re)):
        print(f"[데이터] {name} {d.vid.nunique()}대({d.groupby(['vid','ch']).ngroups}채널), 운행 길이 중앙값 "
              f"{d.groupby('vid').t_true.max().median() / 60:.1f}h, 이탈 기록 {d.out.mean():.1%}, 미수신 "
              f"{d.arrival_min.isna().mean():.1%}, 재전송 {d.backfill.mean():.1%}, 고객군 {d.groupby('group').vid.nunique().to_dict()}")
    # GPS 정차 검출 정확도(반영요청 C 1.1)
    o = F_te[F_te.ch == F_te.groupby("vid").ch.transform("min")]
    st, tr_ = o.stopped.astype(bool).values, o.stopped_true.astype(bool).values
    print(f"[GPS 정차 검출] 반경 50m·2분: 진짜 정차 재현율 {(st & tr_).sum() / max(tr_.sum(), 1):.1%}, "
          f"검출 정차 중 오검출 {(st & ~tr_).sum() / max(st.sum(), 1):.1%}")

    # ---- 학습: 1차·2차 확률(보정), 원인, 1차 임계(검증 데이터의 알림 예산) ----
    choose = a.theta1 is None
    if not choose:
        cfg.theta1 = a.theta1
    B = train_on_sim(cfg, seed=a.seed, model=a.model, cause=a.cause == "learned",
                     data=(d_tr, F_tr, d_va, F_va), choose_theta1=choose)
    m = B["m"]
    te = F_te[~F_te.out]
    p0, p1, p2 = m.predict(te)
    print(f"[확률 모델: {m.kind}] {cfg.horizon_min:.0f}분 안 이탈 시작 예측, 시험 정답 비율 {te.y.mean():.1%}")
    for name, p in (("기본(온도만)", p0), ("+1차 보정(주행 상황·외기·채널 편차)", p1), ("+2차 보정(차량 냉각 특성·계절)", p2)):
        print(f"  {name:34s} PR-AUC {pr_auc(te.y.values, p):.3f}  ROC-AUC {roc_auc(te.y.values, p):.3f}")
    if m.kind == "gb":
        from coldeye.core.features import CORR1, CORR2, CTX2
        from coldeye.engine.model import _GB
        tr = F_tr[~F_tr.out]; cols = list(dict.fromkeys(BASE + CORR1 + CTX2 + CORR2))
        flat = _GB().fit(tr[cols].values, tr.y.values).decision(te[cols].values)
        print(f"  {'(참고) 모든 특징을 한 모델에':34s} PR-AUC {pr_auc(te.y.values, flat):.3f}")
    for F in (F_te, F_re):
        score(F, B)
    ev, ev_re = events(d_te, cfg), events(d_re, cfg)
    te = F_te[~F_te.out]
    y2 = act_labels(F_te, ev, cfg.horizon_min)
    print(f"[확률 보정(검증 차량, isotonic)] 1차: Brier {brier(te.y, te.p_raw):.4f} → {brier(te.y, te.p):.4f}, "
          f"ECE {ece(te.y, te.p_raw):.3f} → {ece(te.y, te.p):.3f} | 2차(중대 사건) PR-AUC {pr_auc(y2, F_te.p2.values):.3f}, "
          f"ECE {ece(y2, F_te.p2_raw):.3f} → {ece(y2, F_te.p2):.3f}")
    if B["theta_table"] is not None:
        print(f"[1차 임계 선택] 검증 데이터, 기사 안내 예산 {cfg.alert_budget_10h:.0f}건/차량·10h 안 재현율 최대 → θ1 = "
              f"{cfg.theta1} (오경보 1건 비용 = 미탐 1건의 {cfg.theta1 / (1 - cfg.theta1):.1f}배라는 가정과 같다)")
        print(B["theta_table"].drop(columns=["θ1"]).to_string(index=False))
    yy, pp = te.y.values, te.p.values; pi0 = yy.mean(); pi_re = F_re[~F_re.out].y.mean()
    tpr = ((pp >= cfg.theta1) & (yy == 1)).sum() / max(yy.sum(), 1)
    fpr = ((pp >= cfg.theta1) & (yy == 0)).sum() / max((1 - yy).sum(), 1)
    print(f"[기저율 민감도, 기록 단위 1차 확률 ≥ {cfg.theta1}] TPR {tpr:.2f}, FPR {fpr:.3f}; "
          + ", ".join(f"π={pi:.3f}: 정밀도 {precision_at_prevalence(tpr, fpr, pi):.2f}·PR-AUC {pr_auc_at_prevalence(yy, pp, pi):.3f}"
                      for pi in (pi0 / 2, pi0, pi0 * 2, pi_re)) + " (마지막이 실기저율)")

    # ---- 사건 정의 ----
    print(f"[사건] 시험 {len(ev)}건: 중대 v2(종합 조사 8.3) {ev.act_v2.sum()}건, 예전 v1(시작부터 허용 시간) "
          f"{ev.act_v1.sum()}건 → 이번 평가는 {cfg.act_def}")
    print("  v2 중대 사유:", ev[ev.act_v2].act_reason.value_counts().to_dict(),
          "| 원인:", ev[ev.act].cause.value_counts().to_dict())

    # ---- 시험(사건 늘림): 탐지 성능 ----
    b = cfg.eval_before_min
    alerts, hist = run(F_te, cfg, seed=a.seed, durations=B["dt"])
    A = pd.DataFrame(alerts); L = _levels(A); drv, mgr = L["drv"], L["mgr"]
    h_te = hours(d_te)
    cur_v = current_rule(d_te, cfg, "vehicle")
    print(f"[탐지 성능: 시험(사건 늘림), 중대 사건 {ev.act.sum()}건, θ1 {cfg.theta1}, θ2 {cfg.theta2}, 정차 안내 '{cfg.stop_alert}']")
    rows = [summarize("현행: 즉시 + 차량 20분", ev, cur_v, h_te, b, same_channel=False),
            summarize("현행: 즉시 + 채널 10분", ev, current_rule(d_te, cfg, "channel"), h_te, b),
            summarize("현행: 차량 20분, 늦은 기록 알림 없음", ev, current_rule(d_te, cfg, "vehicle", late_alert=False),
                      h_te, b, same_channel=False),
            summarize("현행: 차량 20분, 근무시간만(v2.1.4)", ev, in_work_hours(cur_v, d_te), h_te, b, same_channel=False),
            summarize("968 흐름: 2차(관리자)", ev, mgr, h_te, b),
            summarize("968 흐름: 2차, 근무시간만", ev, in_work_hours(mgr, d_te), h_te, b),
            summarize("엔진 관리자 경보 전체(2차+E5)", ev, pd.concat([mgr, L["e5"]]), h_te, b),
            summarize("968 흐름: 1차(기사)", ev, drv, h_te, b)]
    print(pd.DataFrame(rows).to_string(index=False))
    ev1 = ev.assign(act=ev.act_v1)
    print("  (같은 알림을 예전 v1 정의로 채점) " + "; ".join(
        f"{r['방식']}: 포착 {r['대응필요_포착']}·지연 {r['포착_지연_중앙값_분']}분" for r in
        (summarize("현행 차량 20분", ev1, cur_v, h_te, b, same_channel=False), summarize("968 2차", ev1, mgr, h_te, b))))
    wh = d_te.groupby("vid").work_reg_min.first()
    out_wh = ev[ev.act & (ev.on.values > wh.reindex(ev.vid).values)]
    print(f"  근무시간 밖에서 시작한 중대 사건 {len(out_wh)}건(근무시간 알림이면 알림 없음) | 현행 토스트 해제 {release_count(d_te)}건")
    if len(mgr):
        print("  2차 유형:", mgr.type.value_counts().to_dict(), "| 물리 추정(냉각 부족)으로만 올라간 것", int(mgr.by_phys.sum()))
    if len(L["rep"]):
        print(f"  1차 리포트(경보 억제) {len(L['rep'])}건: {L['rep'].why.value_counts().to_dict()}")
    if len(L["late"]):
        print(f"  지난 이탈(늦은 도착) {len(L['late'])}건 기록(실시간 알림이 아닌 사후 기록)")
    # 고객군별(반영요청 C 2.3)
    grp = d_te.groupby("vid").group.first()
    rows = []
    for g in grp.unique():
        vids = set(grp[grp == g].index)
        e = ev[ev.vid.isin(vids)]
        if not e.act.any():
            continue
        hh = d_te[d_te.vid.isin(vids)].groupby("vid").t_true.max().sum() / 60
        s = summarize(g, e.reset_index(drop=True), mgr[mgr.vid.isin(vids)], hh, b)
        s["현행 차량20분 알림"] = round(len(cur_v[cur_v.vid.isin(vids)]) / hh * 10, 2); s["중대 사건"] = int(e.act.sum())
        rows.append(s)
    if rows:
        print("[고객군별: 968 2차 vs 현행 차량 20분 알림 수]")
        print(pd.DataFrame(rows).to_string(index=False))

    # ---- 판정 엔진 E5·E7·E9, 운행 상태 ----
    veh = d_te.groupby(["vid", "ch"]).agg(se=("setting_err", "first"), tm=("tamper", "first")).reset_index()
    flagged = lambda X: set(zip(X.vid, X.ch)) if len(X) else set()
    se, tm = set(zip(veh[veh.se].vid, veh[veh.se].ch)), set(zip(veh[veh.tm].vid, veh[veh.tm].ch))
    f5, f9 = flagged(L["e5"]), flagged(L["e9"])
    print(f"[E5 설정 오류·라벨 불일치] 대상 {len(se)}채널 중 판정 {len(se & f5)}, 잘못 판정 {len(f5 - se)}"
          + (f", 판정 시각 중앙값 {L['e5'].t_meas.median():.0f}분" if len(L["e5"]) else "")
          + f"; 그 채널들의 다른 알림 {len(A[A.apply(lambda x: (x.vid, x.ch) in se, axis=1) & A.level.isin(['1차(기사)', '2차(관리자)'])]) if len(A) else 0}건")
    print(f"[E9 평탄(조작 의심)] 대상 {len(tm)}채널 중 표시 {len(tm & f9)}, 잘못 표시 {len(f9 - tm)} (리포트만)")
    if len(L["e7"]):
        print(f"[E7 공백] {len(L['e7'])}건, 공백 길이 중앙값 {L['e7'].gap_min.median():.0f}분, 재전송으로 채워짐 "
              f"{L['e7'].backfilled.mean():.0%}, 공백 직후 이미 이탈 {L['e7'].out_after_gap.mean():.0%}")
    fe = d_te[d_te.forgot_end & (d_te.cause == "parked")].groupby("vid").t_true.min()   # 주차 시작 시각
    if len(fe):
        inpark = lambda X: int(sum(((X.vid == v) & (X.t_alert >= t0)).sum() for v, t0 in fe.items())) if len(X) else 0
        print(f"[운행 종료 누락] {len(fe)}대, 근무 뒤 주차 구간의 알림: 엔진 1차 {inpark(drv)}·2차 {inpark(mgr)}·리포트 "
              f"{inpark(L['rep'])}건, 현행 차량 20분 {inpark(cur_v)}건")

    isfail = (ev.act & (ev.cause == "failure")).values
    if isfail.any():
        asg = assign_alerts(ev, drv, b)
        pre = [(j, t, c) for j, t, c in zip(asg, drv.t_alert.values, drv.cause.values)
               if j >= 0 and isfail[j] and t < ev.on.values[j]]
        hit = {j for j, _, _ in pre}; hit_c = {j for j, _, c in pre if c == "냉동기 이상"}
        a2 = assign_alerts(ev, mgr, b); m_hit = {j for j in a2 if j >= 0 and isfail[j]}
        print(f"[냉동기 이상] 중대 {isfail.sum()}건 중 이탈 전({b:.0f}분 안) 기사 안내 {len(hit)}건, 원인을 '냉동기 이상'으로 안내 "
              f"{len(hit_c)}건, 관리자 통지 {len(m_hit)}건")
    if len(drv):
        print(f"[기사 응답] 수락 {drv.accepted.mean():.0%}, 수락 확률 평균 {drv.p_accept.mean():.2f} "
              f"(안내 정밀도에 연동, 오경보 {cfg.ignore_after_false}번 연속이면 무시)")
    for label, al in (("1차 안내 시점", drv), ("2차 통지 시점(원인 갱신)", mgr)):
        _report_cause(label, al, ev, learned=B["cm"] is not None, before=b)

    # ---- 손실: 2차 통지의 추정 vs 그 사건의 실제 손실 ----
    if len(mgr):
        R = pd.DataFrame(list(mgr.loss_range))
        j = np.array(assign_alerts(ev, mgr, b))
        est = np.array([l["loss_krw"] for l in mgr.loss]); tru = np.where(j >= 0, ev.loss_true.values[np.maximum(j, 0)], np.nan)
        ok = np.isfinite(tru)
        print(f"[손실(가상 제품온도·유통기한)] 2차 통지 {len(mgr)}건, 합계 " + ", ".join(
            f"{c} {R[c].sum() / 1e6:.1f}" for c in R.columns) + "백만 원; 기본 등급 "
              + str(pd.Series([l["grade"] for l in mgr.loss]).value_counts().to_dict()))
        if ok.any():
            print(f"  기본 추정 vs 실제(사건 대응 {ok.sum()}건): 추정 합 {est[ok].sum() / 1e6:.1f}·실제 합 {tru[ok].sum() / 1e6:.1f}"
                  f"백만 원, 손실 유무 일치 {((est[ok] > 0) == (tru[ok] > 0)).mean():.0%}")
        lt = ev.loss_true
        print(f"  시험 전체 실제 손실(기본): 중대 사건 {lt[ev.act].sum() / 1e6:.1f}, 중대 아님 {lt[~ev.act].sum() / 1e6:.1f}백만 원")

    # ---- 위밋 지표와 나란히(반영요청 C 2.2): 같은 이탈률, 다른 사건 ----
    kp = side_by_side(F_te, ev)
    kp["이탈률 대 시간 비율 차(%p)"] = (kp["이탈률(%)"] - kp["이탈 시간 비율(%)"]).round(2)
    print(f"[위밋 지표] 운행별 이탈률(기록 수 기준)과 시간 기준 이탈 비율의 차: 중앙값 "
          f"{kp['이탈률 대 시간 비율 차(%p)'].median():.2f}%p, 절댓값 최대 {kp['이탈률 대 시간 비율 차(%p)'].abs().max():.2f}%p "
          "(정차 중 기록이 더 성기게 들어오는 영향)")
    band = kp[(kp["이탈률(%)"] >= 3) & (kp["이탈률(%)"] <= 8)].sort_values("중대 사건 수")
    if len(band) >= 2:
        show = pd.concat([band.head(2), band.tail(2)]).drop_duplicates("운행")
        print("  이탈률 3~8% 운행 중 중대 사건이 가장 적은/많은 운행:")
        print(show[["운행", "이탈률(%)", "이탈 시간 비율(%)", "이탈 사건 수", "중대 사건 수", "누적 열노출(℃·분)",
                    "최장 이탈(분)"]].to_string(index=False))

    # ---- 실기저율: 알림 수와 관제 부담 ----
    Ar = pd.DataFrame(run(F_re, cfg, seed=a.seed, durations=B["dt"])[0]); Lr = _levels(Ar); h_re = hours(d_re)
    per = lambda X: len(X) / h_re * 10
    cur_rv, cur_rc = current_rule(d_re, cfg, "vehicle"), current_rule(d_re, cfg, "channel")
    mgr_stream = per(Lr["mgr"]) + per(Lr["e5"]) + per(Lr["e7"])
    nmax = lambda x: cfg.operator_alerts_per_h * cfg.operator_util / max(x / 10, 1e-9)
    print(f"[실기저율: 알림 수(차량·10시간당)] 기사 1차 {per(Lr['drv']):.2f}, 관리자 2차 {per(Lr['mgr']):.2f}, "
          f"E5 {per(Lr['e5']):.2f}, E7 {per(Lr['e7']):.2f}, 리포트 {per(Lr['rep']):.2f} | 현행 차량 20분 {per(cur_rv):.2f}, "
          f"채널 10분 {per(cur_rc):.2f}")
    print(f"  관제 1인이 볼 수 있는 차량 수(시간당 {cfg.operator_alerts_per_h:.0f}건 × 이용률 {cfg.operator_util}): "
          f"관리자 경보(2차+E5+E7) {nmax(mgr_stream):.0f}대 | 현행 차량 20분 {nmax(per(cur_rv)):.0f}대, "
          f"채널 10분 {nmax(per(cur_rc)):.0f}대 (시나리오 50/100/200/500대와 비교)")
    if ev_re.act.any():
        s = summarize("2차", ev_re, Lr["mgr"], h_re, b)
        print(f"  실기저율 탐지: 중대 {ev_re.act.sum()}건, 2차 포착 {s['대응필요_포착']}, 지연 {s['포착_지연_중앙값_분']}분, "
              f"일시 상승 알림 {s['일시상승에_알림']}")

    if a.sweep:
        print("[임계값 리포트] 2차 임계값별(시험, 1차 임계 고정)")
        sw = []
        for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            c2 = Config(**{**cfg.__dict__, "theta2": th})
            sw.append(summarize(f"θ2={th}", ev, _levels(pd.DataFrame(run(F_te, c2, seed=a.seed, durations=B["dt"])[0]))["mgr"],
                                h_te, b))
        print(pd.DataFrame(sw).to_string(index=False))
        print("[정차 중 1차 안내 정책 비교](시험)")
        sw = []
        for pol in ("all", "once", "report"):
            c2 = Config(**{**cfg.__dict__, "stop_alert": pol})
            Lp = _levels(pd.DataFrame(run(F_te, c2, seed=a.seed, durations=B["dt"])[0]))
            sw.append(summarize(f"정차 안내 {pol}: 1차", ev, Lp["drv"], h_te, b))
            sw.append(summarize(f"정차 안내 {pol}: 2차", ev, Lp["mgr"], h_te, b))
        print(pd.DataFrame(sw).to_string(index=False))

    if a.fig:
        from coldeye.sim.viz import plot_patterns
        plot_patterns(d_te, ev, a.fig); print(f"[그림] 원인별 온도 패턴 → {a.fig}")
    if len(A):
        print(f"[966 규칙] 급격 이탈 표시 {A.rapid.mean():.0%}, 품목 위험 표시 {A.product_risk.mean():.0%}")
    if len(mgr):
        ex = mgr.iloc[0]
        print(f"[예시 2차 통지] 차량 {ex.vid} 채널 {ex.ch}({ex.kind}) {ex.t_alert:.0f}분, 유형 {ex.type}·우선순위 {ex.priority}, "
              f"원인 '{ex.cause}', 예측 이탈 {ex.pred_min}분, 손실 {ex.loss_range}")
    top = sorted(((v, k) for k, v in hist.n.items()), reverse=True)[:3]
    print("[시나리오 이력(청구항 7)]", [(k[0], k[1], n, f"성공률 {hist.success_rate(*k):.0%}") for n, k in top])


if __name__ == "__main__":
    main()
