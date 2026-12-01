"""가상데이터 검증과 문제별 기준선(현행 규칙) 표.

1) 충실도: 가상 CSV를 실데이터와 '같은 함수'(read_raw → to_long → profile)로 읽어 지표를 나란히 놓는다.
   실데이터 쪽은 배경을 뽑은 학습 구간(앞 60%)만 쓴다. 표의 '용도' 열: 보정 = 생성기 손잡이를 맞출 지표,
   검증 = 맞추려고 손잡이를 돌리지 않는 지표(통합 보고서 9.5).
2) 문제별 기준선: 현행 규칙(차량 20분·채널 10분)이 사건 유형별로 어떻게 반응하는지.
   정상 운영 사건(문 개방·제상)에 알림이 나간 비율 = 오경보, 대응 필요 사건의 포착률·지연 = 조기 발견.
3) 손실: 채널 운행 × 배정 품목의 손실(하한·기본·상한)과 배경만 있었을 때의 손실 → 사건 탓 손실.
"""
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.core.evaluate import current_rule
from coldeye.real.data import channel_runs, profile, read_raw, to_long
from 이도겸.synth.problems import DISPLAY, PROBLEMS

CALIB = {"이탈 기록 비율(채널 기준)", "냉동 온도 5·25·50·75·95%", "냉장 온도 5·25·50·75·95%", "냉장 하한 아래 기록 비율",
         "채널 운행: 이탈 없음", "채널 운행: 가끔 이탈", "채널 운행: 상시 이탈", "가끔 이탈 채널의 이탈 구간 수(채널 운행 시간당)",
         "이탈 구간 길이 중앙값(분)", "이탈 구간 5분 이하 비율", "이탈 구간 30분 초과 비율", "이탈 구간 하한 쪽 비율"}
VALID = {"현행(차량 20분) 알림/운행시간", "현행(채널 10분) 알림/운행시간", "현행(차량 20분) 알림 중 상시 이탈 채널 비중"}


def fidelity(L_real, L_syn, cfg=Config(), train_frac=0.6):
    trips = np.sort(L_real.vid.unique())
    Lr = L_real[L_real.vid.isin(trips[: int(len(trips) * train_frac)])]
    pr, _, _ = profile(Lr, cfg)
    ps, runs_s, ev_s = profile(L_syn, cfg)
    rows = []
    for k in pr:
        if isinstance(pr[k], dict):
            continue
        rows.append(dict(지표=k, 실데이터_학습구간=pr[k], 가상데이터=ps.get(k), 용도="보정" if k in CALIB else "검증" if k in VALID else "참고"))
    return pd.DataFrame(rows), runs_s, ev_s


def rule_by_event(L_syn, E, cfg=Config(), slack=5.0):
    """사건마다 현행 규칙 알림이 [시작, 끝+slack] 안에 그 채널에서 났는지, 첫 알림까지 몇 분인지."""
    out = []
    for per in ("vehicle", "channel"):
        al = current_rule(L_syn, cfg, per=per)
        idx = al.groupby(["vid", "ch"]).t_meas.apply(np.sort).to_dict() if len(al) else {}
        for r in E.itertuples():
            ts = idx.get((r.trip, r.ch), np.array([]))
            hit = ts[(ts >= r.onset_min) & (ts <= r.end_min + slack)]
            out.append(dict(event_id=r.event_id, ch=r.ch, rule=per, alerted=len(hit) > 0,
                            delay_min=float(hit[0] - r.onset_min) if len(hit) else np.nan,
                            before_out=bool(len(hit) and (np.isnan(r.first_out_min) or hit[0] <= r.first_out_min))))
    extra = [c for c in ("detectable", "scored") if c in E]
    A = pd.DataFrame(out).merge(E[["event_id", "ch", "type", "should_alert", "normal_ops", "caused_out"] + extra], on=["event_id", "ch"])
    tab = A.groupby(["rule", "type"]).agg(사건=("event_id", "size"), 이탈발생=("caused_out", "mean"), 알림비율=("alerted", "mean"),
                                         지연중앙_분=("delay_min", "median")).round(3).reset_index()
    if extra:
        # v2: 채점 대상(겹침·배경 이탈 아님) 중 관측 가능한 사건만의 알림 비율 = 엔진과 비교할 기준선
        S = A[A.scored.astype(bool) & A.detectable.astype(bool)]
        t2 = S.groupby(["rule", "type"]).agg(채점사건=("event_id", "size"), 채점_알림비율=("alerted", "mean"),
                                              채점_지연중앙_분=("delay_min", "median")).round(3).reset_index()
        t3 = A.groupby(["rule", "type"]).agg(관측가능=("detectable", "mean"), 채점대상=("scored", "mean")).round(3).reset_index()
        tab = tab.merge(t3, on=["rule", "type"], how="left").merge(t2, on=["rule", "type"], how="left")
    tab["사건명"] = tab.type.map(DISPLAY)
    return A, tab


def losses(L_syn, S, T, cfg=Config()):
    """배정 품목의 손실(사건 포함)과 배경만의 손실. S는 생성기 메모리 결과(T_bg 열)."""
    from coldeye.real.loss import run_losses
    runs = channel_runs(L_syn, cfg)
    R = run_losses(L_syn, runs, cfg)
    bgT = S[["vid", "ch", "t_min", "T_bg"]]
    Lb = L_syn.merge(bgT, on=["vid", "ch", "t_min"], how="left")
    Lb["T"] = Lb.T_bg.where(Lb.T_bg.notna(), Lb["T"])
    Rb = run_losses(Lb.drop(columns="T_bg"), runs, cfg)
    item = T.melt(id_vars="trip", value_vars=[c for c in T if c.endswith("_item")], var_name="ch", value_name="item")
    item["ch"] = item.ch.str.extract(r"ch(\d)").astype(int)
    k = ["vid", "ch", "item", "scenario"]
    M = R.merge(Rb[k + ["loss_krw", "frac"]].rename(columns={"loss_krw": "loss_bg", "frac": "frac_bg"}), on=k)
    M = M.merge(item.rename(columns={"trip": "vid"}), on=["vid", "ch", "item"])
    M["loss_by_events"] = (M.loss_krw - M.loss_bg).clip(lower=0)
    return M


def problem_summary(tab, E, M, Ls_runs):
    """문제 9개 각각의 '현행 규칙 기준선' 한 줄."""
    v = tab[tab.rule == "vehicle"].set_index("type")
    g = lambda t, c: float(v.loc[t, c]) if t in v.index else np.nan
    base = M[M.scenario == "기본"]
    setting_runs = E[E.group == "설정"][["trip", "ch"]].drop_duplicates()
    rows = [
        ("P1", f"문 개방 사건 중 현행 알림 {g('door_open', '알림비율'):.0%}, 제상 {g('defrost', '알림비율'):.0%}"),
        ("P2", f"포착률 고장 {g('failure', '알림비율'):.0%}·성능 저하 {g('degradation', '알림비율'):.0%}·정차 중 정지 {g('unit_off_stop', '알림비율'):.0%}, "
               f"원인 시작→첫 알림 중앙 고장 {g('failure', '지연중앙_분'):.0f}분·성능 저하 {g('degradation', '지연중앙_분'):.0f}분"),
        ("P3", f"과냉 사건 포착률 {g('overcool', '알림비율'):.0%} (이탈 발생 {g('overcool', '이탈발생'):.0%})"),
        ("P4", f"설정 문제 채널 운행 {len(setting_runs)}개 — 현행은 유형 구분 없이 20분마다 반복 알림"),
        ("P5", f"예냉 부족 포착률 {g('precool', '알림비율'):.0%} (출발 직후 알림 = 식히는 중에도 울림)"),
        ("P6", "현행 규칙은 회복 속도를 보지 않음 — 성능 저하 운행 선별 기능 없음"),
        ("P7", f"평탄 구간 {int((E.type == 'tamper_flat').sum() and E[E.type == 'tamper_flat'].event_id.nunique())}개 — 현행 규칙은 범위 안 평탄값을 보지 않음"),
        ("P8", f"운행별 판정 없음(운행일지는 이탈 횟수·평균온도만). 가상 제품온도 기준 손실 발생 채널 운행 {float((base.frac > 0).mean()):.1%}"),
        ("P9", f"기본 시나리오 사건 탓 손실 합 {base.loss_by_events.sum() / 1e4:,.0f}만 원 / 채널 운행 {len(base)}개"),
    ]
    return pd.DataFrame(rows, columns=["문제", "현행 규칙 기준선(가상데이터)"]).assign(이름=lambda d: d.문제.map(lambda p: PROBLEMS[p]["name"]))


def validate(L_real, runs_real, S, E, T, out_dir, cfg=Config()):
    Ls = to_long(read_raw(os.path.join(out_dir, "synthetic_trips.csv")))
    fid, runs_s, ev_s = fidelity(L_real, Ls, cfg)
    A, tab = rule_by_event(Ls, E, cfg)
    M = losses(Ls, S, T, cfg)
    P = problem_summary(tab, E, M, runs_s)
    # 사실감 시험(판별 AUC·KS·재사용, 이도겸/synth/realism.py)
    from coldeye.paths import raw_csv
    from 이도겸.synth.realism import realism
    summ, ks, imp = realism(raw_csv(), os.path.join(out_dir, "synthetic_trips.csv"), os.path.join(out_dir, "trips.csv"))
    ks.to_csv(os.path.join(out_dir, "realism_ks.csv"), index=False, encoding="utf-8-sig")
    imp.to_csv(os.path.join(out_dir, "realism_importance.csv"), index=False, encoding="utf-8-sig")
    fid.to_csv(os.path.join(out_dir, "fidelity.csv"), index=False, encoding="utf-8-sig")
    tab.to_csv(os.path.join(out_dir, "current_rule_by_event.csv"), index=False, encoding="utf-8-sig")
    M.to_csv(os.path.join(out_dir, "losses.csv"), index=False, encoding="utf-8-sig")
    P.to_csv(os.path.join(out_dir, "problems_baseline.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "validation.txt"), "w", encoding="utf-8") as f:
        f.write("[사실감: 채널 운행별 통계 26개 판별 시험(배경 묶음 5겹 AUC, 0.5 = 구별 못함)·KS·배경 재사용]\n")
        f.write("\n".join(f"{k}: {v}" for k, v in summ.items()))
        f.write("\n\n[사실감: 판별에 가장 많이 쓰인 통계]\n" + imp.head(10).to_string(index=False))
        f.write("\n\n[사실감: KS 거리가 큰 통계(실데이터끼리 KS와 비교)]\n" + ks.sort_values("KS", ascending=False).head(15).to_string(index=False))
        f.write("\n\n[충실도: 실데이터 학습 구간 vs 가상데이터]\n" + fid.to_string(index=False))
        f.write("\n\n[현행 규칙의 사건 유형별 반응]\n" + tab.to_string(index=False))
        f.write("\n\n[문제별 기준선]\n" + P.to_string(index=False))
    print(fid.to_string(index=False)); print(tab[tab.rule == "vehicle"].to_string(index=False)); print(P.to_string(index=False))
    return fid, tab, M, P
