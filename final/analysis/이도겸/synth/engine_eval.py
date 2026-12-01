"""엔진을 가상데이터로 채점한다(문제 P1~P9 중 정답이 필요한 부분, 2026-11-27).

1) 엔진은 실데이터로 학습한다(coldeye.real.engine과 같은 방식: 운행번호 순서 앞 60% 학습·다음 20% 검증, 팀 전처리 제외).
2) 학습한 엔진을 가상 운행에 그대로 돌려 알림을 낸다(같은 특징 함수·같은 상태기계).
3) 정답표(events.csv)에서 채점 대상(scored: 배경 이탈·기록 공백 아님, 대응 필요 사건과 안 겹침) ∧ 관측 가능(detectable)인
   사건마다 [시작, 끝+5분] 안에 그 채널 알림이 났나·몇 분 걸렸나를 현행 규칙(차량 20분·채널 10분)과 나란히 센다.
   - 정상 운영(문 개방·제상): 알림이 나가면 오경보(P1). 낮을수록 좋다
   - 대응 필요(정지·고장·성능 저하·예냉·과냉): 포착률과 지연(P2·P3·P5). 높을수록·짧을수록 좋다
   - 설정 문제(P4): 채널 운행당 알림 수(적을수록 좋다)와 첫 알림 시각
한계: 가상 운행의 배경은 엔진 학습 구간(앞 60%) 실제 운행이다. 배경 이탈은 채점하지 않으므로 주입 사건 채점에는 영향이 작지만,
'운행 10시간당 알림 수'에는 학습에 쓴 배경의 몫이 섞인다(실데이터 평가 구간 수치를 기본으로 쓴다).

실행: python -m 이도겸.synth.engine_eval --synth 이도겸/data/v2/real-rate [--out out/synth_engine/real-rate]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.core.evaluate import current_rule
from coldeye.core.features import compute
from coldeye.engine.monitor import run as monitor_run
from coldeye.engine.pipeline import score, train_on_sim
from coldeye.real.data import channel_runs, read_raw, to_long
from coldeye.real.engine import prepare, real_config, split_features, split_trips, train_parts
from 이도겸.synth.problems import DISPLAY

LEVELS = {"엔진: 2차 + E5": ["2차(관리자)", "E5 설정 오류"],
          "엔진: 보내는 알림 전체": ["1차(기사)", "2차(관리자)", "E5 설정 오류", "E7 공백"]}
ACTION = ["unit_off_stop", "failure", "degradation", "precool", "overcool"]
NORMAL = ["door_open", "defrost"]
SETTING = ["setting_mode_mismatch", "setting_high", "setting_no_cooling", "setting_too_cold"]


def train_engine(L, runs, cfg, model="auto", log=print):
    tr, va, te = split_trips(L.vid.values, 0, order=True)
    d = prepare(L)
    parts, empty = split_features(d, (tr, va, te), cfg)
    data, _ = train_parts(parts, runs, "team", False, False, cfg)
    B = train_on_sim(cfg, data=data, cause=False, model=model, log=log)
    return B, empty


def engine_alerts(Ls, B, cfg, empty):
    d = prepare(Ls)
    dd, FF = compute(d, cfg.horizon_min, cfg.merge_gap_min, gps_stops=False, bridge=False)
    FF[[c for c in empty if c in FF]] = 0.0
    score(FF, B)
    A = pd.DataFrame(monitor_run(FF, cfg, seed=0, durations=B["dt"])[0])
    return A


def hit_table(E, alerts, name, slack=5.0):
    """사건마다 [시작, 끝+slack] 안 첫 알림. alerts: vid, ch, t_meas."""
    idx = alerts.groupby(["vid", "ch"]).t_meas.apply(np.sort).to_dict() if len(alerts) else {}
    out = []
    for r in E.itertuples():
        ts = idx.get((r.trip, r.ch), np.array([]))
        h = ts[(ts >= r.onset_min) & (ts <= r.end_min + slack)]
        out.append(dict(event_id=r.event_id, ch=r.ch, 방식=name, alerted=len(h) > 0, n_alerts=len(h),
                        delay=float(h[0] - r.onset_min) if len(h) else np.nan,
                        before_out=bool(len(h) and (np.isnan(r.first_out_min) or h[0] <= r.first_out_min))))
    return pd.DataFrame(out)


def evaluate(Ls, E, A, cfg):
    sets = {"현행: 차량 20분": current_rule(Ls, cfg, "vehicle"), "현행: 채널 10분": current_rule(Ls, cfg, "channel")}
    for nm, lv in LEVELS.items():
        sets[nm] = A[A.level.isin(lv)] if len(A) else A
    E = E.copy()
    for c in ("scored", "detectable", "caused_out"):
        E[c] = E[c].astype(str).str.lower().eq("true") if E[c].dtype == object else E[c].astype(bool)
    S = E[E.scored & E.detectable]
    H = pd.concat([hit_table(S, al, nm) for nm, al in sets.items()], ignore_index=True)
    extra = ["needs_action"] if "needs_action" in S else []
    H = H.merge(S[["event_id", "ch", "type", "first_out_min"] + extra], on=["event_id", "ch"])
    if extra:   # v2.2: 대응이 실제로 필요했던 사건만(예냉 실패, 이탈했거나 2℃ 넘게 벌어진 장비·운영 문제)
        H["needs_action"] = H.needs_action.astype(str).str.lower().eq("true")
    tab = H.groupby(["type", "방식"]).agg(사건=("event_id", "size"), 알림비율=("alerted", "mean"),
                                          지연중앙_분=("delay", "median"), 이탈전_알림=("before_out", "mean"),
                                          사건당_알림=("n_alerts", "mean")).round(3).reset_index()
    if "needs_action" in H:
        na = H[H.needs_action].groupby(["type", "방식"]).agg(대응필요_사건=("event_id", "size"), 대응필요_알림비율=("alerted", "mean"),
                                                               대응필요_지연중앙_분=("delay", "median")).round(3).reset_index()
        tab = tab.merge(na, on=["type", "방식"], how="left")
    tab["사건명"] = tab.type.map(DISPLAY)
    hours = (Ls.groupby("vid").t_min.max() - Ls.groupby("vid").t_min.min()).clip(lower=1).sum() / 60
    rate = {nm: round(len(al) / hours * 10, 2) for nm, al in sets.items()}
    return tab, rate, H


def summary_by_problem(tab):
    piv = tab.pivot(index="type", columns="방식", values="알림비율")
    dl = tab.pivot(index="type", columns="방식", values="지연중앙_분")
    na = tab.pivot(index="type", columns="방식", values="사건당_알림")
    methods = [m for m in ["현행: 차량 20분", "현행: 채널 10분", "엔진: 2차 + E5", "엔진: 보내는 알림 전체"] if m in piv]
    rows = []
    for grp, types, what in (("P1 오경보(낮을수록 좋음)", NORMAL, "알림 비율"), ("P2·P3·P5 포착(높을수록 좋음)", ACTION, "알림 비율"),
                             ("P4 설정 문제(사건당 알림, 적을수록 좋음)", SETTING, "사건당 알림")):
        for t in types:
            if t not in piv.index:
                continue
            src = na if what == "사건당 알림" else piv
            row = {"묶음": grp, "사건": DISPLAY.get(t, t), "사건 수": int(tab[(tab.type == t)].사건.iloc[0])}
            for m in methods:
                row[m] = round(float(src.loc[t, m]), 2)
                if grp.startswith("P2"):
                    row[m + " 지연"] = dl.loc[t, m]
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True, help="가상데이터 폴더(synthetic_trips.csv, events.csv)")
    ap.add_argument("--out", default=None); ap.add_argument("--model", default="auto")
    a = ap.parse_args(argv)
    out = a.out or os.path.join("out", "synth_engine", os.path.basename(os.path.normpath(a.synth)))
    os.makedirs(out, exist_ok=True)
    from coldeye.paths import raw_csv
    cfg = real_config(persist_feats="v2")
    L = to_long(read_raw(raw_csv())); runs = channel_runs(L, cfg)
    B, empty = train_engine(L, runs, cfg, a.model)
    Ls = to_long(read_raw(os.path.join(a.synth, "synthetic_trips.csv")))
    E = pd.read_csv(os.path.join(a.synth, "events.csv"), encoding="utf-8-sig")
    A = engine_alerts(Ls, B, cfg, empty)
    tab, rate, H = evaluate(Ls, E, A, cfg)
    P = summary_by_problem(tab)
    tab.to_csv(os.path.join(out, "engine_by_event.csv"), index=False, encoding="utf-8-sig")
    P.to_csv(os.path.join(out, "engine_by_problem.csv"), index=False, encoding="utf-8-sig")
    json.dump(dict(alerts_per_10h=rate, theta1=cfg.theta1, theta2=cfg.theta2, model=B["m"].kind),
              open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 250)
    print("운행 10시간당 알림:", rate)
    print(P.to_string(index=False))
    return tab, P, rate


if __name__ == "__main__":
    main()
