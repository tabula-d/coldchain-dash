"""위밋 사내 실행 패키지 (반영요청 C 2.5). 원본 데이터가 밖으로 나오지 않게, 회사가 사내에서 돌리고 집계표만 돌려준다.

  python -m coldeye.engine.run_company --input <콜드아이 CSV 폴더> --out <집계 폴더>

1. CSV를 읽고 정제한다(sources.load_coldeye_csv: 미사용 채널·센티널·라벨 불일치·두 채널 동일 표시, 앱 버전 구간).
2. 위경도로 정차를 검출하고 특징을 만든다(속도 칸 없음).
3. 엔진 모델은 시뮬레이터로 학습한다(실제 정답이 없으므로). 실데이터로 다시 맞추려면 회사 확인이 필요하다.
4. 서버 도착 순서로 재생하며 현행 규칙(차량 20분·채널 10분)과 엔진을 함께 돌린다.
5. 개인정보·온도 원본 없이 집계표만 쓴다. 운행ID는 해시하고, 좌표·차량번호·기사·원시 온도는 내보내지 않는다.

외기는 --weather를 주면 위치(0.25° 격자)별 Open-Meteo를 붙인다(사내망에서 막히면 빼고 돌린다).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.core.evaluate import current_rule, events, first_alert, in_work_hours
from coldeye.core.features import compute
from coldeye.engine.monitor import run
from coldeye.engine.pipeline import score, train_on_sim
from coldeye.engine.report import mask_id, side_by_side
from coldeye.core.sources import load_coldeye_csv


def audit(d):
    """수신 간격·결측·정제 감사표(앱 버전 구간별)."""
    rows = []
    for era, g in d[d.ch == d.groupby("vid").ch.transform("min")].groupby("app_era"):
        gap = g.sort_values(["vid", "t_min"]).groupby("vid").t_min.diff().dropna() * 60
        rows.append({"앱 버전 구간": era, "운행 수": g.vid.nunique(), "기록 수": len(g),
                     "수신 간격 p10(초)": round(gap.quantile(0.1), 1), "중앙값(초)": round(gap.median(), 1),
                     "p90(초)": round(gap.quantile(0.9), 1), "10분 넘는 공백 수": int((gap > 600).sum()),
                     "늦게 도착 비율(%)": round(100 * (g.arrival_min > g.t_min + 0.5).mean(), 2)})
    a = pd.DataFrame(rows)
    a["센서 이상 기록"] = int(d.sensor_err.sum())
    a["라벨·범위 불일치 운행"] = int(d[d.label_mismatch].vid.nunique()) if "label_mismatch" in d else 0
    a["두 채널 늘 같은 운행"] = int(d[d.get("ch_identical", False) == True].vid.nunique()) if "ch_identical" in d else 0
    return a


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-sim", type=int, default=80, help="엔진 모델을 학습할 시뮬레이터 차량 수")
    ap.add_argument("--salt", default="", help="운행ID 해시에 섞을 값(회사가 정함)")
    ap.add_argument("--weather", action="store_true", help="위치별 Open-Meteo 외기 붙이기")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(a.out, exist_ok=True)
    cfg = Config()
    d = load_coldeye_csv(a.input)
    print(f"[입력] 운행 {d.vid.nunique()}개, 기록 {len(d):,}행(채널별)")
    if a.weather and d.lat.notna().any():
        from coldeye.core.sources import openmeteo_hourly_at
        ta = []
        for vid, g in d.groupby("vid"):
            p = g.dropna(subset=["lat"]).iloc[0]
            f = openmeteo_hourly_at(str(p.ts.date()), p.lat, p.lon)
            ta.append(pd.Series([f(h) for h in g.ts.dt.hour + g.ts.dt.minute / 60], index=g.index))
        d["Ta"] = pd.concat(ta)
    d_obs, F = compute(d, cfg.horizon_min, cfg.merge_gap_min)
    print(f"[학습] 시뮬레이터 {a.train_sim}대로 엔진 모델 학습")
    B = train_on_sim(cfg, a.train_sim, max(a.train_sim // 2, 20), log=print)
    score(F, B)
    A = pd.DataFrame(run(F, cfg, durations=B["dt"])[0])
    ev = events(F, cfg)                                   # 기록값 기준 사건(실제 정답 없음)
    F["month"] = pd.to_datetime(F.ts).dt.strftime("%Y-%m")
    key = F.groupby("vid").agg(group=("group", "first"), month=("month", "first"))
    hours = F.groupby("vid").t_min.max() / 60

    def per_group(al, name):
        if not len(al):
            return pd.Series(dtype=float, name=name)
        return al.groupby(al.vid.map(key.group).astype(str) + " | " + al.vid.map(key.month)).size().rename(name)

    cur_v, cur_c = current_rule(d_obs, cfg, "vehicle"), current_rule(d_obs, cfg, "channel")
    lv = A.level if len(A) else pd.Series(dtype=str)
    tab = pd.concat([per_group(cur_v, "현행 차량20분"), per_group(cur_c, "현행 채널10분"),
                     per_group(in_work_hours(cur_v, d_obs), "현행 차량20분(근무시간)"),
                     per_group(A[lv == "1차(기사)"], "엔진 1차"), per_group(A[lv == "2차(관리자)"], "엔진 2차"),
                     per_group(A[lv == "E5 설정 오류"], "E5"), per_group(A[lv == "E7 공백"], "E7"),
                     per_group(A[lv == "1차(리포트)"], "리포트")], axis=1).fillna(0)
    hrs = hours.groupby(key.group.astype(str) + " | " + key.month).sum()
    tab["운행시간(h)"] = hrs.reindex(tab.index).round(1)
    tab.index.name = "고객군 | 월"
    tab.to_csv(os.path.join(a.out, "alerts_by_group_month.csv"), encoding="utf-8-sig")
    kp = side_by_side(F, ev)
    kp["운행"] = kp["운행"].map(lambda x: mask_id(x, a.salt))
    kp.to_csv(os.path.join(a.out, "kpi_by_trip_masked.csv"), index=False, encoding="utf-8-sig")
    if len(ev):
        mgr = A[lv == "2차(관리자)"] if len(A) else A
        lead_e = first_alert(ev, mgr, cfg.eval_before_min); lead_c = first_alert(ev, cur_v, cfg.eval_before_min, False)
        bins = [-np.inf, -10, 0, 10, 30, 60, np.inf]
        cut = lambda x: pd.Series(pd.cut(x, bins)).value_counts(sort=False)
        lt = pd.DataFrame({"엔진 2차": cut(lead_e[ev.act.values]), "현행 차량20분": cut(lead_c[ev.act.values])})
        lt.index = lt.index.astype(str); lt.index.name = "중대 사건 첫 알림 - 사건 시작(분)"
        lt.to_csv(os.path.join(a.out, "lead_time.csv"), encoding="utf-8-sig")
        ev.groupby(["kind", "act_reason"]).size().rename("건수").to_csv(
            os.path.join(a.out, "events_by_type.csv"), encoding="utf-8-sig")
    if len(A) and "type" in A:
        A.groupby(["level", A.get("type").fillna("-")]).size().rename("건수").to_csv(
            os.path.join(a.out, "engine_alert_types.csv"), encoding="utf-8-sig")
    audit(d).to_csv(os.path.join(a.out, "audit.csv"), index=False, encoding="utf-8-sig")
    print(f"[출력] {a.out}: alerts_by_group_month, kpi_by_trip_masked, lead_time, events_by_type, "
          "engine_alert_types, audit (운행ID 해시, 좌표·원시 온도 없음)")


if __name__ == "__main__":
    main()
