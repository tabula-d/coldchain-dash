"""실데이터·전처리 결과에서 문제 9개(이도겸/synth/problems.py)별 인사이트를 뽑는다 (2026-11-27).

모든 숫자는 위밋 원본(temperature_3months.csv)을 to_long으로 읽은 값과 팀 전처리 표시(prep, prep_run)에서 나온다.
현행 규칙은 회신 기준(같은 차량 20분)과 책자 기준(같은 채널 10분)을 모두 본다.

실행: python -m 이도겸.insights [--out out/real_insights]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.core.evaluate import current_rule
from coldeye.real.data import channel_runs, episodes, read_raw, to_long


def _alert_context(L, runs, cfg):
    """현행 알림마다: 채널 운행 유형, 팀 전처리 표시(그 기록·그 채널 운행), 예냉 구간 여부, 속한 이탈 구간의 길이·폭."""
    typ = runs.assign(t=np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)).set_index(["vid", "ch"]).t
    ev = episodes(L, runs, cfg, keep_types=("episodic", "unstable", "mode_mismatch", "setpoint_high", "no_cooling", "too_cold"))
    rowkey = L.set_index(["vid", "ch", "t_min"])
    out = {}
    for per in ("vehicle", "channel"):
        al = current_rule(L, cfg, per=per)
        k = pd.MultiIndex.from_arrays([al.vid, al.ch, al.t_meas])
        r = rowkey.reindex(k)
        al["run_type"] = typ.reindex(pd.MultiIndex.from_arrays([al.vid, al.ch])).values
        al["prep_row"] = r.prep.fillna("").values
        al["prep_run"] = r.prep_run.fillna("").values
        al["precool"] = r.precool.fillna(False).values
        # 알림이 속한 이탈 구간
        e = ev.set_index(["vid", "ch"]).sort_index()
        dur, peak, side = [], [], []
        for v, c, t in zip(al.vid, al.ch, al.t_meas):
            if (v, c) in e.index:
                g = e.loc[[(v, c)]]
                m = g[(g.on <= t) & (g.on + g.dur >= t)]
                if len(m):
                    dur.append(m.dur.iat[0]); peak.append(m.peak.iat[0]); side.append(m.side.iat[0]); continue
            dur.append(np.nan); peak.append(np.nan); side.append("")
        al["ep_dur"], al["ep_peak"], al["ep_side"] = dur, peak, side
        out[per] = al
    return out, ev


def insights(L, runs, cfg=Config()):
    A, ev = _alert_context(L, runs, cfg)
    av, ac = A["vehicle"], A["channel"]
    hours = runs.groupby("vid").hours.max().clip(lower=1 / 60).sum()
    R = []

    def add(p, k, v, note=""):
        R.append(dict(문제=p, 항목=k, 값=v, 설명=note))

    # P1 오경보
    short = av.ep_dur <= 5
    add("P1", "현행(차량 20분) 알림 중 5분 이하로 끝난 이탈에서 나온 비율", round(float(short.mean()), 3),
        "짧게 튀고 돌아온 이탈(문 개방·제상 추정)에 나간 알림")
    add("P1", "  그중 최대 폭 1℃ 미만", round(float((short & (av.ep_peak < 1)).mean()), 3), "한계를 1℃도 안 넘고 5분 안에 돌아옴")
    add("P1", "현행(채널 10분) 알림 중 5분 이하 이탈 비율", round(float((ac.ep_dur <= 5).mean()), 3))
    flagged = (av.prep_row != "") | (av.prep_run.isin(["설정 불일치 의심", "짧은 운행"]))
    add("P1", "현행(차량 20분) 알림 중 팀 전처리가 이상으로 표시한 기록·채널 운행에서 나온 비율", round(float(flagged.mean()), 3),
        "스파이크·값 고정·설정 불일치 의심·짧은 운행 — 온도 사고가 아닐 가능성이 큰 알림")
    add("P1", "  그중 '설정 불일치 의심' 채널 운행", round(float((av.prep_run == "설정 불일치 의심").mean()), 3))
    add("P1", "  그중 스파이크 기록", round(float((av.prep_row == "스파이크").mean()), 3))
    # P2 조기 발견: 길게 간 이탈은 시작 전·초기에 신호가 있나
    up = ev[(ev.side == "상한") & ~ev.at_start]
    long_, short_ = up[up.dur > 30], up[up.dur <= 5]
    add("P2", "상한 이탈 중 30분 넘게 간 구간 비율", round(float((up.dur > 30).mean()), 3))
    add("P2", "시작 직전 5분 기울기 중앙값(℃/분): 30분 초과 이탈 vs 5분 이하 이탈",
        f"{long_.pre_s5.median():.2f} vs {short_.pre_s5.median():.2f}", "긴 이탈은 시작 전에 이미 천천히 오르고, 짧은 이탈은 갑자기 튄다")
    add("P2", "시작 3분 안 최대 폭 중앙값(℃): 30분 초과 vs 5분 이하", f"{long_.peak3.median():.2f} vs {short_.peak3.median():.2f}",
        "초기 3분 폭만으로도 둘이 갈린다 → 조기 판정 신호")
    # P3 놓치는 하한 이탈
    lo = ev[(ev.side == "하한") & (ev.kind == "chilled")]
    hit = []
    alv = av.groupby(["vid", "ch"]).t_meas.apply(np.sort).to_dict()
    alv_any = av.groupby("vid").t_meas.apply(np.sort).to_dict()
    for r in lo.itertuples():
        ts = alv.get((r.vid, r.ch), np.array([]))
        hit.append(bool(((ts >= r.on) & (ts <= r.on + r.dur)).any()))
    lo = lo.assign(alerted=hit)
    add("P3", "냉장 하한 이탈 구간 수 / 그중 현행(차량 20분) 알림이 없던 비율", f"{len(lo)} / {1 - np.mean(hit):.3f}" if len(lo) else "0",
        "하한 쪽은 짧고(중앙 %.0f분) 같은 차의 다른 채널 알림 뒤 20분 억제에 가려진다" % (lo.dur.median() if len(lo) else 0))
    add("P3", "냉장 하한 이탈 최대 폭 중앙값(℃)", round(float(lo.peak.median()), 2) if len(lo) else np.nan)
    # P4 설정 문제
    setting = av.run_type.isin(["mode_mismatch", "setpoint_high", "no_cooling", "too_cold"])
    add("P4", "현행(차량 20분) 알림 중 설정 문제 채널 운행에서 나온 비율", round(float(setting.mean()), 3))
    n_set = int(runs.chronic_type.isin(["mode_mismatch", "setpoint_high", "no_cooling", "too_cold"]).sum())
    add("P4", "설정 문제 채널 운행 1개당 현행 알림 수(평균)", round(float(setting.sum() / max(n_set, 1)), 1),
        "운행당 1회만 알리면 줄일 수 있는 알림")
    add("P4", "냉동 범위 채널 운행 중 설정 문제 비율", round(float(runs[runs.kind == "frozen"].chronic_type.isin(
        ["mode_mismatch", "setpoint_high", "no_cooling"]).mean()), 3), "냉동 칸이 설정 문제의 대부분")
    # P5 예냉
    add("P5", "현행(차량 20분) 알림 중 출발 예냉 구간에서 나온 비율", round(float(av.precool.mean()), 3),
        "출발 직후 '식히는 중' 알림 — 예냉 경과로 따로 다룰 수 있음")
    pc = runs[runs.precool_min > 0]
    add("P5", "출발 예냉 구간이 있는 채널 운행 비율", round(float(len(pc) / len(runs)), 3))
    # P6 예방정비: 회복 속도
    rr = ev[(ev.side == "상한") & ev.rec_rate.notna()].groupby(["vid", "ch", "kind"]).rec_rate.median().reset_index()
    for k in ("frozen", "chilled"):
        x = rr[rr.kind == k].rec_rate
        if len(x):
            slow = x < x.quantile(0.1)
            add("P6", f"{'냉동' if k == 'frozen' else '냉장'} 채널 운행 회복 속도 중앙값 / 하위 10% 경계(℃/분)",
                f"{x.median():.2f} / {x.quantile(0.1):.2f}", "하위 10% = 예방정비 후보(회복이 느린 차량)")
    # P7 평탄
    flat_runs = runs[runs.n_flat > 0]
    add("P7", "값 고정(60분 이상 같은 값) 기록이 있는 채널 운행 수 / 비율", f"{len(flat_runs)} / {len(flat_runs) / len(runs):.3f}",
        "팀 전처리 '값 고정' 6,612행이 몰린 채널 운행")
    if len(flat_runs):
        inside = L[(L.prep == "값 고정")]
        add("P7", "값 고정 기록 중 범위 안 비율", round(float((~inside.out).mean()), 3),
            "범위 안에서 고정 = 현행 규칙으로는 절대 보이지 않는 구간")
    # P8 평균온도 판정 vs 시간가중
    v = L[~L.missing & ~L.sensor_err & ~L.implausible]
    g = v.groupby(["vid", "ch"])
    mean_ok = g.apply(lambda x: bool(x.lower.iat[0] <= x["T"].mean() <= x.upper.iat[0]))
    exc = np.maximum(v["T"] - v.upper, v.lower - v["T"]).clip(lower=0)
    dm = exc.groupby([v.vid, v.ch]).sum()
    big = dm > 60                                                     # 60 ℃·분 = 3℃ 넘게 20분
    add("P8", "평균온도는 범위 안인데 초과 노출 60℃·분 이상인 채널 운행 비율", round(float((mean_ok & big).mean()), 3),
        "운행일지의 평균온도로는 '정상'인데 실제로는 오래·크게 벗어난 운행")
    add("P8", "  같은 조건을 '이탈 있는 채널 운행' 안에서 본 비율", round(float((mean_ok & big).sum() / max((dm > 0).sum(), 1)), 3))
    # P9 손실은 docs/결과/손실_시나리오에 이미 있다(real.loss). 여기서는 알림 부담 대비 운행시간만
    add("P9", "운행 1시간당 현행 알림(차량 20분 / 채널 10분)", f"{len(av) / hours:.2f} / {len(ac) / hours:.2f}", "검증 기준값(가상데이터 보정에 쓰지 않음)")
    return pd.DataFrame(R), A, ev


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="out/real_insights")
    a = ap.parse_args(argv)
    from coldeye.paths import raw_csv
    L = to_long(read_raw(raw_csv())); runs = channel_runs(L)
    R, A, ev = insights(L, runs)
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, "insights.csv"), index=False, encoding="utf-8-sig")
    A["vehicle"].to_csv(os.path.join(a.out, "alerts_vehicle_context.csv"), index=False, encoding="utf-8-sig")
    print(R.to_string(index=False))


if __name__ == "__main__":
    main()
