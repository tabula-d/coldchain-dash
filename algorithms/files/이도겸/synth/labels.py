"""분 단위 정답 — 이탈 조기 경보용 (2026-11-28, v2.7 확정본에 붙임).

같은 정의를 실데이터와 가상데이터에 적용한다(가상으로 학습하고 실데이터 평가 구간으로 채점할 때 정답이 어긋나지 않게).
정답은 **기록값** 기준이다(실데이터에서 보이는 것과 같게). ±100℃ 밖 값(센서 이상값)은 빈 값으로 본다.

열(채널 운행 × 기록이 있는 분)
  trip, ch, kind, t_min, T              운행, 채널, 칸 종류, 경과(분), 기록 온도
  lower, upper                          허용 범위
  out_now, out_side                     지금 범위 밖인가, 밖이면 '상한'/'하한'
  min_to_next_out                       다음 '이탈 시작'까지 남은 분(지금 범위 안일 때만, 운행 끝까지 없으면 빈 값)
  will_out_{10,30,60}                   10·30·60분 안에 이탈이 시작되는가(지금 범위 안인 분만 정의, 밖이면 빈 값)
  min_to_end                            운행 끝까지 남은 분(도착 예정 시각의 대리값, MaxQ식 '이탈까지 대 도착까지' 비교용)
  seg_time                              출발 30분 / 운송 중 / 도착 30분(실데이터에서도 만들 수 있는 구간)
  (가상만) next_out_cause, next_out_needs_action   다음 이탈이 시작되는 시각에 걸친 정답 사건 유형과 그 사건의 '대응 필요(범위 기준)'
  rec_state                             기록만 보고 아는 상태(실데이터에도 있음): 정상 / 이상값(±100℃ 밖) / 결측(값 없음)
  (가상만) quality_state                 정답 사건으로 아는 기록·기기 상태(2026-11-28 추가, 오류 학습용):
                                        정상 / 조작 / 이상값 / 공백·백필 / 치우침. 겹치면 이 순서로 앞의 것.
                                        조작(평탄·편차·전원 끔)은 기록이 정상처럼 보이므로 rec_state는 '정상'일 수 있다 = 기록만으로는 못 보는 오류
  (가상만) quality_events                그 분에 걸친 오류 사건 유형(쉼표로)
이탈 시작 = 범위 안 → 밖으로 바뀐 기록(운행 첫 기록이 밖이면 그 시각도 시작으로 본다).
실행: python -m 이도겸.synth.labels --synth <가상 폴더>   → <가상 폴더>/minute_labels.csv
"""
import argparse
import os

import numpy as np
import pandas as pd

HORIZONS = (10, 30, 60)
PRIORITY = ["failure", "unit_off_stop", "tamper_unit_off", "degradation", "precool", "overcool", "idle_stop", "door_open", "defrost",
            "setting_no_cooling", "setting_mode_mismatch", "setting_high", "setting_too_cold", "sensor_drift", "bg_episode"]


def minute_labels(L):
    """L: long 표(trip, ch, kind, t_min, T, lower, upper). 반환: 분 단위 정답 표."""
    rows = []
    for (tr, ch), g in L.sort_values(["trip", "ch", "t_min"]).groupby(["trip", "ch"], sort=False):
        t = g.t_min.to_numpy(float)
        T = g["T"].to_numpy(float)
        rec_state = np.where(np.isnan(T), "결측", np.where(np.abs(T) < 100, "정상", "이상값"))
        T = np.where(np.abs(T) < 100, T, np.nan)
        lo, up = g.lower.to_numpy(float), g.upper.to_numpy(float)
        valid = np.isfinite(T)
        out = valid & ((T > up) | (T < lo))
        prev = np.r_[False, out[:-1]]
        start = out & ~prev
        st_t = t[start]
        nxt = np.full(len(t), np.nan)
        if len(st_t):
            j = np.searchsorted(st_t, t, side="right")          # 지금 시각보다 뒤의 첫 이탈 시작
            ok = j < len(st_t)
            nxt[ok] = st_t[j[ok]] - t[ok]
        nxt[out | ~valid] = np.nan
        d = pd.DataFrame(dict(trip=tr, ch=ch, kind=g.kind.iat[0], t_min=t, T=T, lower=lo, upper=up,
                              out_now=out, out_side=np.where(out, np.where(T > up, "상한", "하한"), ""),
                              min_to_next_out=nxt, rec_state=rec_state))
        inr = valid & ~out
        for h in HORIZONS:
            d[f"will_out_{h}"] = np.where(inr, (nxt <= h).astype(float), np.nan)
        dur = t.max()
        d["min_to_end"] = np.round(dur - t, 1)
        d["seg_time"] = np.where(t < 30.0, "출발 30분", np.where(t >= dur - 30.0, "도착 30분", "운송 중"))
        rows.append(d)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def attach_causes(D, E):
    """가상데이터: 다음 이탈 시작 시각에 걸친 정답 사건(유형, 대응 필요 범위 기준)."""
    E = E[~E.type.isin(["data_gap", "gap_backfill", "sensor_error"])].copy()
    E["chn"] = pd.to_numeric(E.ch, errors="coerce")
    eg = {k: g for k, g in E.groupby(["trip", "chn"])}
    cause = np.full(len(D), "", object); na = np.full(len(D), np.nan)
    key = D.trip.to_numpy(); chs = D.ch.to_numpy(float); tt = (D.t_min + D.min_to_next_out).to_numpy()
    for i in np.flatnonzero(np.isfinite(tt)):
        g = eg.get((key[i], chs[i]))
        if g is None:
            continue
        m = g[(g.onset_min - 1 <= tt[i]) & (g.end_min + 1 >= tt[i])]
        if len(m):
            ty = set(m.type)
            c = next((p for p in PRIORITY if p in ty), m.type.iat[0])
            cause[i] = c
            na[i] = float(m[m.type == c].get("needs_action_range", pd.Series([np.nan])).astype(float).max())
    D = D.copy()
    D["next_out_cause"] = np.where(np.isfinite(tt) & (cause == ""), "원인 표시 없음", cause)
    D["next_out_needs_action"] = na
    return D


# 기록·기기 오류 사건 → 분 단위 상태. 앞쪽이 우선(겹치면 앞의 것)
QUALITY = [("조작", ("tamper_",)), ("이상값", ("sensor_error",)), ("공백·백필", ("data_gap", "gap_backfill")), ("치우침", ("sensor_drift",))]


def quality_name(ty):
    return next((name for name, pre in QUALITY if any(str(ty).startswith(p) for p in pre)), None)


def attach_quality(D, E):
    """가상데이터: 그 분의 기록이 기기·기록 오류 사건(조작·이상값·공백·백필·치우침) 안에 있는가.
    사건 구간은 [시작, 끝](양끝 포함). 모델이 '온도가 진짜 변함'과 '기록·기기가 이상함'을 나눠 배우게 하는 정답이다."""
    E = E.copy()
    E["q"] = E.type.map(quality_name)
    E = E[E.q.notna()]
    E["chn"] = pd.to_numeric(E.ch, errors="coerce")
    state = np.full(len(D), "정상", object)
    evs = np.full(len(D), "", object)
    rank = {name: i for i, (name, _) in enumerate(QUALITY)}
    best = np.full(len(D), len(QUALITY))
    idx = D.groupby(["trip", "ch"]).indices
    t_all = D.t_min.to_numpy(float)
    for (tr, ch), g in E.groupby(["trip", "chn"]):
        ix = idx.get((tr, int(ch))) if ch == ch else None
        if ix is None:
            continue
        t = t_all[ix]
        for r in g.itertuples():
            m = (t >= r.onset_min) & (t <= r.end_min)
            if not m.any():
                continue
            k = ix[m]
            evs[k] = np.where(evs[k] == "", r.type, evs[k] + "," + r.type)
            better = rank[r.q] < best[k]
            state[k[better]] = r.q
            best[k[better]] = rank[r.q]
    D = D.copy()
    D["quality_state"] = state
    D["quality_events"] = evs
    return D


def from_synth(synth_dir):
    from 이도겸.synth import realism as rz
    X = rz.read(os.path.join(synth_dir, "synthetic_trips.csv"))
    parts = []
    for c in ("1", "2"):
        x = X[["trip", "el", "u" + c, "t" + c, "lo" + c, "hi" + c]].copy()
        x.columns = ["trip", "el", "usage", "T", "lower", "upper"]
        x["ch"] = int(c)
        parts.append(x[x.usage.isin(list(rz.KIND))])
    L = pd.concat(parts)
    L["kind"] = L.usage.map(rz.KIND); L["t_min"] = L.el / 60.0
    D = minute_labels(L)
    E = pd.read_csv(os.path.join(synth_dir, "events.csv"))
    return attach_quality(attach_causes(D, E), E)


def from_real(L):
    """실데이터 long 표(coldeye: vid, ch, kind, t_min, T, lower, upper) → 같은 정의의 분 단위 정답(원인 없음)."""
    return minute_labels(L.rename(columns={"vid": "trip"})[["trip", "ch", "kind", "t_min", "T", "lower", "upper"]])


def main(argv=None):
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    a = ap.parse_args(argv)
    D = from_synth(a.synth)
    D.to_csv(os.path.join(a.synth, "minute_labels.csv"), index=False, encoding="utf-8-sig")
    inr = D[D.will_out_30.notna()]
    print("분", len(D), "범위 안 분", len(inr), "30분 안 이탈 비율", round(inr.will_out_30.mean(), 4))
    print(inr[inr.will_out_30 == 1].next_out_cause.value_counts(normalize=True).round(3).head(10).to_dict())
    print("기록 상태(rec_state)", D.rec_state.value_counts().to_dict())
    print("기기·기록 오류 상태(quality_state)", D.quality_state.value_counts().to_dict())
    print("조작인데 기록은 정상처럼 보임", int(((D.quality_state == "조작") & (D.rec_state == "정상")).sum()))


if __name__ == "__main__":
    main()
