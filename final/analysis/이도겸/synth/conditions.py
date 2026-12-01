"""사건 조건 라벨 — '같은 사건이라도 조건에 따라 이탈 여부가 갈린다'를 데이터로 보이게 한다 (2026-11-28, v2.7).

팀 정리(외기·문 개방 시간·냉각기 상태·출발 시 내부 온도, 여러 조건이 겹친 이탈)를 사건마다 라벨로 붙인다.
생성기 물리에는 이미 들어 있다(외기 = 같은 기간 실측 날씨, 문 열림 열량 ∝ 내외 온도 차, 문 열림 길이·재개방, 냉동기 상태,
배경 실운행의 출발 온도). 여기서는 그 조건을 사건 표에 열로 꺼내고, 조건별 이탈 비율과 회복 시간을 센다.

  외기        운행 평균 외기: 더운 날(25℃ 이상) / 보통 / 선선한 날(15℃ 미만)
  문 유형     짧게(3분 미만) / 보통 / 오래(10분 이상), 회복 전 재개방 = 같은 칸 직전 문 닫힘 뒤 5분 안에 다시 엶(실데이터 절반 회복 약 2분)
  냉각기 상태  사건 시작 때: 고장 / 성능 저하(부분 고장 포함) / 일시 정지(하역 중 끔·정차 중 정지) / 정상
  직전 여유   사건 시작 1분 전 기록의 '상한까지 여유': 상한 근처(1℃ 미만, 이미 밖 포함) / 중간(1~3℃) / 충분(3℃ 이상)
  출발 여유   운행 첫 기록의 상한까지 여유(같은 구간)
  겹친 원인   co_causes(v2.7 정답표 열)
실행: python -m 이도겸.synth.conditions --synth <가상 폴더> [--out <폴더>]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from 이도겸.synth import realism as rz


def _band(x, lo, hi, names):
    return np.where(x < lo, names[0], np.where(x >= hi, names[2], names[1]))


def label(synth_dir):
    E = pd.read_csv(os.path.join(synth_dir, "events.csv"))
    T = pd.read_csv(os.path.join(synth_dir, "trips.csv")).set_index("trip")
    X = rz.long(rz.read(os.path.join(synth_dir, "synthetic_trips.csv"))).dropna(subset=["t"])
    X["t_min"] = X.el / 60.0
    rec = {k: (g.t_min.to_numpy(), g.t.to_numpy(float), float(g.hi.iat[0])) for k, g in X.groupby(["trip", "ch"])}
    E = E[pd.to_numeric(E.ch, errors="coerce").notna()].copy()
    E["chn"] = E.ch.astype(int)
    amb = E.trip.map(T.T_amb_mean)
    E["외기"] = np.where(amb >= 25, "더운 날", np.where(amb < 15, "선선한 날", "보통"))

    # 냉각기 상태(사건 시작 시점, 같은 운행)
    eq = E[E.type.isin(["failure", "degradation"])][["trip", "onset_min", "type", "params"]]
    eq_by = {tr: g for tr, g in eq.groupby("trip")}
    stops = E[E.type.isin(["unit_off_stop", "tamper_unit_off"])][["trip", "onset_min", "end_min"]]
    st_by = {tr: g for tr, g in stops.groupby("trip")}

    def unit_state(r):
        g = eq_by.get(r.trip)
        if g is not None:
            act = g[g.onset_min <= r.onset_min]
            if len(act):
                a = act.iloc[-1]
                if a.type == "failure" and '"complete": true' in str(a.params):
                    return "고장"
                return "성능 저하"
        if r.type == "door_open" and '"unit_off": true' in str(r.params):
            return "일시 정지"
        s = st_by.get(r.trip)
        if s is not None and ((s.onset_min <= r.onset_min) & (s.end_min >= r.onset_min)).any():
            return "일시 정지"
        return "정상"

    E["냉각기"] = [unit_state(r) for r in E.itertuples()]

    # 직전 여유·출발 여유·회복(기록값 기준)
    pre, start, rise, half = [], [], [], []
    for r in E.itertuples():
        x = rec.get((r.trip, r.chn))
        if x is None:
            pre.append(np.nan); start.append(np.nan); rise.append(np.nan); half.append(np.nan); continue
        t, y, up = x
        ok = np.abs(y) < 100
        t, y = t[ok], y[ok]
        start.append(up - y[0] if len(y) else np.nan)
        b = (t >= r.onset_min - 3) & (t < r.onset_min)
        y0 = float(np.median(y[b])) if b.any() else np.nan
        pre.append(up - y0)
        if r.type == "door_open" and np.isfinite(y0):
            w = (t >= r.onset_min) & (t <= r.end_min + 5)
            if w.any():
                k = np.argmax(np.where(w, y, -np.inf)); pk = y[k]; rs = pk - y0
                rise.append(rs)
                aft = np.flatnonzero((t > max(t[k], r.end_min)) & (t <= r.end_min + 60) & (y <= y0 + 0.5 * rs))
                half.append(float(t[aft[0]] - r.end_min) if (len(aft) and rs >= 1.0) else np.nan)
                continue
        rise.append(np.nan); half.append(np.nan)
    E["직전_여유_c"] = np.round(pre, 2); E["출발_여유_c"] = np.round(start, 2)
    E["직전여유"] = _band(E["직전_여유_c"].fillna(-99), 1.0, 3.0, ["상한 근처", "중간", "충분"])
    E["출발여유"] = _band(E["출발_여유_c"].fillna(-99), 1.0, 3.0, ["상한 근처", "중간", "충분"])
    E["문_상승_c"] = np.round(rise, 2); E["문_절반회복_분"] = half

    # 문 유형
    D = E[E.type.eq("door_open")].sort_values(["trip", "chn", "onset_min"])
    prev_end = D.groupby(["trip", "chn"]).end_min.shift(1)
    reopen = (D.onset_min - prev_end) < 5.0
    E["문유형"] = ""
    E.loc[D.index, "문유형"] = np.where(D.end_min - D.onset_min < 3, "짧게", np.where(D.end_min - D.onset_min >= 10, "오래", "보통"))
    E.loc[D.index[reopen.fillna(False).to_numpy()], "문유형"] = E.loc[D.index[reopen.fillna(False).to_numpy()], "문유형"] + "+회복 전 재개방"

    # 잦은 개방 누적 상승(위밋 서비스 문서의 AI 목표 '임계치 아래라도 문이 자주 열려 온도가 서서히 오르는 조짐', 윌로그 사례 B):
    #  같은 칸에서 문 열림이 10분 안 간격으로 3번 이상 이어지고(한 묶음), 묶음 안 '열기 직전 온도'가 처음보다 1℃ 이상 올라감.
    #  묶음의 첫 열림 때 아직 범위 안이었으면(직전 여유 > 0) '범위 안에서 시작한 누적 상승' = 미리 경고할 기회
    E["누적상승"] = ""; E["누적상승_c"] = np.nan; E["누적묶음"] = ""
    D = E[E.type.eq("door_open")].sort_values(["trip", "chn", "onset_min"])
    for (tr, ch), g in D.groupby(["trip", "chn"]):
        on, en, pre = g.onset_min.to_numpy(), g.end_min.to_numpy(), g["직전_여유_c"].to_numpy(float)
        start = 0
        for k in range(1, len(g) + 1):
            if k == len(g) or on[k] - en[k - 1] >= 10.0:
                if k - start >= 3 and np.isfinite(pre[start]) and np.isfinite(pre[k - 1]):
                    creep = pre[start] - pre[k - 1]                 # 여유가 줄어든 만큼 = 열기 직전 온도가 오른 만큼
                    if creep >= 1.0:
                        ix = g.index[start:k]
                        E.loc[ix, "누적상승"] = "범위 안에서 시작" if pre[start] > 0 else "이미 범위 밖에서 시작"
                        E.loc[ix, "누적상승_c"] = round(float(creep), 2)
                        E.loc[ix, "누적묶음"] = f"{tr}-{ch}-{int(on[start])}"
                start = k
    return E


def summarize(E):
    out = {}
    # 문 열림은 채점 여부(장비 사건과 겹치면 채점 제외)와 상관없이 쓴다 — 성능 저하·고장 중 문 열림이 바로 보고 싶은 경우다.
    #  배경 이탈(원인 모름)과 겹친 문 열림만 뺀다
    bgov = E["co_causes"].fillna("").str.contains("bg_episode") if "co_causes" in E else ~E.scored.astype(bool)
    D = E[E.type.eq("door_open") & ~bgov]
    tab = D.groupby(["문유형", "직전여유"]).agg(문열림=("event_id", "size"), 이탈비율=("caused_out", "mean")).round(3)
    out["문 유형 × 직전 여유 → 이탈 비율"] = tab
    tab2 = D.groupby(["냉각기"]).agg(문열림=("event_id", "size"), 이탈비율=("caused_out", "mean"),
                                    상승_중앙=("문_상승_c", "median"), 절반회복_중앙분=("문_절반회복_분", "median")).round(2)
    out["냉각기 상태별 문 열림(정상 대 성능 저하: 닫은 뒤 회복)"] = tab2
    tab3 = D.groupby(["외기"]).agg(문열림=("event_id", "size"), 이탈비율=("caused_out", "mean"), 상승_중앙=("문_상승_c", "median")).round(2)
    out["외기별 문 열림"] = tab3
    # 같은 조건(같은 문 유형·같은 냉각기 상태)인데 이탈 여부가 갈린 비율
    g = D.groupby(["문유형", "냉각기", "외기"]).caused_out.agg(["size", "mean"])
    g = g[g["size"] >= 20]
    out["같은 조건(문 유형·냉각기·외기)에서 이탈이 갈린 묶음"] = pd.DataFrame(
        {"묶음 수": [len(g)], "이탈 0%도 100%도 아닌 묶음": [int(((g["mean"] > 0) & (g["mean"] < 1)).sum())]})
    C = E[E["누적묶음"].ne("") & ~bgov]
    if len(C):
        grp = C.groupby("누적묶음").agg(시작=("누적상승", "first"), 상승=("누적상승_c", "first"), 이탈=("caused_out", "max"), 열림수=("event_id", "size"))
        out["잦은 개방 누적 상승 묶음(문 3번 이상, 10분 안 간격, 열기 직전 온도 1℃ 이상 상승)"] = grp.groupby("시작").agg(
            묶음=("이탈", "size"), 이탈한_묶음=("이탈", "mean"), 상승_중앙=("상승", "median"), 열림수_중앙=("열림수", "median")).round(2)
        Dn = D[~D.index.isin(C.index)]
        out["누적 상승 묶음 밖 문 열림(비교)"] = pd.DataFrame({"문열림": [len(Dn)], "이탈비율": [round(Dn.caused_out.mean(), 3)]})
    A = E[E.needs_action.astype(bool) & E.scored.astype(bool)]
    if "co_causes" in A:
        cc = A.co_causes.fillna("").ne("")
        out["대응 필요 사건 중 여러 조건이 겹친 것"] = pd.DataFrame({"대응필요": [len(A)], "겹침": [int(cc.sum())],
                                                     "겹침_이탈비율": [round(A[cc].caused_out.mean(), 3) if cc.any() else np.nan],
                                                     "단독_이탈비율": [round(A[~cc].caused_out.mean(), 3) if (~cc).any() else np.nan]})
    return out


def main(argv=None):
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    E = label(a.synth)
    out = a.out or a.synth
    os.makedirs(out, exist_ok=True)
    cols = ["trip", "ch", "event_id", "type", "onset_min", "end_min", "caused_out", "needs_action", "scored", "외기", "문유형", "냉각기",
            "직전여유", "직전_여유_c", "출발여유", "출발_여유_c", "문_상승_c", "문_절반회복_분", "누적상승", "누적상승_c", "누적묶음"] + (["co_causes"] if "co_causes" in E else [])
    E[cols].to_csv(os.path.join(out, "events_conditions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out, "conditions_summary.txt"), "w", encoding="utf-8") as f:
        for k, v in summarize(E).items():
            s = f"\n[{k}]\n{v.to_string()}\n"
            print(s); f.write(s)


if __name__ == "__main__":
    main()
