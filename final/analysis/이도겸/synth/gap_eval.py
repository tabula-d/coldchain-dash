"""공백·백필 평가(v2.3, 2026-11-27): 콜드아이 구조(기사 폰 BLE 중계, 메모리 링커 백필)에서 생기는 문제를 잰다.

1) 백필 지연: 알림은 데이터가 서버에 도착한 뒤에만 나갈 수 있다. 백필 구간의 기록으로 판단한 알림은 재연결 시각까지 늦어진다.
2) E7 공백 경보: 기록이 유실된 공백(앱 꺼짐)에 엔진 E7이 나가나. 냉동기가 함께 꺼진 '위험한 공백'과 나머지를 나눠 본다.
3) E9 소급 경보(제안): 늦게 도착한 백필 기록 안에 범위 이탈이 있으면 도착 즉시 1건 알린다("늦게 확인됨").
"""
import numpy as np
import pandas as pd

from coldeye.core.evaluate import current_rule


def segments(arr):
    """arrivals.csv(trip, ch, t_min, arrival_min) → 백필 구간(trip, ch, start, end, arrival)."""
    if arr is None or not len(arr):
        return pd.DataFrame(columns=["trip", "ch", "start", "end", "arrival"])
    return arr.groupby(["trip", "ch", "arrival_min"]).t_min.agg(["min", "max"]).reset_index().rename(
        columns={"arrival_min": "arrival", "min": "start", "max": "end"})


def apply_arrival(al, seg):
    """알림 측정 시각이 백필 구간 안이면 알림 시각을 도착 시각 뒤로 민다."""
    if not len(al) or not len(seg):
        return al.copy()
    al = al.copy(); idx = seg.groupby(["trip", "ch"]).indices
    t_new = al.t_alert.to_numpy(float).copy()
    for i, (v, c, tm) in enumerate(zip(al.vid.values, al.ch.values, al.t_meas.values)):
        ix = idx.get((v, c))
        if ix is None:
            continue
        s = seg.iloc[ix]
        hit = s[(s.start <= tm + 1e-9) & (tm <= s.end + 1e-9)]
        if len(hit):
            t_new[i] = max(t_new[i], float(hit.arrival.max()))
    al["t_alert"] = t_new
    return al


def e9_retro(Ls, seg):
    """E9 소급 경보: 백필 구간 기록에 범위 이탈이 있으면 도착 시각에 1건."""
    rows = []
    if not len(seg):
        return pd.DataFrame(columns=["vid", "ch", "t_meas", "t_alert", "level"])
    key = Ls.groupby(["vid", "ch"]).indices
    for r in seg.itertuples():
        ix = key.get((r.trip, r.ch))
        if ix is None:
            continue
        g = Ls.iloc[ix]
        m = (g.t_min >= r.start) & (g.t_min <= r.end) & g.out.astype(bool)
        if m.any():
            rows.append((r.trip, r.ch, float(g.t_min[m].iloc[0]), float(r.arrival), "E9 소급 확인"))
    return pd.DataFrame(rows, columns=["vid", "ch", "t_meas", "t_alert", "level"])


def evaluate_gaps(Ls, E, A_engine, arr, cfg):
    """반환: (요약 dict, 표들)."""
    seg = segments(arr)
    E = E.copy()
    gaps = E[E.type.isin(["data_gap", "gap_backfill"])].copy()
    gaps["unit_off"] = gaps.params.str.contains('"unit_off": true')
    out = {}
    # 1) 백필 지연: 현행(도착 시각 반영)·엔진 알림
    Lc = Ls.copy()
    if len(arr):
        m = arr.rename(columns={"trip": "vid"}).set_index(["vid", "ch", "t_min"]).arrival_min
        k = pd.MultiIndex.from_arrays([Lc.vid, Lc.ch, Lc.t_min])
        a = m.reindex(k).to_numpy()
        Lc["arrival_min"] = np.where(np.isnan(a), Lc.arrival_min, a)
    cur0, cur1 = current_rule(Ls, cfg, "vehicle"), current_rule(Lc, cfg, "vehicle")
    eng0 = A_engine[A_engine.level.isin(["2차(관리자)", "E5 설정 오류"])]
    eng1 = apply_arrival(eng0, seg)
    for nm, a0, a1 in (("현행: 차량 20분", cur0, cur1), ("엔진: 2차 + E5", eng0, eng1)):
        a1 = a1.reset_index(drop=True); a0 = a0.reset_index(drop=True)
        late = (a1.t_alert.values - a0.t_alert.values[:len(a1)]) if len(a0) == len(a1) else np.array([])
        out[nm] = dict(알림=len(a1), 늦어진_알림=int((late > 0.5).sum()) if len(late) else None,
                       늦어진_비율=round(float((late > 0.5).mean()), 3) if len(late) else None,
                       늦어진_알림의_지연_중앙_분=round(float(np.median(late[late > 0.5])), 1) if (len(late) and (late > 0.5).any()) else None)
    # 2) E7 공백 경보: 유실 공백(10분 이상)에 E7이 [시작, 끝+10] 안에 났나
    e7 = A_engine[A_engine.level == "E7 공백"]
    idx = e7.groupby(["vid", "ch"]).t_alert.apply(np.sort).to_dict() if len(e7) else {}
    lost = gaps[(gaps.type == "data_gap") & ((gaps.end_min - gaps.onset_min) >= 10)]
    hit = []
    for r in lost.itertuples():
        ts = idx.get((r.trip, r.ch), np.array([]))
        h = ts[(ts >= r.onset_min) & (ts <= r.end_min + 10)]
        hit.append((len(h) > 0, float(h[0] - r.onset_min) if len(h) else np.nan))
    lost = lost.assign(e7=[h for h, _ in hit], e7_delay=[d for _, d in hit])
    out["E7 유실 공백(10분 이상)"] = lost.groupby("unit_off").agg(공백=("e7", "size"), E7_비율=("e7", "mean"),
                                                                 지연_중앙=("e7_delay", "median"),
                                                                 공백뒤_최대폭=("max_excess_c", "median")).round(3).reset_index().to_dict("records")
    # 3) E9 소급 경보
    e9 = e9_retro(Ls, seg)
    bf = gaps[gaps.type == "gap_backfill"]
    out["백필 구간"] = dict(구간=int(len(seg)), 그중_이탈_포함=int(len(e9)),
                         냉동기_정지_동반=int(bf.unit_off.sum()), 평균_길이_분=round(float((bf.end_min - bf.onset_min).mean()), 1) if len(bf) else None)
    # 4) 공백 뒤 온도 변화(실데이터와 비교용): 유실 공백 앞뒤 기록 차
    return out, dict(e9=e9, lost=lost, seg=seg)
