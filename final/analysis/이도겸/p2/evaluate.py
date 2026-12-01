"""E8(P2 조기 발견 감지기) 평가: 실데이터(성능 근거) + 가상데이터(원인별 시험).

순환 방지:
- 임계값은 '조정 세트'(가상데이터 seed 1 enriched + 실데이터 검증 구간)에서만 고른다.
- 보고는 '평가 세트'(가상데이터 seed 0 v2.2 enriched·real-rate + 실데이터 평가 구간)에서 한다.
- 실데이터에는 원인 정답이 없으므로, 실데이터에서는 '나빠지지 않는가'(알림 수, 중대 이탈 포착·선행 시간, 사건 없는 알림)를 본다.

실행: python -m 이도겸.p2.evaluate --tune 이도겸/data/v2.2s1/enriched --test 이도겸/data/v2.2/enriched [--test2 이도겸/data/v2.2/real-rate]
"""
import argparse
import itertools
import json
import os
import pickle

import numpy as np
import pandas as pd

from coldeye.core.evaluate import current_rule, events, summarize
from coldeye.real.data import channel_runs, read_raw, to_long
from coldeye.real.engine import prepare, real_config, split_trips
from 이도겸.p2.early import DEFAULT, detect, features
from 이도겸.synth import engine_eval as ee

ENG = ["2차(관리자)", "E5 설정 오류"]
ENG_ALL = ["1차(기사)", "2차(관리자)", "E5 설정 오류", "E7 공백"]
TYPES_ACT = ["unit_off_stop", "failure", "degradation"]
TYPES_NORMAL = ["door_open", "defrost"]


def _cat(*als):
    a = [x[["vid", "ch", "t_meas", "t_alert"]] for x in als if len(x)]
    return pd.concat(a, ignore_index=True).sort_values(["vid", "ch", "t_alert"]) if a else als[0]


def real_set(L, vids, B, cfg, empty):
    Lx = L[L.vid.isin(vids)]
    d = prepare(Lx)
    ev = events(d[d.arrival_min.notna()], cfg)
    hours = (d.groupby("vid").t_min.max() - d.groupby("vid").t_min.min()).clip(lower=1).sum() / 60
    A = ee.engine_alerts(Lx, B, cfg, empty)
    return dict(L=Lx, ev=ev, hours=hours, A=A, cur=current_rule(Lx, cfg, "vehicle"))


def real_report(R, P, cfg):
    eng = R["A"][R["A"].level.isin(ENG)]
    rows = [summarize("현행: 차량 20분", R["ev"], R["cur"], R["hours"], cfg.eval_before_min),
            summarize("엔진: 2차 + E5", R["ev"], eng, R["hours"], cfg.eval_before_min),
            summarize("E8 단독", R["ev"], P, R["hours"], cfg.eval_before_min),
            summarize("엔진: 2차 + E5 + E8", R["ev"], _cat(eng, P), R["hours"], cfg.eval_before_min)]
    return pd.DataFrame(rows)


def synth_set(path, B, cfg, empty):
    Ls = to_long(read_raw(os.path.join(path, "synthetic_trips.csv")))
    E = pd.read_csv(os.path.join(path, "events.csv"), encoding="utf-8-sig")
    for c in ("scored", "detectable", "caused_out", "needs_action"):
        if c in E and E[c].dtype == object:
            E[c] = E[c].astype(str).str.lower().eq("true")
    A = ee.engine_alerts(Ls, B, cfg, empty)
    hours = (Ls.groupby("vid").t_min.max() - Ls.groupby("vid").t_min.min()).clip(lower=1).sum() / 60
    return dict(L=Ls, E=E, A=A, hours=hours, cur=current_rule(Ls, cfg, "vehicle"))


def synth_report(S, P):
    E = S["E"]; Sx = E[E.scored & E.detectable]
    eng = S["A"][S["A"].level.isin(ENG)]; engall = S["A"][S["A"].level.isin(ENG_ALL)]
    sets = {"현행: 차량 20분": S["cur"], "엔진: 2차 + E5": eng, "E8 단독": P, "엔진: 2차 + E5 + E8": _cat(eng, P),
            "엔진: 전체 + E8": _cat(engall, P)}
    H = pd.concat([ee.hit_table(Sx, al, nm) for nm, al in sets.items()], ignore_index=True)
    H = H.merge(Sx[["event_id", "ch", "type", "needs_action"]], on=["event_id", "ch"])
    rows = []
    for nm in sets:
        h = H[H.방식 == nm]
        r = {"방식": nm, "알림_10시간당": round(len(sets[nm]) / S["hours"] * 10, 2)}
        for t in TYPES_NORMAL:
            r[f"{t} 오경보"] = round(float(h[h.type == t].alerted.mean()), 3)
        for t in TYPES_ACT + ["precool", "overcool"]:
            hh = h[(h.type == t) & h.needs_action]
            r[f"{t} 포착(대응필요 {len(hh)})"] = round(float(hh.alerted.mean()), 3) if len(hh) else np.nan
            r[f"{t} 지연"] = round(float(hh.delay.median()), 1) if hh.alerted.any() else np.nan
            r[f"{t} 이탈전"] = round(float(hh.before_out.mean()), 3) if len(hh) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def objective(SR, RR):
    """조정 목표: 장비·운영 문제(대응 필요) 포착 평균 ↑, 단 문 개방·제상 오경보 +3%p 이하, 실데이터 알림 +1.0/10h 이하."""
    e, b = SR.set_index("방식").loc["엔진: 2차 + E5 + E8"], SR.set_index("방식").loc["엔진: 2차 + E5"]
    catch = np.nanmean([e[c] for c in e.index if "포착" in c and any(t in c for t in TYPES_ACT)])
    fa = max(e[f"{t} 오경보"] - b[f"{t} 오경보"] for t in TYPES_NORMAL)
    rr = RR.set_index("방식")
    extra = rr.loc["엔진: 2차 + E5 + E8", "알림_10시간당_대당"] - rr.loc["엔진: 2차 + E5", "알림_10시간당_대당"]
    ok = (fa <= 0.03) and (extra <= 1.0)
    return (catch if ok else -1.0), dict(포착=round(float(catch), 3), 오경보_증가=round(float(fa), 3), 실데이터_알림증가=round(float(extra), 2))


GRID = dict(a1=[1.0, 1.5], s1=[0.07, 0.1, 0.15], c1=[0.4, 0.55, 0.7], H=[20.0, 40.0], s3=[0.02, 0.03, 0.05], c3=[0.6, 0.8])


def tune(SY, RV, grid=GRID, log=print):
    best, rows = None, []
    keys = list(grid)
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        SR = synth_report(SY, detect(None, p, SY["F"])); RR = real_report(RV, detect(None, p, RV["F"]), RV["cfg"])
        score, info = objective(SR, RR)
        rows.append(dict(**p, 점수=score, **info))
        if best is None or score > best[0]:
            best = (score, p)
    T = pd.DataFrame(rows).sort_values("점수", ascending=False)
    log(T.head(10).to_string(index=False))
    return best[1], T


def frontier(SY, RV, grid, log=print):
    """조합마다 (실데이터 알림 증가, 가상 포착, 오경보 증가)를 내고, 알림 증가 구간별 최고 포착 조합(파레토)을 고른다."""
    keys = list(grid); rows = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        SR = synth_report(SY, detect(None, p, SY["F"])); RR = real_report(RV, detect(None, p, RV["F"]), RV["cfg"])
        _, info = objective(SR, RR)
        rr = RR.set_index("방식")
        info["E8_사건없는_알림"] = rr.loc["E8 단독", "사건없는_알림"]
        rows.append(dict(**p, **info))
    T = pd.DataFrame(rows)
    T = T.sort_values(["실데이터_알림증가", "포착"], ascending=[True, False])
    best, front = -1, []
    for _, r in T.iterrows():
        if r.포착 > best and r.오경보_증가 <= 0.05:
            front.append(r); best = r.포착
    F = pd.DataFrame(front)
    log(F.to_string(index=False))
    return T, F


# ───────── 빠른 조정(2026-11-27): 조합마다 무거운 실데이터 사건 대조 없이 고른다 ─────────
def _windows(S, types):
    E = S["E"]; X = E[E.scored & E.detectable & E.type.isin(types)]
    if "needs_action" in X and not set(types) <= set(TYPES_NORMAL):   # 정상 운영(문 개방·제상)은 오경보를 세므로 거르지 않는다
        X = X[X.needs_action]
    return X


def fast_rate(S, X, al, slack=5.0):
    """사건 창 [시작, 끝+slack] 안에 알림이 있는 비율."""
    if not len(X):
        return np.nan
    idx = al.groupby(["vid", "ch"]).t_alert.apply(np.sort).to_dict() if len(al) else {}
    hit = 0
    for v, c, s, e in zip(X.trip.values, X.ch.values, X.onset_min.values, X.end_min.values):
        ts = idx.get((v, c))
        if ts is not None:
            j = np.searchsorted(ts, s)
            hit += int(j < len(ts) and ts[j] <= e + slack)
    return hit / len(X)


def fast_frontier(SY, RV, grid, log=print):
    eng = SY["A"][SY["A"].level.isin(ENG)][["vid", "ch", "t_meas", "t_alert"]]
    XA = _windows(SY, TYPES_ACT); XN = {t: _windows(SY, [t]) for t in TYPES_NORMAL}
    base_c = {t: fast_rate(SY, XA[XA.type == t], eng) for t in TYPES_ACT}
    base_n = {t: fast_rate(SY, XN[t], eng) for t in TYPES_NORMAL}
    keys = list(grid); rows = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        p = dict(zip(keys, vals))
        Ps = detect(None, p, SY["F"]); Pr = detect(None, p, RV["F"])
        comb = _cat(eng, Ps)
        catch = {t: fast_rate(SY, XA[XA.type == t], comb) for t in TYPES_ACT}
        fa = max(fast_rate(SY, XN[t], comb) - base_n[t] for t in TYPES_NORMAL)
        rows.append(dict(**{k: (str(v) if isinstance(v, tuple) else v) for k, v in p.items()},
                         포착=round(float(np.nanmean(list(catch.values()))), 3), **{f"{t}_포착": round(catch[t], 3) for t in TYPES_ACT},
                         오경보_증가=round(float(fa), 3), 실데이터_알림증가=round(len(Pr) / RV["hours"] * 10, 2)))
    T = pd.DataFrame(rows).sort_values(["실데이터_알림증가", "포착"], ascending=[True, False])
    best, front = -1, []
    for _, r in T.iterrows():
        if r.포착 > best and r.오경보_증가 <= 0.05:
            front.append(r); best = r.포착
    F = pd.DataFrame(front)
    log(f"기준(엔진 2차+E5) 포착: {base_c} / 오경보: {base_n}")
    log(F.to_string(index=False))
    return T, F
