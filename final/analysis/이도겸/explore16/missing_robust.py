"""E5 경보의 결측 강건성 (사전 등록 변경 22, 2026-11-30 밤, 탐색 — 검증 구간만).

검증 구간(운행번호 60~80%) 실데이터 기록을 인위로 지우고(기록 없음 = 실시간 공백), 고정된 값(params.json·modelA)으로
기준선과 제안 체계(SELECTED)를 다시 계산한 뒤, 지우기 전 자료의 긴 이탈을 정답으로 채점한다.
상황: 무작위 5·10·20·30% · 연속 공백 10·30·60분(전체 분의 약 10%) · 센서 고장(채널 운행 10%, 10~90% 지점부터 끝까지) ·
     이탈 구간 공백(정답 긴 이탈의 50%, 시작 10분 전 ~ 시작 20분 뒤). 상황마다 난수 2개.
봉인 구간(80~100%)은 읽지 않는다(split_ids 의 '검증'만).
실행: python -m 이도겸.explore16.missing_robust → out/explore16/missing_robust.csv
      python -m 이도겸.explore16.missing_robust --variant → missing_robust_gaptol.csv (변경 22-1: 결측 허용 B 변형과 원래 체계, 포착 창 +1분 민감도)
      python -m 이도겸.explore16.missing_robust --joint → missing_robust_joint.csv (변경 22-3: 무작위·연속을 차량 단위로 — 같은 분의 두 칸을 함께 지움)
"""
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

from 이도겸.alarm import data as D
from 이도겸.alarm import run as AR
from 이도겸.risk import long_exc as le

OUT = os.path.join(D.ROOT, "out", "explore16")
SCEN = [("없음", 0.0)] + [("무작위", r) for r in (0.05, 0.10, 0.20, 0.30)] + [("연속", b) for b in (10, 30, 60)] + [("센서 고장", 0.10), ("이탈 구간", 0.5)]
SEEDS = (1, 2)


def make_mask(L, kind, x, rng, Etrue, joint=False):
    """지울 행(bool, L 행 순서). joint: 무작위·연속을 (운행, 분) 단위로 — 같은 분의 모든 칸을 함께(통신 결측)."""
    n = len(L)
    if kind == "없음":
        return np.zeros(n, bool)
    t = np.round(L.t_min.to_numpy()).astype(int)
    if kind == "무작위":
        if not joint:
            return rng.random(n) < x
        key = pd.MultiIndex.from_arrays([L.vid.to_numpy(), t])
        u = key.unique(); drop = pd.Series(rng.random(len(u)) < x, index=u)
        return drop.reindex(key).to_numpy()
    grp = (L.groupby(["vid"], sort=False) if (joint and kind == "연속") else L.groupby(["vid", "ch"], sort=False)).ngroup().to_numpy()
    df = pd.DataFrame(dict(g=grp, t=t, i=np.arange(n)))
    m = np.zeros(n, bool)
    if kind == "연속":                                            # 분마다 x분 공백이 시작할 확률 0.10/x → 전체의 약 10%
        for _, d in df.groupby("g", sort=False):
            tt = d.t.to_numpy(); t0, t1 = tt.min(), tt.max()
            starts = np.flatnonzero(rng.random(t1 - t0 + 1) < 0.10 / x)
            if len(starts):
                hit = np.zeros(t1 - t0 + 1 + int(x), bool)
                for s in starts:
                    hit[s:s + int(x)] = True
                m[d.i.to_numpy()[hit[tt - t0]]] = True
        return m
    if kind == "센서 고장":
        for _, d in df.groupby("g", sort=False):
            if rng.random() < x:
                tt = d.t.to_numpy(); cut = tt.min() + rng.uniform(0.1, 0.9) * (tt.max() - tt.min())
                m[d.i.to_numpy()[tt >= cut]] = True
        return m
    if kind == "이탈 구간":
        X = Etrue[Etrue.long & ~Etrue.precool]
        X = X[rng.random(len(X)) < x]
        win = {(r.trip, r.ch, mm) for r in X.itertuples() for mm in range(int(r.start_m) - 10, int(r.start_m) + 21)}
        k = zip(L.vid.to_numpy(), L.ch.to_numpy(), t)
        return np.fromiter((kk in win for kk in k), bool, n)
    raise ValueError(kind)


_ORIG_B = AR.alerts_B


def alerts_B_gaptol(G, Es, thrB):
    """변경 22-1(탐색): 기록 없는 분은 직전 관측 상태를 MERGE(5)분까지 이어 본다. 나머지는 run.alerts_B 와 같다."""
    st = pd.Series(np.where(G.obs.to_numpy(), G.out.to_numpy().astype(float), np.nan), index=G.index)
    carry = st.groupby([G.trip, G.ch], sort=False).ffill(limit=le.MERGE).fillna(0).astype(bool).to_numpy()
    k = G.k.to_numpy(float); ev = G.ev.to_numpy()
    th = np.where(G.kind.to_numpy() == "frozen", thrB["frozen"], thrB["chilled"])
    c = (ev >= 0) & (G.out.to_numpy() | (~G.obs.to_numpy() & carry)) & G.active.to_numpy() & (k >= th)
    X = G.loc[c, ["trip", "ch", "ev", "m"]].groupby(["trip", "ch", "ev"]).m.min().reset_index()
    ok = Es[Es.stable0].set_index(["trip", "ch", "ev"]).index
    X = X[pd.MultiIndex.from_frame(X[["trip", "ch", "ev"]]).isin(ok)]
    return pd.DataFrame(dict(trip=X.trip, ch=X.ch, t=X.m, typ="② B 지속"))


def cap_wide(alerts, X, extra=1):
    """등록 포착 창을 extra분 넓힌 포착률(시작 10분 전 ~ 시작 + D/2 + extra)."""
    lg = X[X.long]
    al = alerts.groupby(["trip", "ch"]).t.apply(lambda v: np.asarray(v, float)).to_dict()
    hit = [bool(((ts := al.get((r.trip, r.ch), np.array([]))) >= r.start_m - le.LEAD).__and__(ts <= r.start_m + r.D // 2 + extra).any()) for r in lg.itertuples()]
    return float(np.mean(hit)) if hit else np.nan


def setup_signal_degraded(ids, gone):
    """run.setup_signal 과 같은 계산에서 지운 기록(gone: (trip, ch, 분) 집합)만 비운다."""
    from 이도겸.loss.always_out import channel_table, early_signal
    from 이도겸.loss.team_def import classify, load_long
    Lt = load_long(); Lt = Lt[Lt.trip.isin(ids)].copy()
    if gone:
        k = zip(Lt.trip.to_numpy(), Lt.ch.to_numpy(), np.round(Lt.el.to_numpy() / 60.0).astype(int))
        drop = np.fromiter((kk in gone for kk in k), bool, len(Lt))
        Lt.loc[drop, "T"] = np.nan
    T, C = channel_table(classify(Lt))
    s = early_signal(C, 30.0).reindex(T.index).fillna(False)
    always = ~T.anyin & (T.n > 0)
    return pd.DataFrame(dict(signal=s, always=always, dev=T.dev, usage=T.usage))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    joint = "--joint" in sys.argv
    variant = "--variant" in sys.argv or joint
    scen = ([("없음", 0.0)] + [("무작위", r) for r in (0.05, 0.10, 0.20, 0.30)] + [("연속", b) for b in (10, 30, 60)]) if joint else         ([("없음", 0.0), ("무작위", 0.10), ("무작위", 0.20), ("연속", 10), ("이탈 구간", 0.5)] if variant else SCEN)
    fout = os.path.join(OUT, "missing_robust_joint.csv" if joint else "missing_robust_gaptol.csv" if variant else "missing_robust.csv")
    os.makedirs(OUT, exist_ok=True)
    raw, L, R = D.load(); ids = D.split_ids(raw, L)["검증"]
    Lv = L[L.vid.isin(ids)].reset_index(drop=True)
    Et, Gt = D.grid_part(L, ids, "검증")                         # 정답(지우기 전)
    P = json.load(open(AR.PARAMS, encoding="utf-8"))
    clf = pickle.load(open(os.path.join(D.CACHE, "modelA.pkl"), "rb"))
    h = D.trip_hours(L, ids)
    rows = []
    for kind, x in scen:
        for sd in (SEEDS if kind != "없음" else (0,)):
            t0 = time.time(); rng = np.random.default_rng(1000 * sd + 7)
            m = make_mask(Lv, kind, x, rng, Et, joint=joint)
            Ld = Lv.copy()
            Ld.loc[m, "T"] = np.nan; Ld.loc[m, "missing"] = True; Ld.loc[m, "out"] = False; Ld.loc[m, "arrival_min"] = np.nan
            if m.any():
                Eg, Gg = le.build(D.le_input(Ld, ids)); Gg = D.add_features(Gg)
                gone = set(zip(Lv.vid.to_numpy()[m], Lv.ch.to_numpy()[m], np.round(Lv.t_min.to_numpy()[m]).astype(int)))
            else:
                Eg, Gg, gone = Et, Gt, set()
            S = AR.setup_signal(ids) if not gone else setup_signal_degraded(ids, gone)
            for bv in ((("원래", _ORIG_B), ("결측 허용 B", alerts_B_gaptol)) if variant else (("원래", _ORIG_B),)):
                AR.alerts_B = bv[1]
                try:
                    _, st = AR.evaluate_part("검증", ids, Ld, Eg, Gg, P, clf, S)
                finally:
                    AR.alerts_B = _ORIG_B
                for nm in (AR.BASE, AR.SELECTED):
                    if nm == AR.BASE and bv[0] != "원래":
                        continue
                    r, X = D.score(st[nm], Et, Gt, h)              # 정답 = 지우기 전 사건
                    lab = "기준선" if nm == AR.BASE else ("제안 체계" if bv[0] == "원래" else "제안 체계(결측 허용 B)")
                    rows.append(dict(상황=kind, 값=x, 씨드=sd, 지운비율=float(m.mean()), 방식=lab,
                                     경보_10h=r["경보_10h"], 포착률_등록=r["포착률_등록"], 포착률=r["포착률"], 리드_중앙=r["리드_중앙"], 덮음=r["℃분_덮음"],
                                     포착률_냉장=r["포착률_냉장"], 포착률_냉동=r["포착률_냉동"], **({"포착률_창+1분": cap_wide(st[nm], X)} if variant else {})))
            print(kind, x, sd, f"지움 {m.mean():.3f}", [(q["방식"], round(q["경보_10h"], 2), round(q["포착률_등록"], 3)) for q in rows[-3:]], f"{time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(fout, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
