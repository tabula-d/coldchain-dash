"""E1 두 칸 패턴으로 경보 원인 나누기 (2026-11-30, 사전 등록 변경 16, 탐색 — 실데이터 학습·검증 구간만, 봉인 구간 쓰지 않음).

두 칸 기록이 있는 운행에서, 한 칸의 이탈이 시작되는 분(예냉 구간·길이 모름 제외)에 같은 시각 다른 칸의 직전 5분 변화를 본다.
  다른 칸 변화를 이탈 방향(상한 위면 오름, 하한 아래면 내림)으로 맞춘 값 = peer_move(℃/5분)
  동시 = peer_move ≥ θ (두 칸이 같은 방향으로 함께 움직임 — 공유 냉동기 정지·시동 꺼짐, 또는 큰 외기 유입 가설)
  한 칸만 = 그 밖 (그 칸만 — 그 칸의 문·증발기·설정 가설)
  실데이터에는 냉동기 상태가 없어 두 가설을 가르지 못한다. 칸 종류가 섞이므로 칸 종류 × 방향으로 나눠 봐야 한다(11-30 점검 정정, 사전 등록 기록).
θ 는 학습 구간에서 {0.5, 1.0, 1.5, 2.0} 중 '긴 이탈 비율 차이'가 가장 큰 값으로 정하고, 검증 구간에서 보고한다.
이탈 사건·긴 이탈·예냉 제외 정의는 이도겸/risk/long_exc.py(1안 정의) 그대로.
실행: python -m 이도겸.explore16.two_channel → out/explore16/two_channel.json, two_channel_events.csv
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.risk import long_exc as le
from 이도겸.routesim.vehicles import ROOT, split_ids

OUT = os.path.join(ROOT, "out", "explore16")
THETAS = (0.5, 1.0, 1.5, 2.0)


def events(L, R, vids, part):
    rows = []
    cls = R.set_index(["vid", "ch"]).cls
    for vid, g in L[L.vid.isin(vids)].groupby("vid"):
        if g.ch.nunique() != 2:
            continue
        G = {}
        for ch, gc in g.groupby("ch"):
            gr = le.grid(gc.sort_values("t_min"))
            if gr is not None:
                G[ch] = gr
        if len(G) != 2:
            continue
        for ch in G:
            peer = [c for c in G if c != ch][0]
            m, T, lo, hi = G[ch]; mp, Tp, lop, hip = G[peer]
            ev, info = le.channel(m, T, lo, hi)
            idx_p = {int(v): i for i, v in enumerate(mp)}
            for e in ev:
                if e["precool"] or e["censored"]:
                    continue
                M = int(m[e["s"]])
                if e["s"] < 5 or not np.isfinite(T[e["s"] - 5]):
                    continue
                own = (T[e["s"]] - T[e["s"] - 5]) * (1 if e["dir_hi"] else -1)
                i0, i1 = idx_p.get(M - 5), idx_p.get(M)
                if i0 is None or i1 is None or not (np.isfinite(Tp[i0]) and np.isfinite(Tp[i1])):
                    continue
                peer_move = (Tp[i1] - Tp[i0]) * (1 if e["dir_hi"] else -1)
                peer_out = bool((Tp[i1] > hip) or (Tp[i1] < lop))
                rows.append(dict(part=part, vid=int(vid), ch=int(ch), kind=e["kind"], peer_kind=le.kind_of(hip), dir_hi=e["dir_hi"],
                                 long=bool(e["long"]), length=int(e["length"]), own_move=float(own), peer_move=float(peer_move),
                                 peer_out=peer_out, cls=cls.get((vid, ch), "na")))
    return pd.DataFrame(rows)


def summarize(E, theta):
    E = E.assign(동시=E.peer_move >= theta)
    out = {}
    for lab, g in E.groupby("동시"):
        out["동시" if lab else "한칸만"] = dict(n=int(len(g)), 긴이탈_비율=float(g.long.mean()), 길이_중앙=float(g.length.median()),
                                               만성칸_비율=float((g.cls == "chronic").mean()), 상한위_비율=float(g.dir_hi.mean()))
    return out


def boot_diff(E, theta, n=2000, seed=0):
    """운행 단위 부트스트랩: P(긴|한칸만) − P(긴|동시)."""
    E = E.assign(동시=E.peer_move >= theta)
    vids = E.vid.unique(); by = {v: g for v, g in E.groupby("vid")}; rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        X = pd.concat([by[v] for v in rng.choice(vids, len(vids))], ignore_index=True)
        a, b = X[~X.동시].long.mean(), X[X.동시].long.mean()
        d.append(a - b)
    return [float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, _ = split_ids(L.vid.unique())                       # 봉인 구간은 쓰지 않는다
    Etr, Eva = events(L, R, tr, "학습"), events(L, R, va, "검증")
    sel = {}
    for th in THETAS:
        s = summarize(Etr, th)
        if "동시" in s and "한칸만" in s:
            sel[th] = abs(s["한칸만"]["긴이탈_비율"] - s["동시"]["긴이탈_비율"])
    theta = max(sel, key=sel.get)
    res = dict(theta=theta, theta_후보_학습차이=sel, 학습=summarize(Etr, theta), 검증=summarize(Eva, theta),
               검증_차이_95=boot_diff(Eva, theta), 사건수=dict(학습=len(Etr), 검증=len(Eva)),
               검증_칸종류별={f"{k}|{pk}": summarize(g, theta) for (k, pk), g in Eva.groupby(["kind", "peer_kind"]) if len(g) >= 30},
               검증_칸종류별_차이_95={f"{k}|{pk}": boot_diff(g, theta) for (k, pk), g in Eva.groupby(["kind", "peer_kind"]) if len(g) >= 30})   # 한칸만 − 동시
    pd.concat([Etr, Eva]).to_csv(os.path.join(OUT, "two_channel_events.csv"), index=False, encoding="utf-8-sig")
    json.dump(res, open(os.path.join(OUT, "two_channel.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
