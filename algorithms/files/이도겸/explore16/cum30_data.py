"""E3 30분 누적 이탈량 예측 — 실데이터 자료 만들기 (2026-11-30, 사전 등록 변경 16).

칸(운행·채널)마다 1분 격자(이도겸/risk/long_exc.grid, 1안 정의)에서, 예냉 구간(처음으로 범위 안 5분 연속 전)이 끝난 뒤 5분 간격 시점.
목표: 다음 30분(시점 다음 분부터 30분) 범위 밖 정도 합(℃·분). 그 30분 중 관측 28분 미만이면 뺀다.
입력은 그 시점까지의 기록만(미래를 보지 않음).
  A 온도 이력(팀원 모델의 TEMP와 같은 뜻): 온도, 상한까지·하한까지 거리, 지금 이탈 정도, 냉동 여부, 이탈 지속 분, 1·5·10분 변화, 최근 30분 최대 이탈
  B 팀원 변수 중 실데이터에 있는 것: 두 칸(다른 칸 있음, 다른 칸 이탈 정도, 다른 칸 5분 변화, 두 칸 동시 2℃/5분 이상 상승),
    냉각 반응 대리(온도만): 최근 30분 가장 빠른 1분 하강, 최근 30분 최고점 대비 지금까지 내려온 폭, 최근 30분 톱니 폭(최고 − 최저), 최근 30분 1분 1℃ 이상 급상승 횟수
GRU 입력 열: 최근 30분 1분 값(온도 − 상한, 온도 − 하한, 다른 칸 5분 변화 맞춤값, 관측 여부).
실행: python -m 이도겸.explore16.cum30_data --part 학습|검증|가상학습|가상검증 → out/explore16/cum30_<part>.pkl   (봉인은 사전 등록·봉인 열기 뒤 한 번만: --part 봉인)
"""
import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.risk import long_exc as le
from 이도겸.routesim.vehicles import ROOT, split_ids

OUT = os.path.join(ROOT, "out", "explore16")
H, STEP, WIN = 30, 5, 30
A_COLS = ["T", "to_hi", "to_lo", "excess", "frozen", "dur", "ch1", "ch5", "ch10", "maxex30"]
B_COLS = A_COLS + ["peer_has", "peer_excess", "peer_ch5", "both_rise", "fast_cool30", "drop_from_peak30", "saw30", "spikes30"]


def chan_arrays(gr):
    m, T, lo, hi = gr
    obs = np.isfinite(T)
    ex = np.where(obs, np.maximum(0, np.maximum(T - hi, lo - T)), np.nan)
    return m, T, lo, hi, obs, ex


def build(L, vids, part):
    rows, seqs = [], []
    for vid, g in L[L.vid.isin(vids)].groupby("vid"):
        G = {}
        for ch, gc in g.groupby("ch"):
            gr = le.grid(gc.sort_values("t_min"))
            if gr is not None:
                G[ch] = chan_arrays(gr)
        for ch, (m, T, lo, hi, obs, ex) in G.items():
            ev, info = le.channel(m, T, lo, hi)
            peer = [c for c in G if c != ch]
            if peer:
                mp, Tp, lop, hip, obsp, exp_ = G[peer[0]]
                off = int(m[0] - mp[0])                       # 같은 분 맞추기: 다른 칸 위치 = 이 칸 위치 + off
            n = len(T); frozen = int(info["kind"] == "frozen")
            for i in range(max(info["pc_end"], WIN), n - H, STEP):
                fut = ex[i + 1:i + 1 + H]
                if np.isfinite(fut).sum() < H - 2 or not obs[i]:
                    continue
                y = float(np.nansum(fut))
                w = slice(i - WIN + 1, i + 1)
                Tw = T[w]; d1 = np.diff(Tw)
                def chg(k):
                    return float(T[i] - T[i - k]) if np.isfinite(T[i - k]) else np.nan
                dur = 0
                j = i
                while j >= 0 and np.isfinite(ex[j]) and ex[j] > 0:
                    dur += 1; j -= 1
                r = dict(part=part, vid=int(vid), ch=int(ch), i=int(i), y=y, T=float(T[i]), to_hi=float(hi - T[i]), to_lo=float(T[i] - lo),
                         excess=float(ex[i]), frozen=frozen, dur=dur, ch1=chg(1), ch5=chg(5), ch10=chg(10), maxex30=float(np.nanmax(ex[w])),
                         fast_cool30=float(np.nanmin(d1)) if np.isfinite(d1).any() else np.nan,
                         drop_from_peak30=float(np.nanmax(Tw) - T[i]), saw30=float(np.nanmax(Tw) - np.nanmin(Tw)),
                         spikes30=int(np.nansum(d1 >= 1.0)))
                pk = np.full(WIN, np.nan)
                if peer:
                    ip = i + off
                    if 5 <= ip < len(Tp) and np.isfinite(Tp[ip]):
                        pch5 = float(Tp[ip] - Tp[ip - 5]) if np.isfinite(Tp[ip - 5]) else np.nan
                        r.update(peer_has=1, peer_excess=float(exp_[ip]), peer_ch5=pch5,
                                 both_rise=int(np.isfinite(pch5) and pch5 >= 2.0 and np.isfinite(r["ch5"]) and r["ch5"] >= 2.0))
                        a0 = ip - WIN + 1
                        if a0 >= 5:
                            pk = Tp[a0:ip + 1] - Tp[a0 - 5:ip - 4]
                    else:
                        r.update(peer_has=0, peer_excess=np.nan, peer_ch5=np.nan, both_rise=0)
                else:
                    r.update(peer_has=0, peer_excess=np.nan, peer_ch5=np.nan, both_rise=0)
                rows.append(r)
                seqs.append(np.c_[Tw - hi, Tw - lo, pk, np.isfinite(Tw).astype(float)].astype(np.float32))
    D = pd.DataFrame(rows); D["seq"] = seqs
    return D


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, choices=["학습", "검증", "봉인", "가상학습", "가상검증"]); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.part.startswith("가상"):                         # 가상데이터 v2.7 context(배경 = 실데이터 학습 구간 운행만) — 같은 입력만 만든다
        sp = {"가상학습": "train", "가상검증": "val"}[a.part]
        M = pd.read_csv(os.path.join(ROOT, "out", "v27_splits", sp, "context", "minute_labels.csv"), usecols=["trip", "ch", "t_min", "T", "lower", "upper", "rec_state"])
        M.loc[M.rec_state != "정상", "T"] = np.nan
        M = M.rename(columns={"trip": "vid"})
        D = build(M, M.vid.unique(), a.part)
        pickle.dump(D, open(os.path.join(OUT, f"cum30_{a.part}.pkl"), "wb"))
        print(a.part, "시점", len(D), "운행", D.vid.nunique(), "| 목표 평균", round(D.y.mean(), 2), "90%", round(D.y.quantile(.9), 1), "| 다른 칸 있음", round(D.peer_has.mean(), 3))
        return
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, se = split_ids(L.vid.unique())
    if a.part == "봉인" and not os.path.exists(os.path.join(ROOT, "이도겸", "data", "봉인_열기기록.json")):
        raise SystemExit("봉인 구간은 open_sealed 로 연 뒤에만(사전 등록 변경 16)")
    vids = {"학습": tr, "검증": va, "봉인": se}[a.part]
    D = build(L, vids, a.part)
    pickle.dump(D, open(os.path.join(OUT, f"cum30_{a.part}.pkl"), "wb"))
    print(a.part, "시점", len(D), "운행", D.vid.nunique(), "| 목표 평균", round(D.y.mean(), 2), "90%", round(D.y.quantile(.9), 1), "| 다른 칸 있음", round(D.peer_has.mean(), 3))


if __name__ == "__main__":
    main()
