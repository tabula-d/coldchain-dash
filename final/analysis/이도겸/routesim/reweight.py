"""운행 길이 가중: 시뮬레이터 결과를 위밋 실제 운행 길이 분포에 맞춰 다시 낸다 (2026-11-30, 사전 등록 변경 8-1, 사후 탐색).

실제 분포: 운행번호 0~80% 운행의 기록 길이(시간). 시뮬레이터: 차량 운행 하나의 길이(P1 배차 기준).
가중 = 실제 구간 비율 ÷ 시뮬레이터 구간 비율(구간 0~1·1~2·2~3·3~4·4~5·5~6·6~8·8 h 이상). 시뮬레이터 비율이 2% 미만인 구간은 가중하지 않고
'덮지 못함'으로 실제 몫을 적는다(가중이 수십 배가 되어 몇 운행이 결과를 정함).
가중 단위는 **시나리오**(그 시나리오 P1 배차의 차량 평균 운행 길이) — 정책마다 차량-노선 짝이 바뀌므로(P3는 노선을 차량에 다시 배정) 차량 단위 가중은 정책끼리 공정하지 않다.
(첫 시도: 차량 단위·하한 없음 → 0~1 h 구간 가중 54배, 유효 운행 703/4260, P3가 −33%로 뒤집힘. 정책 간 짝이 깨진 인공물로 판단해 버림 — 기록)
자료: 정책 6개 × 10번 반복 평균이 차량별로 있는 표 — 시험 정답(9000~9999)과 새 시나리오(11000~11499).
  고정 정책 비교(P3 대 P1, P4b 대 P4a, P1R 대 P1, P3 대 P1R): 두 자료 모두(1,500 시나리오)
  GRU 추천기(GRU가 고른 정책 대 P1·항상 P3): 새 시나리오만(시험 정답은 고르는 방식을 정할 때 봤으므로)
값: P1(또는 짝 기준) 대비 ℃·분 감소 %(가중 전·후), 시나리오 단위 부트스트랩 2,000회 95% 구간, 유효 표본 수(Kish).
실행: python -m 이도겸.routesim.reweight → out/routesim/reweight.csv
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch

from 이도겸.routesim import surr_train as ST
from 이도겸.routesim.vehicles import OUT, ROOT, split_ids

EDGES = [0, 1, 2, 3, 4, 5, 6, 8, 99]


def real_lengths():
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, _ = split_ids(L.vid.unique())
    g = L[L.vid.isin(np.r_[tr, va])].groupby("vid").t_min
    return ((g.max() - g.min()) / 60.0).to_numpy()


def gru_pick(T, tag=""):
    import __main__; __main__.Norm = ST.Norm
    nm = pickle.load(open(os.path.join(ST.SD, f"norm{tag}.pkl"), "rb"))
    S, L, X = nm.tensors(T); preds = []
    for s in ST.SEEDS:
        net = ST.GRUNet().to(ST.DEV); net.load_state_dict(torch.load(os.path.join(ST.SD, f"gru{tag}_s{s}.pt"), map_location=ST.DEV))
        preds.append(ST.predict_gru(net, S, L, X) * ST.YS)
    return np.mean(preds, 0)


def effect(W, a, b, n=2000, seed=0):
    """W: 시나리오 × 정책 가중 합 표. b 대비 a 의 감소 %(합 비율), 시나리오 부트스트랩."""
    x, y = W[a].to_numpy(), W[b].to_numpy(); rng = np.random.default_rng(seed); m = len(x)
    pt = 100 * (1 - x.sum() / y.sum())
    B = []
    for _ in range(n):
        i = rng.integers(0, m, m); B.append(100 * (1 - x[i].sum() / y[i].sum()))
    return round(pt, 1), round(float(np.quantile(B, .025)), 1), round(float(np.quantile(B, .975)), 1)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="", help="추천 모델: '' = 원래(정책 4개 학습), '_all' = 합본(사후)"); a = ap.parse_args()
    rl = real_lengths()
    real_share = np.histogram(rl, EDGES)[0] / len(rl)
    sets = {"시험": "truth_*.pkl", "새": "fresh_*.pkl"}
    D = []
    for nm_, pat in sets.items():
        X = pd.concat([pickle.load(open(f, "rb")) for f in glob.glob(os.path.join(ST.SD, pat))], ignore_index=True)
        X["set"] = nm_
        if nm_ == "새":
            X["pred_gru"] = gru_pick(X, a.tag)
        D.append(X)
    D = pd.concat(D, ignore_index=True)
    D["key"] = D.set + "_" + D.scen.astype(str)
    sh = D[D.policy == "P1"].groupby("key").hours.mean()                # 시나리오 길이 = P1 배차 차량 평균(행을 버리지 않음 — 정책마다 쓰는 차량 수가 달라도 합이 공정)
    sim_share = np.histogram(sh.to_numpy(), EDGES)[0] / len(sh)
    ok_bin = sim_share >= 0.02
    w_bin = np.where(ok_bin, real_share / np.maximum(sim_share, 1e-12), 0.0)
    uncovered = float(real_share[~ok_bin].sum())
    ws = pd.Series(w_bin[np.clip(np.digitize(sh.to_numpy(), EDGES) - 1, 0, len(w_bin) - 1)], index=sh.index)
    D["w"] = D.key.map(ws)
    wt = ws.to_numpy(); kish = wt.sum() ** 2 / (wt ** 2).sum()
    print("길이 구간", EDGES); print("실제 비율", real_share.round(3).tolist()); print("시뮬 비율", sim_share.round(3).tolist())
    print(f"가중 {w_bin.round(2).tolist()} | 덮지 못한 실제 몫 {uncovered:.3f} | 유효 시나리오 수 {kish:.0f} / {len(wt)}")
    rows = []
    for wname, wcol in (("가중 전", None), ("실제 길이 가중", "w")):
        D["v"] = D.cmin_mean * (D[wcol] if wcol else 1.0)
        for scope, X in [("전체", D)] + list(D.groupby("type_name")):
            W = X.pivot_table(index="key", columns="policy", values="v", aggfunc="sum").dropna()
            for pa, pb in (("P3", "P1"), ("P4b", "P4a"), ("P1R", "P1"), ("P3", "P1R"), ("P1D", "P1"), ("P1T", "P1")):
                rows.append(dict(가중=wname, 범위=scope, 비교=f"{pa} 대 {pb}", 시나리오=len(W), 감소=effect(W, pa, pb)))
            Xn = X[X.set == "새"]
            if len(Xn):
                Wn = Xn.pivot_table(index="key", columns="policy", values="v", aggfunc="sum").dropna()
                pg = Xn.groupby(["key", "policy"]).pred_gru.sum().unstack().loc[Wn.index]
                Wn["GRU선택"] = [Wn.loc[k, pg.loc[k].idxmin()] for k in Wn.index]
                for b in ("P1", "P3"):
                    rows.append(dict(가중=wname, 범위=scope, 비교=f"GRU선택 대 {b}(새 시나리오)", 시나리오=len(Wn), 감소=effect(Wn, "GRU선택", b)))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, f"reweight{a.tag}.csv"), index=False, encoding="utf-8-sig")
    P = R.pivot_table(index=["범위", "비교"], columns="가중", values="감소", aggfunc="first")
    print(P.to_string())


if __name__ == "__main__":
    main()
