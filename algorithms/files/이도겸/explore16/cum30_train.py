"""E3 30분 누적 이탈량 예측 — 학습·검증 구간 비교 (2026-11-30, 사전 등록 변경 16·17).

모델(같은 자료·같은 목표, ℃·분):
  기준선  지금 이탈 × 30분(이대로 이어진다고 봄)
  부스팅  팀원 설정(잎 31개, 160회, 시드 42, 제곱 오차) — A(온도 이력) / B(A + 두 칸 + 냉각 반응 대리)
  GRU     최근 30분 1분 열(온도 − 상한, 온도 − 하한, [B만] 다른 칸 5분 변화, 관측 여부) + 운행 값(A 또는 B) → 1층 64 → MLP 64 → 출력 1,
          절대 오차(MAE)로 학습, 씨드 3개 평균, 멈춤 판단 = 학습 구간 안 운행 번호 끝자리 0(검증 구간은 고르기에만)
  GRU-B 사전 학습  가상데이터 v2.7 context(배경 = 실데이터 학습 구간 운행)로 먼저 학습 → 실데이터 학습 구간으로 마무리(학습률 3e-4)
평가(검증 구간): MAE 전체, 큰 이탈(목표 ≥ 학습 구간 90% 분위), 상위 10% 포착(실제 상위 10% 중 예측 상위 10% 안), 순위상관,
   짝 비교 = 운행 단위 부트스트랩 2,000회 95% 구간(A − B, 실데이터만 − 사전 학습).
실행: python -m 이도겸.explore16.cum30_train → out/explore16/cum30_검증결과.json, models/
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from 이도겸.explore16.cum30_data import A_COLS, B_COLS, OUT

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2)
MD = os.path.join(OUT, "models")


def load(p):
    return pickle.load(open(os.path.join(OUT, f"cum30_{p}.pkl"), "rb")).reset_index(drop=True)


class Norm:
    def __init__(self, D, cols):
        X = D[cols].to_numpy(float); self.cols = cols
        self.m, self.s = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
        S = np.concatenate(D.seq.tolist()); self.sm, self.ss = np.nanmean(S, 0), np.nanstd(S, 0) + 1e-6

    def tensors(self, D, seq_cols):
        X = (D[self.cols].to_numpy(float) - self.m) / self.s
        X = np.nan_to_num(X, nan=0.0).astype(np.float32)
        S = np.stack(D.seq.tolist()).astype(float)
        S = np.nan_to_num((S - self.sm) / self.ss, nan=0.0)[:, :, seq_cols].astype(np.float32)
        return torch.from_numpy(S), torch.from_numpy(X)


class Net(nn.Module):
    def __init__(self, ns, nx, h=64):
        super().__init__()
        self.gru = nn.GRU(ns, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(h + nx, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, S, X):
        _, hN = self.gru(S)
        return self.mlp(torch.cat([hN[-1], X], 1)).squeeze(1)


@torch.no_grad()
def pred_net(net, S, X, bs=8192):
    net.eval()
    return np.concatenate([net(S[i:i + bs].to(DEV), X[i:i + bs].to(DEV)).cpu().numpy() for i in range(0, len(S), bs)])


def fit_net(S, X, y, Sv, Xv, yv, seed, init=None, lr=1e-3, epochs=40, patience=5, bs=512):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(S.shape[2], X.shape[1]).to(DEV)
    if init is not None:
        net.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    yt = torch.tensor(y, dtype=torch.float32)
    best, state, bad = 1e18, None, 0
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(y))
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs])
            loss = nn.functional.l1_loss(net(S[b].to(DEV), X[b].to(DEV)), yt[b].to(DEV))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        mae = float(np.abs(np.maximum(pred_net(net, Sv, Xv), 0) - yv).mean())
        if mae < best - 1e-4:
            best, bad, state = mae, 0, {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    return state, best


def metrics(y, p, trips, thr):
    p = np.maximum(p, 0)
    big = y >= thr
    k = max(int(len(y) * 0.1), 1)
    top_true = set(np.argsort(-y)[:k]); top_pred = set(np.argsort(-p)[:k])
    return dict(MAE=float(np.abs(p - y).mean()), MAE_큰이탈=float(np.abs(p - y)[big].mean()), 상위10_포착=len(top_true & top_pred) / k,
                순위상관=float(spearmanr(y, p).statistic))


def paired(y, pa, pb, trips, n=2000, seed=0):
    """운행 단위 부트스트랩: MAE(a) − MAE(b) 의 95% 구간(양수 = b가 나음)."""
    d = np.abs(np.maximum(pa, 0) - y) - np.abs(np.maximum(pb, 0) - y)
    g = pd.DataFrame(dict(t=trips, d=d)).groupby("t").d.agg(["sum", "size"])
    s, c = g["sum"].to_numpy(), g["size"].to_numpy(); rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    B = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.quantile(B, .025)), float(np.quantile(B, .975))], float(d.mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(MD, exist_ok=True)
    tr, va, sy, syv = load("학습"), load("검증"), load("가상학습"), load("가상검증")
    thr = float(tr.y.quantile(.9))
    hold = (tr.vid % 10 == 0).to_numpy()                       # 멈춤 판단용(학습 구간 안)
    P = {"기준선(지금 이탈×30)": va.excess.to_numpy() * 30.0}
    for nm, cols in (("A", A_COLS), ("B", B_COLS)):
        gb = HistGradientBoostingRegressor(max_leaf_nodes=31, max_iter=160, early_stopping=False, random_state=42).fit(tr[cols], tr.y)
        P[f"부스팅-{nm}"] = gb.predict(va[cols]); pickle.dump(gb, open(os.path.join(MD, f"gb_{nm}.pkl"), "wb"))
    for nm, cols, sc in (("A", A_COLS, [0, 1, 3]), ("B", B_COLS, [0, 1, 2, 3])):
        no = Norm(tr, cols)
        S, X = no.tensors(tr, sc); Sv, Xv = no.tensors(va, sc)
        preds, states = [], []
        for seed in SEEDS:
            st, b = fit_net(S[~hold], X[~hold], tr.y.to_numpy()[~hold], S[hold], X[hold], tr.y.to_numpy()[hold], seed)
            net = Net(S.shape[2], X.shape[1]).to(DEV); net.load_state_dict(st); preds.append(pred_net(net, Sv, Xv)); states.append(st)
            print(f"GRU-{nm} seed{seed} 멈춤 MAE {b:.3f}", flush=True)
        P[f"GRU-{nm}"] = np.mean(preds, 0); pickle.dump(dict(norm=no, states=states, seq_cols=sc, cols=cols), open(os.path.join(MD, f"gru_{nm}.pkl"), "wb"))
        if nm == "B":                                          # 가상 사전 학습 → 실데이터 마무리
            Ss, Xs = no.tensors(sy, sc); Ssv, Xsv = no.tensors(syv, sc)
            preds, states = [], []
            for seed in SEEDS:
                st0, b0 = fit_net(Ss, Xs, sy.y.to_numpy(), Ssv, Xsv, syv.y.to_numpy(), seed)
                st, b = fit_net(S[~hold], X[~hold], tr.y.to_numpy()[~hold], S[hold], X[hold], tr.y.to_numpy()[hold], seed, init=st0, lr=3e-4)
                net = Net(S.shape[2], X.shape[1]).to(DEV); net.load_state_dict(st); preds.append(pred_net(net, Sv, Xv)); states.append(st)
                print(f"GRU-B 사전학습 seed{seed} 가상 MAE {b0:.3f} → 실 멈춤 MAE {b:.3f}", flush=True)
            P["GRU-B 사전학습"] = np.mean(preds, 0); pickle.dump(dict(norm=no, states=states, seq_cols=sc, cols=cols), open(os.path.join(MD, "gru_B_pre.pkl"), "wb"))
    y = va.y.to_numpy(); trips = va.vid.to_numpy()
    res = {"검증_시점": len(va), "검증_운행": int(va.vid.nunique()), "큰이탈_문턱": thr, "모델": {k: metrics(y, v, trips, thr) for k, v in P.items()}, "짝비교": {}}
    for a, b in (("부스팅-A", "부스팅-B"), ("GRU-A", "GRU-B"), ("GRU-B", "GRU-B 사전학습"), ("GRU-A", "GRU-B 사전학습"), ("부스팅-B", "GRU-B 사전학습"),
                 ("기준선(지금 이탈×30)", "GRU-B 사전학습")):
        ci, m = paired(y, P[a], P[b], trips)
        res["짝비교"][f"{a} → {b}"] = dict(MAE_감소=m, 구간95=ci)
    json.dump(res, open(os.path.join(OUT, "cum30_검증결과.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
