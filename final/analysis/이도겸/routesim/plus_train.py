"""P3+ 딥러닝 손실 모델 학습 (2026-11-30, 사전 등록 변경 13).

자료: plus_data 운행(난수 40000~47999 + T3·T6 보충 48000~49299, 변경 13-2). 시나리오 번호 끝자리 0~7 학습, 8 멈춤 판단, 9 시험(여기서만 성능 보고).
목표: 운행 돈 손실(원)의 기대값 — 고를 때는 기대값이 필요하므로 제곱 오차(평균을 맞추는 손실)로 학습한다(값 / 10만).
  보조 출력(같이 학습, 표현을 돕는 용도): 팀 ℃·분 / 1000, 긴 이탈 유무(이진).
모델
  GRU(본 모델): 정차 열(15개 값, 표준화) → GRU 1층 64 → 마지막 상태 + 차량·운영 값(표준화) → MLP 64-64 → 출력 3. 씨드 3개 평균.
  부스팅(기준선): 같은 정보를 운행 단위로 모은 값 → HistGradientBoosting(제곱 오차).
보고: 시험 구간 운행 단위 R², 시나리오 합 R², 순위 상관(Spearman), 기준선(유형 평균).
실행: python -m 이도겸.routesim.plus_train → out/routesim/plus/model_gru.pkl, model_gb.pkl, 학습보고.json
"""
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from 이도겸.routesim import plus as PL

YS = 1e5          # 검증 구간 비교로 정함(1e4·자르기 1.0 → 검증 MSE 667, 1e5·자르기 없음 → 470, 부스팅 657)
DEV = "cpu" if os.environ.get("PLUS_CPU") == "1" else ("cuda" if torch.cuda.is_available() else "cpu")      # 여러 프로세스로 고를 때는 PLUS_CPU=1
if DEV == "cpu":
    torch.set_num_threads(1)                          # 여러 프로세스가 각자 코어 수만큼 스레드를 쓰면 서로 막힌다
SEEDS = (0, 1, 2)


def load():
    fs = sorted(glob.glob(os.path.join(PL.PD, "data_*.pkl")))
    return pd.concat([pickle.load(open(f, "rb")) for f in fs], ignore_index=True)


def norm_fit(D):
    S = np.concatenate(D.seq.tolist())
    X = D[PL.STATIC].to_numpy(float)
    return dict(sm=S.mean(0), ss=S.std(0) + 1e-6, xm=X.mean(0), xs=X.std(0) + 1e-6)


def tensors(nm, D):
    L = np.array([max(len(s), 1) for s in D.seq]); m = int(L.max())
    S = np.zeros((len(D), m, PL.NSEQ), np.float32)
    for i, s in enumerate(D.seq):
        if len(s):
            S[i, :len(s)] = (np.asarray(s) - nm["sm"]) / nm["ss"]
    X = ((D[PL.STATIC].to_numpy(float) - nm["xm"]) / nm["xs"]).astype(np.float32)
    return torch.from_numpy(S), torch.from_numpy(L), torch.from_numpy(X)


class Net(nn.Module):
    def __init__(self, nx=len(PL.STATIC), h=64):
        super().__init__()
        self.gru = nn.GRU(PL.NSEQ, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(h + nx, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, S, L, X):
        pk = nn.utils.rnn.pack_padded_sequence(S, L.cpu(), batch_first=True, enforce_sorted=False)
        _, hN = self.gru(pk)
        return self.mlp(torch.cat([hN[-1], X], 1))


@torch.no_grad()
def _pred_net(net, S, L, X, bs=4096):
    net.eval(); out = []
    for i in range(0, len(S), bs):
        out.append(net(S[i:i + bs].to(DEV), L[i:i + bs], X[i:i + bs].to(DEV))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def fit(tr, va, nm, seed, epochs=80, patience=8, bs=512, lr=1e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    S, L, X = tensors(nm, tr)
    y = torch.tensor(np.c_[tr.loss_won / YS, tr.cmin / 1000.0, tr.has_long], dtype=torch.float32)
    Sv, Lv, Xv = tensors(nm, va); yv = va.loss_won.to_numpy() / YS
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e18, None, 0
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(tr))
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs])
            p = net(S[b].to(DEV), L[b], X[b].to(DEV)); yb = y[b].to(DEV)
            loss = nn.functional.mse_loss(p[:, 0], yb[:, 0]) + 0.3 * nn.functional.mse_loss(p[:, 1], yb[:, 1]) + \
                0.3 * nn.functional.binary_cross_entropy_with_logits(p[:, 2], yb[:, 2])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 100.0); opt.step()      # 큰 손실 꼬리를 배우도록 사실상 자르지 않음
        mse = float(np.mean((_pred_net(net, Sv, Lv, Xv) - yv) ** 2))
        if mse < best - 1e-6:
            best, bad, state = mse, 0, {k: v.detach().clone().cpu() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    print(f"  GRU seed{seed}: 에포크 {ep + 1}, 검증 MSE {best:.3f}", flush=True)
    return state


def agg(D):
    rows = []
    for s in D.seq:
        s = np.asarray(s, float)
        if not len(s):
            s = np.zeros((1, PL.NSEQ))
        rows.append(np.r_[s.sum(0), s.mean(0), s.max(0), s.min(0), len(s)])
    return np.c_[np.array(rows), D[PL.STATIC].to_numpy(float)]


def predict(M, D, kind="gru"):
    """M: 저장된 모델 dict, D: seq + STATIC 열 표 → 예측 돈 손실(원)."""
    if kind == "gb":
        return np.maximum(M["gb"].predict(agg(D)), 0.0)
    S, L, X = tensors(M["norm"], D)
    ps = []
    for st in M["states"]:
        net = M.get("_nets", {}).get(id(st))
        if net is None:
            net = Net().to(DEV); net.load_state_dict(st); M.setdefault("_nets", {})[id(st)] = net
        ps.append(_pred_net(net, S, L, X))
    return np.maximum(np.mean(ps, 0), 0.0) * YS


def report(D, p):
    y = D.loss_won.to_numpy()
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    G = pd.DataFrame(dict(scen=D.scen, y=y, p=p)).groupby("scen").sum()
    r2s = 1 - np.sum((G.y - G.p) ** 2) / np.sum((G.y - G.y.mean()) ** 2)
    return dict(운행_R2=float(r2), 시나리오_R2=float(r2s), 운행_순위상관=float(spearmanr(y, p).statistic), 시나리오_순위상관=float(spearmanr(G.y, G.p).statistic))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    D = load()
    r = D.scen % 10                                  # 변경 13-2: T3·T6 보충 자료(48000~)도 세 구간에 고루 들어가게 시나리오 번호 끝자리로 나눔
    tr, va, te = D[r <= 7].reset_index(drop=True), D[r == 8].reset_index(drop=True), D[r == 9].reset_index(drop=True)
    print(f"운행: 학습 {len(tr)}, 멈춤 {len(va)}, 시험 {len(te)} | {DEV}", flush=True)
    nm = norm_fit(tr)
    states = [fit(tr, va, nm, s) for s in SEEDS]
    Mg = dict(norm=nm, states=states)
    pg = predict(Mg, te, "gru")
    gb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True, validation_fraction=0.15, random_state=0)
    gb.fit(agg(pd.concat([tr, va], ignore_index=True)), pd.concat([tr, va]).loss_won.to_numpy())
    Mb = dict(gb=gb); pb = predict(Mb, te, "gb")
    base = te.groupby("ttype").loss_won.transform("mean").to_numpy() * 0 + tr.groupby("ttype").loss_won.mean().reindex(te.ttype).to_numpy()
    rep = dict(GRU=report(te, pg), 부스팅=report(te, pb), 유형평균=report(te, base), 시험_운행=len(te), 시험_시나리오=int(te.scen.nunique()), 걸린_초=round(time.time() - t0),
               유형별={t: dict(GRU=report(g, pg[g.index]), 부스팅=report(g, pb[g.index]), 운행=len(g)) for t, g in te.groupby("ttype") if g.scen.nunique() > 5})
    Mg.pop("_nets", None)
    pickle.dump(Mg, open(os.path.join(PL.PD, "model_gru.pkl"), "wb")); pickle.dump(Mb, open(os.path.join(PL.PD, "model_gb.pkl"), "wb"))
    json.dump(rep, open(os.path.join(PL.PD, "학습보고.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
