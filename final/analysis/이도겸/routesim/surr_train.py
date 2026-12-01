"""대리 모델 학습·판정 (2026-11-30, 사전 등록 변경 3·6, 설계 7절).

자료: 학습 = surr_data 난수 1000~8999 운행(가정 배수 LHS 포함). 그 안에서 시나리오 8200~8999를 멈춤 판단용으로 떼어 둔다(하이퍼파라미터는 고정, 고르지 않음).
목표: 운행 팀 ℃·분(①+②) 기대값. 사건 흔들림이 커서 제곱 오차(평균을 맞추는 손실)로 학습한다(값은 /1000 크기 조정).
모델
  GRU(본 모델): 정차 열(9개 값, 표준화) → GRU 1층 64 → 마지막 상태 + 운행 값(표준화) → MLP 64 → 출력. 씨드 3개 평균.
  부스팅(기준선): 같은 정보를 운행 단위로 모은 값(정차 열의 합·평균·최대·최소, 정차 수 + 운행 값) → HistGradientBoosting.
판정(시험 정답 = surr_truth 난수 9000~9999, 정책 6개 × 10번 반복 평균, 시나리오 = 차량 합):
  τ = 시나리오마다 정책 6개 예측 합과 정답 합의 Kendall τ, 시나리오 중앙값 ≥ 0.8
  후회 = 정답[예측이 고른 정책] − 정답 최소. 평균 후회 ≤ 0.2 × 평균(정답[P1] − 정답 최소)
  규칙: GRU 통과 → GRU. GRU 못 하고 부스팅 통과 → 부스팅(보고). 둘 다 못 하면 대리 모델 없이 회복표 규칙만.
실행: python -m 이도겸.routesim.surr_train → out/routesim/surr/판정.json, 예측표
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
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from 이도겸.routesim.vehicles import OUT

SD = os.path.join(OUT, "surr")
STATIC = ["combo", "kind", "sp_lo", "hi_sp", "band", "Q", "UA", "C", "tau", "s_probe", "type", "amb0"] + [f"x_{k}" for k in __import__("이도겸.routesim.surr_data", fromlist=["LHS_KEYS"]).LHS_KEYS]
YS = 1000.0
NSEQ = 11          # v2 정차 특징 수(surr_data.stop_features)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (0, 1, 2)


def load_train(prefix="data"):
    """prefix: 'data'(정책 4개) · 'p6'(정책 6개) · 'data+p6'(합본, 사후 탐색 변경 10)."""
    fs = []
    for pf in prefix.split("+"):
        fs += [f for f in glob.glob(os.path.join(SD, f"{pf}_*.pkl")) if int(os.path.basename(f).split("_")[1]) < 9000]
    return pd.concat([pickle.load(open(f, "rb")) for f in sorted(fs)], ignore_index=True)


def load_truth():
    return pd.concat([pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(SD, "truth_*.pkl")))], ignore_index=True)


class Norm:
    def fit(self, D):
        S = np.concatenate(D.seq.tolist()); self.sm, self.ss = S.mean(0), S.std(0) + 1e-6
        X = D[STATIC].to_numpy(float); self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        return self

    def tensors(self, D):
        L = np.array([len(s) for s in D.seq]); m = max(L.max(), 1)
        S = np.zeros((len(D), m, NSEQ), np.float32)
        for i, s in enumerate(D.seq):
            S[i, :len(s)] = (s - self.sm) / self.ss
        X = ((D[STATIC].to_numpy(float) - self.xm) / self.xs).astype(np.float32)
        return torch.from_numpy(S), torch.from_numpy(L), torch.from_numpy(X)


class GRUNet(nn.Module):
    def __init__(self, nx=len(STATIC), h=64):
        super().__init__()
        self.gru = nn.GRU(NSEQ, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(h + nx, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, S, L, X):
        pk = nn.utils.rnn.pack_padded_sequence(S, L.cpu(), batch_first=True, enforce_sorted=False)
        _, hN = self.gru(pk)
        return self.mlp(torch.cat([hN[-1], X], 1)).squeeze(1)


def fit_gru(tr, va, nm, seed, epochs=60, patience=6, bs=256, lr=1e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    S, L, X = nm.tensors(tr); y = torch.tensor(tr.cmin.to_numpy() / YS, dtype=torch.float32)
    Sv, Lv, Xv = nm.tensors(va); yv = va.cmin.to_numpy() / YS
    net = GRUNet().to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e18, None, 0
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(tr))
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs])
            p = net(S[b].to(DEV), L[b], X[b].to(DEV))
            loss = nn.functional.mse_loss(p, y[b].to(DEV))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        pv = predict_gru(net, Sv, Lv, Xv); mse = float(np.mean((pv - yv) ** 2))
        if mse < best - 1e-6:
            best, bad, state = mse, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    print(f"  GRU seed{seed}: 에포크 {ep + 1}, 검증 MSE {best:.4f}", flush=True)
    return net


@torch.no_grad()
def predict_gru(net, S, L, X, bs=2048):
    net.eval(); out = []
    for i in range(0, len(S), bs):
        out.append(net(S[i:i + bs].to(DEV), L[i:i + bs], X[i:i + bs].to(DEV)).float().cpu().numpy())
    return np.concatenate(out)


def agg(D):
    rows = []
    for s in D.seq:
        s = np.asarray(s, float)
        rows.append(np.r_[s.sum(0), s.mean(0), s.max(0), s.min(0), len(s)])
    return np.c_[np.array(rows), D[STATIC].to_numpy(float)]


def judge(T, pred_col):
    """T: 시험 정답 표(차량 행). 시나리오·정책 합으로 τ·후회."""
    G = T.groupby(["scen", "policy"])[["cmin_mean", pred_col]].sum().reset_index()
    taus, reg, imp = [], [], []
    for k, g in G.groupby("scen"):
        if len(g) < 3:
            continue
        tau = kendalltau(g[pred_col], g.cmin_mean).statistic
        taus.append(0.0 if np.isnan(tau) else tau)
        tmin = g.cmin_mean.min(); pick = g.loc[g[pred_col].idxmin()]
        reg.append(pick.cmin_mean - tmin)
        p1 = g[g.policy == "P1"].cmin_mean
        imp.append(float(p1.iat[0]) - tmin if len(p1) else np.nan)
    taus, reg, imp = np.array(taus), np.array(reg), np.array(imp)
    res = dict(tau_중앙=float(np.median(taus)), tau_평균=float(np.mean(taus)), 후회_평균=float(np.mean(reg)), 개선폭_평균=float(np.nanmean(imp)),
               후회_비=float(np.mean(reg) / max(np.nanmean(imp), 1e-9)), 시나리오=int(len(taus)),
               최선_맞춤=float(np.mean(reg <= 1e-9)))
    res["통과"] = bool(res["tau_중앙"] >= 0.8 and res["후회_비"] <= 0.2)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    t0 = time.time()
    D = load_train(a.data); T = load_truth()
    va_mask = D.scen >= 8200
    tr, va = D[~va_mask].reset_index(drop=True), D[va_mask].reset_index(drop=True)
    print(f"학습 운행 {len(tr)}, 멈춤용 {len(va)}, 시험 정답 행 {len(T)}(시나리오 {T.scen.nunique()}) | {DEV}", flush=True)
    nm = Norm().fit(tr)
    St, Lt, Xt = nm.tensors(T)
    preds, nets = [], []
    for s in SEEDS:
        net = fit_gru(tr, va, nm, s)
        preds.append(predict_gru(net, St, Lt, Xt) * YS)
        torch.save(net.state_dict(), os.path.join(SD, f"gru{a.tag}_s{s}.pt")); nets.append(net)
    T["pred_gru"] = np.mean(preds, 0)
    for s, p in zip(SEEDS, preds):
        T[f"pred_gru_s{s}"] = p
    gb = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, early_stopping=True, validation_fraction=0.1, random_state=0)
    gb.fit(agg(tr), tr.cmin.to_numpy())
    T["pred_gb"] = gb.predict(agg(T))
    pickle.dump(gb, open(os.path.join(SD, f"gb{a.tag}.pkl"), "wb")); pickle.dump(nm, open(os.path.join(SD, f"norm{a.tag}.pkl"), "wb"))
    res = {"GRU": judge(T, "pred_gru"), "부스팅": judge(T, "pred_gb")}
    # 사후 판(변경 10)의 확인: 고칠지 정할 때 쓰지 않은 새 시나리오(11000~11499)의 정답으로도 같은 판정을 낸다
    ff = sorted(glob.glob(os.path.join(SD, "fresh_*.pkl")))
    if ff:
        F = pd.concat([pickle.load(open(f, "rb")) for f in ff], ignore_index=True)
        Sf, Lf, Xf = nm.tensors(F)
        F["pred_gru"] = np.mean([predict_gru(n_, Sf, Lf, Xf) for n_ in nets], 0) * YS
        F["pred_gb"] = gb.predict(agg(F))
        res["새시나리오_GRU"] = judge(F, "pred_gru"); res["새시나리오_부스팅"] = judge(F, "pred_gb")
    res.update({f"GRU_seed{s}": judge(T, f"pred_gru_s{s}") for s in SEEDS})
    # 참고: 운행 단위 예측 오차(정답 = 10번 평균)
    for c in ("pred_gru", "pred_gb"):
        e = T[c] - T.cmin_mean
        res[c + "_운행_R2"] = float(1 - (e ** 2).sum() / ((T.cmin_mean - T.cmin_mean.mean()) ** 2).sum())
    pick = "GRU" if res["GRU"]["통과"] else ("부스팅" if res["부스팅"]["통과"] else "없음(회복표 규칙만)")
    res["고른_대리모델"] = pick; res["분"] = round((time.time() - t0) / 60, 1)
    json.dump(res, open(os.path.join(SD, f"판정{a.tag}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    T.drop(columns="seq").to_csv(os.path.join(SD, f"시험_예측{a.tag}.csv"), index=False, encoding="utf-8-sig")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
