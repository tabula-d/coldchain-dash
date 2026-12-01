"""출발 전 위험 확률: 운행 계획만 보고 '이 운행에서 긴 이탈(1안 정의)이 생길 확률'을 낸다 (2026-11-30, 탐색, 대시보드용).

자료: surr_data 운행 합본(정책 4개 + 정책 6개, 난수 1000~8999, 사전 등록 변경 10). 시나리오 1000~8199 학습, 8200~8599 멈춤 판단, 8600~8999 시험(여기서만 성능 보고).
모델: GRU 분류(surr_train 과 같은 구조, 출력만 확률) — 본 모델. 기준선: HistGradientBoosting 분류(같은 정보를 운행 단위로 모은 값).
보고: 시험 AUC, Brier 점수, 보정(예측 확률 10구간별 실제 비율). 시뮬레이터 안 확률이므로 '예시 시나리오에서의 위험 순위'로만 쓴다.
실행: python -m 이도겸.routesim.surr_risk → out/routesim/surr/risk_gru_s{0,1,2}.pt, risk_gb.pkl, 위험확률_성능.json
"""
import json
import os
import pickle
import sys

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from torch import nn

from 이도겸.routesim import surr_train as ST

SD = ST.SD


def fit_clf(tr, va, nm, seed, epochs=40, patience=5, bs=256, lr=1e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    S, L, X = nm.tensors(tr); y = torch.tensor(tr.has_long.to_numpy(), dtype=torch.float32)
    Sv, Lv, Xv = nm.tensors(va); yv = va.has_long.to_numpy()
    net = ST.GRUNet().to(ST.DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(tr))
        for i in range(0, len(perm), bs):
            b = torch.from_numpy(perm[i:i + bs])
            z = net(S[b].to(ST.DEV), L[b], X[b].to(ST.DEV))
            loss = nn.functional.binary_cross_entropy_with_logits(z, y[b].to(ST.DEV))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        pv = 1 / (1 + np.exp(-ST.predict_gru(net, Sv, Lv, Xv)))
        bl = brier_score_loss(yv, pv)
        if bl < best - 1e-6:
            best, bad, state = bl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    return net


def calib(y, p, k=10):
    q = np.clip((p * k).astype(int), 0, k - 1)
    return [dict(구간=f"{i / k:.1f}~{(i + 1) / k:.1f}", n=int((q == i).sum()), 예측=float(p[q == i].mean()) if (q == i).any() else None,
                 실제=float(y[q == i].mean()) if (q == i).any() else None) for i in range(k)]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D = ST.load_train("data")                           # v2: 학습 자료에 정책 8개가 모두 들어 있음(변경 11)
    tr, va, te = D[D.scen < 8200].reset_index(drop=True), D[(D.scen >= 8200) & (D.scen < 8600)].reset_index(drop=True), D[D.scen >= 8600].reset_index(drop=True)
    nm = ST.Norm().fit(tr)
    St, Lt, Xt = nm.tensors(te); yt = te.has_long.to_numpy()
    ps = []
    for s in ST.SEEDS:
        net = fit_clf(tr, va, nm, s)
        ps.append(1 / (1 + np.exp(-ST.predict_gru(net, St, Lt, Xt))))
        torch.save(net.state_dict(), os.path.join(SD, f"risk_gru_s{s}.pt"))
    pg = np.mean(ps, 0)
    gb = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.05, early_stopping=True, random_state=0).fit(ST.agg(tr), tr.has_long.to_numpy())
    pb = gb.predict_proba(ST.agg(te))[:, 1]
    pickle.dump(gb, open(os.path.join(SD, "risk_gb.pkl"), "wb")); pickle.dump(nm, open(os.path.join(SD, "risk_norm.pkl"), "wb"))
    res = dict(시험_운행=int(len(te)), 긴이탈_비율=float(yt.mean()),
               GRU=dict(AUC=float(roc_auc_score(yt, pg)), Brier=float(brier_score_loss(yt, pg)), 보정=calib(yt, pg)),
               부스팅=dict(AUC=float(roc_auc_score(yt, pb)), Brier=float(brier_score_loss(yt, pb)), 보정=calib(yt, pb)),
               기준_Brier_평균만=float(brier_score_loss(yt, np.full(len(yt), tr.has_long.mean()))))
    json.dump(res, open(os.path.join(SD, "위험확률_성능.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "보정"}) for k, v in res.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
