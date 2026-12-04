"""H2 모델: 작은 인과 GRU(최근 60분 → will_out_30). 두 갈래(실만·사전 학습)에서 구조·설정이 똑같다.

학습 방식(두 갈래 공통, 실데이터 검증 구간으로만 멈춤 시점을 고름):
  AdamW lr 1e-3, weight_decay 1e-4, 배치 512, 200걸음마다 검증 PR-AUC 계산,
  가장 좋은 시점의 가중치를 남기고 6번 연속 나아지지 않으면 멈춤(최대 50번 = 10,000걸음).
  사전 학습은 같은 방식으로 가상 학습 구간에서 배우고 가상 검증 구간으로 멈춘다.
"""
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from 이도겸.h2.data import C_IN

DEV = "cuda" if torch.cuda.is_available() else "cpu"
W = 60                      # 입력 창(분)
CFG = dict(model="GRU 1층 64 + 선형", window_min=W, lr=1e-3, weight_decay=1e-4, batch=512,
           steps_per_check=200, max_checks=50, patience=6)


class Net(nn.Module):
    def __init__(self, C=C_IN, H=64):
        super().__init__()
        self.gru = nn.GRU(C, H, num_layers=1, batch_first=True)
        self.head = nn.Linear(H, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(1)


class Seq:
    """격자 묶음(data.to_grid 결과)을 GPU에 올리고 정답 위치마다 최근 W분 창을 잘라 준다.
    운행·채널마다 앞에 W-1개 패딩 행(패딩 표시 = 1)을 붙여 창이 다른 채널로 넘어가지 않게 한다."""
    def __init__(self, G):
        X, new = G["X"], G["new"]
        g = np.cumsum(new)                                   # 1부터 시작하는 그룹 번호
        ppos = np.arange(len(X)) + g * (W - 1)
        P = np.zeros((len(X) + g[-1] * (W - 1), C_IN), np.float32)
        P[:, -1] = 1.0
        P[ppos, :-1] = X; P[ppos, -1] = 0.0
        self.P = torch.from_numpy(P).to(DEV)
        self.end = torch.from_numpy(ppos[G["lab_pos"]]).to(DEV)      # 정답 행의 창 끝(그 분 포함)
        self.y = torch.from_numpy(G["y"]).to(DEV)
        self.y_np, self.trip = G["y"], G["trip"]
        self.off = torch.arange(-W + 1, 1, device=DEV)

    def __len__(self):
        return len(self.y_np)

    def batch(self, idx):
        return self.P[self.end[idx][:, None] + self.off], self.y[idx]

    @torch.no_grad()
    def predict(self, net, bs=16384):
        net.eval(); out = []
        for i in range(0, len(self), bs):
            idx = torch.arange(i, min(i + bs, len(self)), device=DEV)
            x, _ = self.batch(idx)
            out.append(torch.sigmoid(net(x)))           # 예측은 float32(동점이 생기지 않게)
        return torch.cat(out).cpu().numpy()


def bce(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(net, tr, tr_idx, va, seed, log=None, tag="", lr=None, fixed_steps=None, max_checks=None):
    """tr: 학습 Seq, tr_idx: 쓸 정답 행 번호(np 배열), va: 멈춤 판단용 검증 Seq. 가장 좋은 상태로 되돌린 net 반환.
    lr: 학습 속도(없으면 CFG). fixed_steps: 주면 검증 없이 정확히 그 걸음 수만 학습(갈래 (c) 사전 학습, 분량 맞추기)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr or CFG["lr"], weight_decay=CFG["weight_decay"])
    if fixed_steps is not None:
        perm = rng.permutation(tr_idx); ptr = 0; net.train(); tot = 0.0
        for step in range(1, fixed_steps + 1):
            if ptr + CFG["batch"] > len(perm):
                perm = rng.permutation(tr_idx); ptr = 0
            idx = torch.from_numpy(perm[ptr: ptr + CFG["batch"]]).to(DEV); ptr += CFG["batch"]
            x, y = tr.batch(idx)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                z = net(x).float()
            loss = nn.functional.binary_cross_entropy_with_logits(z, y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot += loss.item()
            if step % CFG["steps_per_check"] == 0:
                if log is not None:
                    log.epoch(step // CFG["steps_per_check"] - 1, train_loss=tot / CFG["steps_per_check"], step=step)
                tot = 0.0
        print(f"  [{tag}] 고정 {fixed_steps}걸음 학습", flush=True)
        return net, dict(best_val_pr_auc=float("nan"), best_check=-1, steps=fixed_steps)
    best, best_state, bad, step, k = -1.0, None, 0, 0, 0
    perm = rng.permutation(tr_idx); ptr = 0
    for chk in range(max_checks or CFG["max_checks"]):
        net.train(); t0 = time.time(); tot = 0.0
        for _ in range(CFG["steps_per_check"]):
            if ptr + CFG["batch"] > len(perm):
                perm = rng.permutation(tr_idx); ptr = 0
            idx = torch.from_numpy(perm[ptr: ptr + CFG["batch"]]).to(DEV); ptr += CFG["batch"]
            x, y = tr.batch(idx)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                z = net(x).float()
            loss = nn.functional.binary_cross_entropy_with_logits(z, y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot += loss.item(); step += 1
        pv = va.predict(net)
        ap = float(average_precision_score(va.y_np, pv))
        if log is not None:
            log.epoch(chk, train_loss=tot / CFG["steps_per_check"], val_loss=bce(va.y_np, pv), val_pr_auc=ap,
                      step=step, 초=round(time.time() - t0, 1))
        if ap > best + 1e-5:
            best, bad, k = ap, 0, chk
            best_state = {n: v.detach().clone() for n, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    net.load_state_dict(best_state)
    print(f"  [{tag}] 최고 검증 PR-AUC {best:.4f} (점검 {k}, 총 {step}걸음)", flush=True)
    return net, dict(best_val_pr_auc=best, best_check=k, steps=step)
