"""딥러닝(GRU) 조기 경보 — 그래디언트 부스팅과 같은 정답·같은 채점으로 비교 (2026-11-29, 실험 E2).

같은 것: 정답(y30 = 30분 안 이탈 시작, y30_5 = 5분 이상 이어지는 이탈, y_prod30 = 30분 안 상자 겉면 한계 초과),
         특징 계산(early_warning.features, 지금까지의 기록만), 실데이터 학습·검증·평가 나누기(운행번호 순 60/20/20),
         경보 문턱(검증 구간에서 시간당 경보 목표에 맞춤 → 평가 구간에 적용), 10분 재경보 금지, 채점 함수(alert_metrics).
다른 것: GRU는 사람이 만든 특징 대신 최근 W분(기본 60)의 기록 순서를 그대로 본다.
  입력(분마다, 모두 그 시점까지의 값): 상한까지 여유/5, 하한까지 여유/5, 1분 변화, 범위 밖 여부, 빈 값 표시, 상자 겉면 여유/5, 운행 경과/300,
  앞쪽 빈칸 표시(운행 시작 전). 칸 종류(냉동)는 마지막에 붙인다. 세 정답을 한 모델이 함께 배운다(빈 정답은 손실에서 뺌).
학습 세트 ① 가상(v2.7 real-rate 학습) ② 실데이터 학습 구간 ③ 둘 다. 검증 구간 PR-AUC로 가장 좋은 에포크를 고른다.
기록: 대시보드(out/runs, RunLogger)와 이도겸/data/risk/조기경보_GRU비교_*.csv.
실행: SYNTH_WORK=<out 폴더의 상위> python -m 이도겸.risk.gru_warning [--epochs 8] [--window 60] [--sets 1,2,3] [--seeds 0]
"""
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from 이도겸.dash.runlog import RunLogger
from 이도겸.risk.early_warning import FEATS, FEATS_P, alert_metrics, features, find_threshold, synth_minutes
from 이도겸.synth.labels import from_real

TARGETS = ["y30", "y30_5", "y_prod30"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def seq_inputs(F):
    """특징 표 F(운행·채널별로 이어져 있고 시간순) → 분마다 입력 채널. 모두 인과적(지금까지의 값)."""
    T = F["T"].to_numpy(float)
    miss = ~np.isfinite(T)
    grp = (F.trip.astype(str) + "_" + F.ch.astype(str)).to_numpy()
    new = np.r_[True, grp[1:] != grp[:-1]]
    d1 = np.r_[np.nan, np.diff(T)]; d1[new] = 0.0
    out = (F.m_up.to_numpy() < 0) | (F.m_lo.to_numpy() < 0)
    X = np.stack([np.nan_to_num(F.m_up.to_numpy() / 5.0), np.nan_to_num(F.m_lo.to_numpy() / 5.0),
                  np.clip(np.nan_to_num(d1), -3, 3), out.astype(float), miss.astype(float),
                  np.nan_to_num(F.m_prod.to_numpy() / 5.0), F.elapsed.to_numpy() / 300.0], 1).astype(np.float32)
    X = np.clip(X, -20, 20)
    return X, new


def padded(F, W):
    """운행·채널마다 앞에 W-1개 빈 줄(빈칸 표시 채널=1)을 붙인 큰 배열과, 각 행의 위치."""
    X, new = seq_inputs(F)
    g = np.cumsum(new)                      # 1부터 시작하는 그룹 번호
    pos = np.arange(len(F)) + g * (W - 1)
    P = np.zeros((len(F) + g[-1] * (W - 1), X.shape[1] + 1), np.float32)
    P[:, -1] = 1.0                          # 빈칸 표시(기본 1, 실제 행은 0)
    P[pos, :-1] = X; P[pos, -1] = 0.0
    return torch.from_numpy(P), torch.from_numpy(pos)


class Net(nn.Module):
    def __init__(self, C, H=64):
        super().__init__()
        self.gru = nn.GRU(C, H, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(H + 1, 64), nn.ReLU(), nn.Linear(64, len(TARGETS)))

    def forward(self, x, frozen):
        _, h = self.gru(x)
        return self.head(torch.cat([h[-1], frozen[:, None]], 1))


class Seq:
    """한 데이터(특징 표)를 GPU에 올려 두고 창을 잘라 준다."""
    def __init__(self, F, W):
        self.F, self.W = F, W
        P, pos = padded(F, W)
        self.P, self.pos = P.to(DEV), pos.to(DEV)
        self.frozen = torch.tensor(F.frozen.to_numpy(np.float32), device=DEV)
        self.Y = torch.tensor(F[TARGETS].to_numpy(np.float32), device=DEV)       # 빈 값 = nan
        self.off = torch.arange(-W + 1, 1, device=DEV)

    def batch(self, idx):
        return self.P[self.pos[idx][:, None] + self.off], self.frozen[idx], self.Y[idx]

    @torch.no_grad()
    def predict(self, net, bs=16384):
        net.eval(); out = []
        for i in range(0, len(self.F), bs):
            idx = torch.arange(i, min(i + bs, len(self.F)), device=DEV)
            x, f, _ = self.batch(idx)
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                out.append(torch.sigmoid(net(x, f).float()).cpu())
        return torch.cat(out).numpy()


def prauc(F, P):
    return {t: float(average_precision_score(F.loc[F[t].notna(), t], P[F[t].notna().to_numpy(), k])) for k, t in enumerate(TARGETS)}


def train(name, trains, val, epochs, seed, W, log):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(trains[0].P.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * sum((len(s.F) // 4096 + 1) for s in trains))
    best, best_state = -1, None
    for ep in range(epochs):
        net.train(); t0 = time.time(); tot, n = 0.0, 0
        order = [(si, j) for si, s in enumerate(trains) for j in torch.randperm(len(s.F)).split(4096)]
        np.random.shuffle(order)
        for si, idx in order:
            x, f, y = trains[si].batch(idx.to(DEV))
            m = ~torch.isnan(y)
            if not m.any():
                continue
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                z = net(x, f).float()
            loss = nn.functional.binary_cross_entropy_with_logits(z[m], y[m])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * m.sum().item(); n += m.sum().item()
        pv = val.predict(net); ap = prauc(val.F, pv)
        yv = val.F[TARGETS].to_numpy(float); mv = np.isfinite(yv)
        vloss = float(-np.mean(yv[mv] * np.log(np.clip(pv[mv], 1e-6, 1)) + (1 - yv[mv]) * np.log(np.clip(1 - pv[mv], 1e-6, 1))))
        score = ap["y30"] + ap["y_prod30"]
        log.epoch(ep, train_loss=tot / max(n, 1), val_loss=vloss, **{f"val_PR_AUC_{k}": v for k, v in ap.items()}, 초=round(time.time() - t0, 1))
        print(f"  [{name} seed{seed}] ep{ep} loss {tot / max(n, 1):.4f} val {vloss:.4f} {ap} {time.time() - t0:.0f}s", flush=True)
        if score > best:
            best = score; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net


def evaluate(method, P_ev, P_va, ev, va, rows, alerts):
    """같은 채점: PR-AUC + 검증 구간에서 고른 문턱으로 평가 구간 경보 지표."""
    for k, t in enumerate(TARGETS):
        m = ev[t].notna().to_numpy()
        y = ev.loc[m, t].to_numpy()
        rows.append(dict(정답=t, 방법=method, PR_AUC=average_precision_score(y, P_ev[m, k]), ROC_AUC=roc_auc_score(y, P_ev[m, k]), 양성비율=y.mean()))
        se = pd.Series(np.where(m, P_ev[:, k], np.nan), index=ev.index)
        sv = pd.Series(np.where(va[t].notna().to_numpy(), P_va[:, k], np.nan), index=va.index)
        plan = {"y30": [(1.0, "start", "모든 이탈"), (1.0, "start_fresh5", "새로 시작한 5분 이상 이탈")],
                "y30_5": [(0.5, "start5", "5분 이상 이탈"), (1.0, "start5", "5분 이상 이탈"), (1.0, "start_fresh5", "새로 시작한 5분 이상 이탈")],
                "y_prod30": [(0.1, "start_prod", "상자 겉면 한계 초과 시작"), (0.2, "start_prod", "상자 겉면 한계 초과 시작")]}[t]
        for rate, col, nm in plan:
            thr = find_threshold(va, sv, rate)
            alerts.append(dict(정답=t, 방법=method, 목표_시간당경보=rate, 채점_이탈=nm, 이탈수=int(ev[col].sum()), **alert_metrics(ev, se, thr, start_col=col)))
    return rows, alerts


def main():
    from 이도겸.sealguard import require_open; require_open("risk/gru_warning.py")   # 사전 등록 변경 25
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--sets", default="1,2,3"); ap.add_argument("--seeds", default="0"); ap.add_argument("--no-gbm", action="store_true")
    a = ap.parse_args()
    S = os.environ.get("SYNTH_WORK", ".")
    OUT = os.path.join("이도겸", "data", "risk"); os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(S, "out", "gru_feats.pkl")
    if os.path.exists(cache):
        F, Fs = pickle.load(open(cache, "rb"))
    else:
        raw, L, R = pickle.load(open(os.path.join(S, "out", "real_raw_L_runs.pkl"), "rb"))
        ids = np.sort(L.vid.unique()); n = len(ids)
        part = {"학습": ids[: int(n * .6)], "검증": ids[int(n * .6): int(n * .8)], "평가": ids[int(n * .8):]}
        F = {k: features(from_real(L[L.vid.isin(v) & ~L.missing.astype(bool)])) for k, v in part.items()}
        Fs = features(synth_minutes(os.path.join(S, "out", "v27_splits", "train", "real-rate")))
        pickle.dump((F, Fs), open(cache, "wb"))
    print("분 수: 실 학습", len(F["학습"]), "검증", len(F["검증"]), "평가", len(F["평가"]), "가상", len(Fs), "| 장치", DEV, flush=True)
    W = a.window
    D = {"가상": Seq(Fs, W), "실학습": Seq(F["학습"], W), "검증": Seq(F["검증"], W), "평가": Seq(F["평가"], W)}
    ev, va = F["평가"], F["검증"]
    sets = {"1": ("① 가상데이터만", ["가상"]), "2": ("② 실데이터 학습 구간", ["실학습"]), "3": ("③ 가상+실데이터", ["가상", "실학습"])}
    rows, alerts = [], []
    # 비교 기준: 같은 실행 안에서 부스팅·규칙도 같은 함수로 채점
    if not a.no_gbm:
        for key in a.sets.split(","):
            nm, parts = sets[key]
            Tr = pd.concat([{"가상": Fs, "실학습": F["학습"]}[p] for p in parts])
            Pe, Pv = np.zeros((len(ev), 3)), np.zeros((len(va), 3))
            for k, t in enumerate(TARGETS):
                fe = FEATS_P if t == "y_prod30" else FEATS; m = Tr[t].notna()
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(Tr.loc[m, fe], Tr.loc[m, t])
                Pe[:, k] = clf.predict_proba(ev[fe])[:, 1]; Pv[:, k] = clf.predict_proba(va[fe])[:, 1]
            evaluate("부스팅 " + nm, Pe, Pv, ev, va, rows, alerts)
            print("부스팅", nm, {r["정답"]: round(r["PR_AUC"], 4) for r in rows[-3:]}, flush=True)
        rule = lambda X: np.stack([np.nan_to_num(-X.m_up.where(X.frozen == 0, X.m_up / 2).to_numpy(), nan=-99)] * 2 + [-X.m_prod.to_numpy()], 1)
        evaluate("규칙: 여유만", rule(ev), rule(va), ev, va, rows, alerts)
    for key in a.sets.split(","):
        nm, parts = sets[key]
        for seed in [int(s) for s in a.seeds.split(",")]:
            log = RunLogger(f"GRU {nm} seed{seed}", dict(model="GRU 2층 64", window_min=W, epochs=a.epochs, seed=seed, train=nm,
                                                       targets=TARGETS, data="실데이터 평가 구간(운행번호 순 80~100%)"))
            with log:
                net = train(nm, [D[p] for p in parts], D["검증"], a.epochs, seed, W, log)
                Pe, Pv = D["평가"].predict(net), D["검증"].predict(net)
                r0 = len(rows); evaluate(f"GRU {nm} seed{seed}", Pe, Pv, ev, va, rows, alerts)
                fin = {f"평가_PR_AUC_{r['정답']}": r["PR_AUC"] for r in rows[r0:]}
                gb = {r["정답"]: r["PR_AUC"] for r in rows if r["방법"] == "부스팅 " + nm}
                rl = {r["정답"]: r["PR_AUC"] for r in rows if r["방법"] == "규칙: 여유만"}
                log.finish(fin, compare={"GRU": {t: fin[f"평가_PR_AUC_{t}"] for t in TARGETS}, "부스팅": gb, "규칙: 여유만": rl} if gb else None)
                # 대시보드 겹쳐 보기용: 평가 구간 실운행의 30분 안 이탈 위험 점수와 경보(검증에서 정한 시간당 1회 문턱)
                thr = find_threshold(va, pd.Series(np.where(va.y30.notna(), Pv[:, 0], np.nan), index=va.index), 1.0)
                trips = {}
                for (tr, ch), g in ev.assign(p=Pe[:, 0]).groupby(["trip", "ch"]):
                    if ch != g.ch.iat[0]:
                        continue
                    s = g.p.where(g.y30.notna()); al, last = [], -1e9
                    for t_, v in zip(g.t_min, s):
                        if v == v and v >= thr and t_ - last >= 10:
                            al.append(round(float(t_), 1)); last = t_
                    d = trips.setdefault(int(tr), dict(t=[], score=[], alerts=[]))
                    if not d["t"]:
                        d.update(t=g.t_min.round(1).tolist(), score=np.round(s.fillna(0).to_numpy(), 3).tolist(), alerts=al)
                log.save_preds("data/raw/temperature_3months.csv", trips, threshold=float(thr), horizon_min=30, label=f"GRU {nm}")
                print(f"GRU {nm} seed{seed}", {r["정답"]: round(r["PR_AUC"], 4) for r in rows[r0:r0 + 3]}, flush=True)
    R_ = pd.DataFrame(rows).round(4); A = pd.DataFrame(alerts).round(3)
    R_.to_csv(os.path.join(OUT, "조기경보_GRU비교_성능_평가구간.csv"), index=False, encoding="utf-8-sig")
    A.to_csv(os.path.join(OUT, "조기경보_GRU비교_운영지표_평가구간.csv"), index=False, encoding="utf-8-sig")
    print(R_.pivot_table(index="방법", columns="정답", values="PR_AUC").round(3).to_string())


if __name__ == "__main__":
    main()
