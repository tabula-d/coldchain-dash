"""968 청구항 7: 대응 결과를 저장하고 주기적으로 다시 학습하는 루프 (반영요청 C 4절).

  python -m coldeye.engine.retrain --weeks 3 --n-week 40

0주차 데이터로 학습 → 1주차 운영(점수·알림·시나리오 이력 저장) → 쌓인 데이터로 다시 학습 → 다음 주 …
매주 그 주 데이터(학습 전)에서 1차·2차 확률의 PR-AUC와 2차 통지 성능을 본다. 시나리오 이력(ScenarioHistory)은
주를 넘어 이어진다. 시뮬레이터에서는 기사 대응이 온도를 바꾸지 않으므로 '대응 효과'를 배우는 것은 아니다.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from coldeye.engine.cause import ScenarioHistory
from coldeye.config import Config
from coldeye.core.evaluate import act_labels, events, summarize
from coldeye.engine.model import pr_auc
from coldeye.engine.monitor import run_channel
from coldeye.engine.pipeline import score, sim_data, train_on_sim


def _offset(d, F, k):
    d = d.copy(); F = F.copy(); d["vid"] += k; F["vid"] += k
    return d, F


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=3)
    ap.add_argument("--n-week", type=int, default=40, help="한 주에 들어오는 운행(차량) 수")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = Config()
    d0, F0 = sim_data(a.n_week, a.seed, cfg)
    pool = [(d0, F0)]
    hist = ScenarioHistory(); rng = np.random.default_rng(a.seed); rows = []
    for w in range(1, a.weeks + 1):
        d_all = pd.concat([x[0] for x in pool], ignore_index=True); F_all = pd.concat([x[1] for x in pool], ignore_index=True)
        tr = d_all.vid % 3 != 0                                       # 차량 단위로 학습·검증 나누기
        vt = set(d_all.vid[tr]); vv = set(d_all.vid[~tr])
        B = train_on_sim(cfg, seed=a.seed, data=(d_all[d_all.vid.isin(vt)], F_all[F_all.vid.isin(vt)],
                                                  d_all[d_all.vid.isin(vv)], F_all[F_all.vid.isin(vv)]),
                         choose_theta1=False, log=lambda *x: None)
        dw, Fw = _offset(*sim_data(a.n_week, a.seed + 1000 * w, cfg), 10_000 * w)
        score(Fw, B)
        ev = events(dw, cfg)
        al = []
        order = ["arrival_min", "idx"] if "idx" in Fw else ["arrival_min", "t_min"]
        for _, g in Fw.sort_values(order).groupby(["vid", "ch"], sort=False):
            al += run_channel(g, cfg, hist, rng, B["dt"])
        A = pd.DataFrame(al)
        mgr = A[A.level == "2차(관리자)"] if len(A) else A
        te = Fw[~Fw.out]
        s = summarize(f"{w}주차", ev, mgr, dw.groupby("vid").t_true.max().sum() / 60, cfg.eval_before_min)
        rows.append(dict(주차=w, 학습_운행=d_all.vid.nunique(), 학습_중대사건=int(B["ev_tr"].act.sum()),
                         PR_AUC_1차=round(pr_auc(te.y.values, te.p.values), 3),
                         PR_AUC_2차=round(pr_auc(act_labels(Fw, ev, cfg.horizon_min), Fw.p2.values), 3),
                         **{k: v for k, v in s.items() if k != "방식"}))
        pool.append((dw, Fw))                                         # 이번 주 결과를 저장 → 다음 학습에 포함
        print(f"[{w}주차 끝] 학습 운행 {d_all.vid.nunique()}개")
    print(pd.DataFrame(rows).to_string(index=False))
    top = sorted(((v, k) for k, v in hist.n.items()), reverse=True)[:3]
    print("[시나리오 이력(주를 넘어 누적)]", [(k[0], k[1], n, f"성공률 {hist.success_rate(*k):.0%}") for n, k in top])


if __name__ == "__main__":
    main()
