"""손실 기반 경보를 사건 수준의 경보량(시간당 0.05·0.1·0.2회)에서 채점. 실행: SYNTH_WORK=<작업 폴더> python 이도겸/risk/prod_budget_run.py"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
from 이도겸.sealguard import require_open; require_open("risk/prod_budget_run.py")   # 사전 등록 변경 25
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from 이도겸.risk.early_warning import FEATS_P, features, synth_minutes, alert_metrics, find_threshold
from 이도겸.synth.labels import from_real
S = os.environ.get("SYNTH_WORK", ".")
raw, L, R = pickle.load(open(os.path.join(S, "out", "real_raw_L_runs.pkl"), "rb"))
ids = np.sort(L.vid.unique()); n = len(ids)
part = {"학습": ids[: int(n * .6)], "검증": ids[int(n * .6): int(n * .8)], "평가": ids[int(n * .8):]}
F = {k: features(from_real(L[L.vid.isin(v) & ~L.missing.astype(bool)])) for k, v in part.items()}
Fs = features(synth_minutes(os.path.join(S, "out", "v27_splits", "train", "real-rate")))
ev, va = F["평가"], F["검증"]; tgt = "y_prod30"
rows = []
for name, Tr in {"① 가상데이터만": Fs, "② 실데이터 학습 구간": F["학습"], "규칙: 상자 겉면 여유만": None}.items():
    if Tr is None:
        e, v = -ev["m_prod"], -va["m_prod"]
    else:
        m = Tr[tgt].notna()
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(Tr.loc[m, FEATS_P], Tr.loc[m, tgt])
        e = pd.Series(np.nan, index=ev.index); e[ev[tgt].notna()] = clf.predict_proba(ev.loc[ev[tgt].notna(), FEATS_P])[:, 1]
        v = pd.Series(np.nan, index=va.index); v[va[tgt].notna()] = clf.predict_proba(va.loc[va[tgt].notna(), FEATS_P])[:, 1]
    e = e.where(ev[tgt].notna()); v = v.where(va[tgt].notna())
    for rate in (0.05, 0.1, 0.2):
        thr = find_threshold(va, v, rate, lo_q=0.9, hi_q=0.99999)
        am = alert_metrics(ev, e, thr, start_col="start_prod")
        rows.append(dict(방법=name, 목표_시간당경보=rate, 이탈수=int(ev.start_prod.sum()), **am)); print(rows[-1], flush=True)
pd.DataFrame(rows).round(3).to_csv(os.path.join("이도겸", "data", "risk", "손실기반경보_경보량별_평가구간.csv"), index=False, encoding="utf-8-sig")
