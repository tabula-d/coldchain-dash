import numpy as np, pandas as pd, sys
from pathlib import Path
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).parent / "out"
F = pd.read_csv(OUT / "run_feats.csv")
KIND = {"냉장": "chilled", "냉동": "frozen"}
F["kind"] = F.usage.map(KIND)

STAT = ["mean", "std", "med", "p05", "p95", "iqr", "margin_mean", "first", "first10_mean",
        "d_std", "d_mad", "d_p99", "d_max", "d_zero", "d_small", "d_big", "d_ac1", "t_ac1",
        "d_skew", "d_kurt", "up_frac", "out_frac", "exc_per_h", "dur_h", "dec1", "nan_frac"]
MODEL_X = [c for c in STAT if c not in ("dec1", "nan_frac")]  # format tells reported separately

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)

def q(s):
    s = s.dropna(); return f"{s.quantile(.1):7.2f} {s.median():7.2f} {s.quantile(.9):7.2f} | m {s.mean():7.2f} sd {s.std():6.2f}"

print("=== format tells ===")
print(F.groupby("src")[["el0", "el_irreg", "dec1", "nan_frac"]].mean().round(3))

for kind in ("chilled", "frozen"):
    print(f"\n=== {kind}: per channel-run stats, p10 / median / p90 | mean, sd  (KS vs real-all) ===")
    R = F[(F.src == "real") & (F.kind == kind)]
    rows = []
    for c in STAT:
        r = dict(feat=c, real=q(R[c]))
        for src in ("real-rate", "enriched"):
            S = F[(F.src == src) & (F.kind == kind)]
            r[src] = q(S[c]); r["KS_" + src] = ks_2samp(R[c].dropna(), S[c].dropna()).statistic
        rt = R[R.part == "train"][c].dropna(); rr = R[R.part == "rest"][c].dropna()
        r["KS_real_vs_real"] = ks_2samp(rt, rr).statistic
        rows.append(r)
    T = pd.DataFrame(rows).sort_values("KS_real-rate", ascending=False)
    print(T[["feat", "real", "real-rate", "KS_real-rate", "KS_real_vs_real"]].to_string(index=False))
    T.to_csv(OUT / f"stats_{kind}.csv", index=False)

def c2st(A, B, name, X=MODEL_X):
    D = pd.concat([A.assign(y=0), B.assign(y=1)])
    n = min(len(A), len(B)); D = pd.concat([D[D.y == 0].sample(n, random_state=0), D[D.y == 1].sample(n, random_state=0)])
    D = D.assign(chilled=(D.kind == "chilled").astype(int))
    Xc = X + ["chilled"]
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    p = cross_val_predict(m, D[Xc], D.y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    auc = roc_auc_score(D.y, p)
    m.fit(D[Xc], D.y)
    pi = permutation_importance(m, D[Xc], D.y, scoring="roc_auc", n_repeats=5, random_state=0)
    imp = pd.Series(pi.importances_mean, Xc).sort_values(ascending=False)
    print(f"\n[C2ST] {name}: AUC {auc:.3f}  (0.5 = 구별 못함)  top: " + ", ".join(f"{k} {v:.3f}" for k, v in imp.head(8).items()))
    return auc, imp, D.assign(p=p)

print("\n=== classifier two-sample test (5-fold AUC) ===")
R = F[F.src == "real"]
c2st(R[R.part == "train"], R[R.part == "rest"], "실데이터 앞60% vs 뒤40% (기준선)")
auc, imp, D = c2st(R, F[F.src == "real-rate"], "실데이터 전체 vs 가상 real-rate")
imp.to_csv(OUT / "c2st_importance_realrate.csv")
D.to_csv(OUT / "c2st_scores_realrate.csv", index=False)
c2st(R, F[F.src == "enriched"], "실데이터 전체 vs 가상 enriched")
for kind in ("chilled", "frozen"):
    c2st(R[R.kind == kind], F[(F.src == "real-rate") & (F.kind == kind)], f"{kind}만: 실 vs real-rate")
# only level stats (mean/std/quantiles) vs only dynamics
c2st(R, F[F.src == "real-rate"], "수준 통계만(평균·표준편차·분위)", ["mean", "std", "med", "p05", "p95", "iqr", "margin_mean", "out_frac"])
c2st(R, F[F.src == "real-rate"], "변화 통계만(1분 변화량)", ["d_std", "d_mad", "d_p99", "d_max", "d_zero", "d_small", "d_big", "d_ac1", "t_ac1", "d_skew", "d_kurt", "up_frac"])
