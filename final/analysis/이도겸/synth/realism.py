"""가상데이터 사실감 시험(v2, 2026-11-27).

집계 지표(이탈 비율·분위수)는 맞아도 운행 하나하나가 실데이터와 다르면 '실제 같은 데이터에서 채점했다'고 말할 수 없다.
그래서 채널 운행(운행×채널)마다 통계 26개를 내서 세 가지를 본다.

1) 판별 시험(classifier two-sample test, Lopez-Paz & Oquab 2017): 실데이터와 가상 채널 운행을 섞어 분류기에 맞히게 한다.
   5겹 교차검증 AUC가 0.5에 가까울수록 구별이 안 된다. 기준선 = 실데이터끼리(학습 구간 대 나머지) AUC.
2) 통계별 KS 거리: 운행 평균·표준편차·분위수·1분 변화량·자기상관 등 분포 차이. 기준선 = 실데이터끼리 KS.
3) 배경 재사용: 같은 실제 운행이 몇 번 배경으로 쓰였나(외워서 맞히는 문제 방지).

모든 입력은 위밋 원본 형식 CSV(열 12개). 회사 데이터를 저장소 밖으로 내보내지 않는다.
"""
import numpy as np
import pandas as pd

COLS = ["trip", "dur", "el", "u1", "t1", "lo1", "hi1", "u2", "t2", "lo2", "hi2", "status"]
KIND = {"냉장": "chilled", "냉동": "frozen"}
LEVEL = ["mean", "std", "med", "p05", "p95", "iqr", "margin_mean", "out_frac"]
DYN = ["d_std", "d_mad", "d_p99", "d_max", "d_zero", "d_small", "d_big", "d_ac1", "t_ac1", "d_skew", "d_kurt", "up_frac"]
FEATS = LEVEL + DYN + ["first", "first10_mean", "exc_per_h", "dur_h"]
NAMES = {"mean": "운행 평균온도", "std": "운행 내 표준편차", "med": "중앙값", "p05": "5% 분위", "p95": "95% 분위", "iqr": "사분위 범위",
         "margin_mean": "상한까지 평균 여유", "out_frac": "이탈 기록 비율", "d_std": "1분 변화 표준편차", "d_mad": "1분 변화 평균 절대값",
         "d_p99": "1분 변화 99% 크기", "d_max": "1분 최대 변화", "d_zero": "변화 0 비율", "d_small": "변화 0.1℃ 이하 비율",
         "d_big": "변화 2℃ 이상 비율", "d_ac1": "1분 변화 자기상관", "t_ac1": "추세 뺀 온도 자기상관", "d_skew": "변화 왜도",
         "d_kurt": "변화 첨도", "up_frac": "오르는 분 비율", "first": "출발 온도", "first10_mean": "처음 10분 평균",
         "exc_per_h": "시간당 이탈 구간 수", "dur_h": "운행 길이(시간)"}


def read(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    d.columns = COLS
    return d


def long(d):
    parts = []
    for c in ("1", "2"):
        x = d[["trip", "el", "u" + c, "t" + c, "lo" + c, "hi" + c]].copy()
        x.columns = ["trip", "el", "usage", "t", "lo", "hi"]
        x["ch"] = int(c)
        parts.append(x[x.usage.isin(list(KIND))])
    L = pd.concat(parts)
    L.loc[L.t.abs() > 100, "t"] = np.nan                     # 센서 이상값(-4852 등)
    return L.sort_values(["trip", "ch", "el"])


def _ac(v):
    return float(np.corrcoef(v[:-1], v[1:])[0, 1]) if len(v) > 3 and np.std(v) > 0 else np.nan


def run_features(L):
    rows = []
    for (trip, ch), g in L.groupby(["trip", "ch"], sort=False):
        t = g.t.to_numpy(float)
        tt = t[~np.isnan(t)]
        if len(tt) < 30:
            continue
        lo, hi = g.lo.iat[0], g.hi.iat[0]
        d = np.diff(tt)
        out = (tt > hi) | (tt < lo)
        n_exc = int(np.sum(np.diff(np.r_[0, out.astype(int)]) == 1))
        resid = tt - pd.Series(tt).rolling(31, center=True, min_periods=1).mean().to_numpy()
        rows.append(dict(
            trip=trip, ch=ch, kind=KIND[g.usage.iat[0]], dur_h=len(tt) / 60,
            mean=tt.mean(), std=tt.std(), med=np.median(tt), p05=np.percentile(tt, 5), p95=np.percentile(tt, 95),
            iqr=np.subtract(*np.percentile(tt, [75, 25])), margin_mean=hi - tt.mean(), out_frac=out.mean(),
            first=tt[0], first10_mean=tt[:10].mean(), exc_per_h=n_exc / (len(tt) / 60),
            d_std=d.std(), d_mad=np.abs(d).mean(), d_p99=np.percentile(np.abs(d), 99), d_max=np.abs(d).max(),
            d_zero=np.mean(d == 0), d_small=np.mean(np.abs(d) <= 0.1), d_big=np.mean(np.abs(d) >= 2),
            d_ac1=_ac(d), t_ac1=_ac(resid), d_skew=pd.Series(d).skew(), d_kurt=pd.Series(d).kurt(), up_frac=np.mean(d > 0)))
    return pd.DataFrame(rows)


def c2st(A, B, cols=FEATS, seed=0):
    """A(실데이터) 대 B 판별 AUC와 특징 중요도(순열 AUC 감소).
    교차검증은 '묶음' 단위로 나눈다(group 열: 가상은 배경 실제 운행 번호, 실데이터는 운행 번호). 같은 배경에서 나온 가상 운행이
    학습·시험에 함께 들어가면 분류기가 배경을 외워 AUC가 부푼다(조사 B 1장, C2ST는 시험 표본 독립을 가정)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    n = min(len(A), len(B))
    A = A.assign(group="r" + A.trip.astype(str)) if "group" not in A else A
    B = B.assign(group="s" + B.trip.astype(str)) if "group" not in B else B
    D = pd.concat([A.sample(n, random_state=seed).assign(y=0), B.sample(n, random_state=seed).assign(y=1)])
    D = D.sample(frac=1, random_state=seed)
    X = D[cols].assign(chilled=(D.kind == "chilled").astype(int))
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    p = cross_val_predict(m, X, D.y, cv=GroupKFold(5), groups=D.group.values, method="predict_proba")[:, 1]
    auc = roc_auc_score(D.y, p)
    m.fit(X, D.y)
    pi = permutation_importance(m, X, D.y, scoring="roc_auc", n_repeats=3, random_state=seed)
    return float(auc), pd.Series(pi.importances_mean, X.columns).sort_values(ascending=False)


def ks_table(R, S, R2=None):
    from scipy.stats import ks_2samp
    rows = []
    for kind in ("chilled", "frozen"):
        r, s = R[R.kind == kind], S[S.kind == kind]
        for c in FEATS:
            a, b = r[c].dropna(), s[c].dropna()
            row = dict(칸=kind, 통계=NAMES[c], 실데이터_평균=a.mean(), 가상_평균=b.mean(), 실데이터_표준편차=a.std(), 가상_표준편차=b.std(),
                       KS=ks_2samp(a, b).statistic if len(a) and len(b) else np.nan)
            if R2 is not None:
                r2 = R2[R2.kind == kind][c].dropna()
                row["KS_실데이터끼리"] = ks_2samp(a, r2).statistic
            rows.append(row)
    return pd.DataFrame(rows).round(3)


def realism(real_csv, syn_csv, trips_csv=None, train_frac=0.6):
    """실데이터 학습 구간 대 가상데이터. 반환: (요약 dict, KS 표, 중요도 표)."""
    FR = run_features(long(read(real_csv)))
    ids = np.sort(FR.trip.unique())
    cut = ids[int(len(ids) * train_frac)]
    tr, rest = FR[FR.trip < cut], FR[FR.trip >= cut]
    FS = run_features(long(read(syn_csv)))
    if trips_csv is not None:                                  # 가상 운행의 묶음 = 배경 실제 운행
        bgmap = pd.read_csv(trips_csv, encoding="utf-8-sig").set_index("trip").bg_trip
        FS["group"] = "b" + FS.trip.map(bgmap).astype(str)
    base, _ = c2st(tr, rest)
    auc, imp = c2st(tr, FS)
    auc_lvl, _ = c2st(tr, FS, LEVEL)
    auc_dyn, _ = c2st(tr, FS, DYN)
    auc_k = {k: c2st(tr[tr.kind == k], FS[FS.kind == k])[0] for k in ("chilled", "frozen")}
    ks = ks_table(tr, FS, rest)
    summ = {"판별 AUC 실데이터끼리(기준선)": round(base, 3), "판별 AUC 실데이터 대 가상": round(auc, 3),
            "판별 AUC 냉장만": round(auc_k["chilled"], 3), "판별 AUC 냉동만": round(auc_k["frozen"], 3),
            "판별 AUC 수준 통계만": round(auc_lvl, 3), "판별 AUC 변화 통계만": round(auc_dyn, 3),
            "KS 중앙값(가상)": round(float(ks.KS.median()), 3), "KS 최대(가상)": round(float(ks.KS.max()), 3),
            "KS 중앙값(실데이터끼리)": round(float(ks.KS_실데이터끼리.median()), 3)}
    if trips_csv is not None:
        T = pd.read_csv(trips_csv, encoding="utf-8-sig")
        u = T.bg_trip.value_counts()
        summ.update({"배경 운행 종류": int(u.size), "배경 재사용 평균": round(float(u.mean()), 2), "배경 재사용 최대": int(u.max())})
    imp = imp.rename(lambda c: NAMES.get(c, c)).round(4).rename("순열 AUC 감소").reset_index().rename(columns={"index": "통계"})
    return summ, ks, imp


# ───────── 위밋 기준 비교표(2026-11-27): 온도 범위, 이탈 길이와 빈도, 데이터 품질 ─────────
def wemeet_table(df, trips=None):
    """위밋 원본 형식 표(열 12개, read() 결과) → 칸 종류별 지표. trips를 주면 그 운행만.
    채널 단위로 잰다(위밋 통계표는 행 단위 상태라 냉장 이탈이 부풀려진다 — 인계 2장 참고)."""
    if trips is not None:
        df = df[df.trip.isin(trips)]
    rows = {}
    for c in ("1", "2"):
        x = df[["trip", "el", "u" + c, "t" + c, "lo" + c, "hi" + c]].copy()
        x.columns = ["trip", "el", "usage", "t", "lo", "hi"]
        x = x[x.usage.isin(list(KIND))]
        x["ch"] = int(c)
        rows[c] = x
    X = pd.concat(rows.values()).sort_values(["trip", "ch", "el"])
    X["kind"] = X.usage.map(KIND)
    X["anom"] = X.t.abs() > 100
    X["miss"] = X.t.isna()
    out = {}
    for kind, g in X.groupby("kind"):
        v = g[~g.anom & ~g.miss]
        o = (v.t > v.hi) | (v.t < v.lo)
        lens, low = [], []
        hours = 0.0
        for (_tr, _ch), h in v.assign(o=o.values).groupby(["trip", "ch"], sort=False):
            hours += len(h) / 60
            r = _runs_bool(h.o.to_numpy())
            for s, l in r:
                lens.append(l)
                low.append(bool(h.t.iat[s] < h.lo.iat[s]))
        lens = np.array(lens)
        out[kind] = {"평균": v.t.mean(), "표준편차": v.t.std(), "5%": v.t.quantile(.05), "95%": v.t.quantile(.95),
                     "이탈 기록 비율": o.mean(), "운행시간당 이탈 구간": len(lens) / max(hours, 1e-9),
                     "이탈 길이 중앙(분)": float(np.median(lens)) if len(lens) else np.nan,
                     "5분 이하": float((lens <= 5).mean()) if len(lens) else np.nan,
                     "30분 초과": float((lens > 30).mean()) if len(lens) else np.nan,
                     "하한 쪽 비율": float(np.mean(low)) if low else np.nan,
                     "센서 이상값(±100℃ 밖)": g.anom.mean(), "결측": g.miss.mean()}
    return pd.DataFrame(out).round(3)


def _runs_bool(m):
    m = np.r_[False, np.asarray(m, bool), False]
    d = np.diff(m.astype(int)); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1)
    return list(zip(s, e - s))


def wemeet_stats(df):
    """위밋 temperature_stats.csv와 같은 표: 칸 용도(라벨) × 행 상태(전체/전체(이상 제외)/정상/이탈/이상)별
    측정수·평균·분산·표준편차·최소·최대. df는 read() 결과(열 12개, status = 행 단위 온도상태)."""
    rows = []
    for c in ("1", "2"):
        x = df[["u" + c, "t" + c, "status"]].copy(); x.columns = ["usage", "t", "status"]
        rows.append(x[x.usage.isin(list(KIND)) & x.t.notna()])
    X = pd.concat(rows)
    out = []
    for u in ("냉동", "냉장"):
        g = X[X.usage == u]
        for nm, m in (("전체", np.ones(len(g), bool)), ("전체(이상 제외)", (g.status != "이상").to_numpy()),
                      ("정상", (g.status == "정상").to_numpy()), ("이탈", (g.status == "이탈").to_numpy()),
                      ("이상", (g.status == "이상").to_numpy())):
            v = g.t.to_numpy(float)[m]
            out.append({"용도": u, "온도상태": nm, "측정수": len(v), "평균": v.mean() if len(v) else np.nan,
                        "분산": v.var(ddof=1) if len(v) > 1 else np.nan, "표준편차": v.std(ddof=1) if len(v) > 1 else np.nan,
                        "최소": v.min() if len(v) else np.nan, "최대": v.max() if len(v) else np.nan})
    return pd.DataFrame(out)
