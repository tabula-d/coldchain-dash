"""온도 이탈 확률 모델 (968 청구항 2, 설명 S221~S233의 단계적 보정).

같은 구조를 다룬 출원 10-2025-0133049(AI 온도 이탈 확률 예측, 책자 #6)는 원문 미공개라 책자 요약 기준이다.

1단계 기본 모델: 온도 특징만으로 확률 p0
2단계 1차 보정: logit(p0) + 주행 상황·외기 특징 → p1
3단계 2차 보정: logit(p1) + 현재 상황(정차·여유) + 차량별 냉각 특성·계절 특징 → p2
앞 단계 점수는 차량 단위 교차 적합(out-of-fold)으로 만들어 다음 단계를 학습한다.
특허는 보정 계수를 주지 않으므로, 각 단계를 로지스틱 회귀로 데이터에서 학습한다.
외부 라이브러리 없이 numpy로 구현한다(일부 PC에서 scikit-learn이 보안 정책에 막힘).
"""
import numpy as np
import pandas as pd

from coldeye.core.features import BASE, CORR1, CORR2, CTX2, PERSIST_SETS, PERSIST_X


class Logistic:
    """L2 정규화 로지스틱 회귀. 결측은 학습 중앙값으로 채우고 결측 표시 열을 더한다."""

    def __init__(self, l2=1e-3, iters=300, lr=0.5, balanced=False):
        self.l2, self.iters, self.lr, self.balanced = l2, iters, lr, balanced

    def _prep(self, X, fit=False):
        X = np.asarray(X, float)
        miss = np.isnan(X)
        if fit:
            self.med = np.nanmedian(X, axis=0); self.med = np.where(np.isnan(self.med), 0, self.med)
            self.keep_miss = miss.any(axis=0)
        X = np.where(miss, self.med, X)
        X = np.hstack([X, miss[:, self.keep_miss].astype(float)])
        if fit:
            self.mu = X.mean(0); self.sd = X.std(0) + 1e-9
        return (X - self.mu) / self.sd

    def fit(self, X, y):
        Z = self._prep(X, fit=True); y = np.asarray(y, float)
        n, k = Z.shape
        w_pos = (n / (2 * y.sum())) if self.balanced and y.sum() > 0 else 1.0
        w_neg = (n / (2 * (n - y.sum()))) if self.balanced else 1.0
        sw = np.where(y == 1, w_pos, w_neg)
        self.w = np.zeros(k); self.b = 0.0
        for _ in range(self.iters):  # 뉴턴 대신 단순한 경사하강 + 적응 학습률(Adam)
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = sw * (p - y)
            gw = Z.T @ g / n + self.l2 * self.w; gb = g.mean()
            if not hasattr(self, "_m"):
                self._m = np.zeros(k + 1); self._v = np.zeros(k + 1); self._t = 0
            self._t += 1; grad = np.r_[gw, gb]
            self._m = 0.9 * self._m + 0.1 * grad; self._v = 0.999 * self._v + 0.001 * grad ** 2
            step = self.lr * 0.1 * (self._m / (1 - 0.9 ** self._t)) / (np.sqrt(self._v / (1 - 0.999 ** self._t)) + 1e-8)
            self.w -= step[:-1]; self.b -= step[-1]
        return self

    def decision(self, X):
        return self._prep(X) @ self.w + self.b

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.decision(X)))


class _GB:
    """scikit-learn 그래디언트 부스팅(결측 허용). decision은 logit."""

    def __init__(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=0)  # 확률이 부풀지 않게 가중치 없이

    def fit(self, X, y):
        self.m.fit(X, y); return self

    def decision(self, X):
        p = np.clip(self.m.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))


def make_learner(kind="auto"):
    if kind in ("gb", "auto"):
        try:
            _GB(); return _GB
        except ImportError:
            if kind == "gb":
                raise
    return Logistic


class StagedExcursionModel:
    """기본 → 1차 보정 → 2차 보정. predict는 단계별 확률을 모두 돌려준다.
    kind='gb'(scikit-learn 그래디언트 부스팅), 'lr'(numpy 로지스틱), 'auto'(gb가 안 되면 lr)."""

    def __init__(self, kind="auto"):
        self.L = make_learner(kind)
        self.kind = "gb" if self.L is _GB else "lr"

    def _oof(self, X, y, groups, folds=3):
        """앞 단계 점수를 '그 차량을 빼고 학습한 모델'로 만든다(교차 적합). 학습 데이터 점수를 그대로 쓰면
        트리 모델이 학습 데이터에 맞춰져 있어서 다음 단계가 앞 단계만 믿고 새 정보를 무시한다."""
        z = np.empty(len(y)); fold = pd.factorize(np.asarray(groups))[0] % folds   # 차량 순번으로 나눔
        for k in range(folds):
            tr = fold != k
            z[~tr] = self.L().fit(X[tr], y[tr]).decision(X[~tr])
        return z

    def fit(self, F, y):
        y = np.asarray(y); g = F["vid"].values
        X0 = F[BASE].values
        self.m0 = self.L().fit(X0, y); z0 = self._oof(X0, y, g)
        X1 = np.c_[z0, F[CORR1].values]
        self.m1 = self.L().fit(X1, y); z1 = self._oof(X1, y, g)
        self.m2 = self.L().fit(np.c_[z1, F[CTX2 + CORR2].values], y)
        return self

    def predict(self, F):
        z0 = self.m0.decision(F[BASE].values)
        z1 = self.m1.decision(np.c_[z0, F[CORR1].values])
        z2 = self.m2.decision(np.c_[z1, F[CTX2 + CORR2].values])
        sig = lambda z: 1 / (1 + np.exp(-z))
        return sig(z0), sig(z1), sig(z2)


class PersistModel:
    """2차 임계용 확률: '지금 진행 중이거나 곧(지평 안에) 시작될 이탈이 허용 시간을 넘길(또는 하한 이탈할) 확률'.
    968 청구항 1의 2차 임계가 어떤 확률인지 특허에 없어서 이렇게 해석했다(팀 해석).
    정답은 평가와 같은 사건 정의(excursion.segments)로 만든다: evaluate.act_labels."""

    def __init__(self, kind="auto", feats="v2"):
        self.L = make_learner(kind)
        self.cols = PERSIST_SETS.get(feats, PERSIST_X) if isinstance(feats, str) else list(feats)

    def fit(self, F, y):
        self.m = self.L().fit(F[self.cols].values, np.asarray(y)); return self

    def predict(self, F):
        return 1 / (1 + np.exp(-self.m.decision(F[self.cols].values)))


class Calibrator:
    """확률 보정(조사 A 3.3): 학습에 쓰지 않은 검증 차량의 예측으로 isotonic 회귀를 맞춘다.
    순위(PR-AUC)는 바뀌지 않고, 임계값이 '실제 확률'의 뜻을 갖게 된다."""

    def fit(self, p, y):
        from sklearn.isotonic import IsotonicRegression
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(np.asarray(p), np.asarray(y))
        return self

    def __call__(self, p):
        return self.iso.predict(np.asarray(p))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def ece(y, p, bins=10):
    """기대 보정 오차: 확률 구간별 |평균 예측 - 실제 비율|의 가중 평균."""
    y = np.asarray(y); p = np.asarray(p); b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))


def roc_auc(y, p):
    y = np.asarray(y); r = np.argsort(np.argsort(p)) + 1; n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def precision_at_prevalence(tpr, fpr, pi):
    """기저율 pi에서의 정밀도(조사 A 3.3): TPR·π / (TPR·π + FPR·(1-π))."""
    return tpr * pi / max(tpr * pi + fpr * (1 - pi), 1e-12)


def pr_auc_at_prevalence(y, p, pi):
    """음성에 가중치를 줘 기저율을 pi로 바꾼 평균 정밀도."""
    y = np.asarray(y); p = np.asarray(p); pi0 = y.mean()
    w = np.where(y == 1, 1.0, (1 - pi) / pi * pi0 / (1 - pi0))
    o = np.argsort(-p); y, w = y[o], w[o]
    tp = np.cumsum(y); fp = np.cumsum((1 - y) * w)
    prec = tp / np.maximum(tp + fp, 1e-12)
    return float((prec * y).sum() / max(y.sum(), 1))


def pr_auc(y, p):
    """평균 정밀도(PR 곡선 아래 면적)."""
    y = np.asarray(y); o = np.argsort(-np.asarray(p)); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))
