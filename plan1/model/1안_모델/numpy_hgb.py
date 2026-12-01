"""scikit-learn HistGradientBoostingClassifier(이진 분류)를 numpy 만으로 예측하는 경량 예측기.
윈도우 '스마트 앱 컨트롤'이 scikit-learn DLL 을 막는 환경에서도 같은 점수를 내기 위해 사용한다.
트리 구조는 학습된 sklearn 모델에서 그대로 옮겼고, 분기 규칙(x <= 임계값, 결측은 missing_go_to_left)도 동일하다."""
import numpy as np


class NpHGB:
    def __init__(self, baseline, feature, threshold, missing_left, left, right, is_leaf, value, roots):
        self.baseline = float(baseline)
        self.feature = feature.astype(np.int64)
        self.threshold = threshold.astype(np.float64)
        self.missing_left = missing_left.astype(bool)
        self.left = left.astype(np.int64)
        self.right = right.astype(np.int64)
        self.is_leaf = is_leaf.astype(bool)
        self.value = value.astype(np.float64)
        self.roots = roots.astype(np.int64)   # 각 트리의 루트 노드 위치(전역 인덱스)

    @classmethod
    def from_sklearn(cls, m):
        feats, thr, ml, lf, rt, leaf, val, roots = [], [], [], [], [], [], [], []
        off = 0
        for it in m._predictors:
            assert len(it) == 1, "이진 분류만 지원"
            nd = it[0].nodes
            assert not nd["is_categorical"].any(), "범주형 분기 미지원"
            roots.append(off)
            feats.append(nd["feature_idx"]); thr.append(nd["num_threshold"]); ml.append(nd["missing_go_to_left"])
            lf.append(nd["left"].astype(np.int64) + off); rt.append(nd["right"].astype(np.int64) + off)
            leaf.append(nd["is_leaf"]); val.append(nd["value"])
            off += len(nd)
        cat = np.concatenate
        return cls(np.asarray(m._baseline_prediction).ravel()[0], cat(feats), cat(thr), cat(ml),
                   cat(lf), cat(rt), cat(leaf), cat(val), np.asarray(roots))

    def raw(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        n = X.shape[0]
        out = np.full(n, self.baseline)
        rows = np.arange(n)
        for r in self.roots:
            node = np.full(n, r)
            while True:
                leaf = self.is_leaf[node]
                if leaf.all():
                    break
                f = self.feature[node]
                x = X[rows, f]
                go_left = np.where(np.isnan(x), self.missing_left[node], x <= self.threshold[node])
                nxt = np.where(go_left, self.left[node], self.right[node])
                node = np.where(leaf, node, nxt)
            out += self.value[node]
        return out

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.raw(X)))
        return np.c_[1 - p, p]
