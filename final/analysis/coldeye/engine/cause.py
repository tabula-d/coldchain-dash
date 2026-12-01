"""원인 추정, 대응 시나리오와 우선순위 (968 청구항 1·4~7, 966 청구항 1).

콜드아이에는 도어·진동·ECU·냉동기 전력 신호가 없으므로 원인은 온도·GPS 패턴으로 '추정'만 한다.
출원 10-2025-0133051(책자 #8)·10-2025-0122359(#3)는 학습된 AI 모델로 원인을 예측하고 패턴을 시각화한다
(원문 미공개, 책자 요약 기준). 여기서는 두 가지를 둔다.
  infer_cause : 규칙 기반(비교 기준, 학습 데이터가 없을 때의 대체)
  CauseModel  : 이탈 직전·진행 중 온도 패턴으로 원인을 분류하는 학습형 모델. 시뮬레이터의 원인 정답으로 학습한다.
타사 KR102863782B1(운수대통로지스) 청구항 6도 온도 변화 + 냉동기 켜짐·꺼짐 + 도어 개폐로 원인(냉동기 고장,
문 열림 방치, 배송 순서, 주행 중 냉동기 꺼짐, 단기 급변)을 나눈다. 콜드아이에는 도어·냉동기 신호가 없어
여기서는 GPS 정차와 온도 모양으로 대신 추정한다.
시뮬레이터 정답으로 학습했으므로 실제 차량 성능이 아니다. 실제 데이터에서는 기사가 앱에 남긴 원인 기록이나
관제 확인 결과를 정답으로 써야 한다.
"""
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

CAUSES = ["정차 중 열유입", "냉동기 이상", "예냉 부족", "제상", "외기 영향", "설정 오류", "센서 이상", "원인 불명"]
# 학습형 모델의 원인 분류(시뮬레이터에서 정답을 만들 수 있는 것). 정차 중 열유입을 문 개방과 시동 끔으로 나눈다.
LEARNED = ["문 개방", "시동 끔(냉동기 정지)", "냉동기 이상", "예냉 부족", "제상", "설정 오류", "외기·기타"]
SIM_TO_CAUSE = {"door": "문 개방", "engine_off": "시동 끔(냉동기 정지)", "failure": "냉동기 이상",
                "precool": "예냉 부족", "defrost": "제상", "setting": "설정 오류", "unknown": "외기·기타",
                "ambiguous": "모호(제상·정차)"}
AMBIGUOUS = "모호(제상·정차)"   # 보고서 E6: 정차와 겹친 제상. 학습·정확도 채점에서 뺀다
# 규칙(거친 분류)과 비교할 때 쓰는 대응
COARSE = {"문 개방": "정차 중 열유입", "시동 끔(냉동기 정지)": "정차 중 열유입", "외기·기타": "외기·불명",
          "외기 영향": "외기·불명", "원인 불명": "외기·불명"}


def coarse(c):
    return COARSE.get(c, c)


def infer_cause(r):
    """r: 특징이 붙은 기록 한 줄(namedtuple 또는 Series)."""
    if r.margin_up > 40 or r.margin_lo < -40:
        return "센서 이상"
    if r.stopped >= 0.5:
        return "정차 중 열유입"                       # 문 개방·시동 끔 추정
    if r.t_min < 30 and r.margin_up < 3 and r.s15 <= 0.05:
        return "예냉 부족"                            # 보고서 E4: 출발 후 30분 안의 고온
    if r.s15 > 0.03 and r.s5 > 0:
        return "냉동기 이상"                          # 주행 중 꾸준한 상승
    if r.s1 > 0.3 and r.stopped < 0.5:
        return "제상"                                 # 주행 중 짧고 빠른 상승
    if r.amb_diff > 30 and r.s5 > 0.01:
        return "외기 영향"
    return "원인 불명"


def event_labels(F, ev, horizon_min):
    """사건 [시작 - 지평, 종료] 구간의 기록에 그 사건의 원인 정답을 붙인다. 사건 밖 기록은 NaN."""
    lab = pd.Series(np.nan, index=F.index, dtype=object)
    idx = {k: (g.index.values, g.t_min.values) for k, g in F.groupby(["vid", "ch"])}
    for e in ev.itertuples():
        if (e.vid, e.ch) not in idx: continue
        ix, t = idx[(e.vid, e.ch)]
        c = SIM_TO_CAUSE.get(e.cause, "외기·기타")
        if c != AMBIGUOUS:
            lab.loc[ix[(t >= e.on - horizon_min) & (t <= e.off)]] = c
    return lab


class CauseModel:
    """패턴 특징 → 원인 확률(다중 분류, 그래디언트 부스팅). 대응 시나리오는 확률이 가장 높은 원인으로 고른다."""

    def __init__(self, features, max_rows=300_000, seed=0):
        self.features, self.max_rows, self.seed = features, max_rows, seed

    def fit(self, F, labels):
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = labels.notna()
        X, y = F.loc[m, self.features], labels[m].values
        if len(X) > self.max_rows:
            pick = np.random.default_rng(self.seed).choice(len(X), self.max_rows, replace=False)
            X, y = X.iloc[pick], y[pick]
        self.m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, class_weight="balanced",
                                                random_state=self.seed).fit(X, y)
        return self

    def predict_proba(self, F):
        return pd.DataFrame(self.m.predict_proba(F[self.features]), index=F.index, columns=self.m.classes_)

    def predict(self, F):
        P = self.predict_proba(F)
        return P.idxmax(axis=1), P.max(axis=1)


def cause_accuracy(truth, pred):
    """정확도(세분), 정확도(거친 분류: 문 개방·시동 끔 → 정차 중 열유입), 원인별 재현율."""
    t, p = pd.Series(truth).reset_index(drop=True), pd.Series(pred).reset_index(drop=True)
    fine = float((t == p).mean())
    crs = float((t.map(coarse) == p.map(coarse)).mean())
    rec = {c: float((p[t == c] == c).mean()) for c in t.unique()}
    return fine, crs, rec


def pattern_curves(d, ev, before=30, after=60, step=1.0):
    """원인별 대표 온도 곡선(출원 #3의 패턴 시각화): 사건 시작 기준 상대 시각별 '상한 대비 온도'의 중앙값."""
    grid = np.arange(-before, after + step, step); out = {}
    by = {k: (g.t_min.values, (g["T"] - g.upper).values) for k, g in d.groupby(["vid", "ch"])}
    for c, E in ev.groupby(ev.cause.map(lambda x: SIM_TO_CAUSE.get(x, "외기·기타"))):
        rows = []
        for e in E.itertuples():
            t, x = by[(e.vid, e.ch)]
            rows.append(np.interp(e.on + grid, t, x, left=np.nan, right=np.nan))
        R = np.array(rows)
        with warnings.catch_warnings():                       # 사건이 기록 끝에 걸려 빈 칸이 있는 시각은 NaN으로 둔다
            warnings.simplefilter("ignore", RuntimeWarning)
            out[c] = (np.nanmedian(R, 0), np.nanpercentile(R, 25, 0), np.nanpercentile(R, 75, 0), len(E))
    return grid, out


# 원인별 시나리오: (내용, 비용, 효과, 실행 용이성) — 1~5점, 968 청구항 6의 세 기준
SCENARIOS = {
    "문 개방": [("적재함 문 닫기·하역 시간 단축", 1, 4, 5), ("하역 순서 조정(문 개방 최소화)", 2, 3, 3),
             ("에어커튼·비닐 커튼 사용", 2, 3, 3)],
    "시동 끔(냉동기 정지)": [("정차 중 시동(냉동기) 유지", 2, 5, 4), ("대기 전원(스탠바이) 연결", 3, 4, 2)],
    "외기·기타": [("정차 시간 축소·그늘 정차", 1, 3, 4), ("온도 추이 관찰 유지", 0, 1, 5)],
    "정차 중 열유입": [("적재함 문 닫기·하역 시간 단축", 1, 4, 5), ("정차 중 시동(냉동기) 유지", 2, 4, 4),
                  ("하역 순서 조정(문 개방 최소화)", 2, 3, 3)],
    "냉동기 이상": [("관제 서버에 냉동기 점검 요청", 2, 3, 5), ("가까운 센터로 회차·환적", 5, 5, 2),
               ("설정온도 확인 후 재가동", 1, 3, 4)],
    "예냉 부족": [("출발 전 예냉 시간 확보", 2, 4, 3), ("주행 중 냉동기 최대 가동", 1, 3, 5)],
    "제상": [("제상 종료까지 관찰(조치 불필요)", 0, 2, 5)],
    "외기 영향": [("정차 시간 축소·그늘 정차", 1, 3, 4), ("속도 조정·우회 경로", 3, 2, 2)],
    "설정 오류": [("채널 허용 범위·용도 설정 점검", 1, 5, 5)],
    "센서 이상": [("센서·기록계 연결 점검", 1, 4, 4)],
    "원인 불명": [("온도 추이 관찰 유지", 0, 1, 5), ("기사에게 적재함 상태 확인 요청", 1, 2, 4)],
}


class ScenarioHistory:
    """968 청구항 7: 시나리오 실행 여부와 결과를 저장하고, 같은 원인에서 성공률이 높은 시나리오를 앞에 둔다."""

    def __init__(self):
        self.n = defaultdict(int); self.ok = defaultdict(int)

    def record(self, cause, scenario, success):
        self.n[(cause, scenario)] += 1; self.ok[(cause, scenario)] += int(success)

    def success_rate(self, cause, scenario, prior=0.5, k=2):
        n, ok = self.n[(cause, scenario)], self.ok[(cause, scenario)]
        return (ok + prior * k) / (n + k)


def rank_scenarios(cause, history=None, w_cost=1.0, w_effect=1.5, w_ease=1.0, w_hist=3.0):
    out = []
    for name, cost, eff, ease in SCENARIOS.get(cause, []):
        score = w_effect * eff + w_ease * ease - w_cost * cost
        if history is not None:
            score += w_hist * history.success_rate(cause, name)
        out.append((score, name))
    return [n for _, n in sorted(out, reverse=True)]
