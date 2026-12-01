"""이탈 기록과 이탈 사건의 정의. 감시 흐름(monitor)·특징(features)·평가(evaluate)가 모두 이 정의를 쓴다.

- 이탈 기록: 설정 범위 [lower, upper] 밖의 값. 콜드아이 정의와 같다(책자 p.34, 회신 2026-11-12).
  단, -300℃ 미만·100℃ 초과는 '이상'(센서 이상)이라 이탈이 아니다(회사 정의).
- 이탈 사건: 측정 시각 순서로 본 이탈 기록의 연속 구간. 이탈 기록 사이 간격이 merge_gap분 이하면 같은 사건이다.
  회사 자료에는 사건·지속시간 정의가 없다. 이 묶음 규칙과 merge_gap(기본 5분)은 팀 가정이다.
- 지속시간: 첫 이탈 기록부터 마지막 이탈 기록까지의 측정 시각 차이(분). 기록 개수가 아니다
  (기록 간격이 1초·3~7초로 섞이면 기록 수는 시간과 비례하지 않는다).
- '연속 N개 기록으로 이탈 확정'은 알림을 낼지 정하는 규칙(monitor)이지 사건 정의가 아니다.
"""
import numpy as np


def out_flag(T, lower, upper, err_low=-300.0, err_high=100.0):
    """이탈 기록 여부. 센서 이상값은 이탈이 아니다."""
    T = np.asarray(T, float)
    valid = (T >= err_low) & (T <= err_high)
    return valid & ((T > np.asarray(upper, float)) | (T < np.asarray(lower, float)))


def sensor_error(T, err_low=-300.0, err_high=100.0):
    T = np.asarray(T, float)
    return (T < err_low) | (T > err_high)


def segments(t, out, merge_gap, bridge=False):
    """측정 시각 순서의 기록에서 이탈 사건 목록 [(첫 이탈 위치, 마지막 이탈 위치)].
    bridge=True: 두 이탈 기록 사이에 범위 안 기록이 하나도 없으면(= 기록 공백) 간격이 merge_gap보다 길어도 한 사건으로 잇는다
    (팀 가정 '공백 동안에도 이탈이 이어졌다', 민감도 실험용. 실데이터 공백 전후 온도 차 중앙값 0.7~2.6℃)."""
    idx = np.flatnonzero(np.asarray(out, bool))
    if not len(idx):
        return []
    far = np.diff(np.asarray(t, float)[idx]) > merge_gap
    if bridge:
        far &= np.diff(idx) > 1
    cut = np.flatnonzero(far) + 1
    return [(b[0], b[-1]) for b in np.split(idx, cut)]


class Tracker:
    """segments와 같은 규칙을 기록이 들어오는 대로(온라인) 적용한다. 기록은 측정 시각 순서로 넣는다."""

    def __init__(self, merge_gap, bridge=False):
        self.gap = merge_gap
        self.bridge = bridge    # segments(bridge=True)와 같은 규칙
        self.prev_out = False   # 바로 앞 기록이 이탈이었나
        self.on = None          # 진행 중인 사건의 첫 이탈 시각
        self.last = None        # 진행 중인 사건의 마지막 이탈 시각
        self.closed = []        # 끝난 사건들의 지속시간(분)

    def update(self, t, out):
        """기록 하나를 넣는다. 이 기록으로 앞 사건이 끝났다고 판단되면 (시작, 끝)을 돌려준다."""
        ended = None
        bridged = self.bridge and out and self.prev_out
        self.prev_out = bool(out)
        if self.on is not None and t - self.last > self.gap and not bridged:
            ended = (self.on, self.last)
            self.closed.append(self.last - self.on)
            self.on = self.last = None
        if out:
            if self.on is None:
                self.on = t
            self.last = t
        return ended

    def elapsed(self, t):
        """진행 중인 사건이 시작된 뒤 지난 시간(분). 사건이 없으면 0."""
        return 0.0 if self.on is None else t - self.on

    def past_mean(self):
        return float(np.mean(self.closed)) if self.closed else np.nan
