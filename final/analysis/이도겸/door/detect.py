"""온도만으로 문 열림(짧은 열 유입)을 찾는 탐지기 (이도겸, 2026-11-27).

위밋 실데이터에는 문 열림 신호가 없다(온도 1분 값만). 그래서 '문을 열면 생기는 온도 모양'으로 문 열림을 추정한다.
근거(조사 A): 문을 열면 문 쪽 위 공기는 1분 만에 외기 쪽으로 튄다(Kornienko 2020: 0~2℃ → 1분 18℃). 닫으면 차가운 화물·벽과
냉동기가 공기를 빠르게 되돌린다(실데이터 상승 사건 절반 회복 약 2분). 냉동기 정지·고장은 반대로 느리게(0.05~0.3℃/분) 오르고
스스로 돌아오지 않는다.

탐지 규칙(1분 기록)
  1) 시작: 1분 상승 ≥ r1, 2분 상승 ≥ r2, 3분 상승 ≥ r3 중 하나(냉동 칸은 ×k_frozen — 외기와의 차이가 커서 같은 개방에도 더 크게 오른다)
  2) 정점: 시작 뒤 W분 안의 최고값. 상승폭 = 정점 − 시작값 ≥ a_min
  3) 회복: 정점 뒤 R분 안에 상승폭의 절반 이상 내려오면 '짧은 열 유입(문 열림 추정)', 아니면 '지속 상승(냉동기 정지·고장 추정)'
제상(냉각기 히터)도 짧은 열 유입이라 모양만으로는 문 열림과 완전히 가르지 못한다(채점에서 따로 센다).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Params:
    r1: float = 0.7          # 1분 상승 문턱(℃, 냉장 기준)
    r2: float = 1.0          # 2분 상승 문턱
    r3: float = 1.4          # 3분 상승 문턱(센서가 늦게 반응하는 냉각기 쪽 센서용, 2026-11-27 진단: 놓친 큰 개방의 48%가 1~2분 문턱 미달)
    a_min: float = 1.0       # 최소 상승폭
    k_frozen: float = 1.5    # 냉동 칸 문턱 배수
    W: int = 15              # 정점을 찾는 창(분)
    R: int = 15              # 회복을 보는 창(분)


def detect(t, T, kind, p=Params()):
    """한 채널 운행. t: 분(오름차순), T: ℃(NaN·센서 이상값 허용). 반환: 사건 목록(dict)."""
    t = np.asarray(t, float); T = np.asarray(T, float)
    ok = np.isfinite(T) & (np.abs(T) < 100)
    t, T = t[ok], T[ok]
    n = len(T)
    if n < 5:
        return []
    k = p.k_frozen if kind == "frozen" else 1.0
    r1, r2, r3, amin = p.r1 * k, p.r2 * k, p.r3 * k, p.a_min * k
    out = []
    i, last_end = 0, -1
    while i < n - 2:
        if i <= last_end:
            i += 1
            continue
        up1 = (T[i + 1] - T[i] >= r1) and (t[i + 1] - t[i] <= 1.5)
        up2 = (T[i + 2] - T[i] >= r2) and (t[i + 2] - t[i] <= 2.5)
        up3 = i + 3 < n and (T[i + 3] - T[i] >= r3) and (t[i + 3] - t[i] <= 3.5)
        if not (up1 or up2 or up3):
            i += 1
            continue
        w = (t > t[i]) & (t <= t[i] + p.W)
        idx = np.flatnonzero(w)
        if not len(idx):
            i += 1
            continue
        pk = idx[np.argmax(T[idx])]
        rise = T[pk] - T[i]
        if rise < amin:
            i += 1
            continue
        seg = np.arange(i, pk + 1)
        dts = np.diff(t[seg]); dTs = np.diff(T[seg])
        rate = float(np.max(dTs / np.maximum(dts, 1.0))) if len(dTs) else 0.0
        after = np.flatnonzero((t > t[pk]) & (t <= t[pk] + p.R) & (T <= T[i] + 0.5 * rise))
        rec = int(after[0]) if len(after) else None
        end = rec if rec is not None else pk
        out.append(dict(onset=float(t[i]), peak_t=float(t[pk]), end=float(t[end]), T0=float(T[i]), rise=float(rise),
                        max_rate=rate, to_peak=float(t[pk] - t[i]),
                        half_rec=float(t[rec] - t[pk]) if rec is not None else np.nan,
                        cls="짧은 열 유입" if rec is not None else "지속 상승"))
        last_end = end
        i = end + 1
    return out


def detect_long(L, p=Params(), col="T"):
    """long 표(vid, ch, t_min, kind, col) 전체. 반환: 사건 표."""
    rows = []
    for (v, ch), g in L.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False):
        for e in detect(g.t_min.values, g[col].values, g.kind.iat[0], p):
            rows.append(dict(vid=v, ch=ch, kind=g.kind.iat[0], **e))
    return pd.DataFrame(rows, columns=["vid", "ch", "kind", "onset", "peak_t", "end", "T0", "rise", "max_rate", "to_peak", "half_rec", "cls"])
