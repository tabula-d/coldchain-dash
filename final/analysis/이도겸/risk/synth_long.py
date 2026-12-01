"""가상데이터(v2.7 확정본)에 1안과 같은 긴 이탈 정의·채점을 붙인다 (2026-11-29).

  build_set(폴더) → (E 사건 표, G 1분 격자 표)
    G에 붙는 열: 1안 정답(yA, yB, a_row, b_row, long_start …) + 상황 정보(문 센서 door, GPS·배차 stopped·speed_kmh·drop_no·drops_left)
                 + 원인 정답(cause: 그 분이 속한 사건의 원인, 가상만)
    E에 붙는 열: cause(긴·짧은 이탈의 정답 원인, 시작 시각에 걸친 정답 사건 중 synth/labels.PRIORITY 우선), 원인 묶음
  상황 정보 열 출처(문제정의 17.7): ① GPS·배차 ② 문 센서(장착 가정) 만 입력으로 쓴다. ③ 냉동기 컨트롤러(ch*_unit)와
  평가용 열(context_known, stop_physics, min_to_end)은 입력 금지.
  값어치는 두 버전으로 잰다: 상한 = context 모드(모든 정차에 온도 반응), 하한 = real-rate(표시만 한 정차는 문 = 모름).
"""
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.risk import long_exc as le
from 이도겸.synth.labels import PRIORITY

CTX_IN = ["door", "stopped", "speed_kmh", "drop_no", "drops_left"]
# 원인 묶음(발표·전략용): 장비 / 운영(정차·문) / 설정 / 기록·센서 / 배경(원인 모름)
GROUP = {"failure": "장비", "degradation": "장비", "unit_off_stop": "장비", "tamper_unit_off": "기록·센서",
         "precool": "운영", "door_open": "운영", "idle_stop": "운영", "defrost": "운영", "overcool": "설정",
         "setting_no_cooling": "설정", "setting_mode_mismatch": "설정", "setting_high": "설정", "setting_too_cold": "설정",
         "sensor_drift": "기록·센서", "tamper_flat": "기록·센서", "tamper_offset": "기록·센서", "bg_episode": "배경(원인 모름)"}


def read_minutes(d):
    from 이도겸.synth import realism as rz
    X = rz.read(os.path.join(d, "synthetic_trips.csv"))
    parts = []
    for c in ("1", "2"):
        x = X[["trip", "el", "u" + c, "t" + c, "lo" + c, "hi" + c]].copy()
        x.columns = ["trip", "el", "usage", "T", "lower", "upper"]; x["ch"] = int(c)
        parts.append(x[x.usage.isin(list(rz.KIND))])
    L = pd.concat(parts, ignore_index=True)
    L["t_min"] = L.el / 60.0
    return L


def attach_context(G, d):
    p = os.path.join(d, "context.csv")
    C = pd.read_csv(p, usecols=["trip", "t_min"] + CTX_IN, low_memory=False)
    C["m"] = np.round(C.t_min).astype(int)
    C = C.drop(columns="t_min").groupby(["trip", "m"], as_index=False).last()
    G = G.merge(C, on=["trip", "m"], how="left")
    G["door_known"] = G.door.notna().astype(float)          # 하한 버전: 표시만 한 정차는 문 = 모름(NaN)
    for c in CTX_IN:
        G[c] = G[c].fillna(0.0)
    return G


def attach_cause(E, G, d):
    ev = pd.read_csv(os.path.join(d, "events.csv"))
    ev = ev[~ev.type.isin(["data_gap", "gap_backfill", "sensor_error"])]
    ev["chn"] = pd.to_numeric(ev.ch, errors="coerce")
    eg = {k: g for k, g in ev.groupby(["trip", "chn"])}
    rank = {t: i for i, t in enumerate(PRIORITY)}
    cause = []
    for r in E.itertuples():
        g = eg.get((r.trip, float(r.ch)))
        c = "원인 표시 없음"
        if g is not None:
            m = g[(g.onset_min - 1 <= r.start_m) & (g.end_min + 1 >= r.start_m)]
            if len(m):
                c = min(m.type, key=lambda t: rank.get(t, 99))
        cause.append(c)
    E = E.assign(cause=cause)
    E["cause_group"] = E.cause.map(GROUP).fillna("원인 표시 없음")
    key = E.set_index(["trip", "ch", "ev"]).cause_group
    b = G.ev >= 0
    G["cause_group"] = None
    G.loc[b, "cause_group"] = key.reindex(pd.MultiIndex.from_arrays([G.trip[b], G.ch[b], G.ev[b]])).to_numpy()
    return E, G


def build_set(d, cache=None):
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    L = read_minutes(d)
    E, G = le.build(L)
    G = attach_context(G, d)
    E, G = attach_cause(E, G, d)
    if cache:
        pickle.dump((E, G), open(cache, "wb"))
    return E, G


def rates(E, G, name):
    """긴 이탈이 실데이터만큼 자주 나오나: 채널 100시간당 긴·짧은 이탈 수(예냉 밖)."""
    rows = []
    for kind in ("chilled", "frozen"):
        h = G[(G.kind == kind) & G.obs].shape[0] / 60.0
        e = E[(E.kind == kind) & ~E.precool]
        rows.append(dict(세트=name, 칸=kind, 채널시간=round(h), 긴이탈_100h=100 * e.long.sum() / h,
                         짧은이탈_100h=100 * (~e.long & ~e.censored).sum() / h, 긴이탈=int(e.long.sum())))
    return rows
