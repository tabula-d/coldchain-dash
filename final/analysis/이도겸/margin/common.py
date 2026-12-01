"""냉각 여유(D3) 공통: 실데이터 읽기·분할, 채널 운행별 켜짐 비율, 외기 물리 환산 (2026-11-29).

분할(결정 M): 운행번호를 정렬해 0~60% 학습 / 60~80% 검증 / 80~100% 봉인. 여기서는 0~80%만 쓴다.
봉인 구간은 `--sealed` 깃발로만 표시하고 실행하지 않는다(사전 등록 뒤 한 번만 연다).

켜짐 비율(duty)은 생성기와 같은 추정기 `synth.generate.cycle_estimate`(톱니 구간 단위, 인공 톱니로 검증:
켜짐 ±0.06, 상승 속도 ±15%)로 잰다. 예냉 20분은 뺀다(`real_cycles`와 같은 규칙).
"""
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.synth.generate import cycle_estimate, REF_AMB_V27

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "margin")
SKIP_MIN = 20                     # 예냉 제외(분), generate.real_cycles와 같음
MIN_LEN = 50                      # 추정에 필요한 최소 기록 수(분), real_cycles와 같음
TA0 = REF_AMB_V27                 # 관측 외기 기준 18℃(8~11월 운행 평균 17℃ + 일사 1℃, 생성기 가정)
DERATE = 0.015                    # 외기 1℃당 능력 감소율(물리 모델 0.01~0.02의 가운데)
CACHE = os.environ.get("MARGIN_CACHE", os.path.join(os.environ.get("TEMP", "."), "margin_real_cache.pkl"))


def sealed_guard(argv):
    """봉인 구간 깃발: 실행하지 않고 멈춘다."""
    if "--sealed" in argv:
        raise SystemExit("봉인 구간(운행번호 순 80~100%)은 사전 등록 문서를 쓴 뒤 한 번만 연다. 지금은 실행하지 않는다.")


def load_real():
    """실데이터 long 표 L과 채널 운행 표 runs(같은 coldeye 함수). 원자료 읽기가 약 50초라 임시 폴더에 캐시."""
    if os.path.exists(CACHE):
        return pickle.load(open(CACHE, "rb"))
    from coldeye.paths import raw_csv
    from coldeye.real.data import channel_runs, read_raw, to_long
    L = to_long(read_raw(raw_csv()))
    runs = channel_runs(L)
    pickle.dump((L, runs), open(CACHE, "wb"))
    return L, runs


def split_ids(L):
    """운행번호 정렬 → {'train': 0~60%, 'val': 60~80%}. 봉인 80~100%는 돌려주지 않는다."""
    t = np.sort(L.vid.unique()); n = len(t)
    return {"train": set(t[: int(n * 0.6)]), "val": set(t[int(n * 0.6): int(n * 0.8)])}


def _clean_T(g):
    v = g[g["T"].notna() & (g["T"].abs() < 100)]
    if "missing" in v:
        v = v[~v.missing.astype(bool)]
    return v.sort_values("t_min")


def channel_cycles(L, runs, ids):
    """채널 운행마다 켜짐 비율·꺼짐 상승 속도(전체, 앞 절반, 뒤 절반)와 운행 정보."""
    keep = runs[runs.vid.isin(ids)].set_index(["vid", "ch"])
    rows = []
    for (v, ch), g in L[L.vid.isin(ids)].groupby(["vid", "ch"], sort=False):
        if (v, ch) not in keep.index:
            continue
        r = keep.loc[(v, ch)]
        x = _clean_T(g)
        T = x["T"].to_numpy(float)[SKIP_MIN:]
        tm = x.t_min.to_numpy(float)[SKIP_MIN:]
        row = dict(trip=int(v), ch=int(ch), kind=r.kind, cls=r.cls, chronic_type=r.chronic_type, T_med=r.T_med,
                   lower=r.lower, upper=r.upper, hours=r.hours, n_used=len(T))
        full = cycle_estimate(T) if len(T) >= MIN_LEN else None
        row["duty"], row["r_up"] = (full if full else (np.nan, np.nan))
        h = len(T) // 2
        a = cycle_estimate(T[:h]) if h >= MIN_LEN else None
        b = cycle_estimate(T[h:]) if len(T) - h >= MIN_LEN else None
        row["duty_h1"] = a[0] if a else np.nan
        row["duty_h2"] = b[0] if b else np.nan
        row["split_min"] = float(tm[h]) if h < len(tm) and len(tm) else np.nan      # 앞·뒤 절반 경계(운행 경과 분)
        rows.append(row)
    return pd.DataFrame(rows)


def cap_ratio(Ta, Ta0=TA0, k=DERATE):
    """외기 Ta에서 능력 / 기준 외기 Ta0에서 능력(물리 모델: 30℃ 기준 1 − k·(Ta − 30))."""
    return (1 - k * (Ta - 30.0)) / (1 - k * (Ta0 - 30.0))


def duty_at(duty0, Tb, Ta, Ta0=TA0, k=DERATE, f=0.0):
    """기준 외기 Ta0의 켜짐 비율 duty0 → 외기 Ta·능력 손실 f에서 켜짐 비율.
    부하 ∝ (Ta − Tb)(단열 UA 고정), 능력 ∝ (1 − f)·cap_ratio(Ta). 1 이상이면 설정 온도를 못 지킨다."""
    return duty0 * (Ta - Tb) / np.maximum(Ta0 - Tb, 1.0) / ((1 - f) * cap_ratio(Ta, Ta0, k))


def f_loss_of_control(duty0, Tb, Ta, Ta0=TA0, k=DERATE):
    """외기 Ta에서 켜짐 비율이 1이 되는 능력 손실 f(설정 유지 불가 시작). 0 이하 = 건강해도 이미 못 지킴."""
    return 1 - duty0 * (Ta - Tb) / np.maximum(Ta0 - Tb, 1.0) / cap_ratio(Ta, Ta0, k)


def f_sustained_out(duty0, Tb, upper, Ta, Ta0=TA0, k=DERATE):
    """외기 Ta에서 계속 켜져도 평형 온도 T* = Ta − Q/UA 가 상한을 넘는 능력 손실 f(문 없이도 긴 이탈).
    Q0/UA = (Ta0 − Tb)/duty0 → T* > upper ⇔ (1 − f)·cap_ratio·(Ta0 − Tb)/duty0 < Ta − upper."""
    return 1 - duty0 * (Ta - upper) / np.maximum(Ta0 - Tb, 1.0) / cap_ratio(Ta, Ta0, k)


def seoul_ambient():
    """캐시된 서울 시간별 외기(Open-Meteo)에서 8~11월 분포와 여름 한낮 값."""
    from 이도겸.synth.weather import get_hourly
    W = get_hourly("openmeteo", sites=("서울",))
    W = W.assign(month=W.time.dt.month, hour=W.time.dt.hour)
    aug_nov = W[W.month.isin([8, 9, 10, 11]) & W.hour.between(6, 20)]
    summer = W[W.month.isin([7, 8]) & W.hour.between(12, 17)]
    daily = aug_nov.groupby(aug_nov.time.dt.date)["T"].mean()
    return dict(augnov_mean=float(aug_nov["T"].mean()), augnov_day_sd=float(daily.std()),
                augnov_p10=float(aug_nov["T"].quantile(.1)), augnov_p90=float(aug_nov["T"].quantile(.9)),
                summer_noon_mean=float(summer["T"].mean()), summer_noon_p95=float(summer["T"].quantile(.95)))
