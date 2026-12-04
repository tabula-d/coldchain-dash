"""데이터 품질 층(공용, 2026-11-27): 결측·센서 이상값·비현실 값·스파이크·값 고정을 실데이터와 같은 모양으로 넣는다.

출처: 박상원 `박상원/make_synth.py`(inject: 결측·센티널·비현실 값 비율)와 `박상원/make_multisensor.py`(_prep_artifacts:
스파이크·값 고정을 팀 전처리 `coldeye.real.data.prep_flags` 비율·크기대로)를 가져와 두 가지를 더 엄밀하게 바꿨다.
  1) 비율은 **학습 구간(운행번호 순 앞 60%) 운행에서만** 잰다. 전체에서 재면 평가 구간 정보가 가상데이터에 새어 들어간다.
  2) 결측·센서 이상값은 기록마다 독립(베르누이)이 아니라 **연속 구간**으로 넣는다. 실데이터에서 센서 이상값은 몇 분씩 이어진다
     (구간 수·길이·값을 실데이터 표본에서 뽑는다). 스파이크는 단발, 값 고정은 60분 이상 같은 값(실데이터 표본 길이).
가상데이터 v2.4(이도겸 생성기)와 박상원 생성기 개선판이 같은 함수를 쓴다.
"""
import numpy as np
import pandas as pd


def _runs(mask):
    """True 구간들의 (시작 인덱스, 길이)."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(int))
    s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1)
    return list(zip(s, e - s))


def fit_artifacts(L, train_vids):
    """L: real.data.to_long 결과(prep 열 포함). 반환: 채널 운행 단위 발생 확률과 표본(길이·값·크기)."""
    Lt = L[L.vid.isin(train_vids)].sort_values(["vid", "ch", "t_min"])
    out = dict(n_runs=0, err_runs=[], err_vals=[], miss_runs=[], imp_vals=[], spikes=[], flats=[],
               p_err=0.0, p_miss=0.0, p_imp=0.0, p_flat=0.0, spike_rate=0.0)
    n_err_ch = n_miss_ch = n_imp_ch = n_flat_ch = 0
    n_rec = 0; n_spk = 0
    for (_v, _c), g in Lt.groupby(["vid", "ch"], sort=False):
        out["n_runs"] += 1
        n_rec += len(g)
        T = g["T"].to_numpy(float)
        er = _runs(g.sensor_err.to_numpy(bool))
        if er:
            n_err_ch += 1
            out["err_runs"].append([l for _s, l in er])
            out["err_vals"] += [float(T[s]) for s, _l in er]
        mr = _runs(g.missing.to_numpy(bool) & ~g.sensor_err.to_numpy(bool))
        if mr:
            n_miss_ch += 1
            out["miss_runs"].append([l for _s, l in mr])
        imp = g.implausible.to_numpy(bool)
        if imp.any():
            n_imp_ch += 1
            out["imp_vals"].append(list(T[imp]))
        if "prep" in g:
            p = g.prep.to_numpy()
            si = np.flatnonzero(p == "스파이크")
            for i in si:
                if 0 < i < len(T) - 1 and np.isfinite(T[i - 1]) and np.isfinite(T[i + 1]):
                    if abs(T[i - 1]) < 100 and abs(T[i + 1]) < 100:     # 점검(2차): 센서 이상값 옆 행은 스파이크 크기 표본에서 뺀다
                        out["spikes"].append(float(T[i] - (T[i - 1] + T[i + 1]) / 2))
            n_spk += len(si)
            fr = _runs(p == "값 고정")
            if fr:
                n_flat_ch += 1
                out["flats"] += [l for _s, l in fr]
    n = max(out["n_runs"], 1)
    out.update(p_err=n_err_ch / n, p_miss=n_miss_ch / n, p_imp=n_imp_ch / n, p_flat=n_flat_ch / n,
               spike_rate=n_spk / max(n_rec, 1))
    return out


def apply_artifacts(T, A, rng, which=("err", "miss", "imp", "spike", "flat"), existing=None):
    """한 채널 운행의 온도 배열 T(분 단위)에 품질 층을 넣는다. existing: 이미 있는 것은 건너뛸 이름 집합.
    반환: (새 T, 넣은 것 목록[(종류, 시작, 길이)])."""
    T = np.array(T, float); n = len(T); log = []
    skip = set(existing or ())
    if n < 5:
        return T, log
    if "err" in which and "err" not in skip and A["err_runs"] and rng.random() < A["p_err"]:
        pattern = A["err_runs"][rng.integers(len(A["err_runs"]))]        # 실제 채널 운행 하나의 이상 구간 수·길이를 통째로
        for l in pattern:
            l = int(min(l, max(n - 2, 1))); s = int(rng.integers(0, max(n - l, 1)))
            T[s:s + l] = A["err_vals"][rng.integers(len(A["err_vals"]))] if A["err_vals"] else -4852.0
            log.append(("센서 이상값", s, l))
    if "miss" in which and "miss" not in skip and A["miss_runs"] and rng.random() < A["p_miss"]:
        pattern = A["miss_runs"][rng.integers(len(A["miss_runs"]))]
        for l in pattern:
            l = int(min(l, max(n - 2, 1))); s = int(rng.integers(0, max(n - l, 1)))
            T[s:s + l] = np.nan
            log.append(("결측", s, l))
    if "imp" in which and "imp" not in skip and A["imp_vals"] and rng.random() < A["p_imp"]:
        vals = A["imp_vals"][rng.integers(len(A["imp_vals"]))]
        for v in vals[: max(1, n // 50)]:
            i = int(rng.integers(0, n)); T[i] = v
            log.append(("비현실 값", i, 1))
    if "spike" in which and "spike" not in skip and A["spikes"]:
        k = rng.binomial(max(n - 2, 0), A["spike_rate"])
        for i in (rng.choice(np.arange(1, n - 1), k, replace=False) if k else []):
            if np.isfinite(T[i]):
                T[i] = T[i] + A["spikes"][rng.integers(len(A["spikes"]))]
                log.append(("스파이크", int(i), 1))
    if "flat" in which and "flat" not in skip and A["flats"] and n > 70 and rng.random() < A["p_flat"]:
        l = int(min(A["flats"][rng.integers(len(A["flats"]))], n - 1)); s = int(rng.integers(0, max(n - l, 1)))
        if np.isfinite(T[s]) and abs(T[s]) < 100:              # 점검(2차): 시작값이 결측·이상값이면 구간 전체가 결측·이상값이 됐다
            T[s:s + l] = T[s]
        else:
            return T, log
        log.append(("값 고정", s, l))
    return T, log


def summary(A):
    return {"채널운행_센서이상_비율": round(A["p_err"], 4), "채널운행_결측_비율": round(A["p_miss"], 4),
            "채널운행_비현실값_비율": round(A["p_imp"], 4), "채널운행_값고정_비율": round(A["p_flat"], 4),
            "기록당_스파이크": round(A["spike_rate"], 5), "센서이상_구간표본": len(A["err_runs"]),
            "스파이크_표본": len(A["spikes"]), "값고정_표본": len(A["flats"])}
