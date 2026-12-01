"""루티 콜드아이 수집 항목 기반 다중센서 가상데이터 (박상원, 2026-11-27). 손실 예측 모델 실험용.

수집 항목(위밋_수집데이터_조사.md): 온도(2채널) · 습도 · GPS 위치 · 충격 · 온도이탈 상태/알림 · 운행 리포트.
받은 데이터(temperature_3months.csv)에는 온도만 있다. 그래서
  - 온도 관련 파라미터는 **팀 전처리(coldeye.real.data.prep_flags: 결측·센서 이상·비현실 값·스파이크·값 고정,
    짧은 운행·설정 불일치·긴 운행, 출발 예냉 표시)를 거친 깨끗한 값에서 평균·분산을 구한다** (근거 = 실데이터)
  - 전처리가 걸러내는 모양(스파이크·값 고정·출발 예냉·짧은 운행·결측·센서 이상)은 실데이터 비율·크기대로 다시 넣어,
    가상데이터에 같은 전처리를 돌리면 원본과 비슷한 건수가 나오게 한다 (근거 = 실데이터(전처리))
  - 습도·충격·GPS·정차는 실데이터가 없어 **팀 가정값**(평균·분산)을 쓴다 (근거 = 가정, 위밋 확인 필요)
모든 파라미터는 다중센서_평균분산.csv에 근거와 함께 적는다.

생성 순서 (운행 하나)
  1. 운행 길이 ~ 로그정규(실데이터 평균·분산), 기록 간격 = 실데이터 간격 분포, 채널 구성 = 실데이터 빈도
  2. 정차 일정: 정차 수 ~ 포아송(가정 12회), 정차 시간 ~ 로그정규(가정 평균 7·SD 6분, 문 개방). 나머지는 주행
  3. 온도(채널별): 상태(정상 운영/상시 이탈) ~ 실데이터 비율
       정상 운영: 운행 평균 ~ N(실데이터 운행 간 평균·분산, 범위 안 기록 기준) + AR(1)(운행 내 분산·lag-1 자기상관)
                 + 이탈 사건: 시간당 발생률 ~ 감마(실데이터 평균·분산), 사건 폭·길이 ~ 로그정규(실데이터 평균·분산),
                   상한/하한 비율 = 실데이터, 상한 사건의 70%(가정)는 정차(문 개방) 때 시작
       상시 이탈: 운행 평균 ~ N(실데이터 상시 이탈 채널의 평균·분산) + AR(1)
  4. 습도(채널별): 냉장 평균 85%·냉동 75%(가정) + AR(1), 문 개방 중 +10~25%p, 온도 상승 사건과 함께 상승
  5. 충격(차량, 분당 최대 g): 주행 로그정규(평균 0.25g·SD 0.12), 정차 0.03g, 하역 순간 충격, 노면 충격(시간당 0.5회, 평균 2.5g)
  6. GPS: 수도권 범위 안 출발점, 주행 속도 AR(평균 38·SD 12km/h), 정차 0km/h, 위경도 누적
  7. 전처리 대상: 출발 예냉(비율·시간·시작 온도), 스파이크(발생률·방향·크기), 값 고정(비율·길이), 짧은 운행(비율·길이),
     결측·센서 이상 센티널·비현실 값(−40℃ 미만·50℃ 초과)을 실데이터대로 넣고 온도상태(정상/이탈/이상)를 회사 규칙으로 붙인다
  8. 손실 라벨: 생성한 온도를 real_loss.run_losses(기본 시나리오)에 넣어 채널 운행 × 품목 손실

결과 (운행 수가 많아 묶음마다 나눠 gzip으로 저장. GitHub 파일 한도 100MB)
    다중센서_온도기록/part_XX.csv.gz   1분 기록: 원본 12열 + 습도1·2, 충격_g, 속도_kmh, 정차, 위도, 경도
    다중센서_운행요약.csv               운행별 요약(이탈률·평균온도·습도·충격·이동거리·정차 수·알림 수)
    다중센서_손실라벨.csv.gz            채널 운행 × 품목 손실(손실 예측 모델 정답)
    다중센서_평균분산.csv               생성에 쓴 모든 평균·분산과 근거
    다중센서_검증표.md                  원본과 가상데이터의 온도 평균·분산 비교
실행: python 박상원/make_multisensor.py [--trips 50000] [--per-part 2500] [--workers 3] [--seed 20261127]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import make_synth                                     # noqa: E402
from coldeye.real import data as real                              # noqa: E402
from coldeye.config import Config                     # noqa: E402
from coldeye.core.evaluate import current_rule             # noqa: E402
from coldeye.core.excursion import out_flag                # noqa: E402
from coldeye.paths import raw_csv                     # noqa: E402
from coldeye.real.loss import run_losses              # noqa: E402

OUT_DIR = HERE / "다중센서_온도기록"
TRIP0 = 1_000_001
KIND = {"chilled": "냉장", "frozen": "냉동"}

# ---------------------------------------------------------------- 가정값 (실데이터 없음, 위밋 확인 필요)
ASSUME = {
    # 항목: (평균, 분산, 설명)
    "정차_수": (12.0, 12.0, "포아송. 다중배송 8~20정차(저장소 조사 A 가정)"),
    "정차_시간_분": (7.0, 36.0, "로그정규, 문 개방 평균 7·SD 6분(저장소 조사 A 가정)"),
    "문개방_시작_이탈비율": (0.7, 0.0, "상한 이탈 사건 중 정차 때 시작하는 비율(가정)"),
    "사건_한계까지_분": (2.0, 0.0, "이탈 사건이 평소 온도에서 한계까지 오르는 시간(가정, 문 개방)"),
    "사건_복귀_분": (4.0, 0.0, "한계 밖에서 평소 온도로 돌아오는 시간(가정)"),
    "습도_냉장_운행평균": (85.0, 25.0, "%RH, 냉장 적재함(가정)"),
    "습도_냉동_운행평균": (75.0, 64.0, "%RH, 냉동 적재함(가정)"),
    "습도_운행내": (0.0, 4.0, "%RH, AR(1) lag-1 0.95(가정)"),
    "습도_문개방_상승": (17.5, 18.75, "%p, 균등 10~25(가정)"),
    "충격_주행_g": (0.25, 0.0144, "분당 최대 g, 로그정규(가정)"),
    "충격_정차_g": (0.03, 0.0001, "분당 최대 g(가정)"),
    "충격_하역_g": (0.8, 0.09, "정차 시작 1분, 로그정규(가정)"),
    "충격_노면_발생_시간당": (0.5, 0.5, "포아송(가정)"),
    "충격_노면_g": (2.5, 1.0, "로그정규(가정)"),
    "속도_주행_kmh": (38.0, 144.0, "AR(1) lag-1 0.9, 5~90 자름(가정)"),
}


def _lognormal(rng, mean, var, size=None):
    s2 = np.log(1 + var / mean ** 2)
    return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), size)


def _gamma(rng, mean, var, size=None):
    if var <= 0:
        return np.full(size, mean) if size else mean
    return rng.gamma(mean ** 2 / var, var / mean, size)


def _ar1(rng, n, var, phi):
    sd = np.sqrt(max(var, 1e-6))
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _lag1(x):
    x = np.asarray(x, float)
    if len(x) < 10 or np.std(x) == 0:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


# ---------------------------------------------------------------- 1. 실데이터 평균·분산 (팀 전처리 기준)
def clean(L):
    """팀 전처리(prep_flags) 뒤의 값: 값 단위 사유(결측·센서 이상·비현실 값·스파이크·값 고정)가 붙은 기록은 결측으로,
    출발 예냉 구간은 빼고 채널 운행을 다시 분류한다. 지우지 않고 표시만 하는 저장소 원칙과 달리, 여기서는
    '평균·분산을 잴 깨끗한 값'만 남기려고 뺀다(원본·가상데이터에 같은 함수를 쓴다)."""
    L = L[~L.precool].copy()
    bad = (L.prep != "").values
    L.loc[bad, "T"] = np.nan
    L["missing"] = L["T"].isna()
    L["sensor_err"] &= ~bad
    L["implausible"] &= ~bad
    L["out"] &= ~bad
    return L, real.channel_runs(L)


def _spike_stats(L):
    """스파이크(prep == '스파이크') 발생률, 위로 튄 비율, 크기(주변 두 값 평균과의 차) 평균·분산."""
    L = L.sort_values(["vid", "ch", "t_min"]).reset_index(drop=True)
    T = L["T"].values
    same_prev = np.r_[False, (L.vid.values[1:] == L.vid.values[:-1]) & (L.ch.values[1:] == L.ch.values[:-1])]
    same_next = np.r_[same_prev[1:], False]
    i = np.flatnonzero((L.prep == "스파이크").values & same_prev & same_next)
    dev = T[i] - (T[i - 1] + T[i + 1]) / 2
    dev = dev[np.isfinite(dev)]
    a = np.abs(dev)
    return float((L.prep == "스파이크").mean()), float((dev > 0).mean()), float(a.mean()), float(a.var())


def fit(raw, L0, R0):
    """L0 = real.to_long(raw)(팀 전처리 표시 prep·prep_run·precool 포함), R0 = channel_runs(L0)."""
    P = make_synth.fit(raw, L0, R0)                           # 채널 구성·간격·결측·센서 이상 비율
    L, runs = clean(L0)                                       # 전처리 뒤 깨끗한 값만으로 평균·분산을 잰다
    runs = runs[(runs.cls != "no_data") & (runs.prep_run != "짧은 운행")].copy()
    runs["state"] = np.where(runs.cls == "chronic", "chronic", "normal")
    v = L[~L.missing & ~L.sensor_err & ~L.implausible].merge(runs[["vid", "ch", "state", "hours"]], on=["vid", "ch"])
    ep = real.episodes(L, runs)

    rows, T = [], {}
    def add(item, group, mean, var, src, note=""):
        rows.append(dict(항목=item, 집단=group, 평균=mean, 분산=var, 근거=src, 설명=note))

    span = P["trips"]["last"] / 60                            # 기록이 이어진 길이(첫~마지막 기록)
    span = span[span >= 30]
    base, long_ = span[span <= 360], span[span > 360]         # 몇 개의 아주 긴 운행(최대 23시간)이 분산을 키워 따로 잰다
    T["dur"] = (base.mean(), base.var())
    T["long"] = (len(long_) / len(span), long_.mean(), long_.var())
    add("운행_길이_분", "30분~6시간 운행", *T["dur"], "실데이터", "감마")
    add("긴운행_비율", "6시간 초과", T["long"][0], 0.0, "실데이터", "")
    add("긴운행_길이_분", "6시간 초과", T["long"][1], T["long"][2], "실데이터", "로그정규(6~24시간)")
    # ---- 팀 전처리 대상(값 단위·채널 운행 단위): 가상데이터에 같은 비율로 다시 넣는다
    for nm in ("스파이크", "값 고정"):
        add(f"전처리_{nm}_비율", "기록", float((L0.prep == nm).mean()), 0.0, "실데이터(전처리)", "prep_flags 값 단위")
    spk = _spike_stats(L0)
    T["spike"] = spk
    add("스파이크_발생", "기록당", spk[0], 0.0, "실데이터(전처리)", "앞뒤보다 10℃ 넘게 튀었다 돌아온 단발 값")
    add("스파이크_위로_비율", "전체", spk[1], 0.0, "실데이터(전처리)", "위로 = 짧은 문 개방 추정, 아래로 = 센서 오류 추정")
    add("스파이크_크기_℃", "전체", spk[2], spk[3], "실데이터(전처리)", "주변 값과의 차, 로그정규(10℃ 이상)")
    fl = R0[R0.n_flat > 0]
    T["flat"] = (len(fl) / len(R0), fl.n_flat.mean(), fl.n_flat.var())
    add("값고정_채널운행_비율", "전체", T["flat"][0], 0.0, "실데이터(전처리)", "같은 값 60분 이상")
    add("값고정_길이_기록수", "전체", T["flat"][1], T["flat"][2], "실데이터(전처리)", "로그정규(60 이상)")
    sh = R0[R0.prep_run == "짧은 운행"]
    T["short"] = (float((R0.prep_run == "짧은 운행").mean()), sh.n.mean(), sh.n.var())
    add("짧은운행_비율", "채널 운행", T["short"][0], 0.0, "실데이터(전처리)", "유효 기록 30개 미만")
    add("짧은운행_기록수", "전체", T["short"][1], T["short"][2], "실데이터(전처리)", "로그정규(3~29)")
    first = L0[L0.prep == ""].groupby(["vid", "ch"]).first()
    exc = first["T"] - first.upper
    for kind in ("chilled", "frozen"):
        r = R0[(R0.kind == kind) & (R0.cls != "chronic")]       # 상시 이탈 채널은 출발부터 범위 밖이라 따로 넣지 않는다
        p = r[r.precool_min > 0]
        e = exc[(first.kind == kind) & (exc > 0)]
        T[(kind, "precool")] = (float((r.precool_min > 0).mean()), p.precool_min.mean(), p.precool_min.var(), e.mean(), e.var())
        add("출발예냉_비율", KIND[kind], T[(kind, "precool")][0], 0.0, "실데이터(전처리)", "정상 운영 채널 중 첫 기록이 상한보다 따뜻한 비율")
        add("출발예냉_시간_분", KIND[kind], p.precool_min.mean(), p.precool_min.var(), "실데이터(전처리)",
            f"로그정규, 최대 {real.PRECOOL_CAP_MIN[kind]:.0f}분")
        add("출발예냉_시작초과_℃", KIND[kind], e.mean(), e.var(), "실데이터(전처리)", "첫 기록 - 상한, 로그정규")
    for kind in ("chilled", "frozen"):
        k = runs[runs.kind == kind]
        T[(kind, "p_chronic")] = float((k.state == "chronic").mean())
        add("상시이탈_비율", KIND[kind], T[(kind, "p_chronic")], 0.0, "실데이터", "채널 운행 중 상시 이탈 비율")
        # 정상 운영: 범위 안 기록으로 기준선
        n = v[(v.kind == kind) & (v.state == "normal") & ~v.out]
        g = n.groupby(["vid", "ch"])["T"]
        T[(kind, "normal")] = (g.mean().mean(), g.mean().var(), g.var().mean(), float(np.nanmedian(g.apply(_lag1))))
        add("온도_운행평균", f"{KIND[kind]}·정상", T[(kind, "normal")][0], T[(kind, "normal")][1], "실데이터", "범위 안 기록, 운행 간")
        add("온도_운행내", f"{KIND[kind]}·정상", 0.0, T[(kind, "normal")][2], "실데이터",
            f"범위 안 기록, AR(1) lag-1 {T[(kind, 'normal')][3]:.3f}")
        # 상시 이탈은 유형마다 온도대가 달라(냉각 안 됨 ~20℃, 운영 온도대 불일치, 과냉 …) 유형별로 따로 잰다
        c = v[(v.kind == kind) & (v.state == "chronic")].merge(runs[["vid", "ch", "chronic_type"]], on=["vid", "ch"])
        sub = []
        for ct, cc in c.groupby("chronic_type"):
            g = cc.groupby(["vid", "ch"])["T"]
            if g.ngroups < 3:
                continue
            s = (g.ngroups, g.mean().mean(), g.mean().var(), g.var().mean(), float(np.nanmedian(g.apply(_lag1))))
            sub.append((ct,) + s)
            add("온도_운행평균", f"{KIND[kind]}·상시이탈·{ct}", s[1], s[2], "실데이터", f"운행 간, 채널 운행 {s[0]}개")
            add("온도_운행내", f"{KIND[kind]}·상시이탈·{ct}", 0.0, s[3], "실데이터", f"AR(1) lag-1 {s[4]:.3f}")
        n_sub = np.array([s[1] for s in sub], float)
        T[(kind, "chronic")] = [(s[0], n / n_sub.sum()) + tuple(s[2:]) for s, n in zip(sub, n_sub)]
        # 이탈 사건
        nr = runs[(runs.kind == kind) & (runs.state == "normal")].set_index(["vid", "ch"])
        cnt = ep[ep.kind == kind].groupby(["vid", "ch"]).size().reindex(nr.index, fill_value=0)
        rate = cnt / nr.hours.clip(lower=0.5)
        T[(kind, "rate")] = (rate.mean(), rate.var())
        add("이탈사건_시간당", KIND[kind], *T[(kind, "rate")], "실데이터", "정상 운영 채널, 감마→포아송")
        e = ep[ep.kind == kind]
        for side in ("상한", "하한"):
            s = e[e.side == side]
            T[(kind, side)] = (s.peak.mean(), s.peak.var(), s.dur.mean(), s.dur.var())
            add("이탈사건_폭_℃", f"{KIND[kind]}·{side}", s.peak.mean(), s.peak.var(), "실데이터", "로그정규")
            add("이탈사건_길이_분", f"{KIND[kind]}·{side}", s.dur.mean(), s.dur.var(), "실데이터", "로그정규")
        T[(kind, "p_upper")] = float((e.side == "상한").mean())
        add("이탈사건_상한비율", KIND[kind], T[(kind, "p_upper")], 0.0, "실데이터", "")
        rec = v[v.kind == kind]
        add("온도_기록", KIND[kind], rec["T"].mean(), rec["T"].var(), "실데이터", "참고(전체 기록)")
    for name, p in (("결측_비율", P["p_missing"]), ("센서이상_비율", P["p_err"]), ("센서의심_비율", P["p_implausible"])):
        add(name, "전체", p, 0.0, "실데이터", "정제 대상 값")
    for k, (m, var, note) in ASSUME.items():
        add(k, "전체", m, var, "가정", note)
    P["T"] = T
    P["table"] = pd.DataFrame(rows)
    return P


# ---------------------------------------------------------------- 2~7. 운행 하나
def _stops(rng, t_min):
    n_stop = max(1, rng.poisson(ASSUME["정차_수"][0]))
    span = t_min[-1]
    starts = np.sort(rng.uniform(5, max(6, span - 5), n_stop))
    lens = _lognormal(rng, ASSUME["정차_시간_분"][0], ASSUME["정차_시간_분"][1], n_stop).clip(1, 60)
    stopped = np.zeros(len(t_min), bool)
    for s, l in zip(starts, lens):
        stopped |= (t_min >= s) & (t_min < s + l)
    return stopped, starts


def _event(t, t0, amp_gap, peak, dur):
    """이탈 사건 하나(t0 = 한계를 넘는 시각). 문 개방처럼 r_in분 만에 한계까지 오르고, dur분 동안 한계 밖에 있으면서
    가운데에서 최대 peak만큼 벗어났다가, r_out분에 걸쳐 평소 온도로 돌아온다. 한계 밖 시간 = dur, 최대 폭 = peak."""
    r_in, r_out = ASSUME["사건_한계까지_분"][0], ASSUME["사건_복귀_분"][0]
    dt = t - t0
    half = max(dur / 2, 0.5)
    a = np.zeros(len(t))
    m = (dt >= -r_in) & (dt < 0)
    a[m] = amp_gap * (dt[m] + r_in) / r_in
    m = (dt >= 0) & (dt <= dur)
    a[m] = amp_gap + peak * (1 - np.abs(dt[m] - half) / half).clip(0)
    m = (dt > dur) & (dt <= dur + r_out)
    a[m] = amp_gap * (1 - (dt[m] - dur) / r_out)
    return a


def _prep_artifacts(rng, t, x, kind, mu, upper, P, chronic=False):
    """팀 전처리가 잡아내는 모양을 실데이터 비율·크기대로 넣는다: 출발 예냉, 스파이크, 값 고정."""
    T = P["T"]
    x = x.copy()
    p, dm, dv, em, ev = T[(kind, "precool")]
    if chronic is False and mu < upper and rng.random() < p:                     # 출발 예냉: 상한보다 따뜻하게 출발해 D분 뒤 상한 아래로
        D = float(np.clip(_lognormal(rng, dm, dv), 2, real.PRECOOL_CAP_MIN[kind]))
        start = upper + float(_lognormal(rng, em, ev))
        tau = D / np.log(max((start - mu) / max(upper - mu, 0.05), 1.0001))
        x = np.maximum(x, mu + (start - mu) * np.exp(-t / tau))
    n = len(x)
    rate, up_share, sm, sv = T["spike"]
    k = rng.binomial(max(n - 2, 0), rate) if n > 2 else 0
    if k:                                                     # 스파이크: 단발로 10℃ 넘게 튐
        i = rng.choice(np.arange(1, n - 1), k, replace=False)
        mag = np.maximum(_lognormal(rng, sm, sv, k), 10.5)
        x[i] += np.where(rng.random(k) < up_share, mag, -mag)
    share, fm, fv = T["flat"]
    if n > 70 and rng.random() < share:                       # 값 고정: 같은 값이 60분 이상
        m = int(np.clip(_lognormal(rng, fm, fv), 61, n - 1))
        s = rng.integers(0, n - m)
        x[s:s + m] = x[s]
    return x


def channel(rng, t, kind, lower, upper, P, stopped, starts):
    T = P["T"]
    chronic = rng.random() < T[(kind, "p_chronic")]
    if chronic:
        sub = T[(kind, "chronic")]
        ct, _, m, vb, vw, phi = sub[rng.choice(len(sub), p=[s[1] for s in sub])]
    else:
        ct, (m, vb, vw, phi) = "", T[(kind, "normal")]
    mu = rng.normal(m, np.sqrt(vb))
    if not chronic:
        mu = np.clip(mu, lower + 0.5, upper - 0.5)
    x = mu + _ar1(rng, len(t), vw, float(np.clip(phi, 0, 0.995)))
    if not chronic:                                            # 정상 운영: 기준선은 범위 안(한계에서 되튕김 —
        lo_b, hi_b = lower + 0.05, upper - 0.05                # 자르면 같은 값이 이어져 '값 고정'으로 잡힌다)
        for _ in range(3):
            x = np.where(x > hi_b, 2 * hi_b - x, np.where(x < lo_b, 2 * lo_b - x, x))
        x = np.clip(x, lo_b, hi_b)
    door = np.zeros(len(t))
    up_env, lo_env = np.zeros(len(t)), np.zeros(len(t))       # 사건이 겹치면 더하지 않고 큰 쪽(포락선)
    if not chronic:
        lam = _gamma(rng, *T[(kind, "rate")])
        busy = []                                              # 실데이터 사건은 5분 넘게 떨어져 있어야 따로 센다 →
        r_in, r_out = ASSUME["사건_한계까지_분"][0], ASSUME["사건_복귀_분"][0]   # 겹치지 않게 놓는다
        for _ in range(rng.poisson(lam * t[-1] / 60)):
            side = "상한" if rng.random() < T[(kind, "p_upper")] else "하한"
            pm, pv, dm, dv = T[(kind, side)]
            peak = _lognormal(rng, pm, pv)
            dur = float(np.clip(_lognormal(rng, dm, dv), 1, t[-1]))
            t0 = None
            for k in range(30):
                if k < 10 and side == "상한" and len(starts) and rng.random() < ASSUME["문개방_시작_이탈비율"][0]:
                    c = float(rng.choice(starts))
                else:
                    c = float(rng.uniform(0, t[-1]))
                a, b = c - r_in - 5, c + dur + r_out + 5
                if all(b <= s or a >= e for s, e in busy):
                    t0 = c
                    break
            if t0 is None:
                continue
            busy.append((t0 - r_in, t0 + dur + r_out))
            gap = (upper - mu) if side == "상한" else (mu - lower)
            bump = _event(t, t0, max(gap, 0.1), peak, dur)
            if side == "상한":
                up_env = np.maximum(up_env, bump)
                door = np.maximum(door, bump / max(bump.max(), 1e-9))
            else:
                lo_env = np.maximum(lo_env, bump)
        # 사건 중에는 평소 흔들림(AR)이 사건 곡선에 묻힌다: 한계에 가까울수록 흔들림을 줄인다
        w = np.clip(np.maximum(up_env / max(upper - mu, 0.1), lo_env / max(mu - lower, 0.1)), 0, 1)
        x = x - w * (x - mu) + up_env - lo_env
    x = _prep_artifacts(rng, t, x, kind, mu, upper, P, bool(chronic))
    hm = ASSUME["습도_냉장_운행평균" if kind == "chilled" else "습도_냉동_운행평균"]
    h = rng.normal(hm[0], np.sqrt(hm[1])) + _ar1(rng, len(t), ASSUME["습도_운행내"][1], 0.95)
    rise = rng.uniform(10, 25)
    h = h + rise * np.maximum(door, stopped.astype(float) * 0.6)
    return np.round(x, 1), np.round(np.clip(h, 20, 100), 1), ct


def vehicle(rng, t, stopped):
    n = len(t)
    a = ASSUME
    drive = _lognormal(rng, a["충격_주행_g"][0], a["충격_주행_g"][1], n)
    still = np.abs(rng.normal(a["충격_정차_g"][0], np.sqrt(a["충격_정차_g"][1]), n))
    g = np.where(stopped, still, drive)
    onset = stopped & ~np.r_[False, stopped[:-1]]
    g[onset] = np.maximum(g[onset], _lognormal(rng, *a["충격_하역_g"][:2], onset.sum()))
    k = rng.poisson(a["충격_노면_발생_시간당"][0] * t[-1] / 60)
    idx = rng.choice(np.flatnonzero(~stopped), min(k, (~stopped).sum()), replace=False) if (~stopped).any() else []
    g[idx] = _lognormal(rng, *a["충격_노면_g"][:2], len(idx))
    sp = a["속도_주행_kmh"]
    v = np.clip(sp[0] + _ar1(rng, n, sp[1], 0.9), 5, 90)
    v = np.where(stopped, 0.0, v)
    dt_h = np.r_[0, np.diff(t)] / 60
    km = v * dt_h
    head = np.cumsum(rng.normal(0, 0.25, n)) + rng.uniform(0, 2 * np.pi)
    lat = rng.uniform(37.40, 37.70) + np.cumsum(km * np.cos(head)) / 111.0
    lon = rng.uniform(126.80, 127.20) + np.cumsum(km * np.sin(head)) / 88.2
    return np.round(g, 3), np.round(v, 1), np.round(lat, 5), np.round(lon, 5), float(km.sum())


def make_part(P, trip_ids, rng):
    trips = P["trips"]
    pick = rng.choice(trips.index.values, len(trip_ids), replace=True)
    dm, dv = P["T"]["dur"]
    rows, summ = [], []
    for tid, src in zip(trip_ids, pick):
        tr = trips.loc[src]
        ps, sm, sv = P["T"]["short"]
        pl, lm, lv = P["T"]["long"]
        u = rng.random()
        if u < ps:                                            # 짧은 운행(유효 기록 30개 미만): 실데이터 비율
            span = float(np.clip(_lognormal(rng, sm, sv), 3, 29)) * 60
        elif u < ps + pl * (1 - ps):                          # 6시간 넘는 긴 운행
            span = float(np.clip(_lognormal(rng, lm, lv), 361, 24 * 60)) * 60
        else:                                                 # 보통 운행: 감마(평균·분산은 30분~6시간 운행)
            span = float(np.clip(_gamma(rng, dm, dv), 30, 360)) * 60
        steps = rng.choice(P["gaps"], int(span / 50) + 50)
        t_s = np.concatenate([[0], np.cumsum(steps)])
        t_s = t_s[t_s <= span].astype(int)
        t = t_s / 60.0
        stopped, starts = _stops(rng, t)
        g, v, lat, lon, km = vehicle(rng, t, stopped)
        d = {"trip": tid, "dur_s": int(t_s[-1] + rng.choice(P["tail"])), "t_s": t_s}
        info = {"운행번호": tid, "운행시간_h": round(t[-1] / 60, 2), "정차_수": len(starts), "이동거리_km": round(km, 1),
                "충격_평균_g": round(float(g.mean()), 3), "충격_최대_g": round(float(g.max()), 2)}
        for ch in (1, 2):
            label, lo, up = tr[f"label{ch}"], tr[f"lower{ch}"], tr[f"upper{ch}"]
            d[f"label{ch}"], d[f"lower{ch}"], d[f"upper{ch}"] = label, lo, up
            if label == "미사용" or pd.isna(up):
                d[f"T{ch}"], d[f"H{ch}"] = np.nan, np.nan
                continue
            kind = "frozen" if up <= -10 else "chilled"
            T, H, ct = channel(rng, t, kind, lo, up, P, stopped, starts)
            info[f"{ch}채널_상태"] = f"상시이탈·{ct}" if ct else "정상운영"
            info[f"{ch}채널_평균습도"] = round(float(H.mean()), 1)
            d[f"T{ch}"], d[f"H{ch}"] = make_synth.inject(T, P, rng), H
        d.update(G=g, V=v, S=stopped.astype(int), LAT=lat, LON=lon)
        rows.append(pd.DataFrame(d))
        summ.append(info)
    df = pd.concat(rows, ignore_index=True)
    df["status"] = make_synth.status(df)
    return df, pd.DataFrame(summ)


COLS = ["trip", "dur_s", "t_s", "label1", "T1", "lower1", "upper1", "label2", "T2", "lower2", "upper2", "status",
        "H1", "H2", "G", "V", "S", "LAT", "LON"]
HEADER = make_synth.HEADER + ["채널1_습도(ch1_humidity)", "채널2_습도(ch2_humidity)", "충격_g(shock_g)",
                              "속도_kmh(speed_kmh)", "정차(stopped)", "위도(lat)", "경도(lon)"]


def post(df, S, cfg):
    """기록 → 운행 요약(이탈률·평균온도·알림 수) + 손실 라벨."""
    L = real.to_long(df)
    runs = real.channel_runs(L, cfg)
    al = current_rule(L, cfg, per="vehicle")
    rec = L.groupby("vid").agg(수집건수=("t_min", "nunique"))
    rec["이탈률_%"] = (L.groupby(["vid", "t_min"]).out.max().groupby("vid").mean() * 100).round(2)
    for ch in (1, 2):
        c = L[(L.ch == ch) & ~L.sensor_err & ~L.missing]
        rec[f"{ch}채널_평균온도"] = c.groupby("vid")["T"].mean().round(2)
    rec["알림_수"] = al.groupby("vid").size().reindex(rec.index, fill_value=0)
    S = S.merge(rec, left_on="운행번호", right_index=True, how="left")
    R = run_losses(L, runs, cfg, mode="band")
    R = R[R.scenario == "기본"]
    Y = pd.DataFrame({"운행번호": R.vid, "채널": R.ch, "화물": R.kind.map(KIND), "품목": R["item"],
                      "채널유형": R.run_type, "제품온도_최고": R.tp_max.round(2), "제품온도_최저": R.tp_min.round(2),
                      "유통기한_추가소모": R.dF.round(4), "손실비율": R.frac.round(3), "손실등급": R.grade,
                      "손실액_원": R.loss_krw.round(0).astype(int)})
    return S, Y, L, runs


def check(L0, cfg=Config(), R0=None):
    """검증용: 원본·가상데이터에 팀 전처리(prep_flags)를 똑같이 돌린 건수 비율 + 전처리 뒤 온도 평균·분산."""
    R0 = real.channel_runs(L0, cfg) if R0 is None else R0
    out = {}
    for nm in ("결측", "센서 이상", "비현실 값", "스파이크", "값 고정"):
        out[f"전처리: {nm} (기록 비율 %)"] = 100 * float((L0.prep == nm).mean())
    for nm in ("짧은 운행", "설정 불일치 의심", "긴 운행(표시만)"):
        out[f"전처리: {nm} (채널 운행 비율 %)"] = 100 * float((R0.prep_run == nm).mean())
    for kind in ("chilled", "frozen"):
        out[f"전처리: {KIND[kind]} 출발 예냉 (채널 운행 비율 %)"] = 100 * float((R0[R0.kind == kind].precool_min > 0).mean())
    L, runs = clean(L0)
    runs = runs[runs.cls != "no_data"].copy()
    v = L[~L.missing & ~L.sensor_err & ~L.implausible]
    ep = real.episodes(L, runs)
    for kind in ("chilled", "frozen"):
        r = v[v.kind == kind]
        out[f"{KIND[kind]} 기록 온도 평균"] = r["T"].mean()
        out[f"{KIND[kind]} 기록 온도 분산"] = r["T"].var()
        out[f"{KIND[kind]} 이탈 기록 비율"] = r.out.mean()
        e = ep[(ep.kind == kind) & (ep.peak < 40)]               # 센서 의심값(±50℃ 밖)이 낀 사건은 뺀다
        out[f"{KIND[kind]} 이탈 사건 폭 평균(℃, 40℃ 미만)"] = e.peak.mean()
        out[f"{KIND[kind]} 이탈 사건 폭 중앙값(℃)"] = e.peak.median()
        out[f"{KIND[kind]} 이탈 사건 길이 평균(분)"] = e.dur.mean()
        out[f"{KIND[kind]} 이탈 사건 길이 중앙값(분)"] = e.dur.median()
        out[f"{KIND[kind]} 이탈 사건 수 / 채널 운행"] = len(e) / max((runs.kind == kind).sum(), 1)
    return out


def run_part(job):
    """묶음 하나: 생성 → gzip 저장 → 운행 요약·손실 라벨(첫 묶음은 검증 지표도)."""
    P, part, seed, p = job
    cfg = Config()
    rng = np.random.default_rng([seed, p])
    df, S = make_part(P, part, rng)
    df[COLS].to_csv(OUT_DIR / f"part_{p:02d}.csv.gz", index=False, header=HEADER, encoding="utf-8-sig",
                    float_format="%.5g", compression="gzip")
    S, Y, L, runs = post(df, S, cfg)
    return p, S, Y, len(df), (check(L, cfg, runs) if p == 1 else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    ap.add_argument("--trips", type=int, default=50000)
    ap.add_argument("--per-part", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cfg = Config()

    raw = real.read_raw(a.raw or raw_csv())
    L0 = real.to_long(raw)
    R0 = real.channel_runs(L0, cfg)
    P = fit(raw, L0, R0)
    P["table"].round(4).to_csv(HERE / "다중센서_평균분산.csv", index=False, encoding="utf-8-sig")
    base = check(L0, cfg, R0)
    del L0, R0
    del raw
    print("평균·분산 계산 끝", flush=True)

    OUT_DIR.mkdir(exist_ok=True)
    ids = np.arange(TRIP0, TRIP0 + a.trips)
    jobs = [(P, part, a.seed, p) for p, part in enumerate(np.array_split(ids, int(np.ceil(a.trips / a.per_part))), 1)]
    S_all, Y_all, chk, n_rows = {}, {}, None, 0
    from concurrent.futures import ProcessPoolExecutor      # 묶음마다 seed를 따로 써서 순서와 무관하게 같은 결과
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for p, S, Y, n, c in ex.map(run_part, jobs):
            S_all[p], Y_all[p], n_rows = S, Y, n_rows + n
            chk = c if c is not None else chk
            print(f"part {p:02d}: {n:,}행", flush=True)
    pd.concat([S_all[p] for p in sorted(S_all)]).to_csv(HERE / "다중센서_운행요약.csv", index=False, encoding="utf-8-sig")
    Y = pd.concat([Y_all[p] for p in sorted(Y_all)])
    Y.to_csv(HERE / "다중센서_손실라벨.csv.gz", index=False, encoding="utf-8-sig", compression="gzip")

    lines = ["# 다중센서 가상데이터 검증표 (박상원)", "",
             f"운행 {a.trips:,}개, 1분 기록 {n_rows:,}행, 손실 라벨 {len(Y):,}행 (seed {a.seed}).",
             "원본과 가상데이터(part_01)에 **팀 전처리 규칙**(`coldeye.real.data.prep_flags`, 출발 예냉 표시)을 똑같이 돌린 건수 비율과, "
             "전처리 뒤 깨끗한 값으로 다시 잰 온도 지표다.", "",
             "| 지표 | 원본 | 가상 |", "|---|---|---|"]
    lines += [f"| {k} | {base[k]:.3f} | {chk[k]:.3f} |" for k in base]
    lines += ["", "습도·충격·GPS는 실데이터가 없어 가정값으로 만들었다(`다중센서_평균분산.csv`의 근거 = 가정). 위밋에 확인해야 한다."]
    (HERE / "다중센서_검증표.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
