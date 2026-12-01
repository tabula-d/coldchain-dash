"""전처리 결과를 바탕으로 위밋 원본과 같은 형식의 가상 온도 데이터를 만든다 (박상원, 2026-11-26).

흐름
  1. 원본(data/raw/temperature_3months.csv)을 저장소의 전처리 함수로 읽는다
     real.read_raw → real.to_long → real.channel_runs (미사용 채널·센서 이상·범위 기준 용도·채널 운행 분류)
  2. 전처리 결과에서 생성 파라미터를 뽑는다
     - 운행: 채널 구성(용도 라벨·허용 범위 조합), 운행 길이, 기록 간격 분포, 운행시간_초 - 마지막 경과시간
     - 채널 운행: 분류(clean / episodic / chronic 5유형), 중앙값 온도, 변동(표준편차), 이탈 비율
     - 정제 대상 비율: 결측, 센서 이상값(센티널), ±50℃ 밖 '센서 의심' 값
  3. 운행마다 원본 운행 하나를 '틀'로 뽑고, 값에 잡음을 섞어 새 온도 곡선을 만든다
     예냉(출발 온도 높음 → 지수 감소) + AR(1) 변동 + 이탈 사건(급상승 후 회복)을 틀의 이탈 비율에 맞을 때까지 넣는다
  4. 정제가 처리해야 할 값(결측·센티널·센서 의심)을 원본 비율대로 다시 넣고, 회사 '온도상태'를 회사 규칙으로 붙인다
     (한 칸이라도 센서 이상 → 이상, 아니면 한 칸이라도 범위 밖 → 이탈, 아니면 정상)
  5. 만든 데이터를 같은 전처리 함수에 다시 넣어 원본과 지표를 비교한다(검증표.md)

가상데이터에는 원본 기록이 한 줄도 들어가지 않는다. 운행번호는 새로 매긴다(900001부터).
틀로 쓴 원본 운행의 요약값(중앙값·표준편차·이탈 비율·길이)에는 잡음을 섞는다.
이 데이터도 회사 데이터에서 나온 것이므로 저장소 밖으로 보내지 않는다.

실행 (저장소 루트에서)
    python 박상원/make_synth.py                 # 운행 1,000개, seed 20261126
    python 박상원/make_synth.py --trips 300 --seed 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from coldeye.real import data as real                          # noqa: E402
from coldeye.core.excursion import out_flag, sensor_error  # noqa: E402
from coldeye.paths import raw_csv                 # noqa: E402

HEADER = ["운행번호(trip_id)", "운행시간_초(trip_duration_sec)", "경과시간_초(elapsed_sec)",
          "채널1_용도(ch1_usage)", "채널1_온도(ch1_temp)", "채널1_최저허용(ch1_min_temp)", "채널1_최고허용(ch1_max_temp)",
          "채널2_용도(ch2_usage)", "채널2_온도(ch2_temp)", "채널2_최저허용(ch2_min_temp)", "채널2_최고허용(ch2_max_temp)",
          "온도상태(temp_status)"]
TRIP_ID0 = 900001


# ---------------------------------------------------------------- 1·2. 전처리 → 파라미터
def fit(raw, L=None, runs=None):
    L = real.to_long(raw) if L is None else L
    runs = (real.channel_runs(L) if runs is None else runs).copy()
    runs["typ"] = np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)

    g = raw.groupby("trip", sort=True)
    trips = g.agg(dur=("dur_s", "first"), last=("t_s", "max"), n=("t_s", "size"),
                  label1=("label1", "first"), lower1=("lower1", "first"), upper1=("upper1", "first"),
                  label2=("label2", "first"), lower2=("lower2", "first"), upper2=("upper2", "first"))
    trips = trips[trips.n >= 10]                    # 기록 10개 미만 운행은 틀로 쓰지 않음

    same = raw.trip.eq(raw.trip.shift())
    gaps = raw.t_s.diff()[same].values
    tail = (trips.dur - trips["last"]).clip(0, 600).values

    used = L[~L.missing]
    err = used.sensor_err.values
    T = used["T"].values
    return dict(
        trips=trips,
        runs=runs.set_index(["vid", "ch"]),
        gaps=gaps[(gaps > 0) & (gaps <= 3600)],
        tail=tail,
        p_missing=float(L.missing.mean()),
        p_err=float(err.mean()),
        sentinels=T[err],
        p_implausible=float(used.implausible.mean()),
        implausible=T[used.implausible.values],
    )


# ---------------------------------------------------------------- 3. 온도 곡선
def _ar1(n, sd, phi, rng):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def _bump(t, t0, rng, kind):
    """이탈 사건 하나: rise분 동안 rate℃/분으로 오르고, 이후 tau분 시간상수로 회복(문 개방·제상·정차 모양)."""
    rate = rng.uniform(0.3, 1.5) * (1.4 if kind == "frozen" else 1.0)
    rise = rng.lognormal(np.log(2.5), 0.6)         # 원본 이탈 구간 길이 중앙값 약 5분에 맞춤
    tau = rng.lognormal(np.log(3.0), 0.6)
    dt = t - t0
    up = np.clip(dt, 0, rise) * rate
    return np.where(dt < 0, 0.0, np.where(dt <= rise, up, rise * rate * np.exp(-(dt - rise) / tau)))


def channel_temp(t_min, tpl, lower, upper, rng):
    n = len(t_min)
    kind = "frozen" if upper <= -10 else "chilled"
    typ = tpl["typ"]
    med = tpl["T_med"] + rng.normal(0, 0.4)
    sd = max(0.15, tpl["T_sd"] * rng.uniform(0.8, 1.2))
    target = float(np.clip(tpl["out_share"] + rng.normal(0, 0.03), 0, 1)) if typ == "episodic" else 0.0

    base_sd = sd * (0.35 if typ in ("episodic", "clean") else 0.8)
    T = med + _ar1(n, base_sd, 0.93, rng)
    if typ in ("clean", "episodic") and rng.random() < 0.5:        # 예냉: 출발 온도가 높고 내려감
        T += rng.uniform(1, 8) * np.exp(-t_min / rng.uniform(8, 25))

    if typ == "clean":
        T = np.clip(T, lower + 0.2, upper - 0.2)
    elif typ == "episodic" and target > 0:
        for _ in range(300):
            if out_flag(T, lower, upper).mean() >= target:
                break
            T = T + _bump(t_min, rng.uniform(0, t_min[-1]), rng, kind)
    elif typ == "unstable":                                      # 냉각 문제 후보: 천천히 오르는 경향
        T = T + np.linspace(0, rng.uniform(2, 10), n)
    return np.round(T, 1)


# ---------------------------------------------------------------- 4. 정제 대상 값·상태
def inject(T, P, rng):
    T = T.copy()
    n = len(T)
    bad = rng.random(n) < P["p_err"]
    if bad.any() and len(P["sentinels"]):
        T[bad] = rng.choice(P["sentinels"], bad.sum())
    imp = (~bad) & (rng.random(n) < P["p_implausible"])
    if imp.any() and len(P["implausible"]):
        T[imp] = rng.choice(P["implausible"], imp.sum())
    miss = rng.random(n) < P["p_missing"]
    T[miss] = np.nan
    return T


def status(df):
    err = np.zeros(len(df), bool)
    out = np.zeros(len(df), bool)
    for ch in (1, 2):
        T = df[f"T{ch}"].values.astype(float)
        used = df[f"upper{ch}"].notna().values
        err |= used & sensor_error(np.nan_to_num(T, nan=0.0))
        out |= used & out_flag(T, df[f"lower{ch}"].values, df[f"upper{ch}"].values)
    return np.where(err, "이상", np.where(out, "이탈", "정상"))


# ---------------------------------------------------------------- 운행 생성
def make(P, n_trips, seed):
    rng = np.random.default_rng(seed)
    trips, runs = P["trips"], P["runs"]
    pick = rng.choice(trips.index.values, n_trips, replace=True)
    out = []
    for k, src in enumerate(pick):
        tr = trips.loc[src]
        span = max(600.0, tr["last"] * rng.uniform(0.85, 1.15))
        steps = rng.choice(P["gaps"], int(span / 50) + 50)
        t_s = np.concatenate([[0], np.cumsum(steps)])
        t_s = t_s[t_s <= span].astype(int)
        dur = int(t_s[-1] + rng.choice(P["tail"]))
        d = {"trip": TRIP_ID0 + k, "dur_s": dur, "t_s": t_s}
        for ch in (1, 2):
            label, lo, up = tr[f"label{ch}"], tr[f"lower{ch}"], tr[f"upper{ch}"]
            d[f"label{ch}"], d[f"lower{ch}"], d[f"upper{ch}"] = label, lo, up
            if label == "미사용" or pd.isna(up):
                d[f"T{ch}"] = np.nan
            elif (src, ch) not in runs.index:                    # 값이 늘 0.0℃인 칸(전처리에서 빠짐)
                d[f"T{ch}"] = 0.0
            else:
                tpl = runs.loc[(src, ch)]
                if tpl["typ"] == "no_data":
                    d[f"T{ch}"] = np.nan
                else:
                    T = channel_temp(t_s / 60.0, tpl, lo, up, rng)
                    d[f"T{ch}"] = inject(T, P, rng)
        out.append(pd.DataFrame(d))
    df = pd.concat(out, ignore_index=True)
    df["status"] = status(df)
    return df


def to_csv(df, path):
    cols = ["trip", "dur_s", "t_s", "label1", "T1", "lower1", "upper1", "label2", "T2", "lower2", "upper2", "status"]
    df[cols].to_csv(path, index=False, header=HEADER, encoding="utf-8-sig", float_format="%.2f")


# ---------------------------------------------------------------- 5. 검증
def summary(raw):
    L = real.to_long(raw)
    r = real.channel_runs(L)
    typ = pd.Series(np.where(r.cls == "chronic", r.chronic_type, r.cls))
    dur = raw.groupby("trip").dur_s.first() / 3600
    s = {
        "운행 수": raw.trip.nunique(),
        "행 수": len(raw),
        "운행 길이 중앙값(시간)": dur.median(),
        "운행 길이 10%·90%(시간)": f"{dur.quantile(.1):.2f} · {dur.quantile(.9):.2f}",
        "결측 비율(채널 기록)": L.missing.mean(),
        "센서 이상 비율(채널 기록)": L.sensor_err.mean(),
        "센서 의심(±50℃ 밖) 비율": L.implausible.mean(),
        "라벨-범위 불일치 채널 운행 비율": r.label_mismatch.mean(),
    }
    st = raw.status.value_counts(normalize=True)
    for k in ("정상", "이탈", "이상"):
        s[f"온도상태 {k} 비율"] = st.get(k, 0.0)
    tv = typ.value_counts(normalize=True)
    for k in ("clean", "episodic", "mode_mismatch", "unstable", "no_cooling", "setpoint_high", "too_cold"):
        s[f"채널 운행 분류 {k}"] = tv.get(k, 0.0)
    for kd, name in (("chilled", "냉장"), ("frozen", "냉동")):
        x = r[r.kind == kd]
        s[f"{name} 채널 중앙값 온도의 중앙값(℃)"] = x.T_med.median()
        s[f"{name} 채널 표준편차 중앙값(℃)"] = x.T_sd.median()
        s[f"{name} 채널 이탈 비율 평균"] = x.out_share.mean()
    ep = real.episodes(L, r)
    s["이탈 구간 수(운행당, 가끔 이탈 채널)"] = len(ep) / raw.trip.nunique()
    if len(ep):
        s["이탈 구간 길이 중앙값(분)"] = ep.dur.median()
    return s


def report(a, b, path, n_trips, seed):
    def f(v):
        return f"{v:,.0f}" if isinstance(v, (int, np.integer)) or (isinstance(v, float) and v >= 1000) else \
            (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["# 가상데이터 검증표 (박상원)", "",
             f"`make_synth.py --trips {n_trips} --seed {seed}`로 만든 `synthetic_temperature.csv`를 원본과 **같은 전처리 함수**"
             "(`real.to_long`, `real.channel_runs`, `real.episodes`)에 넣어 비교했다. 비율은 0~1.", "",
             "| 지표 | 원본 | 가상 |", "|---|---|---|"]
    for k in a:
        lines.append(f"| {k} | {f(a[k])} | {f(b.get(k, float('nan')))} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="원본 CSV (기본: coldeye.paths.raw_csv())")
    ap.add_argument("--trips", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", default=str(HERE / "synthetic_temperature.csv"))
    a = ap.parse_args()

    raw = real.read_raw(a.raw or raw_csv())
    P = fit(raw)
    syn = make(P, a.trips, a.seed)
    to_csv(syn, a.out)
    syn_back = real.read_raw(a.out)                     # 저장한 파일을 다시 읽어 원본과 같은 경로로 검증
    report(summary(raw), summary(syn_back), HERE / "검증표.md", a.trips, a.seed)
    print(f"저장: {a.out} ({len(syn):,}행, 운행 {a.trips:,}개) / 검증표: {HERE / '검증표.md'}")


if __name__ == "__main__":
    main()
