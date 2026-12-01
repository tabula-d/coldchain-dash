"""박상원 다중센서 가상데이터 생성기의 엄밀화판 (이도겸, 2026-11-27).

원본: 박상원 `박상원/make_synth.py`, `박상원/make_multisensor.py`(브랜치 data/park-sangwon-synth, 커밋 5ab1cf0).
이 폴더의 두 파일은 원본 그대로의 복사본이고, 바꾼 것은 이 파일에만 있다(원본 동작은 건드리지 않는다).

원본 진단(이도겸 사실감 시험 `이도겸/synth/realism.py`): 채널 운행별 통계 26개로 실데이터와 가르면 판별 AUC 0.995
(실데이터끼리 0.50, 이도겸 v2.3 0.51). 1분 변화 모양만으로 0.985 — 운행 안 흔들림을 AR(1)로 만들어 압축기 온오프 톱니가 없고
(냉동 1분 변화 자기상관 실 0.18 대 −0.01), 이탈 사건이 고정 삼각형(2분 상승·4분 복귀)이다.

바꾼 것
  1) 생성 파라미터를 **학습 구간(운행번호 순 앞 60%)에서만** 잰다. 원본은 전체에서 재서, 모델을 실데이터 평가 구간에 적용할 때
     평가 구간 정보가 가상데이터에 새어 들어간다.
  2) 운행 안 흔들림: AR(1) 대신 **실제 운행의 흔들림 조각을 이어 붙인다**(블록 부트스트랩, 조사 B·Bergmeir 2016).
     학습 구간 '이탈 없음' 채널 운행(상시 이탈은 유형별)의 온도 − 15분 이동 중앙값 = 흔들림. 30~90분 조각을 무작위로 이어 붙인다.
  3) 이탈 사건: 고정 삼각형 대신 **실제 이탈 사건 견본**을 쓴다. 학습 구간 사건마다 '한계 기준 초과량' 궤적(시작 5분 전 ~ 끝 8분 뒤)을
     저장하고, 가상 운행에서는 같은 한계 기준으로 겹쳐 넣는다(상한: max(기존, 상한 + 초과량), 하한: min). 길이·폭·모양이 실제 분포를 따른다.
  4) 발생률(시간당 사건 수), 채널 상태(정상/상시 이탈 유형), 운행 길이, 정차, 출발 예냉, 스파이크·값 고정, 결측·센서 이상은 원본 방식 그대로.
  5) 습도·충격·GPS(가정값)는 위밋 원본 형식 CSV에는 넣지 않는다(위치는 위밋이 제공하지 않으므로 모델 입력으로 쓸 수 없다).
     원인 정답은 원본과 마찬가지로 없다 → 쓰임: 데이터 규모가 필요한 '앞으로 N분 안 이탈 시작·이탈까지 남은 시간' 학습(정답이 데이터에서 나옴).

실행: python -m 이도겸.park_rigor.rigor --trips 2500 --seed 1 --out 이도겸/data/park_rigor/s1
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_multisensor as ms                     # noqa: E402  (원본 복사본)
import make_synth                                 # noqa: E402
from coldeye.config import Config                 # noqa: E402
from coldeye.real import data as real             # noqa: E402

PRE, POST = 5, 8


def _grid(t, T):
    """기록 시각 → 1분 격자(짧은 공백 보간)."""
    g = pd.Series(T, index=np.round(t).astype(int)).groupby(level=0).first()
    g = g.reindex(np.arange(g.index.min(), g.index.max() + 1))
    return g.interpolate(limit=3, limit_area="inside").to_numpy()


def build_pools(L, runs, train):
    """흔들림 조각 풀(칸 종류 × 상태)과 실제 이탈 사건 견본(칸 종류 × 상한/하한)."""
    Lc, rc = ms.clean(L)                                    # 원본과 같은 정제(값 단위 사유·출발 예냉 제외)
    rc = rc[rc.vid.isin(train)]
    typ = np.where(rc.cls == "chronic", rc.chronic_type, rc.cls)
    key = dict(zip(zip(rc.vid, rc.ch), typ))
    resid = {}
    for (v, c), g in Lc[Lc.vid.isin(train)].groupby(["vid", "ch"], sort=False):
        ty = key.get((v, c))
        if ty not in ("clean", "mode_mismatch", "setpoint_high", "too_cold", "no_cooling", "unstable"):
            continue
        g = g[~g.missing & ~g.sensor_err & ~g.implausible]
        if len(g) < 60:
            continue
        x = _grid(g.t_min.to_numpy(), g["T"].to_numpy(float))
        x = x[np.isfinite(x)]
        # 2차(엄밀화 v2): 15분 이동 중앙값을 빼면 느린 기준선 움직임이 사라져 운행 안 사분위 범위가 실제의 절반이 됐다(냉장 1.0 대 2.6).
        # 그래서 실제 운행 하나의 궤적에서 평균만 뺀 것(느린 움직임 + 사이클 + 잡음)을 통째로 쓴다.
        r = x - np.nanmean(x)
        if len(r) >= 45:
            resid.setdefault((g.kind.iat[0], "normal" if ty == "clean" else ty), []).append(r.astype(np.float32))
    ep = real.episodes(Lc, rc)
    ep = ep[~ep.at_start & ~ep.at_end & (ep.peak < 40)]
    lib = {}
    Lt = Lc[Lc.vid.isin(train)]
    key2 = Lt.groupby(["vid", "ch"]).indices                 # 점검(2차): 위치 인덱스는 같은 부분표(Lt)에 쓴다
    for e in ep.itertuples():
        ix = key2.get((e.vid, e.ch))
        if ix is None:
            continue
        g = Lt.iloc[ix]; g = g[~g.missing & ~g.sensor_err]
        t = g.t_min.to_numpy(); T = g["T"].to_numpy(float)
        lo, up = g.lower.iat[0], g.upper.iat[0]
        w = (t >= e.on - PRE) & (t <= e.on + e.dur + POST)
        if w.sum() < 3:
            continue
        x = _grid(t[w], T[w])
        exc = (x - up) if e.side == "상한" else (lo - x)
        lib.setdefault((e.kind, e.side), []).append((np.float32(exc), int(round(e.on - t[w][0]))))
    return resid, lib


def fit_rigor(raw, L0, R0, train):
    P = ms.fit(raw[raw.trip.isin(train)], L0[L0.vid.isin(train)], R0[R0.vid.isin(train)])
    P["resid"], P["lib"] = build_pools(L0, R0, train)
    return P


def _boot(rng, pool, n):
    """실제 운행 궤적 하나(평균 뺀 것)를 쓴다. 짧으면 뒤집어 이어 붙여(경계에서 값이 튀지 않게) 길이를 맞춘다."""
    r = pool[rng.integers(len(pool))]
    out = r
    while len(out) < n:
        out = np.r_[out, out[::-1]]
    s = int(rng.integers(0, len(out) - n + 1))
    return out[s:s + n]


def channel_rigor(rng, t, kind, lower, upper, P, stopped, starts):
    """원본 ms.channel과 같은 흐름. AR(1) → 실제 흔들림 조각, 삼각형 사건 → 실제 사건 견본."""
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
    pool = P["resid"].get((kind, ct if chronic else "normal")) or P["resid"].get((kind, "normal"))
    x = mu + _boot(rng, pool, len(t))
    if not chronic:                                        # 기준선은 범위 안(원본과 같은 되튕김)
        lo_b, hi_b = lower + 0.05, upper - 0.05
        for _ in range(3):
            x = np.where(x > hi_b, 2 * hi_b - x, np.where(x < lo_b, 2 * lo_b - x, x))
        x = np.clip(x, lo_b, hi_b)
        lam = ms._gamma(rng, *T[(kind, "rate")])
        busy = []
        for _ in range(rng.poisson(lam * t[-1] / 60)):
            side = "상한" if rng.random() < T[(kind, "p_upper")] else "하한"
            L_ = P["lib"].get((kind, side))
            if not L_:
                continue
            exc, off = L_[rng.integers(len(L_))]
            span = len(exc)
            t0 = None
            for k in range(30):
                if k < 10 and side == "상한" and len(starts) and rng.random() < ms.ASSUME["문개방_시작_이탈비율"][0]:
                    c = float(rng.choice(starts))
                else:
                    c = float(rng.uniform(0, t[-1]))
                a, b = c - off - 5, c - off + span + 5
                if all(b <= s or a >= e for s, e in busy):
                    t0 = c
                    break
            if t0 is None:
                continue
            busy.append((t0 - off, t0 - off + span))
            idx = np.round(t - (t0 - off)).astype(int)
            m_ = (idx >= 0) & (idx < span)
            e = np.full(len(t), -np.inf); e[m_] = exc[idx[m_]]
            e = np.where(np.isfinite(e), e, -np.inf)
            x = np.maximum(x, upper + e) if side == "상한" else np.minimum(x, lower - e)
    x = ms._prep_artifacts(rng, t, x, kind, mu, upper, P, bool(chronic))
    return np.round(x, 1), np.full(len(t), np.nan), ct


def generate(P, n_trips, seed, out_dir, trip0=1_500_001):
    os.makedirs(out_dir, exist_ok=True)
    ms.channel = channel_rigor                             # 원본 make_part가 개선된 채널 함수를 쓰게 한다
    rng = np.random.default_rng(seed)
    df, S = ms.make_part(P, np.arange(trip0, trip0 + n_trips), rng)
    df[ms.COLS[:12]].to_csv(os.path.join(out_dir, "synthetic_trips.csv"), index=False, header=make_synth.HEADER,
                            encoding="utf-8-sig", float_format="%.5g")
    S.drop(columns=[c for c in S if "습도" in c or "충격" in c or "이동거리" in c]).to_csv(
        os.path.join(out_dir, "trips.csv"), index=False, encoding="utf-8-sig")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--trips", type=int, default=2500); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="이도겸/data/park_rigor/s1"); ap.add_argument("--cache", default=None, help="(raw, L, runs) pickle")
    a = ap.parse_args(argv)
    if a.cache:
        import pickle
        raw, L0, R0 = pickle.load(open(a.cache, "rb"))
    else:
        from coldeye.paths import raw_csv
        raw = real.read_raw(raw_csv()); L0 = real.to_long(raw); R0 = real.channel_runs(L0, Config())
    trips = np.sort(raw.trip.unique()); train = set(trips[: int(len(trips) * 0.6)])
    P = fit_rigor(raw, L0, R0, train)
    print("흔들림 풀:", {f"{k[0]}·{k[1]}": len(v) for k, v in P["resid"].items()})
    print("사건 견본:", {f"{k[0]}·{k[1]}": len(v) for k, v in P["lib"].items()}, flush=True)
    generate(P, a.trips, a.seed, a.out)
    json.dump(dict(source="박상원 make_multisensor 5ab1cf0 + 이도겸 엄밀화(rigor.py)", trips=a.trips, seed=a.seed, fit="학습 구간 60%"),
              open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("저장:", a.out)


if __name__ == "__main__":
    main()
