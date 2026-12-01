"""가정 단계 비교(민감도) — 잴 수 없는 가정을 값 하나로 두지 않고 단계별 데이터셋으로 만들어 비교한다 (2026-11-28, v2.7).

한 번에 가정 하나만 바꾼다(나머지는 기준값). 단계마다
  ① 실데이터와 맞는가: 생성에 안 쓴 실데이터(검증 구간)와의 판별 AUC, 위밋 기준 지표가 실데이터 세 구간(학습·검증·평가) 범위 안에 드는 개수.
     어떤 단계가 실데이터 범위를 벗어나면 그 값은 실데이터와 맞지 않는다는 근거가 된다(잴 수 없던 값의 범위를 좁힌다).
  ② 실제로 생긴 사건 수(설정값과 다를 수 있다: 배경 이탈과 겹치면 넣지 않음).
결론(모델·엔진 결과)이 단계에 따라 바뀌는지는 같은 폴더의 데이터셋으로 따로 잰다.
실행: python -m 이도겸.synth.scenarios --cache <real_raw_L_runs.pkl> --weather <weather.pkl> --out <폴더> [--n 1500] [--only failure,drift_p]
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from 이도겸.synth import realism as rz
from 이도겸.synth.generate import run

MODE = "real-rate"
# 빈도형 가정(고장·성능 저하·똑딱이·센서 치우침 비율)은 사건 모양을 바꾸지 않고 개수만 바꾼다 → 여기서 데이터셋을 단계별로 만들지 않는다.
#  사건당 포착률(빈도와 무관)을 enriched에서 재고, 현실 빈도 범위에서 정밀도·알림 수를 식으로 환산한다(가정목록 3-1장).
# 여기에는 데이터 모양(사건 모양 또는 정상 운영 모양)을 바꾸는 가정만 둔다. 단계는 근거 범위의 아래·기준·위.
# (가정 이름, rates 키, 단계, 기준값, 근거)
GRID = [
    ("공회전 냉동 능력 배수", "idle_cap", [(0.45, 0.6), (0.55, 0.75), (0.7, 0.8)], (0.55, 0.75),
     "Carrier 소형 직결식 성능표 압축기 1000/2400 rpm 0.60~0.76(업체 원문). 실제 공회전 rpm이 더 낮을 수 있어 아래 단계 포함"),
    ("정차 중 끄는 습관이 있는 차량", "off_habit", [0.05, 0.12, 0.25], 0.25,
     "비율 근거 없음. 실데이터 '서서히 올랐다 식는 상승' 빈도가 기준값에서 이미 실데이터 수준(상한) → 아래로만"),
]
KEYS = ["이탈 기록 비율", "운행시간당 이탈 구간", "30분 초과", "하한 쪽 비율", "5%", "95%", "결측"]


def real_ranges(raw):
    rd = raw.rename(columns={"dur_s": "dur", "t_s": "el", "label1": "u1", "T1": "t1", "lower1": "lo1", "upper1": "hi1",
                             "label2": "u2", "T2": "t2", "lower2": "lo2", "upper2": "hi2"})[rz.COLS]
    ids = np.sort(rd.trip.unique()); n = len(ids); c6, c8 = ids[int(n * .6)], ids[int(n * .8)]
    parts = {"학습": ids[ids < c6], "검증": ids[(ids >= c6) & (ids < c8)], "평가": ids[ids >= c8]}
    rng = {k: pd.DataFrame({p: rz.wemeet_table(rd, v)[k] for p, v in parts.items()}).loc[KEYS] for k in ("chilled", "frozen")}
    FR = rz.run_features(rz.long(rd))
    return rng, FR[(FR.trip >= c6) & (FR.trip < c8)]


def score(out, rng, va, seeds=3):
    sy = rz.wemeet_table(rz.read(os.path.join(out, "synthetic_trips.csv")))
    miss = []
    for k in ("chilled", "frozen"):
        for m in KEYS:
            lo, hi = rng[k].loc[m].min(), rng[k].loc[m].max()
            if not (lo - 1e-9 <= sy[k][m] <= hi + 1e-9):
                miss.append(f"{'냉장' if k == 'chilled' else '냉동'} {m} {sy[k][m]:.3f}({lo:.3f}~{hi:.3f})")
    T = pd.read_csv(os.path.join(out, "trips.csv"))
    FS = rz.run_features(rz.long(rz.read(os.path.join(out, "synthetic_trips.csv"))))
    FS["group"] = "b" + FS.trip.map(T.set_index("trip").bg_trip).astype(str)
    a = [rz.c2st(va, FS, seed=s)[0] for s in range(seeds)]
    E = pd.read_csv(os.path.join(out, "events.csv"))
    cnt = E.type.value_counts()
    ev = {t: int(cnt.get(t, 0)) for t in ["failure", "degradation", "unit_off_stop", "idle_stop", "sensor_drift", "tamper_unit_off"]}
    na = E[E.needs_action.astype(bool) & E.scored.astype(bool)]
    return dict(auc_val=round(float(np.mean(a)), 3), auc_sd=round(float(np.std(a, ddof=1)), 3), in_range=f"{2 * len(KEYS) - len(miss)}/{2 * len(KEYS)}",
                out_of_range="; ".join(miss), events=ev, needs_action_scored=int(len(na)))


def main(argv=None):
    from 이도겸.sealguard import require_open; require_open("synth/scenarios.py")   # 사전 등록 변경 25
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--weather", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    raw, L, R = pickle.load(open(a.cache, "rb")); W = pd.read_pickle(a.weather)
    rng, va = real_ranges(raw)
    only = set(x for x in a.only.split(",") if x)
    rows, done_base = [], None
    for name, key, levels, base, grade in GRID:
        if only and key not in only:
            continue
        for lv in levels:
            is_base = (lv == base)
            tag = "base" if is_base else f"{key}={lv if not isinstance(lv, tuple) else '-'.join(map(str, lv))}"
            out = os.path.join(a.out, tag)
            if is_base and done_base:
                r = done_base
            else:
                ov = {key: list(lv) if isinstance(lv, tuple) else lv}
                run(a.n, 0, MODE, "first", "openmeteo", out, L, R, W, rate_override=({} if is_base else ov) or None, policy="v2.7")
                r = score(out, rng, va)
                if is_base:
                    done_base = r
            rows.append(dict(가정=name, 키=key, 단계=str(lv), 기준=("○" if is_base else ""), 근거=grade, **r))
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "scenarios.csv"), index=False, encoding="utf-8-sig")
    print(D.drop(columns=["근거", "events"]).to_string(index=False))


if __name__ == "__main__":
    main()
