"""사실감 재측정 — 생성에 쓰지 않은 실데이터와 비교 (2026-11-28, 2차 엄밀성 점검).

이전 방식(realism.c2st로 가상 대 '학습 구간' 실데이터)은 누출이 있었다:
  - 가상 운행의 배경이 바로 그 학습 구간 실운행이다. 실운행 X는 묶음 'r'+X, 배경이 X인 가상 운행은 'b'+X라
    거의 같은 운행이 반대 라벨로 학습 겹과 시험 겹에 갈라졌다 → AUC가 0.5 쪽으로 낮게 나왔다(0.51 대 바로 묶으면 0.65).
그래서 기준을 바꾼다.
  - **보정(튜닝) 기준 = 검증 구간**(운행번호 순 60~80%), **보고 기준 = 평가 구간**(뒤 20%). 둘 다 배경으로 쓰지 않는 실데이터.
  - 분류기 시드 5개의 평균 ± 표준편차로 낸다(시드만 바꿔도 ±0.02 흔들린다 → 소수 셋째 자리 차이는 해석하지 않는다).
  - 참고 줄: 실데이터끼리(학습 대 검증), 배경으로 고른 실운행 그대로 대 검증(배경 선택만의 효과).
실행: python -m 이도겸.synth.realism_heldout --cache <real_raw_L_runs.pkl> --synth <가상 폴더> [--out <json>]
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from 이도겸.synth import realism as rz


def splits(raw):
    rd = raw.rename(columns={"dur_s": "dur", "t_s": "el", "label1": "u1", "T1": "t1", "lower1": "lo1", "upper1": "hi1",
                             "label2": "u2", "T2": "t2", "lower2": "lo2", "upper2": "hi2"})[rz.COLS]
    FR = rz.run_features(rz.long(rd)); ids = np.sort(rd.trip.unique()); n = len(ids)
    c6, c8 = ids[int(n * .6)], ids[int(n * .8)]
    return FR[FR.trip < c6], FR[(FR.trip >= c6) & (FR.trip < c8)], FR[FR.trip >= c8]


def auc(A, B, seeds=5):
    a = [rz.c2st(A, B, seed=s)[0] for s in range(seeds)]
    return dict(mean=round(float(np.mean(a)), 3), sd=round(float(np.std(a, ddof=1)), 3))


def report(raw, synth_dir, seeds=5, refs=True):
    tr, va, ev = splits(raw)
    T = pd.read_csv(f"{synth_dir}/trips.csv")
    FS = rz.run_features(rz.long(rz.read(f"{synth_dir}/synthetic_trips.csv")))
    FS["group"] = "b" + FS.trip.map(T.set_index("trip").bg_trip).astype(str)
    out = {"가상 대 검증(보정 기준)": auc(va, FS, seeds), "가상 대 평가(보고 기준)": auc(ev, FS, seeds)}
    if refs:
        out["참고: 실데이터 학습 대 검증"] = auc(tr, va, seeds)
        out["참고: 배경으로 고른 실운행 그대로 대 검증"] = auc(va, tr[tr.trip.isin(set(T.bg_trip))], seeds)
    _, imp = rz.c2st(va, FS, seed=0)
    out["가상 대 검증 특징 중요도 상위"] = imp.head(6).round(4).to_dict()
    return out


def main(argv=None):
    from 이도겸.sealguard import require_open; require_open("synth/realism_heldout.py")   # 사전 등록 변경 25
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--synth", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--no-refs", action="store_true")
    a = ap.parse_args(argv)
    raw, _L, _R = pickle.load(open(a.cache, "rb"))
    out = report(raw, a.synth, a.seeds, not a.no_refs)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
