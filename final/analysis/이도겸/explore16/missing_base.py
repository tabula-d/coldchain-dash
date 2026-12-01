"""E5 보조: 실데이터 검증 구간(운행번호 60~80%)의 원래 결측률과 B 문턱(보고 문장 연동용, 2026-12-01).

봉인 구간은 읽지 않는다(split_ids 의 '검증'만). 결측 = missing·sensor_err 표시 또는 온도 값 없음.
실행: python -m 이도겸.explore16.missing_base → out/explore16/missing_base.json
"""
import json
import os
import sys

import numpy as np

from 이도겸.alarm import data as D
from 이도겸.alarm import run as AR


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw, L, R = D.load()
    sp = D.split_ids(raw, L); ids = sp["검증"]
    X = L[L.vid.isin(ids)]
    miss = X.missing.astype(bool) | X.sensor_err.astype(bool) | ~np.isfinite(X["T"].to_numpy(float))
    P = json.load(open(AR.PARAMS, encoding="utf-8"))
    res = dict(검증_기록수=int(len(X)), 검증_운행수=int(X.vid.nunique()), 원래_결측률=float(miss.mean()),
               운행_0_80=int(len(sp["학습"]) + len(sp["검증"])),
               B_문턱_분={k: int(np.ceil(v - 1e-9)) for k, v in P["thrB_all"].items()})
    json.dump(res, open(os.path.join(D.ROOT, "out", "explore16", "missing_base.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(res)


if __name__ == "__main__":
    main()
