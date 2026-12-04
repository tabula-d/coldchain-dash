"""H3~H5(H3c·H5c 포함) 전제 판정 — 처음 규칙(1절 H3 전제: 설계 6절 패턴 1·2·5 통과). 변경 18의 좁힘은 변경 19로 되돌림(패턴 7은 보고만).
지금 규칙: 전제 = 패턴 1(P1_slope, 냉장·냉동) + 패턴 2(긴·짧은 이탈 수, 냉장·냉동) + 패턴 5(P5_early_ratio, 냉장). 패턴 7(P7_freeze03)은 보고만.
  패턴마다 통과 기준은 판정 구간 95% 구간 안 또는 ±30%. 전제 행이 하나라도 없거나 미통과면 전제 미충족. 판정구간이 '봉인'이 아니면 holm.py 가 쓰지 않는다.
(옛 규칙, 변경 18 — 되돌림: 패턴 1 + 패턴 2 중 긴 이탈 + 패턴 5 + 패턴 7.)
실행: python -m 이도겸.routesim.premise [--csv out/routesim/patterns_sealed.csv] → 같은 폴더 전제_판정<꼬리>.json
"""
import argparse
import json
import os
import sys

import pandas as pd

from 이도겸.routesim.vehicles import OUT

PREMISE = [("chilled", "P1_slope"), ("frozen", "P1_slope"), ("chilled", "P2_long_100h"), ("frozen", "P2_long_100h"),
           ("chilled", "P2_short_100h"), ("frozen", "P2_short_100h"), ("chilled", "P5_early_ratio")]     # 변경 19: 처음 규칙(패턴 1·2·5)
SEALED_CSV = os.path.join(OUT, "patterns_sealed.csv")


def judge(csv=SEALED_CSV):
    """→ dict(통과, 판정구간, 행) 또는 None(파일 없음)."""
    if not os.path.exists(csv):
        return None
    P = pd.read_csv(csv, encoding="utf-8-sig").set_index(["칸", "패턴"])
    rows = []
    for k in PREMISE:
        if k in P.index:
            r = P.loc[k]
            rows.append(dict(칸=k[0], 패턴=k[1], 시뮬레이터=float(r.시뮬레이터), 실데이터=float(r.실데이터_판정), 통과=bool(r.통과)))
        else:
            rows.append(dict(칸=k[0], 패턴=k[1], 시뮬레이터=None, 실데이터=None, 통과=False))
    judge_part = str(P["판정구간"].iloc[0]) if "판정구간" in P else None
    빠진 = [dict(칸=c, 패턴=p, 통과=bool(P.loc[(c, p)].통과)) for c, p in P.index if (c, p) not in PREMISE]
    return dict(통과=all(r["통과"] for r in rows), 판정구간=judge_part, 전제=rows, 전제밖=빠진, 파일=os.path.basename(csv))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", default=SEALED_CSV); a = ap.parse_args()
    r = judge(a.csv)
    if r is None:
        raise SystemExit(f"패턴 파일 없음: {a.csv}")
    tail = os.path.splitext(os.path.basename(a.csv))[0].replace("patterns", "")
    json.dump(r, open(os.path.join(os.path.dirname(a.csv), f"전제_판정{tail}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
