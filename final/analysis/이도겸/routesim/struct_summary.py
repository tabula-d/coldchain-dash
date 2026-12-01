"""배송 구조 흔들기 요약 (2026-11-30, 사전 등록 변경 8-2, 탐색).
정차 수·정차 시간 0.5·1.5배 변형마다: 정책 비교(P4b 대 P4a, P3 대 P1, P1R 대 P1의 ℃·분 감소 %, T1~T3)와 GRU 추천기(새 시나리오 13000~, P1·항상 P3 대비).
실행: python -m 이도겸.routesim.struct_summary → out/routesim/struct_요약.csv
"""
import glob
import json
import os
import re
import sys

import pandas as pd

from 이도겸.routesim.vehicles import OUT


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for f in glob.glob(os.path.join(OUT, "compare_T*_12000_struct_*.csv")):
        m = re.search(r"compare_(T\d)_12000_struct_(\w+?)_(\d)_(\d)\.csv", os.path.basename(f))
        if not m:
            continue
        t, knob, a, b = m.groups(); var = f"{knob} {a}.{b}배"
        g = pd.read_csv(f)
        W = g.pivot_table(index="scen", columns="policy", values="cmin", aggfunc="sum").dropna()
        for x, y in (("P4b", "P4a"), ("P3", "P1"), ("P1R", "P1")):
            if x in W and y in W:
                rows.append(dict(변형=var, 범위=t, 비교=f"{x} 대 {y}", 감소율=round(100 * (1 - W[x].sum() / W[y].sum()), 1), 시나리오=len(W)))
    for f in glob.glob(os.path.join(OUT, "surr", "추천기_struct_*.json")):
        var = os.path.basename(f).replace("추천기_struct_", "").replace(".json", "")
        model = "합본" if var.endswith("_all") else "원래"
        var = var[:-4] if var.endswith("_all") else var
        knob, a, b = var.rsplit("_", 2); var = f"{knob} {a}.{b}배 · {model} 모델"
        j = json.load(open(f, encoding="utf-8"))
        for scope, v in j.items():
            rows.append(dict(변형=var, 범위=scope, 비교="GRU추천 대 P1", 감소율=v["GRU선택_P1대비감소"][0], 하=v["GRU선택_P1대비감소"][1], 상=v["GRU선택_P1대비감소"][2], 시나리오=v["시나리오"]))
            rows.append(dict(변형=var, 범위=scope, 비교="GRU추천 대 항상P3", 감소율=v["GRU선택_대_항상P3"][0], 하=v["GRU선택_대_항상P3"][1], 상=v["GRU선택_대_항상P3"][2], 시나리오=v["시나리오"]))
    S = pd.DataFrame(rows).sort_values(["비교", "범위", "변형"])
    S.to_csv(os.path.join(OUT, "struct_요약.csv"), index=False, encoding="utf-8-sig")
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
