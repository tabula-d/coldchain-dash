"""적재·배송 순서 정책을 급식형 칸 조건에서 (2026-11-30, 손실 README '검수형을 v4 급식 가정과 맞춤'의 후속).

정책 정의는 loss/policy_run.py 와 같다(① 현행 ② 민감 품목 먼저 ③ 민감 품목 안쪽 ④ ②+③, 검수형 민감 품목 = 적색육·가금·냉장 수산;
일반 ⑤ 엽채 냉각기 앞 피하기 +1·+2℃). 상자 반응 속도 1·0.5·2배.
칸: 실데이터 학습·검증 구간(0~80%, 봉인 구간 안 씀) 냉장 칸 운행을 '급식형 칸'(중앙 0℃ 초과 ~ calib_t2pool 묶음 최대 3.9℃)과 '그 밖'으로 나눈다.
  검수형 = 급식형 칸(v4 가정) · 냉장 칸 전체(조건부 상한, 비교용) / 일반 = 그 밖 칸(v4에서 일반 거래처 차량) · 냉장 칸 전체.
실행: python -m 이도겸.loss.school_policy → 이도겸/data/loss/정책_비교_급식형칸_0-80.csv
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.loss.evidence_model import CARGO_VALUE_WON, ITEMS, channel_loss
from 이도겸.routesim.vehicles import OUT as ROUT, ROOT, split_ids


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    raw, L, R = pickle.load(open(os.path.join(ROOT, "out", "real_raw_L_runs.pkl"), "rb"))
    tr, va, se = split_ids(L.vid.unique()); keep = set(np.concatenate([tr, va]))       # 봉인 구간 제외
    cap = json.load(open(os.path.join(ROUT, "calib_t2pool.json"), encoding="utf-8"))["묶음_설정_최대"]
    Rc = R[R.vid.isin(keep) & (R.kind == "chilled")].set_index(["vid", "ch"]).T_med
    Le = L[L.vid.isin(keep) & ~L.missing.astype(bool)]
    G = {"급식형": [], "그 밖": []}
    for (v, ch), g in Le.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False):
        if (v, ch) not in Rc.index:
            continue
        tm = Rc.loc[(v, ch)]
        G["급식형" if 0 < tm <= cap else "그 밖"].append((g.t_min.values, g["T"].values, g.kind.iat[0]))
    G["냉장 칸 전체"] = G["급식형"] + G["그 밖"]
    sens = {True: ["적색육(진공)", "가금육", "수산(냉장)"], False: ["엽채류", "조리식품·유제품"]}
    POL = {"① 현행(무작위)": {}, "② 민감 품목 먼저 배송": {"early": 1}, "③ 민감 품목 안쪽 적재": {"inner": 1}, "④ ②+③": {"early": 1, "inner": 1},
           "⑤ 엽채류 냉각기 앞 피하기(+1℃)": {"leafy": 1.0}, "⑤′ 엽채류 냉각기 앞 피하기(+2℃)": {"leafy": 2.0}}
    plan = [(True, "급식형"), (True, "냉장 칸 전체"), (False, "그 밖"), (False, "냉장 칸 전체")]
    res = []
    for school, grp in plan:
        chans = G[grp]; S = sens[school]; others = [i for i in ITEMS if i not in S]
        for name, spec in POL.items():
            if school and "leafy" in spec:                 # 감사 A-32: 늘 거짓이던 뒤 조건을 지움(결과 같음)
                continue
            pol = {}
            if "early" in spec:
                pol["early"] = set(S)
            if "inner" in spec:
                pol["pos_weight"] = {**{i: (0.0, 1.0) for i in S}, **{i: (1.0, 0.0) for i in others}}
            if "leafy" in spec:
                pol["leafy_off_evap"] = spec["leafy"]
            for tau in (1.0, 0.5, 2.0):
                v = [channel_loss(t, T, k, school, {"policy": pol, "tau_scale": tau}) for t, T, k in chans]
                v = [x for x in v if x is not None]
                res.append(dict(시나리오="검수형(급식 기준)" if school else "일반(검수 없음)", 칸=grp, 칸운행=len(v), 정책=name, 상자반응_배수=tau,
                                손실률_pct=100 * np.mean([x["합계"] for x in v]), 반품_착지비율=float(np.mean([x["반품_착지비율"] for x in v]))))
            print(res[-3]["시나리오"], grp, name, round(res[-3]["손실률_pct"], 3), flush=True)
    D = pd.DataFrame(res)
    base = D[D.정책 == "① 현행(무작위)"].set_index(["시나리오", "칸", "상자반응_배수"]).손실률_pct
    D["현행 대비 변화_pct"] = [(r.손실률_pct / base[(r.시나리오, r.칸, r.상자반응_배수)] - 1) * 100 for r in D.itertuples()]
    D["운행당_절감_원"] = [(base[(r.시나리오, r.칸, r.상자반응_배수)] - r.손실률_pct) / 100 * np.mean(CARGO_VALUE_WON) for r in D.itertuples()]
    D.round(4).to_csv(os.path.join(ROOT, "이도겸", "data", "loss", "정책_비교_급식형칸_0-80.csv"), index=False, encoding="utf-8-sig")
    T = D[D.상자반응_배수 == 1.0][["시나리오", "칸", "정책", "손실률_pct", "현행 대비 변화_pct", "운행당_절감_원", "반품_착지비율"]]
    rng = D.groupby(["시나리오", "칸", "정책"])["현행 대비 변화_pct"].agg(["min", "max"]).round(1)
    print(T.round(3).to_string(index=False)); print(rng.to_string())


if __name__ == "__main__":
    main()
