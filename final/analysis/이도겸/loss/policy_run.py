"""적재·배송 순서 정책 비교 — 위밋 실데이터 온도 기록 위에서(근거 기반 손실 모델). 실행: SYNTH_WORK=<작업 폴더> python 이도겸/loss/policy_run.py"""
import os, sys, pickle
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from 이도겸.loss.evidence_model import ITEMS, channel_loss, item_outcome, _prep_series, CARGO_VALUE_WON

S = os.environ.get("SYNTH_WORK", ".")
OUT = os.path.join("이도겸", "data", "loss")
raw, L, R = pickle.load(open(os.path.join(S, "out", "real_raw_L_runs.pkl"), "rb"))
ids = np.sort(L.vid.unique()); Le = L[(L.vid >= ids[int(len(ids) * .8)]) & ~L.missing.astype(bool)]
chans = [(g.t_min.values, g["T"].values, g.kind.iat[0]) for _, g in Le.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False)]

def mean_loss(school, p):
    v = [channel_loss(t, T, k, school, p) for t, T, k in chans]
    v = [x for x in v if x is not None]
    return float(np.mean([x["합계"] for x in v])), float(np.mean([x.get("A_검수반품", 0) for x in v])), float(np.mean([x["반품_착지비율"] for x in v]))

# 1) 품목별 민감도: 그 품목만 실었을 때의 손실(같은 칸 종류 운행)
rows = []
for it, v in ITEMS.items():
    for school in (False, True):
        acc = []
        for t, T, k in chans:
            grid, Ta = _prep_series(t, T)
            if grid is None:
                continue
            med = np.nanmedian(Ta); zone = "frozen" if med <= -5 else "chilled"
            if zone != v[0]:
                continue
            o, _, _ = item_outcome(grid, Ta, it, school, {})
            acc.append(sum(o.values()))
        rows.append(dict(품목=it, 시나리오="검수형" if school else "일반", 손실률_pct=np.mean(acc) * 100, 칸운행=len(acc)))
P = pd.DataFrame(rows).pivot_table(index="품목", columns="시나리오", values="손실률_pct").round(3)
print("[품목별 손실률 %(그 품목만 실었을 때)]"); print(P.to_string()); P.to_csv(os.path.join(OUT, "정책_품목민감도.csv"), encoding="utf-8-sig")

# 2) 정책
sens_school = [i for i in ("적색육(진공)", "가금육", "수산(냉장)") if i in ITEMS]          # 급식 기준 5℃ 품목
sens_general = ["엽채류", "조리식품·유제품"]                                                  # 일반: 동결 피해·안전 4시간 규칙 품목
POL = {
    "① 현행(무작위)": {},
    "② 민감 품목 먼저 배송": {"early": None},
    "③ 민감 품목 안쪽 적재": {"inner": None},
    "④ ②+③": {"early": None, "inner": None},
    "⑤ 엽채류 냉각기 앞 피하기(+1℃)": {"leafy_off_evap": 1.0},
    "⑤′ 엽채류 냉각기 앞 피하기(+2℃)": {"leafy_off_evap": 2.0},
}
res = []
for school, sens in ((False, sens_general), (True, sens_school)):
    others = [i for i in ITEMS if i not in sens]
    for name, spec in POL.items():
        pol = {}
        if "early" in spec:
            pol["early"] = set(sens)
        if "inner" in spec:
            pol["pos_weight"] = {**{i: (0.0, 1.0) for i in sens}, **{i: (1.0, 0.0) for i in others}}
        if "leafy_off_evap" in spec:
            pol["leafy_off_evap"] = spec["leafy_off_evap"]
        for tau in (1.0, 0.5, 2.0):
            m, a, rj = mean_loss(school, {"policy": pol, "tau_scale": tau})
            res.append(dict(시나리오="검수형(급식 기준)" if school else "일반(검수 없음)", 정책=name, 상자반응_배수=tau, 손실률_pct=m * 100, 반품_pct=a * 100, 반품_착지비율=rj))
        print(res[-3]["시나리오"], name, round(res[-3]["손실률_pct"], 3), flush=True)
D = pd.DataFrame(res)
base = D[D.정책 == "① 현행(무작위)"].set_index(["시나리오", "상자반응_배수"]).손실률_pct
D["현행 대비 변화_pct"] = [(r.손실률_pct / base[(r.시나리오, r.상자반응_배수)] - 1) * 100 for r in D.itertuples()]
D["운행당_절감_원"] = [(base[(r.시나리오, r.상자반응_배수)] - r.손실률_pct) / 100 * np.mean(CARGO_VALUE_WON) for r in D.itertuples()]
D.round(4).to_csv(os.path.join(OUT, "정책_비교.csv"), index=False, encoding="utf-8-sig")
print(D[D.상자반응_배수 == 1.0][["시나리오", "정책", "손실률_pct", "현행 대비 변화_pct", "운행당_절감_원", "반품_착지비율"]].round(3).to_string(index=False))
print("상자 반응 배수 0.5~2.0에서 변화 범위:"); print(D.groupby(["시나리오", "정책"])["현행 대비 변화_pct"].agg(["min", "max"]).round(1).to_string())
