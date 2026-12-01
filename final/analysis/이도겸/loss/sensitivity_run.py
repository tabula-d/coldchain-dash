"""손실 모델 민감도(토네이도·몬테카를로), 실데이터 평가 구간. 실행: SYNTH_WORK=<작업 폴더> python 이도겸/loss/sensitivity_run.py"""
import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
from 이도겸.sealguard import require_open; require_open("loss/sensitivity_run.py")   # 사전 등록 변경 25
import pickle, numpy as np, pandas as pd, sys, json; sys.path.insert(0, ".")
from 이도겸.loss.evidence_model import run_real, CARGO_VALUE_WON
import os
S = os.environ.get("SYNTH_WORK", ".")
raw, L, R = pickle.load(open(os.path.join(S, "out", "real_raw_L_runs.pkl"), "rb"))
ids = np.sort(L.vid.unique()); c8 = ids[int(len(ids) * .8)]; Le = L[L.vid >= c8]
cols = ["A_검수반품", "B_안전폐기", "C_해동", "D_동결피해", "E_유통기한단축", "합계"]
base = {}
for school in (False, True):
    D = run_real(Le, school=school)
    base[school] = D
    print("검수형" if school else "일반", (D[cols].mean() * 100).round(3).to_dict(), "상위1%", round(D.합계.quantile(.99) * 100, 2), flush=True)
# 하나씩 흔들기(토네이도): 각 가정의 낮음·높음
ranges = {"tau_scale": (0.5, 2.0), "inner_mult": (2.3, 10.0), "position_offset": (-1.5, 3.0), "T0_chilled": (1.0, 5.0),
          "freeze_frac": (0.1, 0.6), "q10_leafy": (2.5, 3.0), "q10_poultry": (3.0, 4.7), "thaw_c": (-3.0, -1.0),
          "include_end": (False, True)}           # 마지막 30분 인계 포함 여부(운행 종료 처리 구간)
rows = []
for school in (False, True):
    b = base[school].합계.mean()
    for k, (lo, hi) in ranges.items():
        v = [run_real(Le, school=school, p={k: x}).합계.mean() for x in (lo, hi)]
        rows.append(dict(시나리오="검수형" if school else "일반", 가정=k, 낮음값=lo, 높음값=hi, 결과_낮음=v[0] * 100, 결과_높음=v[1] * 100, 기준=b * 100))
        print(rows[-1], flush=True)
T = pd.DataFrame(rows); T["폭"] = (T.결과_높음 - T.결과_낮음).abs()
T.sort_values(["시나리오", "폭"], ascending=[True, False]).to_csv(os.path.join("이도겸", "data", "loss", "손실_토네이도_민감도.csv"), index=False, encoding="utf-8-sig")
# 몬테카를로(가정 동시 무작위) 40회
rng = np.random.default_rng(0); mc = []
for i in range(40):
    p = {k: (bool(rng.random() < 0.5) if k == "include_end" else float(rng.uniform(lo, hi))) for k, (lo, hi) in ranges.items()}
    for school in (False, True):
        D = run_real(Le, school=school, p=p); mc.append(dict(i=i, school=school, 평균=D.합계.mean() * 100, 상위1=D.합계.quantile(.99) * 100))
M = pd.DataFrame(mc); M.to_csv(os.path.join("이도겸", "data", "loss", "손실_몬테카를로.csv"), index=False, encoding="utf-8-sig")
print(M.groupby("school")[["평균", "상위1"]].quantile([.05, .5, .95]).round(3).to_string())
