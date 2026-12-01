import sys as _sys, os as _os; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
from 이도겸.sealguard import require_open; require_open("loss/ledger_run.py")   # 사전 등록 변경 25
import pickle, numpy as np, pandas as pd, sys; sys.path.insert(0, ".")
from 이도겸.loss.evidence_model import run_real, CARGO_VALUE_WON
import os
S = os.environ.get("SYNTH_WORK", ".")   # real_raw_L_runs.pkl 이 S/out/ 아래
OUT = r"이도겸\data\loss"
raw, L, R = pickle.load(open(S + r"\out\real_raw_L_runs.pkl", "rb"))
ids = np.sort(L.vid.unique()); n = len(ids)
parts = {"학습": ids[: int(n * .6)], "검증": ids[int(n * .6): int(n * .8)], "평가": ids[int(n * .8):]}
PAY = {"A_검수반품": "공급사(화주)", "B_안전폐기": "수령처", "C_해동": "운송인(클레임)", "D_동결피해": "운송인(클레임)", "E_유통기한단축": "수령처(숨은 손실)"}
paths = list(PAY)
lo, hi = CARGO_VALUE_WON; mid = (lo + hi) / 2
summary = []
for school in (False, True):
    sc = "검수형(급식 기준)" if school else "일반(검수 없음)"
    for pn, v in parts.items():
        D = run_real(L[L.vid.isin(v)], school=school)
        D = D.merge(R[["vid", "ch", "cls", "chronic_type"]], on=["vid", "ch"], how="left")
        D["유형"] = np.where(D.cls == "chronic", "상시:" + D.chronic_type.astype(str), D.cls)
        if pn == "평가":
            D.to_csv(OUT + rf"\칸운행별_손실_{'검수형' if school else '일반'}_평가구간.csv", index=False, encoding="utf-8-sig")
        trip = D.groupby("vid").합계.mean()                     # 운행 단위: 두 칸 차량은 칸 몫을 같게 보고 평균(칸별 화물 몫 자료 없음)
        row = dict(시나리오=sc, 구간=pn, 칸운행=len(D), 운행=len(trip), 운행_손실률_평균=trip.mean() * 100, 운행_중앙=trip.median() * 100,
                   운행_상위5=trip.quantile(.95) * 100, 운행_상위1=trip.quantile(.99) * 100, 운행당_원_중간=trip.mean() * mid,
                   손실률_평균=D.합계.mean() * 100, 손실률_중앙=D.합계.median() * 100,
                   상위5=D.합계.quantile(.95) * 100, 상위1=D.합계.quantile(.99) * 100, 반품_착지비율=D.반품_착지비율.mean())
        for pth in paths:
            row[pth] = D[pth].mean() * 100
        summary.append(row)
        if pn == "평가":
            # 입장별 장부(화물 가치 대비 %와 운행당 원)
            led = pd.DataFrame({"경로": paths, "부담": [PAY[p] for p in paths], "손실률_%": [D[p].mean() * 100 for p in paths]})
            led["운행당_원_중간"] = (led["손실률_%"] / 100 * mid).round(0)
            by = led.groupby("부담")[["손실률_%", "운행당_원_중간"]].sum().round(4)
            print(f"\n[{sc} · 평가 구간] 입장별 장부"); print(by.to_string())
            if school:
                print("  배송지 중 반품 비율", round(D.반품_착지비율.mean(), 3), "→ 재배송 1회 5만~24만 원(용달 시세) × 운행당 배송지 수(가정 5~15)")
            seg = {sg: sum(D[f"구간|{p}|{sg}"].mean() for p in paths) for sg in ("출발 30분", "운송 중", "도착 30분")}
            tot = sum(seg.values())
            hrs = {"출발 30분": 0.5, "도착 30분": 0.5, "운송 중": max(D.hours.mean() - 1.0, 0.1)}
            print("  손실이 생긴 구간 몫:", {k: round(v / tot, 3) for k, v in seg.items()}, " 시간당 손실 밀도(배):", {k: round((v / tot) / hrs[k] * D.hours.mean(), 2) for k, v in seg.items()})
            pd.DataFrame([dict(경로=p, 구간=sg, 손실률_pct=D[f"구간|{p}|{sg}"].mean() * 100) for p in paths for sg in ("출발 30분", "운송 중", "도착 30분")]).to_csv(
                OUT + rf"\손실_구간별_{'검수형' if school else '일반'}_평가구간.csv", index=False, encoding="utf-8-sig")
            g = D.groupby("유형").agg(칸운행=("합계", "size"), 평균_pct=("합계", "mean"), 합=("합계", "sum")); g["손실_몫"] = g.합 / g.합.sum(); g["평균_pct"] *= 100
            print("  실데이터 채널 유형별:"); print(g[["칸운행", "평균_pct", "손실_몫"]].round(3).to_string())
S_ = pd.DataFrame(summary); S_.round(4).to_csv(OUT + r"\손실_요약_구간별.csv", index=False, encoding="utf-8-sig")
print(); print(S_.round(3).to_string(index=False))
