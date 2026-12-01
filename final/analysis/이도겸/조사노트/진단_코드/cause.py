"""Where does the gap come from: background selection vs injection?"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from compare import c2st, F, MODEL_X, q
REPO = Path(r"C:\Users\works\workspace\projects\school\wemeet-mobility\wemeet-algo")

T = pd.read_csv(REPO / "이도겸/data/v1.1/real-rate/trips.csv", encoding="utf-8-sig")
bg = T.bg_trip.value_counts()
print(f"\n배경 운행 종류 {bg.size}개 → 가상 {len(T)}개; 재사용 횟수 분포: " + str(bg.describe()[['mean','50%','max']].round(1).to_dict()))
R = F[F.src == "real"]
B = R[R.trip.isin(bg.index)]
print(f"배경 채널운행 {len(B)} (냉장 {sum(B.kind=='chilled')}, 냉동 {sum(B.kind=='frozen')})")
c2st(R, B, "실데이터 전체 vs 배경(깨끗한 운행) 자체")
c2st(B, F[F.src == "real-rate"], "배경 vs 가상 real-rate (주입 효과)")

for kind in ("chilled", "frozen"):
    print(f"\n--- {kind}: real-all | background | synth (p10 med p90 | mean sd)")
    S = F[(F.src == "real-rate") & (F.kind == kind)]
    for c in ["first", "mean", "std", "iqr", "d_ac1", "t_ac1", "d_p99", "out_frac", "dur_h"]:
        print(f"{c:9s} {q(R[R.kind==kind][c])}  ||  {q(B[B.kind==kind][c])}  ||  {q(S[c])}")

# events: label check
E = pd.read_csv(REPO / "이도겸/data/v1.1/real-rate/events.csv", encoding="utf-8-sig")
E["dur"] = E.end_min - E.onset_min
print("\n--- 사건 라벨 점검 (real-rate) ---")
g = E.groupby("type").agg(n=("type", "size"), caused_out=("caused_out", "mean"),
                          max_exc_med=("max_excess_c", "median"), dur_med=("dur", "median"),
                          should_alert=("should_alert", "mean"))
print(g.round(2).to_string())
# invisible events: should alert but never out and max_excess < -2 (well inside range)
inv = E[E.should_alert == True]
print(f"\n알림 필요 사건 {len(inv)}개 중 범위 밖으로 안 나감 {(~inv.caused_out.astype(bool)).mean():.1%}, "
      f"최대 폭이 한계보다 2℃ 이상 안쪽 {(inv.max_excess_c < -2).mean():.1%}")
# overlap within the same channel
E = E.sort_values(["trip", "ch", "onset_min"])
E["prev_end"] = E.groupby(["trip", "ch"]).end_min.shift()
ov = (E.onset_min < E.prev_end)
print(f"같은 채널 안에서 앞 사건과 겹치는 사건 {ov.mean():.1%}  (유형별 상위) " +
      E[ov].type.value_counts().head(5).to_dict().__str__())
