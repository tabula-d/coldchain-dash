"""D3 실데이터 냉각 여유 분포와 긴 이탈과의 관계 (2026-11-29).

실행: .venv\\Scripts\\python.exe -m 이도겸.margin.margin_real   (PYTHONPATH=. 저장소 뿌리에서)
      --sealed 를 주면 봉인 구간을 열지 않고 멈춘다.

1. 채널 운행마다 켜짐 비율(duty)을 톱니 추정기로 잰다(예냉 20분 제외). 냉각 여유 = 1 − duty
   = 관측 외기(날짜가 없어 모름, 8~11월)에서 남는 능력 몫.
2. 더운 외기로 옮김: 부하 ∝ (외기 − 칸 온도), 능력은 외기 1℃당 1.5% 감소(물리 모델). 기준 외기 18℃(생성기 가정)에서
   +5·+10·+15℃ 일 때 duty ≥ 1 이면 '설정 유지 불가'. 기준 외기를 14·22℃로 흔들어 본다.
3. 긴 이탈(1안 정의, 이도겸/risk/long_exc.py): 냉장 30·냉동 60분 이상, 예냉 안 사건 제외.
   ① 같은 운행 전체 ② 앞 절반으로 잰 여유 → 뒤 절반에서 시작한 긴 이탈(출발 전 점검 대리 시험).
   차량 번호가 없어 '같은 차의 다음 운행'으로는 못 본다(한계).
출력: 이도겸/data/margin/채널별_냉각여유.csv, 냉각여유_분포.csv, 외기상승_통제상실.csv, 여유별_긴이탈.csv
"""
import os
import sys

import numpy as np
import pandas as pd

from 이도겸.margin import common as cm
from 이도겸.risk import long_exc as le

LOW = 0.2                      # 낮은 여유: duty > 0.8 (외기 +5℃만 돼도 냉장은 duty×1.4 → 1 넘음)
DELTAS = (5, 10, 15)


def long_exc_table(L, ids, split_min):
    """채널 운행별 긴 이탈 수(전체, 뒤 절반에서 시작), 관측 시간."""
    X = L[L.vid.isin(ids)][["vid", "ch", "t_min", "T", "lower", "upper"]].rename(columns={"vid": "trip"})
    E, G = le.build(X)
    h = G[G.obs].groupby(["trip", "ch"]).size().rename("obs_min")
    E = E[~E.precool]
    sp = split_min.reindex(pd.MultiIndex.from_arrays([E.trip, E.ch])).to_numpy()
    E = E.assign(late=E.start_m >= sp)
    agg = E.groupby(["trip", "ch"]).agg(n_long=("long", "sum"), n_long_late=("long", lambda s: int((s & E.loc[s.index, "late"]).sum())))
    t = pd.concat([h, agg], axis=1).fillna(0)
    return t


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cm.sealed_guard(argv)
    os.makedirs(cm.OUT, exist_ok=True)
    L, runs = cm.load_real()
    sp = cm.split_ids(L)
    dev = sp["train"] | sp["val"]
    C = cm.channel_cycles(L, runs, dev)
    C["part"] = np.where(C.trip.isin(sp["train"]), "train", "val")
    C["margin"] = 1 - C.duty
    C["margin_h1"] = 1 - C.duty_h1
    for d in DELTAS:
        C[f"duty_p{d}"] = cm.duty_at(C.duty, C.T_med, cm.TA0 + d)
    LX = long_exc_table(L, dev, C.set_index(["trip", "ch"]).split_min)
    C = C.merge(LX, left_on=["trip", "ch"], right_index=True, how="left")
    C[["obs_min", "n_long", "n_long_late"]] = C[["obs_min", "n_long", "n_long_late"]].fillna(0)
    C.to_csv(os.path.join(cm.OUT, "채널별_냉각여유.csv"), index=False, encoding="utf-8-sig")

    amb = cm.seoul_ambient()
    ok = C.cls.isin(["clean", "episodic"])          # 상시 이탈(설정 문제 등)은 여유를 따로 보고
    # ── 분포
    rows = []
    for part in ("train", "val", "all"):
        for kind in ("chilled", "frozen"):
            m = (C.kind == kind) & ok & (C.part == part if part != "all" else True)
            c = C[m]; e = c.duty.dropna()
            rows.append(dict(구간=part, 칸=kind, 채널운행=len(c), 추정됨=len(e), 추정률=len(e) / max(len(c), 1),
                             duty_p10=e.quantile(.1), duty_중앙=e.median(), duty_p90=e.quantile(.9),
                             여유_중앙=1 - e.median(), 낮은여유_비율=(e > 1 - LOW).mean(),
                             상승속도_중앙=c.r_up.median()))
        for kind in ("chilled", "frozen"):
            m = (C.kind == kind) & (C.cls == "chronic") & (C.part == part if part != "all" else True)
            e = C[m].duty.dropna()
            rows.append(dict(구간=part, 칸=kind + "(상시 이탈)", 채널운행=int(m.sum()), 추정됨=len(e), 추정률=len(e) / max(int(m.sum()), 1),
                             duty_중앙=e.median() if len(e) else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(cm.OUT, "냉각여유_분포.csv"), index=False, encoding="utf-8-sig")

    # ── 더운 외기에서 설정 유지 불가 비율(기준 외기 민감도 포함)
    rows = []
    for Ta0 in (14.0, cm.TA0, 22.0):
        for k in (0.01, cm.DERATE, 0.02):
            if Ta0 != cm.TA0 and k != cm.DERATE:
                continue
            for kind in ("chilled", "frozen"):
                c = C[ok & (C.kind == kind) & C.duty.notna()]
                r = dict(기준외기=Ta0, 능력감소율=k, 칸=kind, 채널운행=len(c))
                for d in DELTAS:
                    r[f"+{d}℃_통제상실"] = (cm.duty_at(c.duty, c.T_med, Ta0 + d, Ta0, k) >= 1).mean()
                    r[f"+{d}℃_상한초과지속"] = (cm.f_sustained_out(c.duty, c.T_med, c.upper, Ta0 + d, Ta0, k) <= 0).mean()
                rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(cm.OUT, "외기상승_통제상실.csv"), index=False, encoding="utf-8-sig")

    # ── 여유와 긴 이탈: 여유 4분위·낮은 여유 여부별 긴 이탈률(같은 운행 / 앞 절반 → 뒤 절반)
    rows = []
    for part in ("train", "val"):
        for kind in ("chilled", "frozen"):
            c = C[ok & (C.kind == kind) & (C.part == part)].copy()
            c["grp"] = np.where(c.duty.isna(), "톱니 없음", np.where(c.duty > 1 - LOW, "낮은 여유(<0.2)", "보통 여유"))
            e1 = c.duty.dropna()
            q = pd.qcut(e1, 4, labels=["Q1 여유 큼", "Q2", "Q3", "Q4 여유 작음"])
            c["q"] = q.reindex(c.index).astype(object).fillna("톱니 없음")
            # 앞 절반 여유
            c["grp_h1"] = np.where(c.duty_h1.isna(), "톱니 없음", np.where(c.duty_h1 > 1 - LOW, "낮은 여유(<0.2)", "보통 여유"))
            late_h = (c.obs_min / 2).clip(lower=1) / 60
            for col, how in (("grp", "같은 운행"), ("q", "같은 운행(4분위)"), ("grp_h1", "앞 절반→뒤 절반")):
                for g, s in c.groupby(col):
                    nl = s.n_long_late if how.startswith("앞") else s.n_long
                    hrs = late_h[s.index].sum() if how.startswith("앞") else (s.obs_min / 60).sum()
                    rows.append(dict(구간=part, 칸=kind, 방식=how, 묶음=g, 채널운행=len(s),
                                     긴이탈_있는_비율=(nl > 0).mean(), 긴이탈_100h=100 * nl.sum() / max(hrs, 1e-9)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(cm.OUT, "여유별_긴이탈.csv"), index=False, encoding="utf-8-sig")
    # 순위 상관(앞 절반 duty ↔ 뒤 절반 긴 이탈 유무)
    from scipy.stats import mannwhitneyu
    aucs = []
    for part in ("train", "val"):
        for kind in ("chilled", "frozen"):
            c = C[ok & (C.kind == kind) & (C.part == part) & C.duty_h1.notna()]
            y = c.n_long_late > 0
            if y.sum() >= 5:
                u = mannwhitneyu(c.duty_h1[y], c.duty_h1[~y]).statistic
                aucs.append(dict(구간=part, 칸=kind, 양성=int(y.sum()), 전체=len(c), AUC_앞절반duty=u / (y.sum() * (~y).sum())))
    pd.DataFrame(aucs).to_csv(os.path.join(cm.OUT, "여유_긴이탈_AUC.csv"), index=False, encoding="utf-8-sig")
    pd.Series(amb).to_csv(os.path.join(cm.OUT, "서울_외기_요약.csv"), header=["값"], encoding="utf-8-sig")
    print(pd.read_csv(os.path.join(cm.OUT, "냉각여유_분포.csv")).round(3).to_string())
    print(pd.read_csv(os.path.join(cm.OUT, "외기상승_통제상실.csv")).round(3).to_string())
    print(R.round(3).to_string())
    print(pd.DataFrame(aucs).round(3).to_string())
    print(amb)


if __name__ == "__main__":
    main()
