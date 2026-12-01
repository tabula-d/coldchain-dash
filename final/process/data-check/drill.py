import os, re, sys, numpy as np, pandas as pd
R = sys.argv[1]
def std(df): return df.rename(columns={c: (re.search(r"\(([^)]+)\)$", c).group(1) if re.search(r"\(([^)]+)\)$", c) else c) for c in df.columns})
out = []
for split in ("train", "eval"):
  for mode in ("real-rate", "enriched"):
    d = os.path.join(R, split, mode)
    X = std(pd.read_csv(os.path.join(d, "synthetic_trips.csv"), encoding="utf-8-sig", low_memory=False))
    E = pd.read_csv(os.path.join(d, "events.csv")); M = pd.read_csv(os.path.join(d, "minute_labels.csv"), low_memory=False)
    T = pd.read_csv(os.path.join(d, "trips.csv")); C = pd.read_csv(os.path.join(d, "cargo.csv"), low_memory=False)
    dur = X.groupby("trip_id").trip_duration_sec.first() / 60
    E["chn"] = pd.to_numeric(E.ch, errors="coerce"); E["dur"] = E.trip.map(dur)
    tb = lambda s: s.astype(str).str.lower().isin(["true", "1", "1.0"])
    na, co, coo = tb(E.needs_action_range), tb(E.caused_out_own), tb(E.caused_out)
    out.append(f"[{split}/{mode}] E5 types: {E[na & ~co].type.value_counts().to_dict()}")
    lg = {k: g for k, g in M[["trip", "ch", "t_min", "out_now"]].groupby(["trip", "ch"])}
    miss = {}; late = 0
    for _, e in E[coo & E.chn.notna()].iterrows():
        g = lg.get((e.trip, int(e.chn)))
        if g is None: continue
        w = g[(g.t_min >= e.onset_min - 0.01) & (g.t_min <= e.end_min + 10.01)]
        if not w.out_now.astype(bool).any(): miss[e.type] = miss.get(e.type, 0) + 1
    out.append(f"  E6' (창 = 시작~끝+10분, 기록 기준) 이탈 유발인데 기록상 범위 밖 없음: {miss} / {int(coo.sum())}")
    fo = E.first_out_min.notna() & ((E.first_out_min < E.onset_min - 0.01) | (E.first_out_min > E.end_min + 10.01))
    out.append(f"  E7' 첫 이탈이 시작~끝+10분 밖: {int(fo.sum())}")
    ov = E.end_min - E.dur; out.append(f"  E2b 끝 넘침(분) 분포: {ov[ov > 1].describe()[['count','50%','max']].round(1).to_dict()} 유형 {E[ov > 1].type.value_counts().head(4).to_dict()}")
    for ch in (1, 2):
        u, hi, lo = X[f"ch{ch}_usage"], X[f"ch{ch}_max_temp"], X[f"ch{ch}_min_temp"]
        b = X[(u == "냉장") & (hi < 0)]
        if len(b): out.append(f"  S6a ch{ch} 냉장 상한<0 범위 조합: {b.groupby([f'ch{ch}_min_temp', f'ch{ch}_max_temp']).size().head(3).to_dict()} 운행 {b.trip_id.nunique()}")
        b = X[(u == "냉동") & (hi > 0)]
        if len(b): out.append(f"  S6b ch{ch} 냉동 상한>0 범위 조합: {b.groupby([f'ch{ch}_min_temp', f'ch{ch}_max_temp']).size().head(3).to_dict()} 운행 {b.trip_id.nunique()}")
    xs = X.groupby("trip_id").agg(u1=("ch1_usage", "first"), lo1=("ch1_min_temp", "first"), hi1=("ch1_max_temp", "first"))
    tj = T.set_index("trip").join(xs)
    mm = tj[tj.ch1_kind.map({"chilled": "냉장", "frozen": "냉동"}) != tj.u1]
    out.append(f"  T3 ch1 kind≠usage 예: {mm[['ch1_kind','u1','lo1','hi1','ch1_T_sp_bg']].head(3).values.tolist()} / {len(mm)}")
    out.append(f"  G1 dF_zone<0 예: {C.loc[C.dF_zone < 0, ['kind','item','dF_zone','loss_zone','Ts_max']].head(2).values.tolist()}")
    out.append(f"  G3 겉면 극값: {C.loc[(C.Ts_max > 60) | (C.Ts_min < -60), ['kind','item','Ts_max','Ts_min','bg_class']].head(3).values.tolist()}")
# 실데이터에도 같은 범위 조합이 있나
Rw = std(pd.read_csv(sys.argv[2], encoding="utf-8-sig", low_memory=False))
for ch in (1, 2):
    u, hi = Rw[f"ch{ch}_usage"], Rw[f"ch{ch}_max_temp"]
    out.append(f"[실데이터] ch{ch} 냉장 상한<0 운행 {Rw[(u=='냉장')&(hi<0)].trip_id.nunique()} / 냉동 상한>0 운행 {Rw[(u=='냉동')&(hi>0)].trip_id.nunique()} / 전체 {Rw.trip_id.nunique()}")
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "drill_out.txt"), "w", encoding="utf-8").write("\n".join(out))
