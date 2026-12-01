"""v2.7 확정본 내부 모순 점검(읽기 전용). 사용: python check_v27.py <v27_splits 폴더>"""
import os
import re
import sys

import numpy as np
import pandas as pd

R = sys.argv[1]
res = []


def rep(split, mode, code, desc, n, total, ex=""):
    res.append(dict(split=split, mode=mode, code=code, desc=desc, n=int(n), total=int(total), ex=str(ex)[:160]))


def std(df):
    return df.rename(columns={c: (re.search(r"\(([^)]+)\)$", c).group(1) if re.search(r"\(([^)]+)\)$", c) else c) for c in df.columns})


bg_sets, id_sets = {}, {}
for split in ("train", "val", "eval"):
    for mode in ("real-rate", "enriched", "context"):
        d = os.path.join(R, split, mode)
        X = std(pd.read_csv(os.path.join(d, "synthetic_trips.csv"), encoding="utf-8-sig", low_memory=False))
        E = pd.read_csv(os.path.join(d, "events.csv"), encoding="utf-8-sig")
        M = pd.read_csv(os.path.join(d, "minute_labels.csv"), encoding="utf-8-sig", low_memory=False)
        T = pd.read_csv(os.path.join(d, "trips.csv"), encoding="utf-8-sig")
        C = pd.read_csv(os.path.join(d, "cargo.csv"), encoding="utf-8-sig", low_memory=False)
        CX = pd.read_csv(os.path.join(d, "context.csv"), encoding="utf-8-sig", low_memory=False) if os.path.exists(os.path.join(d, "context.csv")) else None
        n = len(X)
        # ---- 기록 표
        rep(split, mode, "S1", "(운행,경과) 중복", X.duplicated(["trip_id", "elapsed_sec"]).sum(), n)
        rep(split, mode, "S2", "경과 > 운행시간 또는 음수", ((X.elapsed_sec > X.trip_duration_sec) | (X.elapsed_sec < 0)).sum(), n)
        rep(split, mode, "S2b", "운행 안에서 운행시간 값이 여러 개", (X.groupby("trip_id").trip_duration_sec.nunique() > 1).sum(), X.trip_id.nunique())
        st_err = np.zeros(n, bool); st_out = np.zeros(n, bool)
        for ch in (1, 2):
            u, t, lo, hi = X[f"ch{ch}_usage"], X[f"ch{ch}_temp"], X[f"ch{ch}_min_temp"], X[f"ch{ch}_max_temp"]
            used = u.notna() & (u != "미사용")
            rep(split, mode, f"S3_{ch}", f"{ch}채널 하한 ≥ 상한", (used & (lo >= hi)).sum(), used.sum())
            rep(split, mode, f"S4_{ch}", f"{ch}채널 미사용인데 온도 있음", (~used & t.notna()).sum(), (~used).sum())
            err = used & t.notna() & ((t < -300) | (t > 100))
            out = used & t.notna() & ~err & ((t > hi) | (t < lo))
            st_err |= err.to_numpy(); st_out |= out.to_numpy()
            rep(split, mode, f"S6a_{ch}", f"{ch}채널 냉장인데 상한 < 0℃", (used & (u == "냉장") & (hi < 0)).sum(), (used & (u == "냉장")).sum())
            rep(split, mode, f"S6b_{ch}", f"{ch}채널 냉동인데 상한 > 0℃", (used & (u == "냉동") & (hi > 0)).sum(), (used & (u == "냉동")).sum())
            rep(split, mode, f"S7_{ch}", f"{ch}채널 -300~-100℃ 값(상태=이탈/정상, 라벨=무효로 정의가 갈림)",
                (used & t.between(-300, -100, inclusive="both")).sum(), used.sum())
        want = np.where(st_err, "이상", np.where(st_out, "이탈", "정상"))
        bad = want != X.temp_status.astype(str).to_numpy()
        rep(split, mode, "S5", "온도상태가 온도·범위로 다시 계산한 값과 다름", bad.sum(), n, X.loc[bad, ["trip_id", "elapsed_sec", "temp_status"]].head(2).values.tolist())
        # ---- 운행 표
        xs = X.groupby("trip_id").agg(dur=("trip_duration_sec", "first"), u1=("ch1_usage", "first"), u2=("ch2_usage", "first"))
        rep(split, mode, "T1", "trips.csv와 기록 표의 운행 집합 불일치", len(set(T.trip) ^ set(xs.index)), len(xs))
        tj = T.set_index("trip").join(xs, how="inner")
        rep(split, mode, "T2", "운행시간 불일치(1분 넘게)", (abs(tj.dur_min * 60 - tj.dur) > 60).sum(), len(tj))
        kind = {"chilled": "냉장", "frozen": "냉동"}
        for ch in (1, 2):
            k = tj[f"ch{ch}_kind"].map(kind)
            u = tj[f"u{ch}"].where(tj[f"u{ch}"] != "미사용")
            mism = (k.fillna("x") != u.fillna("x"))
            rep(split, mode, f"T3_{ch}", f"trips {ch}채널 칸 종류 ≠ 기록 표 용도", mism.sum(), len(tj), tj.loc[mism, [f"ch{ch}_kind", f"u{ch}"]].head(2).values.tolist())
        bg_sets[(split, mode)] = set(T.bg_trip)
        id_sets[(split, mode)] = set(T.trip)
        rep(split, mode, "T4", "같은 세트 안 배경 운행 재사용", T.bg_trip.duplicated().sum(), len(T))
        # ---- 사건 표
        dur = (X.groupby("trip_id").trip_duration_sec.first() / 60.0)
        Ev = E.copy(); Ev["dur"] = Ev.trip.map(dur)
        Ev["chn"] = pd.to_numeric(Ev.ch, errors="coerce")
        rep(split, mode, "E1", "사건 시작 > 끝", (Ev.onset_min > Ev.end_min).sum(), len(Ev))
        rep(split, mode, "E2", "사건이 운행 밖(시작이 운행 끝+1분 뒤, 또는 음수)", ((Ev.onset_min > Ev.dur + 1) | (Ev.onset_min < -1)).sum(), len(Ev),
            Ev.loc[(Ev.onset_min > Ev.dur + 1), ["trip", "type", "onset_min", "dur"]].head(2).values.tolist())
        rep(split, mode, "E2b", "사건 끝이 운행 끝+1분 뒤", (Ev.end_min > Ev.dur + 1).sum(), len(Ev),
            Ev.loc[(Ev.end_min > Ev.dur + 1), ["trip", "type", "end_min", "dur"]].head(2).values.tolist())
        rep(split, mode, "E3", "사건 운행이 기록 표에 없음", (~Ev.trip.isin(dur.index)).sum(), len(Ev))
        usedch = {}
        for ch in (1, 2):
            uu = X.groupby("trip_id")[f"ch{ch}_usage"].first()
            usedch[ch] = set(uu[(uu.notna()) & (uu != "미사용")].index)
        e3 = Ev.chn.notna() & ~np.array([tr in usedch.get(int(c), set()) if c == c else True for tr, c in zip(Ev.trip, Ev.chn)])
        rep(split, mode, "E4", "사건 채널이 그 운행에서 미사용", e3.sum(), len(Ev), Ev.loc[e3, ["trip", "ch", "type"]].head(2).values.tolist())
        if "needs_action_range" in Ev:
            na = Ev.needs_action_range.astype(str).str.lower().isin(["true", "1", "1.0"])
            co = Ev.caused_out_own.astype(str).str.lower().isin(["true", "1", "1.0"]) if "caused_out_own" in Ev else None
            if co is not None:
                rep(split, mode, "E5", "대응 필요(범위)인데 자기 이탈 없음", (na & ~co).sum(), na.sum())
        # 이탈 유발(caused_out)이 참인데 그 구간 기록이 전부 범위 안
        Lg = M[["trip", "ch", "t_min", "out_now"]]
        lg = {k: g for k, g in Lg.groupby(["trip", "ch"])}
        coo = Ev.caused_out.astype(str).str.lower().isin(["true", "1", "1.0"])
        miss = 0; tot = 0; exs = []
        for _, e in Ev[coo & Ev.chn.notna()].iterrows():
            g = lg.get((e.trip, int(e.chn)))
            if g is None:
                continue
            tot += 1
            w = g[(g.t_min >= e.onset_min - 1) & (g.t_min <= e.end_min + 1)]
            if not w.out_now.astype(bool).any():
                miss += 1
                if len(exs) < 2:
                    exs.append([e.trip, e.type, e.onset_min, e.end_min])
        rep(split, mode, "E6", "이탈 유발=참인데 구간(±1분) 기록이 모두 범위 안", miss, tot, exs)
        fo = Ev.first_out_min.notna() & ((Ev.first_out_min < Ev.onset_min - 1) | (Ev.first_out_min > Ev.end_min + 1))
        rep(split, mode, "E7", "첫 이탈 시각이 사건 구간 밖", fo.sum(), Ev.first_out_min.notna().sum(), Ev.loc[fo, ["type", "onset_min", "end_min", "first_out_min"]].head(2).values.tolist())
        # ---- 분 단위 정답
        Lr = []
        for ch in (1, 2):
            u = X[f"ch{ch}_usage"]
            x = X[(u.notna()) & (u != "미사용")][["trip_id", "elapsed_sec", f"ch{ch}_temp", f"ch{ch}_min_temp", f"ch{ch}_max_temp"]].copy()
            x.columns = ["trip", "el", "T", "lo", "hi"]; x["ch"] = ch; x["t_min"] = x.el / 60.0
            Lr.append(x)
        Lr = pd.concat(Lr)
        rep(split, mode, "L1", "정답 행 수 ≠ 사용 채널 기록 수", abs(len(M) - len(Lr)), len(Lr))
        mm = M.merge(Lr, on=["trip", "ch", "t_min"], how="left", suffixes=("", "_x"), indicator=True)
        rep(split, mode, "L2", "정답 행이 기록 표에 없음", (mm._merge != "both").sum(), len(M))
        tv = mm["T"].notna() | mm["T_x"].between(-100, 100, inclusive="neither")
        dif = tv & ~np.isclose(mm["T"].fillna(-9e9), mm["T_x"].where(mm["T_x"].abs() < 100).fillna(-9e9), atol=0.051)
        rep(split, mode, "L3", "정답 T ≠ 기록 온도", dif.sum(), len(M), mm.loc[dif, ["trip", "ch", "t_min", "T", "T_x"]].head(2).values.tolist())
        rep(split, mode, "L3b", "정답 범위 ≠ 기록 범위", ((abs(mm.lower - mm.lo) > 1e-6) | (abs(mm.upper - mm.hi) > 1e-6)).sum(), len(M))
        oo = mm.out_now.astype(bool) != (mm["T"].notna() & ((mm["T"] > mm.upper) | (mm["T"] < mm.lower)))
        rep(split, mode, "L4", "out_now ≠ 온도·범위", oo.sum(), len(M))
        inr = mm["T"].notna() & ~mm.out_now.astype(bool)
        for h in (10, 30, 60):
            w = mm[f"will_out_{h}"]
            bad = inr & (w != (mm.min_to_next_out <= h).astype(float))
            bad2 = ~inr & w.notna()
            rep(split, mode, f"L5_{h}", f"will_out_{h} ≠ 남은 분 ≤ {h}, 또는 범위 밖인데 값 있음", bad.sum() + bad2.sum(), inr.sum())
        mono = (M.will_out_10.fillna(0) > M.will_out_30.fillna(0)) | (M.will_out_30.fillna(0) > M.will_out_60.fillna(0))
        rep(split, mode, "L6", "10분 안 이탈인데 30·60분 안은 아님(단조성)", mono.sum(), len(M))
        if "next_out_needs_action" in M:
            x = (M.next_out_needs_action == 1) & M.next_out_cause.isin(["원인 표시 없음", "bg_episode"])
            rep(split, mode, "L7", "다음 이탈 대응 필요=1인데 원인 없음/배경", x.sum(), (M.next_out_needs_action == 1).sum())
            x2 = M.min_to_next_out.notna() & (M.next_out_cause.isna() | (M.next_out_cause == ""))
            rep(split, mode, "L8", "다음 이탈이 있는데 원인 칸이 비어 있음", x2.sum(), M.min_to_next_out.notna().sum())
        # 분 단위 정답과 사건 정답이 어긋남: 대응 필요 사건의 첫 이탈 직전 30분에 will_out_30 = 0
        if "needs_action_range" in Ev:
            k = 0; tot = 0
            for _, e in Ev[na & Ev.first_out_min.notna() & Ev.chn.notna()].iterrows():
                g = mm[(mm.trip == e.trip) & (mm.ch == int(e.chn)) & (mm.t_min < e.first_out_min) & (mm.t_min >= e.first_out_min - 30)]
                g = g[g.will_out_30.notna()]
                if len(g):
                    tot += 1; k += int((g.will_out_30 == 0).any())
            rep(split, mode, "L9", "대응 필요 사건 첫 이탈 30분 전 안에 will_out_30=0인 분", k, tot)
        # ---- 화물
        for c in ("loss_zone", "loss_sensor", "dF_zone", "dF_sensor", "dm_운송", "dF_운송"):
            if c in C:
                rep(split, mode, f"G1_{c}", f"화물 {c} 음수", (pd.to_numeric(C[c], errors="coerce") < -1e-9).sum(), len(C))
        if {"Ts_max", "Ts_min"} <= set(C.columns):
            rep(split, mode, "G2", "화물 겉면 최고 < 최저", (C.Ts_max < C.Ts_min - 1e-9).sum(), len(C))
        if {"Ts_max"} <= set(C.columns):
            rep(split, mode, "G3", "화물 겉면 최고 > 60℃ 또는 < -60℃", ((C.Ts_max > 60) | (C.Ts_min < -60)).sum(), len(C))
        rep(split, mode, "G4", "화물 운행이 기록 표에 없음", (~C.trip.isin(dur.index)).sum(), len(C))
        # ---- 상황 정보
        if CX is not None:
            rep(split, mode, "C1", "달리는 중(속도>5)인데 문 열림", ((CX.speed_kmh > 5) & (CX.door.astype(str).isin(["1", "1.0", "True", "open"]))).sum(), len(CX))
            rep(split, mode, "C2", "정차=참인데 속도>5", ((CX.stopped.astype(str).isin(["1", "1.0", "True"])) & (CX.speed_kmh > 5)).sum(), len(CX))
            rep(split, mode, "C3", "남은 시간 음수", (CX.min_to_end < -0.01).sum(), len(CX))
            rep(split, mode, "C4", "상황 정보 운행이 기록 표에 없음", (~CX.trip.isin(dur.index)).sum(), len(CX))
            cmax = CX.groupby("trip").t_min.max(); cd = (cmax - dur.reindex(cmax.index)).abs()
            rep(split, mode, "C5", "상황 정보 끝 시각이 운행 끝과 5분 넘게 다름", (cd > 5).sum(), len(cd))
        print(f"done {split}/{mode}", flush=True)

# ---- 세트 사이 누출
for mode in ("real-rate", "enriched", "context"):
    for a, b in (("train", "val"), ("train", "eval"), ("val", "eval")):
        rep(f"{a}↔{b}", mode, "X1", "배경 운행 겹침(누출)", len(bg_sets[(a, mode)] & bg_sets[(b, mode)]), len(bg_sets[(a, mode)]))
        rep(f"{a}↔{b}", mode, "X2", "가상 운행 번호 겹침", len(id_sets[(a, mode)] & id_sets[(b, mode)]), len(id_sets[(a, mode)]))

df = pd.DataFrame(res)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_v27_result.csv")
df.to_csv(out, index=False, encoding="utf-8-sig")
bad = df[df.n > 0]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120); pd.set_option("display.max_rows", 400)
print(bad.groupby(["code", "desc"]).agg(n=("n", "sum"), total=("total", "sum"), sets=("mode", lambda s: len(s)), ex=("ex", "first")).to_string())
