"""실데이터로 할 수 있는 추가 분석(임계값 리포트의 근거). python -m coldeye.real.analysis <csv> [--out out/real_analysis]

A. 이탈 지속 확률: '이미 k분 이어진 이탈'이 유예 시간(냉장 30·냉동 60분)을 넘길 확률 → '몇 분 기다렸다 알리면 되나'
   (단순 지속시간 규칙의 정밀도·알림 수. 엔진 2차 확률 모델이 이 규칙보다 나은지 비교하는 기준선)
B. 설정온도 여유: 채널 운행의 평소 온도(중앙값)가 상한에서 얼마나 떨어져 있는가 → 이탈 빈도 (고객에게 줄 설정 권고)
C. 출발 직후 예냉: 운행 시작 때 범위 밖에서 출발한 비율, 범위에 들어오기까지 걸린 시간 (E4 판정 기준)
D. 두 채널 동시 이탈: 2칸 차량에서 두 채널이 함께 이탈을 시작한 비율 (공통 원인 = 문·시동 / 한 채널 = 그 칸 문·칸막이)
E. 회복 속도: 이탈 최고점에서 범위로 돌아올 때의 하강 속도(냉각 능력의 대리값). 불안정 채널과 비교
F. 운행 경과 시간별 이탈: 운행 초반·후반에 이탈이 몰리는가
설정 문제 4종(real_engine.SETTING_TYPES) 채널 운행은 온도 사고가 아니므로 A·B·D·E·F에서 뺀다.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.real.data import channel_runs, episodes, read_raw, to_long
from coldeye.paths import raw_csv

KEEP = ("episodic", "unstable")          # 온도 사고 분석 대상: 가끔 이탈 + 상시 이탈 중 불안정(실제 문제 후보)


def survival(ev, runs, cfg):
    """A. 지속시간 규칙 표. k분 넘게 이어진 이탈에 알림을 보낸다면:
    알림 수(10시간당) = k분 이상 이어진 구간 수 / 운행시간, 정밀도 = 그중 유예 시간을 넘긴 비율,
    재현율 = 유예 시간을 넘긴 구간 중 알림을 받은 비율(k < 유예면 항상 100%, 대신 늦게 알림)."""
    hours = runs.groupby(["kind"]).hours.sum()
    rows = []
    for kind, e in ev[ev.side == "상한"].groupby("kind"):
        G = cfg.grace_resume_min[kind]
        long_ = e.dur > G
        for k in (1, 2, 3, 5, 10, 15, 20, 30):
            hit = e.dur >= k
            rows.append(dict(kind=kind, 유예_분=G, 기다림_분=k, 구간=int(hit.sum()),
                             알림_10시간당=round(hit.sum() / hours[kind] * 10, 3),
                             정밀도=round(float(long_[hit].mean()), 3) if hit.any() else np.nan,
                             장기_구간=int(long_.sum()), 장기_재현율=round(float(hit[long_].mean()), 3) if long_.any() else np.nan))
    tab = pd.DataFrame(rows)
    # 시작 후 k분 시점의 최대 폭까지 보면 더 나은가: k분 이어짐 + 그때까지 최대 폭 ≥ x℃
    rows2 = []
    for kind, e in ev[ev.side == "상한"].groupby("kind"):
        G = cfg.grace_resume_min[kind]; long_ = e.dur > G
        for k, col in ((3, "peak3"), (5, "peak5"), (10, "peak10")):
            for x in (0.0, 1.0, 2.0, 3.0, 5.0):
                hit = (e.dur >= k) & (e[col] >= x)
                rows2.append(dict(kind=kind, 기다림_분=k, 최대폭_이상=x, 알림_10시간당=round(hit.sum() / hours[kind] * 10, 3),
                                  정밀도=round(float(long_[hit].mean()), 3) if hit.any() else np.nan,
                                  장기_재현율=round(float(hit[long_].mean()), 3)))
    return tab, pd.DataFrame(rows2)


def setpoint_margin(runs, ev):
    """B. 평소 온도(중앙값)의 상한까지 여유(℃)별 이탈 구간 수(시간당)와 이탈 기록 비율."""
    r = runs[runs.cls.isin(["clean", "episodic"]) & (runs.hours >= 0.5)].copy()
    r["margin"] = r.upper - r.T_med
    n_ev = ev[ev.side == "상한"].groupby(["vid", "ch"]).size()
    r["ep"] = n_ev.reindex(pd.MultiIndex.from_frame(r[["vid", "ch"]])).fillna(0).values
    rows = []
    for kind, g in r.groupby("kind"):
        bins = [-99, 1, 2, 3, 4, 5, 6, 8, 99] if kind == "frozen" else [-99, 1, 2, 3, 4, 5, 6, 8, 99]
        g = g.assign(bin=pd.cut(g.margin, bins))
        for b, h in g.groupby("bin", observed=True):
            rows.append(dict(kind=kind, 상한까지_여유=str(b), 채널운행=len(h),
                             이탈구간_시간당=round(h.ep.sum() / h.hours.sum(), 3),
                             이탈기록_비율=round(float(h.out_share.mean()), 3),
                             이탈없는_운행_비율=round(float((h.cls == "clean").mean()), 3)))
    return pd.DataFrame(rows), r


def pulldown(L, runs, cfg):
    """C. 경과 0부터 기록이 있는 채널 운행: 출발 때 상한 밖이었던 비율, 범위에 들어오기까지 걸린 시간(분)."""
    typ = np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)
    r = runs[(runs.t_first == 0) & np.isin(typ, ("clean",) + KEEP)]                 # 설정 문제 채널 제외
    keep = set(map(tuple, r[["vid", "ch"]].values))
    rows = []
    for (vid, ch), g in L[~L.missing & ~L.sensor_err].groupby(["vid", "ch"], sort=False):
        if (vid, ch) not in keep or g.t_min.iat[0] != 0:
            continue
        T = g["T"].values; t = g.t_min.values; up = g.upper.iat[0]
        start_out = T[0] > up
        inside = np.flatnonzero(T <= up)
        rows.append(dict(vid=vid, ch=ch, kind=g.kind.iat[0], T0_over=T[0] - up, start_out=start_out,
                         t_in=(t[inside[0]] if len(inside) else np.nan) if start_out else 0.0,
                         rate15=(T[0] - T[min(np.searchsorted(t, 15), len(T) - 1)]) / 15 if start_out else np.nan))
    p = pd.DataFrame(rows)
    q = lambda s: [round(float(x), 1) for x in s.dropna().quantile([.25, .5, .75, .9])]
    summ = {}
    for kind, g in p.groupby("kind"):
        so = g[g.start_out]
        summ[kind] = dict(채널운행=len(g), 상한밖_출발_비율=round(float(g.start_out.mean()), 3),
                          상한밖_출발시_초과폭_25_50_75_90=q(so.T0_over),
                          범위진입_분_25_50_75_90=q(so.t_in), 진입못함_비율=round(float(so.t_in.isna().mean()), 3),
                          처음15분_하강속도_중앙값=round(float(so.rate15.median()), 2) if len(so) else None,
                          진입_30분_이내_비율=round(float((so.t_in <= 30).mean()), 3) if len(so) else None)
    return summ, p


def dual(ev, runs, win=3.0):
    """D. 두 채널이 모두 대상인 운행에서 이탈 시작이 ±win분 안에 겹치는 비율."""
    both = runs.groupby("vid").ch.nunique()
    vids = set(both[both == 2].index)
    e = ev[ev.vid.isin(vids) & (ev.side == "상한")]
    on = {k: g.on.values for k, g in e.groupby(["vid", "ch"])}
    co = []
    for r in e.itertuples():
        other = on.get((r.vid, 3 - r.ch))
        co.append(bool(other is not None and np.any(np.abs(other - r.on) <= win)))
    e = e.assign(co=co)
    out = dict(대상_운행=len(vids), 이탈구간=len(e), 동시시작_비율=round(float(e.co.mean()), 3) if len(e) else None)
    for kind, g in e.groupby("kind"):
        out[f"{kind}_동시시작_비율"] = round(float(g.co.mean()), 3)
        out[f"{kind}_지속_중앙값(동시/단독)"] = [float(g[g.co].dur.median()), float(g[~g.co].dur.median())]
        out[f"{kind}_최대폭_중앙값(동시/단독)"] = [round(float(g[g.co].peak.median()), 2), round(float(g[~g.co].peak.median()), 2)]
    return out, e


def recovery(ev, runs):
    """E. 회복 속도(℃/분) 분포: 가끔 이탈 vs 불안정 채널, 같은 운행 앞·뒤 절반 비교."""
    typ = runs.assign(t=np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)).set_index(["vid", "ch"]).t
    e = ev[(ev.side == "상한") & ev.rec_rate.notna() & (ev.rec_rate > 0)].copy()
    e["typ"] = typ.reindex(pd.MultiIndex.from_frame(e[["vid", "ch"]])).values
    out = {}
    for (kind, ty), g in e.groupby(["kind", "typ"]):
        out[f"{kind}/{ty}"] = dict(구간=len(g), 회복속도_25_50_75=[round(float(x), 2) for x in g.rec_rate.quantile([.25, .5, .75])])
    # 운행 안에서 회복이 느려지는가: 같은 채널 운행의 앞 절반·뒤 절반 구간 회복 속도 중앙값의 비
    hrs = runs.set_index(["vid", "ch"]).hours
    e["half"] = np.where(e.t_from_start > hrs.reindex(pd.MultiIndex.from_frame(e[["vid", "ch"]])).values * 30, "뒤", "앞")
    m = e.groupby(["vid", "ch", "typ", "half"]).rec_rate.median().unstack("half").dropna()
    ratio = (m["뒤"] / m["앞"]).groupby(level="typ").median()
    out["뒤절반/앞절반_회복속도_중앙비"] = ratio.round(2).to_dict()
    return out


def elapsed_profile(L, runs, ev):
    """F. 운행 경과 시간대별 이탈 기록 비율과 이탈 시작 수(채널 운행 시간당)."""
    typ = runs.assign(t=np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)).set_index(["vid", "ch"]).t
    v = L[~L.missing & ~L.sensor_err].copy()
    v["typ"] = typ.reindex(pd.MultiIndex.from_frame(v[["vid", "ch"]])).values
    v = v[v.typ.isin(KEEP)]
    bins = [0, 30, 60, 120, 180, 240, 360, 10_000]
    v["bin"] = pd.cut(v.t_min, bins, right=False)
    e = ev[ev.side == "상한"].assign(bin=lambda x: pd.cut(x.t_from_start, bins, right=False))
    rows = []
    for (kind, b), g in v.groupby(["kind", "bin"], observed=True):
        n_min = len(g)                                               # 1분 기록 = 1분
        n_on = int(((e.kind == kind) & (e.bin == b)).sum())
        rows.append(dict(kind=kind, 경과=str(b), 기록=n_min, 이탈기록_비율=round(float(g.out.mean()), 3),
                         이탈시작_시간당=round(n_on / max(n_min / 60, 1e-9), 3)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="out/real_analysis")
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    cfg = Config(act_def="v3")
    L = to_long(read_raw(a.csv)); runs = channel_runs(L, cfg)
    ev = episodes(L, runs, cfg, keep_types=KEEP)
    ev.to_csv(os.path.join(a.out, "episodes.csv"), index=False, encoding="utf-8-sig")
    tab, tab2 = survival(ev, runs[runs.cls.isin(["clean", "episodic"]) | (runs.chronic_type == "unstable")], cfg)
    marg, _ = setpoint_margin(runs, ev)
    pd_sum, _ = pulldown(L, runs, cfg)
    du, _ = dual(ev, runs)
    rec = recovery(ev, runs)
    prof = elapsed_profile(L, runs, ev)
    for nm, df in (("A_survival", tab), ("A_survival_peak", tab2), ("B_margin", marg), ("F_elapsed", prof)):
        df.to_csv(os.path.join(a.out, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    js = dict(C_pulldown=pd_sum, D_dual=du, E_recovery=rec)
    json.dump(js, open(os.path.join(a.out, "CDE.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        for nm, df in (("A 지속시간 규칙", tab), ("A' 지속시간+최대폭 규칙", tab2), ("B 설정온도 여유", marg),
                       ("F 경과 시간별", prof)):
            f.write(f"[{nm}]\n{df.to_string(index=False)}\n\n")
        f.write(json.dumps(js, ensure_ascii=False, indent=1))
    return tab, tab2, marg, js, prof


if __name__ == "__main__":
    main()
