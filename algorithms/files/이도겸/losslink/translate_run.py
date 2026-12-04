"""과제 1·2: 세 단계 번역 표(공기 ℃·분 → 화물 ℃·분 → 원)와 H(가) 짧은 이탈의 전달 몫 (2026-11-29).

실행(저장소 루트): PYTHONPATH=. .venv\\Scripts\\python -m 이도겸.losslink.translate_run [--mc 40] [--jobs 30]
  --sealed 는 봉인 구간(80~100%)용 자리만 있다. 이 작업에서는 돌리지 않는다(engine.pick_trips 가 막는다).
출력: 이도겸/data/losslink/번역표_*.csv, 짧은이탈_전달몫.csv, 내내범위밖_따로.csv, 구간점검_학습검증.csv
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from 이도겸.losslink import engine as en


def save(df, name):
    """열 이름의 Cmin 을 ℃·분으로 바꿔 저장."""
    df.rename(columns=lambda c: c.replace("Cmin", "℃·분")).to_csv(os.path.join(en.OUT, name), index=False, encoding="utf-8-sig")


def channel_bundles(C, H):
    """칸 운행마다 계산에 필요한 배열 묶음."""
    H = H.set_index(["trip", "ch"])
    out = []
    for (tr, ch), g in C.groupby(["trip", "ch"], sort=False):
        h = H.loc[(tr, ch)]
        t, T = g.el.to_numpy() / 60.0, g["T"].to_numpy(float)
        out.append(dict(trip=tr, ch=ch, part=h.part, usage=h.usage, always=bool(h.always), lo=float(h.lo), hi=float(h.hi),
                        w=en.CARGO / h.n_ch_trip, t=t, T=T, cls=g.cls.to_numpy(),
                        zone=en.channel_zone(t, T, h.usage), nat="frozen" if h.usage == "냉동" else "chilled"))
    return out


def work(chunk, p):
    """칸 묶음 하나 → {(구간, 용도, 표시): 합 벡터}.
    표시 = full(실제) / base(이탈 모두 누름 = 범위 안 노출) / Δ<묶음>(섀플리 몫) / M<묶음>(그 묶음만 없앨 때 줄어드는 양)
           / always(내내 범위 밖 칸) / swap(온도대 바뀐 칸: 냉장 칸이 냉동 수준이거나 그 반대 — 경계로 누르면 물리적으로 맞지 않아 따로)."""
    en.patch()
    acc = {}

    def add(key, v):
        if key in acc:
            acc[key] += v
        else:
            acc[key] = v.copy()

    for b in chunk:
        zone = en.channel_zone(b["t"], b["T"], b["usage"])
        if zone is None:
            continue
        full = en.eval_variant(b["t"], b["T"], b["lo"], b["hi"], zone, b["w"], p)
        key = (b["part"], b["usage"])
        if b["always"]:
            add(key + ("always",), full)
            continue
        if zone != ("frozen" if b["usage"] == "냉동" else "chilled"):
            add(key + ("swap",), full)
            continue
        add(key + ("full",), full)
        present = [c for c in en.CLS if (b["cls"] == c).any()]
        k = len(present)
        if not k:
            add(key + ("base",), full)
            continue
        # 섀플리: 있는 묶음의 모든 부분집합 S(살려 둔 묶음)를 계산. S 밖 묶음의 범위 밖 측정은 경계로 누른다
        f = {}
        for mask in range(2 ** k):
            if mask == 2 ** k - 1:
                f[mask] = full
                continue
            kill = np.isin(b["cls"], [present[i] for i in range(k) if not (mask >> i) & 1])
            f[mask] = en.eval_variant(b["t"], en.clamp(b["T"], b["lo"], b["hi"], kill), b["lo"], b["hi"], zone, b["w"], p)
        add(key + ("base",), f[0])
        for i, c in enumerate(present):
            phi = np.zeros(en.NV)
            for mask in range(2 ** k):
                if (mask >> i) & 1:
                    continue
                s = bin(mask).count("1")
                wgt = math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
                phi += wgt * (f[mask | (1 << i)] - f[mask])
            add(key + ("Δ" + c,), phi)
            add(key + ("M" + c,), full - f[(2 ** k - 1) & ~(1 << i)])
    return acc


def run(bundles, p, jobs):
    n = max(1, len(bundles) // (jobs * 4))
    chunks = [bundles[i:i + n] for i in range(0, len(bundles), n)]
    res = Parallel(n_jobs=jobs)(delayed(work)(c, p) for c in chunks)
    acc = {}
    for r in res:
        for k, v in r.items():
            acc[k] = acc[k] + v if k in acc else v.copy()
    return acc


def agg(acc, parts, usage, label):
    vs = [v for (pt, u, lb), v in acc.items() if pt in parts and u == usage and lb == label]
    return np.sum(vs, axis=0) if vs else np.zeros(en.NV)


def krw(v, school, items=None, paths=None):
    s = 0.0
    for i in range(en.NI):
        if items is not None and en.ITEMS[i] not in items:
            continue
        for pa, k in enumerate(en.PATHS):
            if paths is None or k in paths:
                s += v[en.krw_idx(school, i, pa)]
    return s


def prod(v, zone_items, wts, node, pos=None, dose=False):
    """가치 가중 평균 상자의 화물 ℃·분(인계 시각 평균). pos=None 이면 바깥·안쪽 반반."""
    s = 0.0
    for it in zone_items:
        i = en.ITEMS.index(it)
        ps = (0, 1) if pos is None else (pos,)
        for q in ps:
            s += wts[it] / len(ps) * v[en.pdev_idx(i, q, node, dose)]
    return s


def zone_items(usage):
    z = "frozen" if usage == "냉동" else "chilled"
    its = [it for it in en.ITEMS if en.em.ITEMS[it][0] == z]
    ws = sum(en.em.ITEMS[it][1] for it in its)
    return its, {it: en.em.ITEMS[it][1] / ws for it in its}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=30)
    ap.add_argument("--sealed", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(en.OUT, exist_ok=True)
    t0 = time.time()
    C, E, H, trip_h, sp = en.prepare(sealed=a.sealed)
    print(f"준비 {time.time() - t0:.0f}s | 운행 {C.trip.nunique()} 칸운행 {len(H)} 내내범위밖 {int(H.always.sum())}", flush=True)
    B = channel_bundles(C, H)
    parts_all = ("학습", "검증") if not a.sealed else ("봉인",)
    ntrip = {pt: C[C.part == pt].trip.nunique() for pt in ("학습", "검증", "봉인")}
    NT = sum(ntrip[pt] for pt in parts_all)

    # ---- 1단계: 공식 공기 ℃·분(팀 정의) · 사건 수
    # 온도대 바뀐 칸(냉장 칸이 냉동 수준·그 반대)은 내내 범위 밖처럼 따로 본다
    sw = {(b["trip"], b["ch"]) for b in B if not b["always"] and b["zone"] not in (None, b["nat"])}
    H["swap"] = [(t_, c_) in sw for t_, c_ in zip(H.trip, H.ch)]
    keep = H[~H.always & ~H.swap][["trip", "ch"]]
    out = C[C.cls != ""].merge(keep, on=["trip", "ch"])
    air = out.groupby(["usage", "cls"]).dev.sum()
    Ev = E.merge(H[["trip", "ch", "usage", "always", "swap"]], on=["trip", "ch"])
    Ev = Ev[~Ev.always & ~Ev.swap]
    Ev["cls"] = np.where(Ev.team_cat == en.CATS[0], np.where(Ev.precool | Ev.censored, "①기타", np.where(Ev.long, "①긴", "①짧은")),
                         np.where(Ev.team_cat == en.CATS[1], np.where(Ev.long, "②긴", "②짧은·길이모름"), "시작전"))
    nev = Ev.groupby(["usage", "cls"]).size()

    # ---- 기준 계산
    t1 = time.time()
    base_p = {}
    acc = run(B, base_p, a.jobs)
    print(f"기준 계산 {time.time() - t1:.0f}s", flush=True)

    # ---- 몬테카를로(가정 동시 무작위, sensitivity_run 과 같은 범위)
    rng = np.random.default_rng(0)
    mcs = []
    for d in range(a.mc):
        p = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in en.RANGES.items()}
        t2 = time.time()
        mcs.append(run(B, p, a.jobs))
        print(f"  MC {d + 1}/{a.mc} {time.time() - t2:.0f}s", flush=True)

    def q90(fn):
        if not mcs:
            return (np.nan, np.nan)
        x = np.array([fn(m) for m in mcs])
        return tuple(np.nanquantile(x, [.05, .95]))

    rows, item_rows, share_rows = [], [], []
    LABELS = ["Δ" + c for c in en.CLS] + ["base", "full"]
    NAME = {**{"Δ" + c: en.CLS_NOTE[c] for c in en.CLS}, "base": "범위 안 노출(이탈 없음)", "full": "합계(내내 범위 밖·온도대 바뀐 칸 제외)"}
    for usage in ("냉장", "냉동"):
        its, wts = zone_items(usage)
        for school in (False, True):
            for lb in LABELS:
                def val(acc_, lb=lb):
                    return agg(acc_, parts_all, usage, lb)
                v = val(acc)
                c = lb[1:] if lb.startswith("Δ") else None
                a_cmin = float(air.get((usage, c), 0.0)) if c else (float(air.loc[usage].drop("시작전", errors="ignore").sum()) if lb == "full" else np.nan)
                n_e = int(nev.get((usage, c), 0)) if c else np.nan
                k = krw(v, school)
                lo_, hi_ = q90(lambda m: krw(val(m), school))
                r = dict(용도=usage, 시나리오=en.SCEN[school], 묶음=NAME[lb],
                         사건수=n_e, 공기_Cmin=a_cmin, 공기_Cmin_100운행=a_cmin / NT * 100 if np.isfinite(a_cmin) else np.nan,
                         화물이겪은_공기_Cmin=v[en.O_AIR],
                         겉면_Cmin=prod(v, its, wts, 0), 속_Cmin=prod(v, its, wts, 1), 바깥상자겉면_Cmin=prod(v, its, wts, 0, pos=0),
                         원_100운행=k / NT * 100, 원_100운행_5=lo_ / NT * 100, 원_100운행_95=hi_ / NT * 100,
                         원_사건당=k / n_e if c and n_e else np.nan,
                         원_공기1000Cmin당=k / a_cmin * 1000 if c and a_cmin > 0 else np.nan,
                         원_100운행_그묶음만없앨때=krw(agg(acc, parts_all, usage, "M" + c), school) / NT * 100 if c else np.nan)
                for pay in en.PAYERS:
                    r["부담_" + pay + "_100운행"] = krw(v, school, paths=[x for x in en.PATHS if en.PAY[x] == pay]) / NT * 100
                rows.append(r)
                # 품목별(주요 묶음만)
                if lb in ("Δ①긴", "Δ①짧은", "Δ②긴", "Δ②짧은·길이모름", "base", "full"):
                    for it in its:
                        i = en.ITEMS.index(it)
                        ki = krw(v, school, items=[it])
                        lo_i, hi_i = q90(lambda m, it=it: krw(val(m), school, items=[it]))
                        item_rows.append(dict(용도=usage, 시나리오=en.SCEN[school], 품목=it, 묶음=NAME[lb], 원_100운행=ki / NT * 100,
                                              원_100운행_5=lo_i / NT * 100, 원_100운행_95=hi_i / NT * 100,
                                              겉면_Cmin=(v[en.pdev_idx(i, 0, 0)] + v[en.pdev_idx(i, 1, 0)]) / 2,
                                              속_Cmin=(v[en.pdev_idx(i, 0, 1)] + v[en.pdev_idx(i, 1, 1)]) / 2,
                                              **{"부담_" + pay: krw(v, school, items=[it], paths=[x for x in en.PATHS if en.PAY[x] == pay]) / NT * 100
                                                 for pay in en.PAYERS}))
        # ---- H(가): 묶음별 전달 몫(화물 ℃·분 ÷ 화물이 겪은 공기 ℃·분), 시나리오와 무관
        for c in en.CLS:
            def shares(acc_, c=c):
                v = agg(acc_, parts_all, usage, "Δ" + c)
                A = v[en.O_AIR]; Ad = abs(v[en.O_AIR + 1])
                return dict(겉면=prod(v, its, wts, 0) / A, 속=prod(v, its, wts, 1) / A, 바깥겉면=prod(v, its, wts, 0, pos=0) / A,
                            바깥속=prod(v, its, wts, 1, pos=0) / A,
                            열량_겉면=abs(prod(v, its, wts, 0, dose=True)) / Ad, 열량_속=abs(prod(v, its, wts, 1, dose=True)) / Ad) if A > 0 else {}
            s = shares(acc)
            if not s:
                continue
            r = dict(용도=usage, 묶음=en.CLS_NOTE[c], 사건수=int(nev.get((usage, c), 0)), 공기_Cmin=float(air.get((usage, c), 0.0)),
                     화물이겪은_공기_Cmin=agg(acc, parts_all, usage, "Δ" + c)[en.O_AIR])
            for k_, x in s.items():
                r[k_ + "_몫"] = x
                if mcs:
                    xs = np.array([shares(m).get(k_, np.nan) for m in mcs])
                    r[k_ + "_5"], r[k_ + "_95"] = np.nanquantile(xs, [.05, .95])
            share_rows.append(r)

    T = pd.DataFrame(rows); I = pd.DataFrame(item_rows); S = pd.DataFrame(share_rows)
    save(T, "번역표_묶음별.csv")
    save(I, "번역표_품목별.csv")
    save(S, "짧은이탈_전달몫.csv")

    # ---- 내내 범위 밖 칸(손실 아님, 따로)
    AO = []
    for usage in ("냉장", "냉동"):
        for lb, nm, sel in (("always", "내내 범위 밖(팀 정의상 손실 아님)", H.always), ("swap", "온도대 바뀐 칸(설정 문제, 범위 안 측정 있음)", H.swap)):
            v = agg(acc, parts_all, usage, lb)
            ks = H[sel & (H.usage == usage)][["trip", "ch"]]
            AO.append(dict(용도=usage, 구분=nm, 칸운행=len(ks),
                           공기_Cmin=float(C[C.cls != ""].merge(ks, on=["trip", "ch"]).dev.sum()),
                           **{f"원_100운행_{en.SCEN[s]}": krw(v, s) / NT * 100 for s in (False, True)}))
    save(pd.DataFrame(AO), "내내범위밖_따로.csv")

    # ---- 학습·검증 구간 점검(같은 수준인지)
    CK = []
    for pt in parts_all:
        for usage in ("냉장", "냉동"):
            for school in (False, True):
                v = agg(acc, (pt,), usage, "full")
                CK.append(dict(구간=pt, 용도=usage, 시나리오=en.SCEN[school], 운행=ntrip[pt], 원_100운행=krw(v, school) / ntrip[pt] * 100,
                               긴이탈_원_100운행=krw(agg(acc, (pt,), usage, "Δ①긴"), school) / ntrip[pt] * 100,
                               짧은이탈_원_100운행=krw(agg(acc, (pt,), usage, "Δ①짧은"), school) / ntrip[pt] * 100))
    save(pd.DataFrame(CK), "구간점검_학습검증.csv")
    pd.set_option("display.width", 250)
    print(T[["용도", "시나리오", "묶음", "사건수", "공기_Cmin", "겉면_Cmin", "속_Cmin", "원_100운행", "원_100운행_5", "원_100운행_95", "원_사건당", "원_공기1000Cmin당"]].round(1).to_string(index=False))
    print(S.round(4).to_string(index=False))
    print(pd.DataFrame(AO).round(0).to_string(index=False))
    print(pd.DataFrame(CK).round(0).to_string(index=False))
    print(f"끝 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
