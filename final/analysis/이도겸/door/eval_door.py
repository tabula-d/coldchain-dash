"""문 열림 추적 가능성 평가 (이도겸, 2026-11-27).

1) 가상데이터(v2.5 context 모드: 정차·문 개방을 전부 물리 계산에 넣어 정답과 상황 정보가 온도와 맞음)로 탐지기를 채점한다.
   - 정답 단위 = '문 열림 묶음'(같은 정차에서 3분 안에 이어진 개방). 탐지는 '짧은 열 유입'만 문 열림 추정으로 센다.
   - 배경 실제 운행에도 (정답 없는) 실제 문 열림이 있다. 그래서 같은 탐지기를 배경 온도(T_bg)에 돌려 ±3분 안에 같이 잡힌 것은
     '배경 사건(원인 모름)'으로 빼고, 남은 것만 맞음/오탐으로 센다.
   - 문턱은 앞 절반 운행에서 고르고(F1 최대) 뒤 절반에서 보고한다(순환 방지).
2) 기록 방식 비교: 1분 '첫 값'(기본) 대 1분 '최댓값'(10초 기록을 1분으로 줄일 때 최고값을 남기는 경우 — 더 촘촘한 기록의 대리).
3) 상황 정보(정차 여부) 결합: 정차 중 탐지만 남기면 정밀도가 얼마나 오르나.
4) 실데이터 평가 구간(운행번호 순 뒤 20%)에 같은 문턱을 적용해 시간당 '문 열림 추정' 수를 낸다.

실행: python -m 이도겸.door.eval_door --cache <real_raw_L_runs.pkl> --weather <weather.pkl> --out <폴더>
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from 이도겸.door.detect import Params, detect_long
from 이도겸.synth.generate import run

OTHER = ["defrost", "unit_off_stop", "idle_stop", "failure", "degradation", "precool", "overcool", "tamper_flat", "tamper_offset",
         "sensor_error", "sensor_drift", "data_gap", "gap_backfill"]


def door_episodes(E):
    """문 개방 정답(채널별) → 3분 안에 이어진 개방을 묶은 '문 열림 묶음'."""
    D = E[E.type.eq("door_open")].copy()
    D["p"] = D.params.apply(json.loads)
    rows = []
    for (v, ch), g in D.sort_values("onset_min").groupby(["trip", "ch"]):
        cur = None
        for r in g.itertuples():
            if cur and r.onset_min - cur["end"] <= 3.0:
                cur["end"] = max(cur["end"], r.end_min); cur["open_min"] += r.end_min - r.onset_min
                cur["degree"] = max(cur["degree"], r.p["degree"]); cur["unit_off"] |= bool(r.p.get("unit_off"))
                cur["box_return"] |= bool(r.p.get("box_return")); cur["n"] += 1
            else:
                if cur:
                    rows.append(cur)
                cur = dict(vid=v, ch=ch, on=r.onset_min, end=r.end_min, open_min=r.end_min - r.onset_min, degree=r.p["degree"],
                           unit_off=bool(r.p.get("unit_off")), box_return=bool(r.p.get("box_return")), n=1)
        if cur:
            rows.append(cur)
    return pd.DataFrame(rows)


def label(Dt, Db, DE, E):
    """탐지 Dt(합성 온도)에 이름표: door / bg / <다른 사건 유형> / fp."""
    lab = np.full(len(Dt), "fp", object)
    ep = {k: g for k, g in DE.groupby(["vid", "ch"])}
    bg = {k: g.onset.values for k, g in Db.groupby(["vid", "ch"])}
    oth = {k: g for k, g in E[E.type.isin(OTHER)].groupby(["trip", "ch"])}
    match = np.full(len(Dt), -1)
    extra = [[] for _ in range(len(Dt))]
    for j, r in enumerate(Dt.itertuples()):
        key = (r.vid, r.ch)
        # 2차 점검: 배경 사건 제외를 문 열림 맞춤보다 먼저 한다. 전에는 맞춤을 먼저 해서 배경과 겹친 오탐만 빠지고
        #  배경과 겹친 '맞음'(41%)은 남아 정밀도가 부풀었다
        b = bg.get(key)
        if b is not None and np.any(np.abs(b - r.onset) <= 3):
            lab[j] = "bg"
            continue
        g = ep.get(key)
        if g is not None:
            # 엄격 기준: 탐지 시작이 문 열림 묶음 시작 −2~+5분 안. (구간 겹침 기준은 탐지 구간이 중앙 11분이라 정답 시각을
            #  45~90분 옮겨도 18~33%가 '맞음'이 되어 너무 너그러웠다. 엄격 기준의 우연 수준은 6~12%)
            h = np.flatnonzero((r.onset >= g.on.values - 2) & (r.onset <= g.on.values + 5))
            if len(h):
                lab[j] = "door"; match[j] = g.index.values[h[0]]
                continue
        o = oth.get(key)
        if o is not None:
            h = o[(r.onset >= o.onset_min - 2) & (r.onset <= o.end_min + 3)]
            if len(h):
                lab[j] = h.type.iat[0]
    return lab, match, extra


def score(S, E, DE, trips, p, ctx=None):
    L = S[S.vid.isin(trips)]
    Dt = detect_long(L, p); Db = detect_long(L, p, col="T_bg")
    Dt = Dt[Dt.cls.eq("짧은 열 유입")].reset_index(drop=True); Db = Db[Db.cls.eq("짧은 열 유입")]
    lab, match, extra = label(Dt, Db, DE[DE.vid.isin(trips)], E[E.trip.isin(trips)])
    Dt["lab"] = lab; Dt["match"] = match; Dt["extra"] = extra
    if ctx is not None:
        st = {v: g for v, g in ctx[ctx.trip.isin(trips)].groupby("trip")}
        def stopped(r):
            g = st.get(r.vid)
            if g is None:
                return False
            w = g[(g.t_min >= r.onset - 1) & (g.t_min <= r.onset + 2)]
            return bool(w.stopped.max()) if len(w) else False
        Dt["stopped"] = [stopped(r) for r in Dt.itertuples()]
    de = DE[DE.vid.isin(trips)].copy()
    # 재현율도 대칭으로: 배경 탐지(시작 −3~+5분)와 겹치는 문 열림 묶음은 '원인 모름'과 섞여 분모에서 뺀다
    bgo = {k: g.onset.values for k, g in Db.groupby(["vid", "ch"])}
    amb = []
    for v, c, o in zip(de.vid, de.ch, de.on):
        b_ = bgo.get((v, c))
        amb.append(bool(b_ is not None and np.any((b_ >= o - 3) & (b_ <= o + 5))))
    de["ambig"] = amb
    de["hit"] = de.index.isin(set(Dt.match[Dt.match >= 0]) | {x for xs in Dt.extra for x in xs})
    return Dt, de


def prf(Dt, de, gate=False):
    de = de[~de.ambig] if "ambig" in de else de
    X = Dt[Dt.lab != "bg"]
    if gate:
        X = X[X.stopped]
        hit = set(X.match[X.match >= 0]) | {x for xs in X.extra for x in xs}
        rec = de.index.isin(hit).mean()
    else:
        rec = de.hit.mean()
    prec = (X.lab == "door").mean() if len(X) else np.nan
    return float(prec), float(rec), (2 * prec * rec / (prec + rec)) if prec + rec > 0 else 0.0


def main(argv=None):
    from 이도겸.sealguard import require_open; require_open("door/eval_door.py")   # 사전 등록 변경 25
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220)
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--weather", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=800); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    raw, L0, R0 = pickle.load(open(a.cache, "rb")); W = pd.read_pickle(a.weather)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {}
    report = []
    for agg in ("first", "max"):
        S, E, T, meta = run(a.n, a.seed, "context", agg, "openmeteo", str(out / f"synth_{agg}"), L0, R0, W)
        ctx = pd.read_csv(out / f"synth_{agg}" / "context.csv", usecols=["trip", "t_min", "stopped", "t_amb"])
        DE = door_episodes(E)
        trips = np.sort(T.trip.unique()); tune, test = trips[: len(trips) // 2], trips[len(trips) // 2:]
        # 1) 문턱 고르기(앞 절반)
        grid = []
        for r1 in (0.4, 0.5, 0.7, 1.0):
            for amin in (0.6, 1.0, 1.5):
                for r3m in (2.0, 99.0):                     # 99 = 3분 상승 조건 끔
                    p = Params(r1=r1, r2=r1 * 1.4, r3=r1 * r3m, a_min=amin)
                    Dt, de = score(S, E, DE, tune, p)
                    grid.append((r1, amin, r3m, *prf(Dt, de)))
        G = pd.DataFrame(grid, columns=["r1", "a_min", "r3배수", "정밀도", "재현율", "F1"])
        best = G.sort_values("F1").iloc[-1]
        p = Params(r1=float(best.r1), r2=float(best.r1) * 1.4, r3=float(best.r1) * float(best.r3배수), a_min=float(best.a_min))
        report.append(f"\n## 기록 방식 = 1분 {agg}\n문턱 고르기(앞 절반):\n" + G.round(3).to_string(index=False))
        # 2) 뒤 절반 보고
        Dt, de = score(S, E, DE, test, p, ctx)
        P0, R0_, F0 = prf(Dt, de); P1, R1, F1 = prf(Dt, de, gate=True)
        # 운행 묶음 부트스트랩 95% 구간(200회)
        rb = np.random.default_rng(0); tv = np.array(sorted(set(test)))   # 문 열림이 없는 운행(탐지는 모두 오탐)도 포함
        bs = []
        for _ in range(200):
            pick = rb.choice(tv, len(tv), replace=True)
            cnt = pd.Series(pick).value_counts()
            Db_ = pd.concat([Dt[Dt.vid == v] for v in cnt.index for _k in range(cnt[v])], ignore_index=True)
            de_ = pd.concat([de[de.vid == v] for v in cnt.index for _k in range(cnt[v])])
            de_ = de_.reset_index(drop=False)
            m_ = set(Db_.match[Db_.match >= 0])
            de_["hit"] = de_["index"].isin(m_)
            bs.append(prf(Db_.assign(match=-1), de_.drop(columns=["index"]))[:1] + (float(de_[~de_.ambig].hit.mean()),))
        bs = np.array(bs)
        ci = dict(정밀도_95=[round(float(np.percentile(bs[:, 0], 2.5)), 3), round(float(np.percentile(bs[:, 0], 97.5)), 3)],
                  재현율_95=[round(float(np.percentile(bs[:, 1], 2.5)), 3), round(float(np.percentile(bs[:, 1], 97.5)), 3)])
        # 우연 수준: 정답 시각을 ±45·±90분 옮겨도 '맞음'이 되는 비율
        Xn = Dt[Dt.lab != "bg"]; ep_ = {k: g for k, g in de.groupby(["vid", "ch"])}
        def chance(sh):
            c = sum(1 for r in Xn.itertuples() if (g := ep_.get((r.vid, r.ch))) is not None
                    and np.any((r.onset >= g.on.values + sh - 2) & (r.onset <= g.on.values + sh + 5)))
            return round(c / max(len(Xn), 1), 3)
        res_chance = {sh: chance(sh) for sh in (-90, -45, 45, 90)}
        res[agg] = dict(params=dict(r1=p.r1, a_min=p.a_min, r3=p.r3), 우연_정밀도=res_chance, 구간=ci,
                        모호_묶음_제외=int(de.ambig.sum()), 정밀도=round(P0, 3), 재현율=round(R0_, 3), F1=round(F0, 3),
                        정차결합_정밀도=round(P1, 3), 정차결합_재현율=round(R1, 3), 정차결합_F1=round(F1, 3),
                        문열림묶음=len(de), 탐지=int((Dt.lab != "bg").sum()), 배경사건=int((Dt.lab == "bg").sum()))
        conf = Dt[Dt.lab != "bg"].lab.value_counts(normalize=True).round(3)
        amb = ctx.set_index(["trip", "t_min"]).t_amb
        de["gap"] = [amb.get((v, float(np.floor(o))), np.nan) for v, o in zip(de.vid, de.on)]
        kinds = S.drop_duplicates(["vid", "ch"]).set_index(["vid", "ch"]).kind
        de["kind"] = [kinds.get((v, c)) for v, c in zip(de.vid, de.ch)]
        pz = {(int(r.trip), int(z.split(":")[0][2:])): z.split(":")[1] for r in T.itertuples() for z in str(r.probe_zones).split(",") if ":" in z}
        de["probe"] = [pz.get((v, c), "?") for v, c in zip(de.vid, de.ch)]
        de["dur_bin"] = pd.cut(de.open_min, [0, 1, 3, 10, 1e9], labels=["1분 이하", "1~3분", "3~10분", "10분 초과"])
        by = lambda c: de[~de.ambig].groupby(c, observed=True).hit.agg(["mean", "size"]).round(3).rename(columns={"mean": "재현율", "size": "묶음"})
        report.append(f"\n뒤 절반 결과: {json.dumps(res[agg], ensure_ascii=False)}\n탐지 내역(배경 제외):\n{conf.to_string()}")
        for c, name in (("dur_bin", "열린 시간"), ("kind", "칸"), ("probe", "센서 위치(F 냉각기 쪽, M 중앙, RT 문 쪽 위)"),
                        ("unit_off", "하역 중 냉동기 끔"), ("degree", "문(0.5 측문, 1 후문)"), ("box_return", "빈 상자 회수 개방 포함")):
            report.append(f"\n재현율 — {name}:\n{by(c).to_string()}")
        if agg == "first":
            best_p = p
            Dt.to_csv(out / "detections_test.csv", index=False, encoding="utf-8-sig")
            de.to_csv(out / "door_episodes_test.csv", index=False, encoding="utf-8-sig")
    # 4) 실데이터 평가 구간
    trips = np.sort(raw.trip.unique()); ev = set(trips[int(len(trips) * 0.8):])
    Lr = L0[L0.vid.isin(ev)][["vid", "ch", "t_min", "T", "kind"]]
    Dr = detect_long(Lr, best_p)
    hours = Lr.groupby(["vid", "ch", "kind"]).t_min.agg(lambda s: (s.max() - s.min() + 1) / 60).groupby("kind").sum()
    sh = Dr[Dr.cls.eq("짧은 열 유입")]
    real = pd.DataFrame({"짧은 열 유입(문 열림 추정)/시간": sh.groupby("kind").size() / hours,
                         "지속 상승/시간": Dr[Dr.cls.eq("지속 상승")].groupby("kind").size() / hours,
                         "상승폭 중앙": sh.groupby("kind").rise.median(), "최대 1분 상승 중앙": sh.groupby("kind").max_rate.median(),
                         "절반 회복 중앙(분)": sh.groupby("kind").half_rec.median()}).round(2)
    report.append("\n## 실데이터 평가 구간(뒤 20%) 적용\n" + real.to_string())
    txt = "\n".join(report)
    (out / "door_eval.txt").write_text(txt, encoding="utf-8")
    json.dump(res, open(out / "door_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    real.to_csv(out / "real_eval_door.csv", encoding="utf-8-sig")
    print(txt)


if __name__ == "__main__":
    main()
