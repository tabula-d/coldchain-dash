r"""지표 바꾸기(결정 E)·위험 점수(지표)·H(다) 하한 아래 짧은 이탈·기록 신뢰 (2026-11-29).

모두 실데이터 운행번호 순 0~80%(학습 + 검증)에서만 계산한다. 봉인 구간은 --sealed 로만(지표라 고를 값이 없어 같은 식 그대로).
E   회사 행 단위 이탈률(온도상태 '이탈' 행 비율) 대 채널 운행 단위 비율 대 공기 ℃·분(팀 정의 team_def) 대 긴 이탈 수(1안 long_exc)
    대 설정 문제 칸 비율(팀 정의 '내내 범위 밖'). 행 단위가 무엇을 가리는지 본다.
위험 점수(지표, 상품 아님)  칸 운행마다 ① 운행 중 손실 100 ℃·분 = 1점 + 긴 이탈 1건 = 1점 + 설정 문제(내내 범위 밖) = 1점. 운행 점수 = 칸 합.
H(다)  냉장 짧은 이탈(1안: 길이를 알고 30분 미만, 예냉 제외) 중 시작 분이 하한 아래인 몫과 그 ℃·분
기록 신뢰  칸 운행별 기록 공백·센서 이상 코드·값 고정·스파이크·불가능값·늦은 시작/이른 끝·불규칙 간격,
          그리고 이탈 사건이 신뢰 낮은 구간(공백·표시 기록 ±5분)에 걸친 비율. 백필(늦게 도착한 기록)은 실데이터에 서버 수신 시각이
          없어 알 수 없다 → 가상데이터(v2.7 enriched 학습·검증 배경)의 정답 사건으로 '기록만으로 보이나'를 잰다.
실행: PYTHONPATH=. .venv\Scripts\python -m 이도겸.alarm.indicators [--sealed]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

from 이도겸.alarm import data as D
from 이도겸.loss.team_def import CATS, classify, load_long

SYN = os.path.join(D.ROOT, "out", "v27_splits")
TRUST_PAD = 5


def team_channels(ids):
    C = classify(load_long())
    C = C[C.trip.isin(ids)]
    g = C.groupby(["trip", "ch"], sort=False)
    T = pd.DataFrame(dict(usage=g.usage.first(), meas=g.meas.sum(), outm=(C.meas & ~C.inr).groupby([C.trip, C.ch]).sum(),
                          anyin=g.inr.max(), dev=g.dev.sum()))
    for c in CATS:
        T[c] = C[C.cat == c].groupby(["trip", "ch"]).dev.sum().reindex(T.index).fillna(0)
    T["always"] = ~T.anyin & (T.meas > 0)
    return T, C


def indicator_E(raw, T, Elong, ids):
    """행 단위 대 채널 단위 대 ℃·분 대 긴 이탈 대 설정 문제 칸 — 냉장·냉동·전체."""
    r = raw[raw.trip.isin(ids)]
    rows = [dict(지표="회사 행 단위 이탈률(온도상태 '이탈' 행 / 전체 행)", 전체=float((r.status == "이탈").mean()))]
    lg = Elong.groupby(["trip", "ch"]).size()
    T = T.assign(n_long=lg.reindex(T.index).fillna(0).to_numpy())
    for u in ("냉장", "냉동", None):
        x = T if u is None else T[T.usage == u]
        col = "전체" if u is None else u
        vals = {
            "칸 기록 단위 이탈률(범위 밖 측정 / 측정)": x.outm.sum() / x.meas.sum(),
            "칸 운행 단위: 범위 밖 기록이 하나라도 있는 칸 비율": (x.outm > 0).mean(),
            "칸 운행 단위: ① 운행 중 손실이 있는 칸 비율": (x[CATS[0]] > 0).mean(),
            "칸 운행 단위: 긴 이탈(1안)이 있는 칸 비율": (x.n_long > 0).mean(),
            "칸 운행 단위: 설정 문제 칸(내내 범위 밖) 비율": x.always.mean(),
            "범위 밖 기록 중 설정 문제 칸에서 나온 몫": x.outm[x.always].sum() / max(x.outm.sum(), 1),
            "벗어난 양(℃·분) 중 설정 문제 칸 몫": x.dev[x.always].sum() / max(x.dev.sum(), 1e-9),
            "① 운행 중 손실 ℃·분(합)": x[CATS[0]].sum(),
            "② 운행 종료 직전 손실 ℃·분(합)": x[CATS[1]].sum(),
            "내내 범위 밖 ℃·분(합, 손실 아님)": x[CATS[3]].sum(),
            "긴 이탈 수(1안, 예냉 제외)": x.n_long.sum(),
            "칸 운행 수": len(x),
        }
        for k, v in vals.items():
            hit = [d for d in rows if d["지표"] == k]
            if hit:
                hit[0][col] = float(v)
            else:
                rows.append({"지표": k, col: float(v)})
    return pd.DataFrame(rows)[["지표", "냉장", "냉동", "전체"]], T


def risk_score(T, raw, ids):
    """위험 점수(지표): 칸 운행 = ①/100 + 긴 이탈 수 + 설정 문제(0/1). 운행 = 칸 합. 행 단위 이탈률 순위와 비교."""
    T = T.assign(점수=T[CATS[0]] / 100.0 + T.n_long + T.always.astype(float))
    tr = T.groupby(level=0).agg(점수=("점수", "sum"), 운행중손실=(CATS[0], "sum"), 긴이탈=("n_long", "sum"), 설정문제=("always", "max"))
    r = raw[raw.trip.isin(ids)]
    tr["행단위_이탈률"] = (r.status == "이탈").groupby(r.trip).mean().reindex(tr.index)
    n10 = max(int(round(len(tr) * .1)), 1)
    top_s = set(tr.점수.nlargest(n10).index); top_r = set(tr.행단위_이탈률.nlargest(n10).index)
    q = tr.점수.quantile([.5, .75, .9, .95, .99])
    summ = [
        ("운행 수", len(tr)), ("점수 0인 운행 비율", (tr.점수 == 0).mean()),
        ("점수 중앙·75·90·95·99%", " / ".join(f"{v:.2f}" for v in q)),
        ("상위 10% 운행이 가진 ① 운행 중 손실 ℃·분 몫", tr.loc[list(top_s), "운행중손실"].sum() / max(tr.운행중손실.sum(), 1e-9)),
        ("상위 10% 운행이 가진 긴 이탈 몫", tr.loc[list(top_s), "긴이탈"].sum() / max(tr.긴이탈.sum(), 1)),
        ("점수 대 행 단위 이탈률 순위상관(스피어만)", tr.점수.corr(tr.행단위_이탈률, method="spearman")),
        ("상위 10% 겹침(점수 대 행 단위)", len(top_s & top_r) / n10),
        ("행 단위 상위 10% 중 설정 문제만 있고 ① 손실·긴 이탈이 없는 운행 비율",
         float(((tr.loc[list(top_r), "설정문제"]) & (tr.loc[list(top_r), "운행중손실"] == 0) & (tr.loc[list(top_r), "긴이탈"] == 0)).mean())),
        ("행 단위 상위 10%가 가진 ① 운행 중 손실 ℃·분 몫", tr.loc[list(top_r), "운행중손실"].sum() / max(tr.운행중손실.sum(), 1e-9)),
    ]
    return tr, pd.DataFrame(summ, columns=["항목", "값"])


def indicator_H(E, G):
    """냉장 짧은 이탈(길이 앎, 30분 미만): 상한 위 대 하한 아래. 예냉 제외(1안 채점 집합)와 포함 둘 다."""
    X = D.event_minutes(E, G)
    rows = []
    for nm, sel in (("예냉 제외(1안 채점 집합)", ~X.precool), ("예냉 포함", X.precool | ~X.precool)):
        x = X[sel & (X.kind == "chilled") & ~X.long & ~X.censored]
        for side, m in (("상한 위", x.dir_hi), ("하한 아래", ~x.dir_hi)):
            y = x[m]
            rows.append({"집합": nm, "방향": side, "사건": len(y), "사건_몫": len(y) / max(len(x), 1), "℃분_합": y.cmin.sum(),
                         "℃분_몫": y.cmin.sum() / max(x.cmin.sum(), 1e-9), "℃분_중앙": y.cmin.median(), "길이_중앙": y.length.median()})
    return pd.DataFrame(rows)


def trust_real(raw, L, R, E, G, ids):
    """실데이터 기록 신뢰: 칸 운행 비율과, 이탈 사건이 신뢰 낮은 구간에 걸친 비율."""
    Rr = R[R.vid.isin(ids)]
    r = raw[raw.trip.isin(ids)].sort_values(["trip", "t_s"])
    st = r.groupby("trip").t_s.diff()
    short = (st < 45).groupby(r.trip).sum()
    Rr = Rr.assign(short_step=short.reindex(Rr.vid).to_numpy())
    flags = {
        "기록 공백(간격 2분 초과) 있음": Rr.gap2 > 0,
        "긴 공백(10분 초과) 있음": Rr.max_gap > 10,
        "센서 이상 코드(−300℃ 미만·100℃ 초과) 있음": Rr.sensor_err > 0,
        "값 없음(빈칸) 있음": Rr.missing > 0,
        "불가능값(−40℃ 미만·50℃ 초과) 있음": Rr.implausible > 0,
        "스파이크(10℃ 튀고 돌아옴) 있음": Rr.n_spike > 0,
        "값 고정(같은 값 60분 이상) 있음": Rr.n_flat > 0,
        "늦은 시작(첫 기록 10분 뒤)": Rr.cut_start.astype(bool),
        "이른 끝(운행시간보다 10분 넘게 일찍 끝남)": Rr.cut_end.astype(bool),
        "불규칙 간격(45초 미만, 운행 단위)": Rr.short_step > 0,
    }
    any_ = np.zeros(len(Rr), bool)
    rows = []
    for k, v in flags.items():
        v = v.fillna(False).to_numpy(bool); any_ |= v
        rows.append(dict(항목=k, 칸운행_비율=v.mean(), 칸운행=int(v.sum())))
    rows.append(dict(항목="하나라도 있음", 칸운행_비율=any_.mean(), 칸운행=int(any_.sum())))
    # 분 단위 신뢰 낮음: 격자에서 기록이 빈 분(공백·센서 이상) + 팀 전처리가 표시한 기록(값 고정·스파이크·불가능값) ±5분
    low = ~G.obs.to_numpy().copy()
    Lf = L[L.vid.isin(ids) & (L.prep.isin(["값 고정", "스파이크", "비현실 값"]))]
    if len(Lf):
        first = G.groupby(["trip", "ch"]).agg(i0=("m", lambda s: s.index[0]), m0=("m", "first"), n=("m", "size"))
        f = first.reindex(pd.MultiIndex.from_arrays([Lf.vid, Lf.ch]))
        pos = f.i0.to_numpy() + np.round(Lf.t_min.to_numpy()) - f.m0.to_numpy()
        ok = np.isfinite(pos) & (np.round(Lf.t_min.to_numpy()) - f.m0.to_numpy() < f.n.to_numpy())
        low[pos[ok].astype(int)] = True
    # 격자 앞뒤 끝 밖으로 번지지 않게 채널마다 팽창
    key = G.key.to_numpy()
    lowd = pd.Series(low.astype(float)).groupby(key).transform(
        lambda s: s.rolling(2 * TRUST_PAD + 1, center=True, min_periods=1).max()).to_numpy() > 0
    cs = np.r_[0, np.cumsum(lowd)]
    X = D.event_minutes(E[~E.precool], G)
    X["low"] = (cs[X.i1.to_numpy() + 1] - cs[X.i0.to_numpy()]) > 0
    rows += [dict(항목="이탈 사건(예냉 제외) 중 신뢰 낮은 구간에 걸친 비율", 칸운행_비율=X.low.mean(), 칸운행=int(X.low.sum())),
             dict(항목="긴 이탈 중 신뢰 낮은 구간에 걸친 비율", 칸운행_비율=X[X.long].low.mean(), 칸운행=int(X[X.long].low.sum())),
             dict(항목="이탈 ℃·분 중 신뢰 낮은 구간에 걸친 사건 몫", 칸운행_비율=X.cmin[X.low].sum() / max(X.cmin.sum(), 1e-9), 칸운행=np.nan),
             dict(항목="백필(늦게 도착한 기록)", 칸운행_비율=np.nan, 칸운행=np.nan)]
    return pd.DataFrame(rows)


def trust_synth():
    """가상데이터(enriched, 학습·검증 배경)의 공백·백필 정답 사건이 기록(분 단위 시계열)만으로 보이는가, 도착 시각이 있으면 보이는가."""
    rows = []
    for part in ("train", "val"):
        d = os.path.join(SYN, part, "enriched")
        if not os.path.exists(os.path.join(d, "events.csv")):
            continue
        E = pd.read_csv(os.path.join(d, "events.csv"), usecols=["trip", "ch", "type", "onset_min", "end_min"])
        E = E[E.type.isin(["data_gap", "gap_backfill"])]
        M = pd.read_csv(os.path.join(d, "minute_labels.csv"), usecols=["trip", "ch", "t_min", "rec_state", "quality_state"], low_memory=False)
        A = pd.read_csv(os.path.join(d, "arrivals.csv"))
        tm = M.groupby("trip").t_min.apply(lambda s: np.unique(np.round(s.to_numpy(), 3)))
        late = A[A.arrival_min - A.t_min > 0.5].groupby("trip").t_min.apply(np.asarray)
        for r in E.itertuples():
            t = tm.get(r.trip, np.array([]))
            w = t[(t >= r.onset_min - 2) & (t <= r.end_min + 2)]
            vis = (len(w) < 2) or (np.diff(w).max() > 2 if len(w) > 1 else True)
            lt = late.get(r.trip, np.array([]))
            arr = bool(((lt >= r.onset_min) & (lt <= r.end_min)).any())
            rows.append(dict(구간=part, 유형=r.type, 길이=r.end_min - r.onset_min, 기록만으로_보임=vis, 도착시각으로_보임=arr or vis))
        q = M[M.quality_state == "공백·백필"]
        rows.append(dict(구간=part, 유형="(분) 공백·백필 상태 분 중 기록이 정상처럼 보이는 비율", 길이=np.nan,
                         기록만으로_보임=float((q.rec_state == "정상").mean()) if len(q) else np.nan, 도착시각으로_보임=np.nan))
    X = pd.DataFrame(rows)
    ev = X[X.유형.isin(["data_gap", "gap_backfill"])]
    S = ev.groupby("유형").agg(사건=("길이", "size"), 길이_중앙=("길이", "median"), 기록만으로_보이는_비율=("기록만으로_보임", "mean"),
                              도착시각까지_쓰면_보이는_비율=("도착시각으로_보임", "mean")).reset_index()
    S["유형"] = S.유형.map({"data_gap": "공백(기록 유실)", "gap_backfill": "백필(늦게 도착)"})
    extra = X[~X.유형.isin(["data_gap", "gap_backfill"])]
    return S, extra


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed", action="store_true")
    a = ap.parse_args(argv)
    raw, L, R = D.load()
    P = D.split_ids(raw)
    parts = ["봉인"] if a.sealed else ["학습", "검증"]
    sfx = "봉인" if a.sealed else "0-80"
    ids = np.concatenate([P[p] for p in parts])
    EG = [D.grid_part(L, P[p], p) for p in parts]
    Es = [e for e, _ in EG]
    T, _ = team_channels(ids)
    Elong = pd.concat([e[e.long & ~e.precool] for e in Es])
    tabE, T = indicator_E(raw, T, Elong, ids)
    tabE.to_csv(os.path.join(D.OUT, f"E_지표비교_{sfx}.csv"), index=False, encoding="utf-8-sig")
    print(tabE.round(4).to_string(index=False))
    tr, summ = risk_score(T, raw, ids)
    tr.round(3).to_csv(os.path.join(D.OUT, f"E_위험점수_운행_{sfx}.csv"), encoding="utf-8-sig")
    summ.to_csv(os.path.join(D.OUT, f"E_위험점수_요약_{sfx}.csv"), index=False, encoding="utf-8-sig")
    print(summ.to_string(index=False))
    H = pd.concat([indicator_H(E_, G_).assign(구간=p) for p, (E_, G_) in zip(parts, EG)])
    Hs = H.groupby(["집합", "방향"])[["사건", "℃분_합"]].sum().reset_index()
    for c, tot in (("사건", "사건"), ("℃분_합", "℃분_합")):
        Hs[c + "_몫"] = Hs[c] / Hs.groupby("집합")[tot].transform("sum")
    Hs.to_csv(os.path.join(D.OUT, f"H다_냉장짧은이탈_방향_{sfx}.csv"), index=False, encoding="utf-8-sig")
    print(Hs.round(3).to_string(index=False))
    TR = pd.concat([trust_real(raw, L, R, E_, G_, P[p]).assign(구간=p) for p, (E_, G_) in zip(parts, EG)])
    TR.to_csv(os.path.join(D.OUT, f"기록신뢰_실데이터_{sfx}.csv"), index=False, encoding="utf-8-sig")
    print(TR.round(4).to_string(index=False))
    if not a.sealed:
        S, extra = trust_synth()
        S.to_csv(os.path.join(D.OUT, "기록신뢰_가상_공백백필_검출.csv"), index=False, encoding="utf-8-sig")
        print(S.round(3).to_string(index=False)); print(extra.to_string(index=False))


if __name__ == "__main__":
    main()
