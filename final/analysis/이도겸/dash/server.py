"""데이터셋·학습 결과 대시보드 (콜드아이 관제 화면 구성을 따름).

  .venv\\Scripts\\python -m 이도겸.dash            # http://127.0.0.1:8050
  .venv\\Scripts\\python -m 이도겸.dash --port 8060

읽는 곳(쓰지 않음):
  데이터셋 = meta.json이 있는 폴더(이도겸/data/*, out/*). synthetic_trips.csv가 있어야 운행 화면이 나온다
             (csv는 git에 안 올라가므로 generate.py로 다시 만든다). 실데이터 data/raw/temperature_3months.csv도 고를 수 있다.
  학습 결과 = out/runs/*/ (runlog.RunLogger가 쓰는 형식)
추가 패키지 없음(표준 라이브러리 + pandas). 이 PC 안에서만 열린다(127.0.0.1).
"""
import argparse
import glob
import json
import math
import os
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

from 이도겸.dash.runlog import ROOT, RUNS_DIR, _clean

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_CSV = os.path.join(ROOT, "data", "raw", "temperature_3months.csv")
DATA_ROOTS = [os.path.join(ROOT, "이도겸", "data"), os.path.join(ROOT, "out")]
VALID = (-60.0, 100.0)          # 이 밖은 센서 이상값(-8888 등)으로 보고 그래프에서 뺀다

# 봉인(결정 기록 M): 실데이터 운행번호 순 80~100%는 마지막 한 번 열 때까지 보지 않는다.
# 대시보드도 그 운행과, 그 운행을 배경으로 만든 가상 평가 세트(bg_split=eval)를 빼고 보여 준다. DASH_UNSEAL=1이면 다 보인다(봉인 해제 뒤에만).
SEAL_FRAC = 0.8
UNSEAL = os.environ.get("DASH_UNSEAL") == "1"
OPENED = os.path.exists(os.path.join(ROOT, "이도겸", "data", "봉인_열기기록.json"))   # 2026-12-01 평가 구간을 열어 최종 판정함 → 이제 숨길 이유가 없다
UNSEAL = UNSEAL or OPENED
# 현행 규칙(결정 기록 J, 회사 서면 회신 11/12): 이탈 기록 1건이라도 있으면 알림, 같은 차량 20분 재알림 제한.
# 대시보드에는 도착 시각이 없어 측정 시각 기준으로 센다. 차량 번호가 없어 운행 = 차량으로 본다.
RULE_REALERT_MIN = 20
SETUP_WIN_MIN, SETUP_GAP_C = 30.0, 2.0     # 출발 직후 설정 점검 신호(loss/always_out.early_signal과 같은 정의)


def seal_cut(trip_ids):
    """봉인 경계: 운행번호 순 SEAL_FRAC 위치의 운행번호(이 번호부터 봉인). 해제면 None."""
    if UNSEAL:
        return None
    ids = np.sort(np.unique(trip_ids))
    return ids[int(len(ids) * SEAL_FRAC)] if len(ids) else None


def sealed_synth(meta):
    """가상 세트 중 배경이 봉인 구간(실데이터 80~100%)에서 온 것."""
    bg = meta.get("bg_split") or (meta.get("rates") or {}).get("bg_split")
    return (not UNSEAL) and bg == "eval"

# 사건 종류 → 화면 이름. 모르는 종류는 영어 그대로 보인다.
TYPE_KO = {
    "door": "문 개방", "door_open": "문 개방", "defrost": "제상", "stop_off": "정차 중 정지", "engine_off": "시동 끔",
    "failure": "냉동기 고장", "degradation": "성능 저하", "precool": "예냉 부족", "overcool": "과냉",
    "overcool_1c": "과냉(1℃)", "overcool_2c": "과냉(2℃)", "tamper": "조작", "setting": "설정 문제",
    "data_gap": "기록 공백", "gap_backfill": "백필", "sensor_error": "센서 이상값", "sensor_drift": "센서 치우침",
    "bg_episode": "배경(실운행) 이탈", "empty_return": "빈 상자 회수 개방", "rest_off": "휴게 중 정지",
    "idle_cap": "공회전 능력 저하", "restart_fail": "재시동 실패",
}


def ko_type(t):
    if t in TYPE_KO:
        return TYPE_KO[t]
    for k, v in TYPE_KO.items():
        if t.startswith(k + "_"):
            return v + t[len(k):].replace("_", " ")
    return t


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


def safe_path(p):
    """저장소 밖 경로는 거절한다."""
    full = os.path.realpath(os.path.join(ROOT, p))
    if not full.startswith(os.path.realpath(ROOT) + os.sep):
        raise ValueError("저장소 밖 경로")
    return full


# ---------------- 데이터셋 ----------------
def list_datasets():
    out = []
    if os.path.exists(REAL_CSV):
        out.append(dict(id=rel(REAL_CSV), name="실운행 3개월" + ((" (전체 — 학습·검증·평가 구간)" if OPENED else "") if UNSEAL else " (운행번호 0~80%, 평가 구간 제외)"), kind="real",
                        has_trips=True, mtime=os.path.getmtime(REAL_CSV)))
    seen = set()
    for root in DATA_ROOTS:
        for meta in glob.glob(os.path.join(root, "**", "meta.json"), recursive=True):
            d = os.path.dirname(meta)
            if "runs" in rel(d).split("/") or d in seen:
                continue
            seen.add(d)
            try:
                m = json.load(open(meta, encoding="utf-8"))
            except (OSError, ValueError):
                m = {}
            if sealed_synth(m):
                continue                # 봉인 구간을 배경으로 만든 가상 평가 세트
            has =os.path.exists(os.path.join(d, "synthetic_trips.csv"))
            out.append(dict(id=rel(d), name="가상 " + rel(d).replace("이도겸/data/", "").replace("out/v27_splits/", "v2.7 ").replace("out/", ""), kind="synth",
                            has_trips=has, policy=m.get("policy"), mode=m.get("mode"), n=m.get("n"), seed=m.get("seed"),
                            mtime=os.path.getmtime(meta)))
    out.sort(key=lambda r: (not r["has_trips"], r["kind"] != "real", -r["mtime"]))   # 실운행이 맨 위(운영 화면의 기본)
    return out


_cache, _lock = {}, threading.Lock()


def _std_cols(df):
    """'채널1_온도(ch1_temp)' → 'ch1_temp'."""
    ren = {}
    for c in df.columns:
        m = re.search(r"\(([^)]+)\)\s*$", str(c))
        ren[c] = m.group(1) if m else c
    return df.rename(columns=ren)


def load_dataset(ds_id):
    full = safe_path(ds_id)
    csv = full if full.endswith(".csv") else os.path.join(full, "synthetic_trips.csv")
    key = (csv, os.path.getmtime(csv))
    with _lock:
        if key in _cache:
            return _cache[key]
    t0 = time.time()
    df = _std_cols(pd.read_csv(csv, encoding="utf-8-sig", low_memory=False))
    real = full.endswith(".csv")
    if not real:
        m = _jload(os.path.join(full, "meta.json"), {}) or {}
        if sealed_synth(m):
            raise ValueError("봉인 구간을 배경으로 만든 가상 평가 세트입니다(결정 기록 M). 봉인 해제 뒤 DASH_UNSEAL=1로 여세요")
    cut = seal_cut(df.trip_id) if real else None
    if cut is not None:
        df = df[df.trip_id < cut]
    df = df.sort_values(["trip_id", "elapsed_sec"], kind="stable").reset_index(drop=True)
    ev = None
    evp = os.path.join(os.path.dirname(csv), "events.csv")
    if not real and os.path.exists(evp):
        ev = pd.read_csv(evp, encoding="utf-8-sig")
        ev["name"] = ev["display"].fillna(ev["type"].map(ko_type)) if "display" in ev else ev["type"].map(ko_type)
    A = analyze(df)
    trips = summarize_trips(df, ev, A)
    Z = attach_company(trips) if real else None
    res = dict(df=df, ev=ev, trips=trips, A=A, Z=Z, dir=os.path.dirname(csv), real=real, seal_cut=None if cut is None else int(cut),
               load_sec=round(time.time() - t0, 1))
    with _lock:
        _cache.clear()          # 큰 표라 하나만 들고 있는다
        _cache[key] = res
    return res


def _usage(s):
    s = s.dropna()
    s = s[s != "미사용"]
    return s.iloc[0] if len(s) else None


def analyze(df):
    """기준 코드와 같은 정의로 운행마다 손실·긴 이탈·현행 규칙 알림·설정 점검 신호를 센다(결정 기록 1·3·4·J).
      손실(℃·분)  = loss/team_def.classify (① 운행 중, ② 종료 직전, 시작 전, 내내 범위 밖)
      긴 이탈     = risk/long_exc.build (1안: 냉장 30·냉동 60분, 5분 병합, 예냉 제외)
      현행 알림   = 이탈 기록이 있으면 알림, 같은 운행(차량) 20분 재알림 제한, 측정 시각 기준
      설정 점검   = 출발 후 30분 측정이 모두 범위 밖이고 중앙값이 범위에서 2℃ 넘게 떨어짐(loss/always_out.early_signal)"""
    from 이도겸.loss.team_def import CATS, classify
    from 이도겸.risk import long_exc as le
    bad = df.temp_status.astype(str).eq("이상").to_numpy()
    parts = []
    for c in (1, 2):
        T = df[f"ch{c}_temp"].to_numpy(float)
        x = pd.DataFrame(dict(row=df.index.to_numpy(), trip=df.trip_id.to_numpy(), el=df.elapsed_sec.to_numpy(float), ch=c,
                              usage=df[f"ch{c}_usage"].to_numpy(), T_raw=T, T=np.where(bad, np.nan, T),
                              lo=df[f"ch{c}_min_temp"].to_numpy(float), hi=df[f"ch{c}_max_temp"].to_numpy(float)))
        parts.append(x[x.usage.isin(["냉장", "냉동"])])
    L = pd.concat(parts, ignore_index=True).sort_values(["trip", "ch", "el", "row"], kind="stable").reset_index(drop=True)
    C = classify(L)
    C["loss"] = np.where(np.isin(C.cat, CATS[:2]), C.dev, 0.0)
    C["cum"] = C.groupby(["trip", "ch"], sort=False).loss.cumsum()
    # 1안 긴 이탈(사건 표만 쓴다)
    E, _ = le.build(pd.DataFrame(dict(trip=C.trip, ch=C.ch, t_min=C.el / 60.0, T=C.T_raw, lower=C.lo, upper=C.hi)))
    # 사건별 공기 ℃·분·손실 묶음 → 원(손실 번역 계수, 일반 거래처·검수형 급식). 시작 전·내내 범위 밖은 손실 아님(결정 3)
    if len(E):
        from 이도겸.dash.company import coef
        K = coef()
        m_all = np.round(C.el.to_numpy() / 60.0).astype(int)
        dev, cat = C.dev.to_numpy(), C.cat.to_numpy()
        gi = C.groupby(["trip", "ch"], sort=False).indices
        dsum, grp = np.zeros(len(E)), np.full(len(E), None, object)
        for j, r in enumerate(E.itertuples(index=False)):
            ix = gi.get((r.trip, r.ch))
            if ix is None:
                continue
            ix = ix[(m_all[ix] >= r.start_m) & (m_all[ix] <= r.end_m)]
            if not len(ix):
                continue
            d = dev[ix]; dsum[j] = d.sum()
            w1, w2 = d[cat[ix] == CATS[0]].sum(), d[cat[ix] == CATS[1]].sum()
            if max(w1, w2) <= 0:
                continue
            if w1 >= w2:
                grp[j] = "①긴" if r.long else "①기타" if (r.precool or r.censored) else "①짧은"
            else:
                grp[j] = "②긴" if r.long else "②짧은"
        use = np.where(E.kind == "frozen", "냉동", "냉장")
        E = E.assign(dev_cm=dsum, grp=grp,
                     krw_gen=[d / 1000 * K.get((u, "일반", g), 0.0) if g else 0.0 for d, u, g in zip(dsum, use, grp)],
                     krw_sch=[d / 1000 * K.get((u, "검수", g), 0.0) if g else 0.0 for d, u, g in zip(dsum, use, grp)])
    # 현행 규칙(차량 20분)
    O = C[C.meas & ~C.inr].sort_values(["trip", "el"], kind="stable")
    rule = []
    for tr, g in O.groupby("trip", sort=False):
        last = -1e9
        for t, ch in zip(g.el.to_numpy() / 60.0, g.ch.to_numpy()):
            if t - last >= RULE_REALERT_MIN:
                rule.append((tr, round(t, 1), int(ch))); last = t
    R = pd.DataFrame(rule, columns=["trip", "t", "ch"])
    # 출발 직후 설정 점검
    t0 = C.groupby(["trip", "ch"], sort=False).el.transform("min")
    W = C[((C.el - t0) / 60.0 <= SETUP_WIN_MIN) & C.meas]
    g = W.groupby(["trip", "ch"])
    S = pd.DataFrame(dict(usage=g.usage.first(), lo=g.lo.first(), hi=g.hi.first(), med=g["T"].median(), n=g.size(), anyin=g.inr.max()))
    S["signal"] = ~S.anyin.astype(bool) & ((S.med > S.hi + SETUP_GAP_C) | (S.med < S.lo - SETUP_GAP_C)) & (S.n >= SETUP_WIN_MIN * 0.5)
    S["t"] = (t0.groupby([C.trip, C.ch]).first() / 60.0 + SETUP_WIN_MIN).reindex(S.index)
    S = S.reset_index()
    # 운행 요약
    loss = C.pivot_table(index="trip", columns="cat", values="dev", aggfunc="sum").reindex(columns=CATS).fillna(0.0)
    Ek = E[~E.precool] if len(E) else E
    per = pd.DataFrame(index=np.sort(df.trip_id.unique()))
    per["loss1"], per["loss2"] = loss[CATS[0]].reindex(per.index).fillna(0), loss[CATS[1]].reindex(per.index).fillna(0)
    per["loss_pre"], per["loss_always"] = loss[CATS[2]].reindex(per.index).fillna(0), loss[CATS[3]].reindex(per.index).fillna(0)
    per["n_long"] = Ek[Ek.long].groupby("trip").size().reindex(per.index).fillna(0).astype(int) if len(Ek) else 0
    per["n_short"] = Ek[~Ek.long & ~Ek.censored].groupby("trip").size().reindex(per.index).fillna(0).astype(int) if len(Ek) else 0
    gc = C.groupby(["trip", "ch"])
    always = ~gc.inr.max() & gc.meas.max()          # 측정은 있는데 범위 안이 한 번도 없음
    per["always"] = always.groupby(level=0).any().reindex(per.index).fillna(False).astype(bool)
    per["setup"] = S[S.signal].groupby("trip").size().reindex(per.index).fillna(0).astype(int) > 0
    per["n_rule"] = R.groupby("trip").size().reindex(per.index).fillna(0).astype(int)
    for c in ("krw_gen", "krw_sch"):
        per[c] = E.groupby("trip")[c].sum().reindex(per.index).fillna(0.0) if len(E) and c in E else 0.0
    return dict(C=C[["row", "trip", "ch", "cat", "dev", "cum"]], E=E, R=R, S=S, per=per)


def attach_company(T):
    """실데이터: 제안 경보 체계(이도겸/alarm)·위험 점수를 운행 표에 붙인다. 현행 규칙도 그쪽 기준선(회사 규칙, 도착 시각 포함)으로 맞춘다."""
    from 이도겸.dash import company
    Z = company.proposal()
    if not Z.get("ok"):
        return Z
    idx = T.trip
    cnt = lambda X: X.groupby("trip").size().reindex(idx).fillna(0).astype(int).to_numpy()
    B = Z["base"][Z["base"].primary.astype(bool)] if "primary" in Z["base"] else Z["base"]   # 감사 B-1: 포착 계산용 보조 행(primary=False, 변경 9)은 알림 수에서 뺀다
    T["n_prop"], T["n_mgr"], T["n_rule"] = cnt(Z["disp"]), cnt(Z["mgr"]), cnt(B)
    T["n_setupal"] = cnt(Z["disp"][Z["disp"].typ == "① 설정 점검"])
    for k, v in (Z.get("pre") or {}).items():                  # 경보 설정 빠른 선택(민감·조용히)
        T[f"n_prop_{k}"], T[f"n_mgr_{k}"] = cnt(v["disp"]), cnt(v["mgr"])
    rs = company.risk_scores()
    T["risk"] = [rs.get(int(t)) for t in idx]
    T["part"] = [Z["part"].get(int(t)) for t in idx]
    return Z


def summarize_trips(df, ev, A=None):
    g = df.groupby("trip_id", sort=True)
    st = df["temp_status"].astype(str)
    T = pd.DataFrame({
        "dur_h": g["elapsed_sec"].max() / 3600.0,
        "n_rec": g.size(),
        "out_frac": (st == "이탈").groupby(df["trip_id"]).mean(),
        "has_err": (st == "이상").groupby(df["trip_id"]).any(),
        "u1": g["ch1_usage"].agg(_usage), "u2": g["ch2_usage"].agg(_usage),
    })
    for ch in (1, 2):
        v = df[f"ch{ch}_temp"].where(df[f"ch{ch}_temp"].between(*VALID))
        T[f"last{ch}"] = v.groupby(df["trip_id"]).last()
        T[f"max{ch}"] = v.groupby(df["trip_id"]).max()
        T[f"lo{ch}"] = g[f"ch{ch}_min_temp"].first()
        T[f"hi{ch}"] = g[f"ch{ch}_max_temp"].first()
    T["layout"] = [" + ".join([u for u in (a, b) if isinstance(u, str)]) or "미사용" for a, b in zip(T.u1, T.u2)]
    # 결측 감시(최종 결과의 약점 보완): 쓰는 칸마다 '있어야 할 1분 기록' 중 빠지거나 이상값인 비율, 칸 중 큰 값
    exp_min = (g["elapsed_sec"].max() / 60.0).round() + 1
    miss, dead = [], []
    for ch in (1, 2):
        used = df[f"ch{ch}_usage"].isin(["냉장", "냉동"])
        ok = used & df[f"ch{ch}_temp"].between(*VALID) & (st != "이상")
        n_ok = ok.groupby(df["trip_id"]).sum()
        has = used.groupby(df["trip_id"]).any()
        miss.append((1 - n_ok / exp_min).clip(0, 1).where(has))
        dead.append(((n_ok / exp_min) < 0.05) & has)   # 쓰는 칸인데 정상 기록이 5% 미만 = 센서 무응답(드문드문 빠짐과 다른 고장)
    T["miss"] = pd.concat(miss, axis=1).max(axis=1).fillna(0.0).round(4)
    T["dead"] = pd.concat(dead, axis=1).any(axis=1).astype(int)
    T["n_action"], T["causes"] = 0, ""
    if ev is not None and len(ev):
        e = ev[~ev["type"].isin(["bg_episode", "data_gap", "gap_backfill", "sensor_error"])]
        na = e[e.get("needs_action", False).astype(bool)] if "needs_action" in e else e.iloc[0:0]
        T["n_action"] = na.groupby("trip").size().reindex(T.index).fillna(0).astype(int)
        top = e.groupby("trip")["name"].agg(lambda s: ", ".join(dict.fromkeys(s)))
        T["causes"] = top.reindex(T.index).fillna("")
        T["main"] = na.groupby("trip")["name"].first().reindex(T.index).fillna(
            e.groupby("trip")["name"].first().reindex(T.index)).fillna("사건 없음")
        T["status"] = np.where(T.n_action > 0, "action", np.where(T.has_err, "error", "normal"))
    else:
        T["main"] = "—"
        T["status"] = "normal"
    if A is not None:
        P = A["per"].reindex(T.index)
        for c in P.columns:
            T[c] = P[c].to_numpy()
        T["loss"] = T.loss1 + T.loss2
        if ev is None or not len(ev):
            # 실데이터: 원인 정답이 없으니 1안 긴 이탈(예냉 밖)이 있으면 '대응 필요'로 본다(결정 기록 1)
            T["status"] = np.where(T.n_long > 0, "action", np.where(T.has_err, "error", "normal"))
    return T.reset_index().rename(columns={"trip_id": "trip"})


ESC_MIN = 10        # 기사에게 먼저 간 알림(② A·B)이 이 분 뒤에도 범위 밖이면 관제로 올린 것으로 본다(할 일 카드: 기사 → 안 풀리면 관제)


def escalation(df, X):
    """X(trip, ch, t[분], typ, m)마다 0 해당 없음 · 1 기사 선에서 해결 · 2 관제로 올림 · 3 그 전에 운행 끝."""
    out = np.zeros(len(X), int)
    first = X.typ.astype(str).str.startswith(("② A", "② B")).to_numpy() & (X.m.to_numpy() == 0)
    if not first.any():
        return out.tolist()
    bad = df.temp_status.astype(str).eq("이상").to_numpy()
    tr, el = df.trip_id.to_numpy(), df.elapsed_sec.to_numpy(float)
    oc = {}
    for c in (1, 2):
        T = df[f"ch{c}_temp"].to_numpy(float)
        with np.errstate(invalid="ignore"):
            oc[c] = ~bad & ((T < df[f"ch{c}_min_temp"].to_numpy(float)) | (T > df[f"ch{c}_max_temp"].to_numpy(float)))
    starts = np.flatnonzero(np.r_[True, tr[1:] != tr[:-1]])
    span = {int(tr[a]): (a, b) for a, b in zip(starts, np.r_[starts[1:], len(tr)])}
    xt, xc, xm = X.trip.astype(int).to_numpy(), X.ch.astype(int).to_numpy(), X.t.to_numpy(float)
    for j in np.flatnonzero(first):
        ab = span.get(int(xt[j]))
        if ab is None or xc[j] not in oc:
            continue
        a, b = ab
        target = el[a] + (xm[j] + ESC_MIN) * 60
        if target > el[b - 1]:
            out[j] = 3
            continue
        i = a + int(np.searchsorted(el[a:b], target, side="right")) - 1
        out[j] = 2 if oc[xc[j]][i] else 1
    return out.tolist()


FREEZE_C = -0.3     # 엽채(상추·시금치) 동결점 — loss/evidence_model.py 경로 D


def cold_stats(df, T):
    """냉장 칸이 너무 차가워진 운행(동결 위험). 기록 이상 값은 뺀다. 분 = 다음 기록까지 시간(최대 10분)의 합.
    반환: (요약, {운행: 하한 아래 분})"""
    bad = df.temp_status.astype(str).eq("이상").to_numpy()
    parts = []
    for c in (1, 2):
        m = (df[f"ch{c}_usage"].to_numpy() == "냉장") & ~bad
        parts.append(pd.DataFrame(dict(trip=df.trip_id.to_numpy()[m], ch=c, el=df.elapsed_sec.to_numpy(float)[m],
                                       T=df[f"ch{c}_temp"].to_numpy(float)[m], lo=df[f"ch{c}_min_temp"].to_numpy(float)[m])))
    x = pd.concat(parts, ignore_index=True).dropna(subset=["T"]).sort_values(["trip", "ch", "el"], kind="stable")
    if not len(x):
        return None, {}
    x["dt"] = (-x.groupby(["trip", "ch"]).el.diff(-1)).clip(upper=600).fillna(0) / 60.0
    x["m03"] = x.dt * (x["T"] < FREEZE_C)
    x["mlo"] = x.dt * (x["T"] < x.lo)
    g = x.groupby(["trip", "ch"]).agg(tmin=("T", "min"), lo=("lo", "median"), m03=("m03", "sum"), mlo=("mlo", "sum")).reset_index()
    setup = set(T.trip[T.setup.astype(bool)].astype(int)) if "setup" in T else set()
    g["setup"] = g.trip.astype(int).isin(setup)
    below = g[g.tmin < FREEZE_C]
    top = g[g.mlo > 0].sort_values("mlo", ascending=False).head(200)
    r1 = lambda v: None if v != v else round(float(v), 1)
    return dict(freeze_c=FREEZE_C, n=int(len(g)), n_trips=int(g.trip.nunique()), n_03=int(len(below)), n_03_10=int((g.m03 >= 10).sum()),
                n_03_setup=int(below.setup.sum()), n_deep=int((below.tmin < -5).sum()), n_lo=int((g.mlo > 0).sum()), min_lo=float(g.mlo.sum()),
                top=[dict(trip=int(r.trip), ch=int(r.ch), tmin=r1(r.tmin), lo=r1(r.lo), mlo=int(round(r.mlo)), m03=int(round(r.m03)), setup=bool(r.setup))
                     for r in top.itertuples()]), g.groupby("trip").mlo.sum().round(0).to_dict()


def dataset_payload(ds_id):
    D = load_dataset(ds_id)
    T = D["trips"]
    real = D["real"]
    counts = T.status.value_counts().to_dict()
    lab = dict(action="대응 필요(긴 이탈)" if real else "대응 필요", error="기록 이상", normal="긴 이탈 없음")   # 감사 6-D27: 하한 아래·설정 문제 칸도 '정상'으로 보이지 않게
    ev_types = []
    if D["ev"] is not None:
        e = D["ev"]
        agg = dict(n=("type", "size"))
        for c in ("needs_action", "caused_out", "scored"):
            if c in e:
                agg[c] = (c, "mean")
        agg["name"] = ("name", "first")
        tb = e.groupby("type").agg(**agg).reset_index().sort_values("n", ascending=False)
        ev_types = tb.to_dict("records")
    A = D["A"]
    E = A["E"][~A["E"].precool] if len(A["E"]) else A["E"]
    hours = float(T.dur_h.sum())
    ops = dict(
        rule_n=int(T.n_rule.sum()), rule_per10h=10 * float(T.n_rule.sum()) / max(hours, 1e-9), rule_realert_min=RULE_REALERT_MIN,
        long={k: int(E[(E.kind == k) & E.long].shape[0]) if len(E) else 0 for k in ("chilled", "frozen")},
        short={k: int(E[(E.kind == k) & ~E.long & ~E.censored].shape[0]) if len(E) else 0 for k in ("chilled", "frozen")},
        loss={c: float(T[c].sum()) for c in ("loss1", "loss2", "loss_pre", "loss_always")},
        n_always_trips=int(T.always.sum()), n_setup_trips=int(T.setup.sum()), seal_cut=D["seal_cut"],
        krw_gen=float(T.krw_gen.sum()), krw_sch=float(T.krw_sch.sum()),
        setup=A["S"][A["S"].signal][["trip", "ch", "usage", "lo", "hi", "med", "t"]].to_dict("records"),
    )
    ops["cold"], cold_min = cold_stats(D["df"], T)      # 동결 위험(배차·출발 전, 운행일지)
    T = T.assign(cold_min=T.trip.map(cold_min).fillna(0).astype(int))
    from 이도겸.dash import company as _co
    ops["route"] = _co.route_tables()
    ops["roles"] = _co.role_tables()           # 기사 카드·화주 손실 번역(결정 N), 데이터셋과 무관한 고정 표
    Z = D.get("Z")
    if Z is not None:
        if Z.get("ok"):
            from 이도겸.dash import company
            ops.update(company=dict(company.tables(), indicators=company.indicator_table()), prop_n=int(T.n_prop.sum()), prop_per10h=10 * float(T.n_prop.sum()) / max(hours, 1e-9),
                       mgr_per10h=10 * float(T.n_mgr.sum()) / max(hours, 1e-9), rule_source="회사 규칙(도착 시각 포함)")
            # 알림 관리 화면: 이 데이터 운행 전체의 제안 알림(관제·기사) + 관리자 대기열, 열 단위로 압축
            keep = set(int(t) for t in T.trip)

            def pack(disp, mgr):
                X = pd.concat([disp.assign(m=0), mgr.assign(m=1)], ignore_index=True)
                X = X[X.trip.astype(int).isin(keep)].sort_values(["trip", "t"])
                types = sorted(X.typ.astype(str).unique())
                return dict(types=types, trip=X.trip.astype(int).tolist(), t=X.t.round(0).astype(int).tolist(),
                            ch=X.ch.astype(int).tolist(), typ=X.typ.astype(str).map(types.index).tolist(), mgr=X.m.astype(int).tolist(),
                            esc=escalation(D["df"], X), esc_min=ESC_MIN)
            ops["alerts"] = pack(Z["disp"], Z["mgr"])
            ops["alerts_pre"] = {k: pack(v["disp"], v["mgr"]) for k, v in (Z.get("pre") or {}).items()}
        else:
            ops["company_error"] = Z.get("error")
    extra = [c for c in ("n_prop", "n_mgr", "n_setupal", "risk", "part", "n_prop_sens", "n_prop_calm", "n_mgr_sens", "n_mgr_calm") if c in T]
    return dict(
        id=ds_id, real=real, load_sec=D["load_sec"], n_trips=len(T), n_rec=int(T.n_rec.sum()),
        hours=hours, counts={k: int(counts.get(k, 0)) for k in lab}, labels=lab, ops=ops,
        trips=T[["trip", "status", "layout", "main", "causes", "n_action", "out_frac", "has_err", "dur_h", "n_rec",
                 "last1", "last2", "lo1", "hi1", "lo2", "hi2", "u1", "u2",
                 "loss", "loss1", "loss2", "loss_always", "n_long", "n_short", "always", "setup", "n_rule", "krw_gen", "krw_sch", "cold_min", "miss", "dead"] + extra].to_dict("records"),
        ev_types=ev_types, side=side_files(D["dir"]) if not real else {},
    )


def side_files(d):
    """사실감 점검 파일(있는 것만)."""
    out = {}
    for f in ("meta.json", "heldout.json"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            out[f.split(".")[0]] = json.load(open(p, encoding="utf-8"))
    for f, key in (("wemeet_stats_compare.csv", "stats_compare"), ("wemeet_table.csv", "table"), ("wemeet_table_heldout.csv", "table_heldout")):
        p = os.path.join(d, f)
        if os.path.exists(p):
            t = pd.read_csv(p, encoding="utf-8-sig")
            out[key] = dict(columns=list(t.columns), rows=t.values.tolist())
    txt = sorted(glob.glob(os.path.join(os.path.dirname(d), "보정기록*.txt")))
    if txt:
        out["calib_log"] = dict(name=os.path.basename(txt[0]), text=open(txt[0], encoding="utf-8").read()[:20000])
    return out


def trip_payload(ds_id, trip):
    D = load_dataset(ds_id)
    df = D["df"]
    s = df[df.trip_id == trip]
    if s.empty:
        raise KeyError(f"운행 {trip} 없음")
    res = dict(trip=trip, t=(s.elapsed_sec / 60.0).round(2).tolist(), status=s.temp_status.astype(str).tolist(), ch={})
    for ch in (1, 2):
        u = _usage(s[f"ch{ch}_usage"])
        if u is None:
            continue
        v = s[f"ch{ch}_temp"]
        bad = ~v.between(*VALID) & v.notna()
        res["ch"][ch] = dict(usage=u, temp=v.where(~bad).tolist(), lo=s[f"ch{ch}_min_temp"].tolist(), hi=s[f"ch{ch}_max_temp"].tolist(),
                             bad=[dict(t=round(t / 60.0, 2), v=float(x)) for t, x in zip(s.elapsed_sec[bad], v[bad])][:200])
    # 손실·긴 이탈·현행 알림·설정 점검(analyze)
    A = D["A"]
    Ct = A["C"][A["C"].trip == trip]
    loss = {}
    for ch, c in res["ch"].items():
        x = Ct[Ct.ch == ch]
        c["cum"] = x.set_index("row").cum.reindex(s.index).ffill().fillna(0).round(1).tolist()     # 누적 운행 손실(①+②) ℃·분
        loss[ch] = x.groupby("cat").dev.sum().round(1).to_dict()
    res["loss"] = loss
    E = A["E"]
    cols = [c for c in ("ch", "start_m", "end_m", "length", "long", "censored", "precool", "kind", "D", "dev_cm", "grp", "krw_gen", "krw_sch") if c in E]
    res["long"] = E[E.trip == trip][cols].to_dict("records") if len(E) else []
    res["rule"] = A["R"][A["R"].trip == trip][["t", "ch"]].to_dict("records")
    Z = D.get("Z")
    if Z and Z.get("ok"):
        pick = lambda X: X[X.trip == trip].sort_values("t")[["t", "ch", "typ"]].to_dict("records")
        B = Z["base"][Z["base"].primary.astype(bool)] if "primary" in Z["base"] else Z["base"]   # 감사 B-1: 실제 알림(차량 단위 1건)만
        res["rule"], res["prop"], res["mgr"] = pick(B), pick(Z["disp"]), pick(Z["mgr"])
        res["prop_pre"] = {k: pick(v["disp"]) for k, v in (Z.get("pre") or {}).items()}
        res["mgr_pre"] = {k: pick(v["mgr"]) for k, v in (Z.get("pre") or {}).items()}
    St = A["S"][(A["S"].trip == trip) & A["S"].signal]
    res["setup"] = St[["ch", "t", "med", "lo", "hi"]].to_dict("records")
    res["events"] = []
    if D["ev"] is not None:
        e = D["ev"][D["ev"].trip == trip].sort_values("onset_min")
        keep = [c for c in ("type", "name", "group", "ch", "onset_min", "end_min", "needs_action", "caused_out", "first_out_min", "max_excess_c",
                            "max_delta_c", "scored", "co_causes") if c in e]
        e = e[keep].copy()
        res["events"] = e.to_dict("records")
    return res


# ---------------- 학습 결과 ----------------
def _jload(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _history(d):
    rows = []
    try:
        for line in open(os.path.join(d, "history.jsonl"), encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass          # 쓰는 중인 마지막 줄
    except OSError:
        pass
    return rows


SCORE_KEYS = ("val_pr_auc", "real_val_pr_auc")      # 실데이터 검증 구간(60~80%) PR-AUC


def _score(met, hist):
    for k in SCORE_KEYS:
        if isinstance(met.get(k), (int, float)):
            return met[k]
    vals = [r.get("val_pr_auc") for r in hist if isinstance(r.get("val_pr_auc"), (int, float))]
    return max(vals) if vals else None          # 학습 중: 지금까지 가장 좋은 검증 값(멈춤 규칙과 같은 기준)


# ---------------- 실험(가설) 요약: 결정 M (2) 실데이터 양 곡선 ----------------
EXP_DATA = os.path.join(ROOT, "이도겸", "data")
SEEDS_PLANNED = 3


def _csv(path):
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path, encoding="utf-8-sig")
    return dict(columns=list(t.columns), rows=t.where(t.notna(), None).values.tolist())


def _exp_files(hyp):
    """이도겸/data/**/<가설>_*.csv·json (예: H2v2_검증_요약.csv). 'H2_'는 'H2v2_'와 섞이지 않는다."""
    out = {}
    for p in glob.glob(os.path.join(EXP_DATA, "**", f"{hyp}_*"), recursive=True):
        key = os.path.basename(p)[len(hyp) + 1:].rsplit(".", 1)[0]       # 검증_요약, 봉인_열기기록 …
        out[key] = p
    return out


def experiments(runs=None):
    """학습 기록 config의 hypothesis로 묶는다. 실행 중에도 out/runs에서 바로 센다(표 파일이 생기면 공식 값을 함께 보인다).
    칸 = (갈래, 실데이터 비율, 마무리 학습 속도). 비율이 없는 실행(사전 학습만)은 비율 0(마무리 없음)으로 본다."""
    runs = runs if runs is not None else list_runs()
    res = []
    for hyp in sorted({r["hyp"] for r in runs if r.get("hyp")}):
        rs = [r for r in runs if r.get("hyp") == hyp]
        cells = {}
        for r in rs:
            f = float(r["frac"]) if r.get("frac") is not None else 0.0
            arm = r.get("arm") or "?"
            if f == 0.0:
                arm = re.sub(r"-?사전$", "", arm).strip() or arm
            k = (arm, f, r.get("lr"))
            c = cells.setdefault(k, dict(arm=arm, frac=f, lr=r.get("lr"), seeds={}, running=0, failed=0))
            if r["state"] == "done" and r.get("score") is not None:
                c["seeds"][str(r.get("seed"))] = r["score"]
            elif r["state"] in ("running", "stale"):
                c["running"] += 1
            elif r["state"] == "failed":
                c["failed"] += 1
        F = _exp_files(hyp)
        sel = _csv(F["검증_학습속도선택"]) if "검증_학습속도선택" in F else None
        opened = _jload(F["봉인_열기기록"]) if "봉인_열기기록" in F else None
        res.append(dict(
            hyp=hyp, n=len(rs), done=sum(r["state"] == "done" for r in rs), running=sum(r["state"] in ("running", "stale") for r in rs),
            failed=sum(r["state"] == "failed" for r in rs), last=max((r.get("updated") or "") for r in rs),
            seeds_planned=SEEDS_PLANNED, cells=list(cells.values()),
            val_summary=_csv(F["검증_요약"]) if "검증_요약" in F else None, lr_select=sel,
            sealed_summary=_csv(F["봉인_요약"]) if "봉인_요약" in F else None, sealed_open=opened,
            files=sorted(rel(p) for p in F.values()),
        ))
    res.sort(key=lambda e: e["last"], reverse=True)
    return res


def _mentions_seal(cfg):
    """설정에 봉인 구간(80~100%) 평가라고 적힌 실행 — 화면에 경고를 붙인다."""
    s = json.dumps(cfg, ensure_ascii=False)
    return ("80~100" in s) or ("봉인" in s)


def list_runs():
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS_DIR, "*")), reverse=True):
        if not os.path.isdir(d):
            continue
        st = _jload(os.path.join(d, "status.json"), {}) or {}
        state = st.get("state", "unknown")
        if state == "running":
            upd = os.path.getmtime(os.path.join(d, "status.json"))
            if time.time() - upd > 15 * 60:
                state = "stale"       # 15분 넘게 소식 없음 = 멈췄거나 강제 종료
        cfg = _jload(os.path.join(d, "config.json"), {}) or {}
        if _mentions_seal(cfg) and not UNSEAL:              # 감사 6-D1: 봉인 구간(80~100%)으로 평가한 옛 실행은 봉인 해제 전까지 목록·데이터에서 뺀다
            continue
        h = _history(d)
        met = _jload(os.path.join(d, "metrics.json"), {}) or {}
        out.append(dict(id=os.path.basename(d), name=cfg.get("name", os.path.basename(d)), state=state, started=st.get("started"),
                        updated=st.get("updated"), message=st.get("message", ""), epochs=len(h),
                        model=cfg.get("model"), data=cfg.get("data"),
                        hyp=cfg.get("hypothesis"), arm=cfg.get("arm"), frac=cfg.get("frac"), seed=cfg.get("seed"),
                        lr=cfg.get("finetune_lr"), score=_score(met, h),
                        preds=_jload(os.path.join(d, "preds_meta.json")), sealed_eval=_mentions_seal(cfg),
                        metrics=_jload(os.path.join(d, "metrics.json"), {}) or (h[-1] if h else {})))
    return out


def run_payload(run_id):
    if not re.fullmatch(r"[\w.\-가-힣]+", run_id):
        raise ValueError("잘못된 이름")
    d = os.path.join(RUNS_DIR, run_id)
    if os.path.isdir(d) and _mentions_seal(_jload(os.path.join(d, "config.json"), {}) or {}) and not UNSEAL:   # 감사 6-D1
        raise ValueError("봉인 구간으로 평가한 실행은 봉인 해제 전까지 보여 주지 않습니다")
    if not os.path.isdir(d):
        raise KeyError(run_id)
    r = next((x for x in list_runs() if x["id"] == run_id), {})
    return dict(r, config=_jload(os.path.join(d, "config.json"), {}), history=_history(d),
                final=_jload(os.path.join(d, "metrics.json")), confusion=_jload(os.path.join(d, "confusion.json")),
                compare=_jload(os.path.join(d, "compare.json")))


def preds_payload(run_id):
    """운행별 모델 예측(runlog.save_preds). 운행 그래프에 겹쳐 그린다."""
    if not re.fullmatch(r"[\w.\-가-힣]+", run_id):
        raise ValueError("잘못된 이름")
    p = os.path.join(RUNS_DIR, run_id, "preds.json")
    if not os.path.exists(p):
        raise KeyError(f"{run_id}: 예측 파일 없음")
    P = _jload(p) or {}
    return _drop_sealed(P)


_real_cut = {}


def _drop_sealed(P):
    """봉인 운행의 예측은 화면·dash-data에 내보내지 않는다(결정 기록 M)."""
    if UNSEAL or not P.get("trips"):
        return P
    ds = str(P.get("dataset", "")).replace("\\", "/").rstrip("/")
    n0 = len(P["trips"])
    if ds == rel(REAL_CSV):
        if "cut" not in _real_cut:
            ids = pd.read_csv(REAL_CSV, usecols=[0], encoding="utf-8-sig").iloc[:, 0]
            _real_cut["cut"] = seal_cut(ids)
        P = dict(P, trips={k: v for k, v in P["trips"].items() if int(k) < _real_cut["cut"]})
    else:
        try:
            m = _jload(os.path.join(safe_path(ds), "meta.json"), {}) or {}
        except ValueError:
            m = {}
        if sealed_synth(m):
            P = dict(P, trips={})
    if len(P["trips"]) < n0:
        P["sealed_dropped"] = n0 - len(P["trips"])
    return P


# ---------------- HTTP ----------------
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False), "application/json; charset=utf-8")

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/truck3d.html":                # 탑차 3D 설명 화면(정적, 데이터 없음)
                return self._send(200, open(os.path.join(HERE, "truck3d.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/rank.html":                   # 관제 보조 순위(검증 구간 실데이터 재생, explore16/rank_card.py)
                return self._send(200, open(os.path.join(HERE, "rank.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/api/rank":
                from 이도겸.dash import build as _b
                p = _b.rank_files().get("rank.json") or os.path.join(ROOT, "out", "explore16", "rank_card.json")   # 평가 구간 E3 결과를 붙인 것(있으면)
                if not os.path.exists(p):
                    return self._send(404, json.dumps({"error": "python -m 이도겸.explore16.rank_card 먼저"}, ensure_ascii=False).encode(), "application/json; charset=utf-8")
                return self._send(200, open(p, "rb").read(), "application/json; charset=utf-8")
            if u.path in ("/brand/logo.png", "/brand/mark.png", "/brand/brand.json"):   # 회사 로고·제품 이름: 비공개 저장소에만 있고 공개 화면 코드에는 없다
                p = os.path.join(HERE, "brand", os.path.basename(u.path))
                if os.path.exists(p):
                    return self._send(200, open(p, "rb").read(), "image/png" if p.endswith(".png") else "application/json; charset=utf-8")
            if u.path == "/api/datasets":
                return self._json(list_datasets())
            if u.path == "/api/dataset":
                return self._json(dataset_payload(q["id"]))
            if u.path == "/api/trip":
                return self._json(trip_payload(q["id"], int(q["trip"])))
            if u.path == "/api/runs":
                return self._json(list_runs())
            if u.path == "/api/experiments":
                return self._json(experiments())
            if u.path == "/api/run":
                return self._json(run_payload(q["id"]))
            if u.path == "/api/preds":
                return self._json(preds_payload(q["id"]))
            if u.path == "/api/pilot":          # 새 데이터 파일럿(업로드 목록·진행·후보 모델) — 이도겸/pilot/pipeline.py
                from 이도겸.pilot import pipeline as PP
                return self._json(PP.state())
            if u.path == "/api/extra":          # 한눈에·배차 예시 지도·신뢰도(데이터셋과 무관, board.py)
                from 이도겸.dash import board
                return self._json(board.extra_payload())
            return self._json(dict(error="없는 주소"), 404)
        except (KeyError, ValueError, FileNotFoundError) as e:
            return self._json(dict(error=str(e)), 400)
        except Exception as e:      # 화면에 원인을 보여 준다
            return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)


    def do_POST(self):
        """새 데이터 파일럿: 올리기(본문 = CSV 바이트), 재학습 시작, 시험용 지우기. 서버는 127.0.0.1 에서만 열린다."""
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        try:
            from 이도겸.pilot import pipeline as PP
            host = (self.headers.get("Origin") or "").split("//")[-1].split(":")[0]
            if host and host not in ("127.0.0.1", "localhost"):          # 다른 사이트에서 보낸 요청은 받지 않음
                return self._json(dict(error="이 PC의 대시보드 화면에서만 올릴 수 있다"), 403)
            if u.path == "/api/upload":
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 500 * 1024 * 1024:
                    return self._json(dict(error="파일 크기는 0보다 크고 500MB 이하"), 400)
                uid = PP.new_upload(self.rfile.read(n), q.get("name", "upload.csv"), test=q.get("test") == "1")
                PP.start_pipeline(uid)
                return self._json(dict(id=uid))
            if u.path == "/api/retrain":
                PP.start_retrain(q["id"])
                return self._json(dict(ok=True))
            if u.path == "/api/feedback":                     # 기사 앱 현장 정보(알림마다 원인 답) — 재학습 원인 분류의 정답
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 10000:
                    return self._json(dict(error="잘못된 크기"), 400)
                return self._json(dict(ok=True, rec=PP.add_feedback(json.loads(self.rfile.read(n).decode("utf-8")))))
            if u.path == "/api/upload_delete":
                PP.delete(q["id"])
                return self._json(dict(ok=True))
            return self._json(dict(error="없는 주소"), 404)
        except (KeyError, ValueError, FileNotFoundError) as e:
            return self._json(dict(error=str(e)), 400)
        except Exception as e:
            return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8050)
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(f"대시보드: http://127.0.0.1:{a.port}  (끄기: Ctrl+C)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
