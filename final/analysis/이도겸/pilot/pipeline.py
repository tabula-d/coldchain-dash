"""새 데이터 파일럿: 올리기 → 형식·품질 점검 → 고정 모델로 채점(H1 파일럿) → 재학습 후보 (2026-12-01).

규칙은 같은 폴더의 `파일럿_사전등록_2026-12-01.md`(새 데이터를 받기 전에 고정). 대시보드 서버(127.0.0.1)가 이 모듈을 부른다.
저장 위치: 이도겸/data/uploads/<업로드 번호>/ (git 제외). 후보 모델: 이도겸/data/uploads/_candidates/<번호>/.
직접 실행(시험): PYTHONPATH=. .venv/Scripts/python -m 이도겸.pilot.pipeline <csv 경로> [--test] [--retrain]
"""
import hashlib
import json
import os
import pickle
import re
import shutil
import sys
import threading
import time
import traceback

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
UP = os.path.join(ROOT, "이도겸", "data", "uploads")
CAND = os.path.join(UP, "_candidates")
RAW = os.path.join(ROOT, "data", "raw", "temperature_3months.csv")
ID_BASE = 10_000_000            # 새 운행번호 = ID_BASE × 업로드 순번 + 원래 번호(원자료·업로드끼리 겹치지 않게)
REQ = ["trip_id", "elapsed_sec", "ch1_usage", "ch1_temp", "ch1_min_temp", "ch1_max_temp",
       "ch2_usage", "ch2_temp", "ch2_min_temp", "ch2_max_temp", "temp_status"]
STEPS = ("점검", "채점", "재학습")
LOCK = threading.Lock()         # 한 번에 한 작업(메모리·GPU)


def _need():
    """파일럿 표본 크기: 사후 검정력 계산의 'H1 하나만, 평가 구간 효과' 값."""
    p = os.path.join(ROOT, "이도겸", "data", "사후_민감도_검정력.json")
    try:
        t = json.load(open(p, encoding="utf-8"))["H1_검정력"]["표"]
        return int(next(r["필요_운행"] for r in t if r["효과_가정"] == "평가 구간 효과" and r["유의수준"].startswith("H1 하나만")))
    except (OSError, KeyError, StopIteration):
        return 1410


def _j(p, default=None):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _w(p, obj):
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, p)


def _f(v):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else (float(v) if isinstance(v, (np.floating, float)) else v)


# ---------------------------------------------------------------- 목록·상태
def list_uploads():
    os.makedirs(UP, exist_ok=True)
    out = []
    for d in sorted(os.listdir(UP)):
        st = _j(os.path.join(UP, d, "status.json"))
        if st:
            out.append(st)
    return out


def state():
    """화면용: 업로드 목록, 파일럿 진행·판정, 후보 모델, 지금 도는 작업."""
    ups = list_uploads()
    os.makedirs(CAND, exist_ok=True)
    cands = [c for c in (_j(os.path.join(CAND, d, "manifest.json")) for d in sorted(os.listdir(CAND))) if c]
    return dict(uploads=ups, pilot=_j(os.path.join(UP, "pilot.json"), dict(need=_need(), n=0, 상태="데이터 없음")), feedback=feedback_summary(),
                candidates=cands, busy=LOCK.locked(), rule="이도겸/pilot/파일럿_사전등록_2026-12-01.md")


def _status(uid):
    return _j(os.path.join(UP, uid, "status.json"))


def _set(uid, **kw):
    p = os.path.join(UP, uid, "status.json")
    st = _j(p, {})
    st.update(kw); st["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _w(p, st)
    return st


def _step(uid, step, **kw):
    st = _status(uid) or {}
    steps = st.get("steps", {})
    steps[step] = dict(steps.get(step, {}), **kw)
    return _set(uid, steps=steps)


# ---------------------------------------------------------------- 1. 올리기·점검
def new_upload(data: bytes, name: str, test=False):
    os.makedirs(UP, exist_ok=True)
    seq = 1 + max([int(s.get("seq", 0)) for s in list_uploads()] or [0])
    uid = time.strftime("%Y%m%d-%H%M%S") + f"-{seq:03d}"
    d = os.path.join(UP, uid); os.makedirs(d)
    open(os.path.join(d, "original.csv"), "wb").write(data)
    _set(uid, id=uid, seq=seq, name=os.path.basename(name or "upload.csv")[:120], test=bool(test), bytes=len(data),
         sha256=hashlib.sha256(data).hexdigest()[:16], made=time.strftime("%Y-%m-%d %H:%M:%S"),
         steps={s: dict(state="대기") for s in STEPS[:2]} | {"재학습": dict(state="누르면 시작")})
    return uid


def _colmap(cols):
    m = {}
    for c in cols:
        k = re.search(r"\(([^)]+)\)\s*$", str(c))
        m[c] = (k.group(1) if k else str(c)).strip().lstrip("﻿")
    return m


def check(uid):
    d = os.path.join(UP, uid)
    _step(uid, "점검", state="진행 중")
    X = pd.read_csv(os.path.join(d, "original.csv"), encoding="utf-8-sig", low_memory=False)
    X = X.rename(columns=_colmap(X.columns))
    errs, warns = [], []
    miss = [c for c in REQ if c not in X.columns]
    if miss:
        errs.append(f"필요한 열이 없음: {', '.join(miss)}")
    if not len(X):
        errs.append("행이 없음")
    rep = dict(행=int(len(X)))
    if not errs:
        for c in ("trip_id", "elapsed_sec", "ch1_temp", "ch2_temp", "ch1_min_temp", "ch1_max_temp", "ch2_min_temp", "ch2_max_temp"):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if X.trip_id.isna().any():
            errs.append(f"운행번호가 숫자가 아닌 행 {int(X.trip_id.isna().sum())}개")
        use = {u for c in ("ch1_usage", "ch2_usage") for u in X[c].dropna().astype(str).unique()}
        bad_use = sorted(use - {"냉장", "냉동", "미사용"})
        if bad_use:
            warns.append(f"모르는 칸 용도 {bad_use[:5]} — 냉장·냉동만 씀")
        trips = X.trip_id.dropna().unique()
        rep.update(운행=int(len(trips)))
        if len(trips) < 10:
            errs.append(f"운행이 {len(trips)}개뿐 — 10개 이상 필요")
        step = X.sort_values(["trip_id", "elapsed_sec"]).groupby("trip_id").elapsed_sec.diff().dropna()
        rep["기록_간격_중앙_초"] = _f(step.median()) if len(step) else None
        if len(step) and abs(step.median() - 60) > 5:
            warns.append(f"기록 간격 중앙 {step.median():.0f}초 — 1분 기록이 아님(분석은 1분 기준)")
        T = pd.concat([X.loc[X.ch1_usage.isin(["냉장", "냉동"]), "ch1_temp"], X.loc[X.ch2_usage.isin(["냉장", "냉동"]), "ch2_temp"]])
        rep["온도_빈칸_비율"] = _f(T.isna().mean()) if len(T) else None
        rep["센서이상_비율"] = _f((T.abs() >= 100).mean()) if len(T) else None
        rep["불가능값_비율"] = _f(((T < -40) | (T > 50)).mean()) if len(T) else None
        rep["상태_이상_비율"] = _f(X.temp_status.astype(str).eq("이상").mean())
        for k, lim in (("온도_빈칸_비율", 0.05), ("센서이상_비율", 0.01)):
            if (rep.get(k) or 0) > lim:
                warns.append(f"{k} {100 * rep[k]:.1f}% — 기준({100 * lim:.0f}%)보다 높음(결측에 약한 경보 체계, 결과 해석 주의)")
        for c in (1, 2):
            u = X[f"ch{c}_usage"].isin(["냉장", "냉동"])
            if (u & ~(X[f"ch{c}_min_temp"] < X[f"ch{c}_max_temp"])).any():
                warns.append(f"채널{c} 허용 범위가 비었거나 거꾸로인 행 {int((u & ~(X[f'ch{c}_min_temp'] < X[f'ch{c}_max_temp'])).sum())}개")
    if errs:
        _step(uid, "점검", state="실패", 오류=errs, 경고=warns, 요약=rep)
        _step(uid, "채점", state="점검 실패로 안 함")
        return False
    me = _status(uid)
    passed = lambda u: str(u.get("steps", {}).get("점검", {}).get("state", "")).startswith("통과")   # 점검에서 거부된 업로드는 세지 않음
    dup = [u["id"] for u in list_uploads() if u["id"] != uid and passed(u) and u.get("sha256") == me.get("sha256")]
    if dup:
        errs.append(f"같은 파일을 이미 올림({dup[0]}) — 같은 운행이 표본에 두 번 들어가는 것을 막음")
    fp = _fingerprints(X)
    if not me.get("test"):                                    # 원자료(이미 분석한 운행)·앞선 업로드와 겹치면 파일럿 표본에 넣지 않음
        raw_fp = _raw_fingerprints()
        prev = set().union(*[set(map(tuple, _j(os.path.join(UP, u["id"], "fingerprints.json"), []))) for u in list_uploads() if u["id"] != uid and not u.get("test") and passed(u)] or [set()])
        n_raw, n_prev = len(fp & raw_fp), len(fp & prev)
        if n_raw:
            errs.append(f"원자료(이미 분석한 3개월)와 같은 운행 {n_raw}개 — 시험용으로 다시 올리세요")
        if n_prev:
            errs.append(f"앞선 업로드와 같은 운행 {n_prev}개 — 중복으로 표본이 부풀지 않게 막음")
    if errs:
        _step(uid, "점검", state="실패", 오류=errs, 경고=warns, 요약=rep)
        _step(uid, "채점", state="점검 실패로 안 함")
        return False
    _w(os.path.join(d, "fingerprints.json"), sorted(map(list, fp), key=str))
    seq = int(me["seq"])
    X["trip_id"] = (ID_BASE * seq + X.trip_id.astype(np.int64)).astype(np.int64)
    if "trip_duration_sec" not in X.columns:
        X["trip_duration_sec"] = X.groupby("trip_id").elapsed_sec.transform("max")
    head = pd.read_csv(RAW, nrows=0, encoding="utf-8-sig").columns          # 원자료와 같은 머리말(한글(영문))로 다시 씀
    hm = _colmap(head)
    X[[hm[c] for c in head]].set_axis(list(head), axis=1).to_csv(os.path.join(d, "data.csv"), index=False, encoding="utf-8-sig")
    _step(uid, "점검", state="통과" if not warns else "통과(경고 있음)", 오류=[], 경고=warns, 요약=rep)
    return True


def _fingerprints(X):
    """운행 지문: (운행 길이 초, 행 수, 처음 기록 두 칸 온도) — 운행번호가 달라도 같은 운행을 알아봄."""
    g = X.sort_values(["trip_id", "elapsed_sec"]).groupby("trip_id")
    f = pd.DataFrame(dict(dur=g.elapsed_sec.max(), n=g.size(), t1=g.ch1_temp.first(), t2=g.ch2_temp.first()))
    return {(int(r.dur), int(r.n), None if pd.isna(r.t1) else round(float(r.t1), 1), None if pd.isna(r.t2) else round(float(r.t2), 1)) for r in f.itertuples()}


def _raw_fingerprints():
    p = os.path.join(UP, "_raw_fingerprints.json")
    if os.path.exists(p):
        return set(map(tuple, _j(p, [])))
    X = pd.read_csv(RAW, encoding="utf-8-sig", low_memory=False)
    X = X.rename(columns=_colmap(X.columns))
    for c in ("ch1_temp", "ch2_temp", "elapsed_sec"):
        X[c] = pd.to_numeric(X[c], errors="coerce")
    fp = _fingerprints(X)
    _w(p, sorted(map(list, fp), key=str))
    return fp


# ---------------------------------------------------------------- 2. 고정 모델로 채점
def _prepare(uid):
    """새 데이터 → (L, ids, E, G, S, 30분 예측 자료). 캐시."""
    d = os.path.join(UP, uid); f = os.path.join(d, "prepared.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    from coldeye.real.data import read_raw, to_long
    from 이도겸.alarm import data as AD
    from 이도겸.explore16.cum30_data import build as e3_build
    from 이도겸.loss.always_out import channel_table, early_signal
    from 이도겸.loss.team_def import classify, load_long
    from 이도겸.risk import long_exc as le
    path = os.path.join(d, "data.csv")
    raw = read_raw(path); L = to_long(raw)
    ids = np.sort(L.vid.unique())
    E, G = le.build(AD.le_input(L, ids)); G = AD.add_features(G)
    Lt = load_long(path); T, C = channel_table(classify(Lt[Lt.trip.isin(ids)]))
    s = early_signal(C, 30.0).reindex(T.index).fillna(False)
    S = pd.DataFrame(dict(signal=s, always=~T.anyin & (T.n > 0), dev=T.dev, usage=T.usage))
    D3 = e3_build(L, ids, "up").reset_index(drop=True)
    out = dict(L=L, ids=ids, E=E, G=G, S=S, D3=D3)
    pickle.dump(out, open(f, "wb"))
    return out


def _alarm(X, P, clf):
    from 이도겸.alarm import run as AR
    tab, st = AR.evaluate_part("새 데이터", X["ids"], X["L"], X["E"], X["G"], P, clf, X["S"])
    t1 = AR.h1_test(st, X["E"], X["G"], X["L"], X["ids"])
    sel = tab[tab["방식"] == AR.SELECTED].iloc[0]; base = tab[tab["방식"] == AR.BASE].iloc[0]
    return dict(H1={k: _f(v) if not isinstance(v, (bool, np.bool_)) else bool(v) for k, v in t1.items()},
                경보_10h=dict(현행=_f(base["경보_10h"]), 제안=_f(sel["경보_10h"])),
                포착_등록=dict(현행=_f(base["포착률_등록"]), 제안=_f(sel["포착률_등록"])),
                포착_확정전=dict(현행=_f(base["포착률"]), 제안=_f(sel["포착률"]))), st


def _e3(D3, model=None):
    from 이도겸.explore16.cum30_pairs import gru_pred
    from 이도겸.explore16.cum30_train import DEV, Net, Norm, paired, pred_net  # noqa: F401 (Norm: pickle 복원용)
    import __main__
    __main__.Norm = Norm                                   # 저장 모델이 __main__.Norm 이름으로 pickle 됨(cum30_train 을 직접 실행해 저장)
    if not len(D3):
        return None
    y, trips = D3.y.to_numpy(), D3.vid.to_numpy()
    base = D3.excess.to_numpy() * 30.0
    if model is None:
        pg = gru_pred("B", D3)
    else:
        M = pickle.load(open(model, "rb")); Sv, Xv = M["norm"].tensors(D3, M["seq_cols"]); ps = []
        for st_ in M["states"]:
            net = Net(Sv.shape[2], Xv.shape[1]).to(DEV); net.load_state_dict(st_); ps.append(pred_net(net, Sv, Xv))
        pg = np.mean(ps, 0)
    ci, m = paired(y, base, pg, trips)
    return dict(시점=int(len(D3)), 운행=int(len(set(trips))), MAE_단순=_f(np.abs(np.maximum(base, 0) - y).mean()), MAE_GRU=_f(np.abs(np.maximum(pg, 0) - y).mean()),
                MAE_감소=_f(m), 구간95=[_f(x) for x in ci])


FROZEN_KEYS = ("이도겸/data/alarm/params.json", "이도겸/data/alarm/_cache/modelA.pkl", "out/explore16/models/gru_B.pkl")


def _check_frozen():
    """사전 등록 2절: 고정 모델·문턱이 평가 구간 열기 때 해시와 같아야 채점한다."""
    rec = _j(os.path.join(ROOT, "이도겸", "data", "봉인_열기기록.json"), {})
    fz = rec.get("frozen_sha256", {})
    bad = []
    for k in FROZEN_KEYS:
        p = os.path.join(ROOT, *k.split("/"))
        h = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
        exp = fz.get(k)
        if not exp or not h or h != exp:
            bad.append(k)
    if bad:
        raise ValueError("고정 모델이 평가 구간 열기 때와 다르다(파일럿 사전 등록 2절) — 채점하지 않음: " + ", ".join(bad))


def score(uid):
    from 이도겸.alarm import data as AD
    d = os.path.join(UP, uid)
    _step(uid, "채점", state="진행 중")
    _check_frozen()
    X = _prepare(uid)
    P = json.load(open(os.path.join(AD.OUT, "params.json"), encoding="utf-8"))
    clf = pickle.load(open(os.path.join(AD.CACHE, "modelA.pkl"), "rb"))
    res, st = _alarm(X, P, clf)
    res["E3"] = _e3(X["D3"])
    pickle.dump(dict(st=st), open(os.path.join(d, "streams.pkl"), "wb"))
    # 후보 모델: 이 업로드로 학습하지 않은 것만 나란히 채점
    res["후보"] = []
    os.makedirs(CAND, exist_ok=True)
    for cd in ([] if (_status(uid) or {}).get("test") else sorted(os.listdir(CAND))):     # 시험용(이미 쓴 운행)으로는 후보를 평가하지 않음
        M = _j(os.path.join(CAND, cd, "manifest.json"))
        if not M or uid in M.get("trained_on", []):
            continue
        Pc = json.load(open(os.path.join(CAND, cd, "params.json"), encoding="utf-8"))
        clf_c = pickle.load(open(os.path.join(CAND, cd, "modelA.pkl"), "rb"))
        rc, _ = _alarm(X, Pc, clf_c)
        res["후보"].append(dict(후보=cd, 경보=rc, E3=_e3(X["D3"], os.path.join(CAND, cd, "gru_B.pkl")) if os.path.exists(os.path.join(CAND, cd, "gru_B.pkl")) else None))
    _w(os.path.join(d, "result.json"), res)
    _step(uid, "채점", state="완료", 결과=res)
    _set(uid, scored=True, 운행=int(len(X["ids"])))
    pilot()
    return res


def pilot():
    """쌓인 업로드(시험용 제외)로 H1 파일럿: 1,410운행 이상이 처음 되는 때 한 번 판정, 그 전·뒤는 보고."""
    from 이도겸.alarm import run as AR
    need = _need()
    pf = os.path.join(UP, "pilot.json")
    prev = _j(pf, {})
    ups = [u for u in list_uploads() if u.get("scored") and not u.get("test")]
    n = int(sum(u.get("운행", 0) for u in ups))
    out = dict(need=need, n=n, uploads=[u["id"] for u in ups], 판정=prev.get("판정"), updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    if not ups:
        out["상태"] = "데이터 없음"; _w(pf, out); return out
    Xs = [_prepare(u["id"]) for u in ups]
    STs = [pickle.load(open(os.path.join(UP, u["id"], "streams.pkl"), "rb"))["st"] for u in ups]
    st = {k: pd.concat([s[k] for s in STs if k in s], ignore_index=True) for k in STs[0]}
    E = pd.concat([x["E"] for x in Xs], ignore_index=True); G = pd.concat([x["G"] for x in Xs], ignore_index=True)
    L = pd.concat([x["L"] for x in Xs], ignore_index=True); ids = np.concatenate([x["ids"] for x in Xs])
    t1 = AR.h1_test(st, E, G, L, ids)
    est = {k: _f(v) if not isinstance(v, (bool, np.bool_)) else bool(v) for k, v in t1.items()}
    ok = bool(t1["경보감소율"] >= 0.30 and t1["감소율_하"] > 0 and max(t1["p_a"], t1["p_b"]) < 0.05)
    if out["판정"] is None and n >= need:                     # 처음 기준 표본에 닿은 때 한 번만
        out["판정"] = dict(통과=ok, 운행=n, 시각=out["updated"], 업로드=out["uploads"], 추정=est,
                         기준="감소율 ≥ 30% · 하한 > 0 · p_H1 = max(p_a, p_b) < 0.05(단측, 비열등 −5%p) — 파일럿 사전 등록 4절")
    out["추정"] = est
    out["상태"] = ("판정 완료" + (" — 이후 업로드는 보고만" if out["판정"] and n > out["판정"]["운행"] else "")) if out["판정"] else f"쌓는 중 {n:,}/{need:,}운행 — 판정 전(현재 추정은 참고)"
    _w(pf, out)
    return out


# ---------------------------------------------------------------- 현장 정보(기사 답 = 원인 정답)
FB = os.path.join(UP, "feedback.jsonl")
FB_CAUSES = ("하역 중(문 열림)", "문 닫았음", "설정 바꿈", "냉동기 이상", "문제 없음(센서·오경보)", "이유 모름")
FB_MIN = 30                      # 원인 분류 후보를 만들 최소 답 수(이유 모름 제외)


def add_feedback(rec):
    """기사 앱 알림 카드에서 누른 답 하나. 같은 (운행, 칸, 시각)은 마지막 답만 쓴다(읽을 때)."""
    if rec.get("cause") not in FB_CAUSES + ("",):
        raise ValueError("모르는 답")
    os.makedirs(UP, exist_ok=True)
    r = dict(trip=int(rec["trip"]), ch=int(rec["ch"]), t=int(round(float(rec["t"]))), typ=str(rec.get("typ", ""))[:60], cause=rec.get("cause", ""),
             preset=str(rec.get("preset", ""))[:10], 시각=time.strftime("%Y-%m-%d %H:%M:%S"))
    open(FB, "a", encoding="utf-8").write(json.dumps(r, ensure_ascii=False) + "\n")
    return r


def feedback():
    """마지막 답만(빈 답 = 취소) 남긴 표."""
    if not os.path.exists(FB):
        return pd.DataFrame(columns=["trip", "ch", "t", "typ", "cause", "시각"])
    X = pd.DataFrame([json.loads(l) for l in open(FB, encoding="utf-8") if l.strip()])
    X = X.drop_duplicates(["trip", "ch", "t", "typ"], keep="last")          # 같은 분에 다른 알림이 있어도 섞이지 않게
    return X[X.cause != ""].reset_index(drop=True)


def feedback_summary():
    X = feedback()
    return dict(n=int(len(X)), 원인별=X.cause.value_counts().to_dict() if len(X) else {}, 쓸_수_있는_답=int((X.cause != "이유 모름").sum()) if len(X) else 0, 최소=FB_MIN,
                rows=X[["trip", "ch", "t", "typ", "cause"]].tail(2000).to_dict("records") if len(X) else [])   # 화면이 누른 상태를 되살리는 데 씀


def _cause_model(cd, Xs):
    """현장 정보로 원인 분류 후보(경보 시각의 온도 특징 → 원인). 답이 모자라면 정답 표만 붙인다."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from 이도겸.alarm import data as AD
    F = feedback()
    F.to_csv(os.path.join(cd, "현장정보_정답.csv"), index=False, encoding="utf-8-sig")
    F = F[F.cause != "이유 모름"]
    if len(F) < FB_MIN or F.cause.nunique() < 2:
        return dict(상태=f"현장 정보 {len(F)}건(이유 모름 제외) — {FB_MIN}건·2종류 미만이라 원인 분류 후보는 만들지 않고 정답 표만 붙임", n=int(len(F)))
    raw, L0, _ = AD.load(); ids0 = AD.split_ids(raw, L0)
    Gs = [AD.grid_part(L0, ids0[p], p)[1] for p in ("학습", "검증")] + [x["G"] for x in Xs]
    G = pd.concat([g[["trip", "ch", "m"] + AD.FEATS_A] for g in Gs], ignore_index=True)
    M = F.merge(G, left_on=["trip", "ch", "t"], right_on=["trip", "ch", "m"], how="inner")
    if len(M) < FB_MIN or M.cause.nunique() < 2:
        return dict(상태=f"온도 기록과 짝지은 답 {len(M)}건 — 모자라서 정답 표만 붙임", n=int(len(M)))
    M = M.sort_values("시각")
    k = int(len(M) * 0.8)                                       # 나중 20%로 정확도 참고(시간 순서로 나눔)
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(M.iloc[:k][AD.FEATS_A], M.iloc[:k].cause)
    acc = float((clf.predict(M.iloc[k:][AD.FEATS_A]) == M.iloc[k:].cause).mean()) if len(M) - k >= 5 else None
    base = float((M.iloc[k:].cause == M.iloc[:k].cause.mode()[0]).mean()) if len(M) - k >= 5 else None
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(M[AD.FEATS_A], M.cause)
    pickle.dump(clf, open(os.path.join(cd, "cause_model.pkl"), "wb"))
    return dict(상태="원인 분류 후보를 만듦(경보 시각 온도 특징 → 기사 답)", n=int(len(M)), 원인=M.cause.value_counts().to_dict(),
                나중20_정확도=acc, 가장흔한답_정확도=base)


# ---------------------------------------------------------------- 3. 재학습 후보
def retrain(uid):
    """학습 구간 + 쌓인 업로드(시험용 포함 여부는 업로드 표시대로)로 후보 모델을 만든다. 고정 모델은 바꾸지 않는다."""
    import torch  # noqa: F401
    from 이도겸.alarm import data as AD, run as AR
    from 이도겸.explore16.cum30_train import B_COLS, Net, Norm, SEEDS, fit_net, load  # noqa: F401
    _step(uid, "재학습", state="진행 중", 단계="자료 모으기")
    ups = [u for u in list_uploads() if u.get("scored") and (not u.get("test") or u["id"] == uid)]
    Xs = [_prepare(u["id"]) for u in ups]
    cid = time.strftime("%Y%m%d-%H%M%S"); cd = os.path.join(CAND, cid); os.makedirs(cd)
    # ① 예고 모델 A: 학습 구간 격자 + 올린 데이터 격자
    _step(uid, "재학습", 단계="예고 모델 A")
    raw, L0, R0 = AD.load(); ids0 = AD.split_ids(raw, L0)
    _, Gtr = AD.grid_part(L0, ids0["학습"], "학습")
    Gup = pd.concat([x["G"] for x in Xs], ignore_index=True)
    clf = AR.train_A(pd.concat([Gtr, Gup], ignore_index=True))
    pickle.dump(clf, open(os.path.join(cd, "modelA.pkl"), "wb"))
    # ② 문턱: 올린 데이터에서 같은 고르는 규칙
    _step(uid, "재학습", 단계="경보 문턱 고르기")
    E = pd.concat([x["E"] for x in Xs], ignore_index=True); L = pd.concat([x["L"] for x in Xs], ignore_index=True)
    S = pd.concat([x["S"] for x in Xs]); ids = np.concatenate([x["ids"] for x in Xs])
    P, _, _ = AR.choose(Gup, E, L, ids, clf, AR.setup_alerts(S, Gup))
    _w(os.path.join(cd, "params.json"), P)
    # ③ 30분 예측 GRU-B: 학습 구간 + 올린 데이터, 같은 구조·설정(씨드 3, 멈춤 판단 = 운행 번호 끝자리 0)
    _step(uid, "재학습", 단계="30분 예측 GRU-B")
    tr = pd.concat([load("학습")] + [x["D3"] for x in Xs if len(x["D3"])], ignore_index=True)
    sc = [0, 1, 2, 3]
    no = Norm(tr, B_COLS); Str, Xtr = no.tensors(tr, sc); y = tr.y.to_numpy(); hold = (tr.vid % 10 == 0).to_numpy()
    states, best = [], []
    for seed in SEEDS:
        st_, b = fit_net(Str[~hold], Xtr[~hold], y[~hold], Str[hold], Xtr[hold], y[hold], seed)
        states.append(st_); best.append(float(b))
    pickle.dump(dict(norm=no, states=states, seq_cols=sc, cols=B_COLS), open(os.path.join(cd, "gru_B.pkl"), "wb"))
    _step(uid, "재학습", 단계="원인 분류(현장 정보)")
    cause = _cause_model(cd, Xs)
    man = dict(id=cid, made=time.strftime("%Y-%m-%d %H:%M:%S"), trained_on=[u["id"] for u in ups], 시험용_포함=any(u.get("test") for u in ups),
               올린_운행=int(sum(len(x["ids"]) for x in Xs)), 문턱=P, GRU_멈춤_MAE=best, 원인분류=cause,
               상태="평가 대기 — 학습에 쓰지 않은 다음 업로드에서 고정 모델과 나란히 채점(자동 교체 없음)")
    _w(os.path.join(cd, "manifest.json"), man)
    _step(uid, "재학습", state="완료", 단계="", 후보=cid)
    return man


# ---------------------------------------------------------------- 작업 실행(서버가 부름)
def _run(fn, uid, step):
    with LOCK:
        try:
            fn(uid)
        except Exception as e:      # 화면에 원인을 보여 준다
            _step(uid, step, state="오류", 오류=[f"{type(e).__name__}: {e}"], trace=traceback.format_exc()[-2000:])


def start_pipeline(uid):
    def job():
        with LOCK:
            try:
                if check(uid):
                    score(uid)
            except Exception as e:
                st = _status(uid) or {}
                step = "채점" if st.get("steps", {}).get("점검", {}).get("state", "").startswith("통과") else "점검"
                _step(uid, step, state="오류", 오류=[f"{type(e).__name__}: {e}"], trace=traceback.format_exc()[-2000:])
    threading.Thread(target=job, daemon=True).start()


def start_retrain(uid):
    st = _status(uid)
    if not st or not st.get("scored"):
        raise ValueError("채점이 끝난 업로드에서만 재학습할 수 있다(평가 먼저)")
    if LOCK.locked():
        raise ValueError("다른 작업이 도는 중")
    threading.Thread(target=_run, args=(retrain, uid, "재학습"), daemon=True).start()


def delete(uid):
    """시험용 업로드 지우기(파일럿 표본에 든 업로드는 지우지 않음)."""
    st = _status(uid)
    if not st:
        raise ValueError("없는 업로드")
    if not st.get("test") and st.get("scored"):              # 사전 등록 3절: 결과를 보고 표본을 바꾸지 않는다(점검에서 거부된 업로드는 표본에 없어 지울 수 있음)
        raise ValueError("시험용이 아닌 업로드는 지우지 않는다(결과를 보고 표본을 바꾸는 것을 막음)")
    log = os.path.join(UP, "삭제기록.jsonl")
    open(log, "a", encoding="utf-8").write(json.dumps(dict(id=uid, name=st.get("name"), sha256=st.get("sha256"), 지운때=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False) + "\n")
    shutil.rmtree(os.path.join(UP, uid))
    pilot()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--test", action="store_true"); ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()
    u = new_upload(open(a.csv, "rb").read(), a.csv, test=a.test)
    print("업로드", u, flush=True)
    if check(u):
        r = score(u); print(json.dumps({k: r[k] for k in ("H1", "경보_10h", "포착_등록", "E3")}, ensure_ascii=False, indent=1))
        if a.retrain:
            print(json.dumps(retrain(u), ensure_ascii=False, indent=1, default=str))
    print(json.dumps(_status(u)["steps"]["점검"], ensure_ascii=False, indent=1))
