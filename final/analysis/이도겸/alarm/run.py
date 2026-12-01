r"""경보 체계 제안(결정 J ①~⑤)을 실데이터에서 회사 기준선과 같은 채점으로 비교한다 (2026-11-29).

기준선  회사 서면 회신(11/12): 이탈 기록 1건이라도 있으면 알림, 같은 차량(= 운행) 20분 재알림 제한
        → coldeye.core.evaluate.current_rule(per='vehicle') 그대로.
①  출발 직후 설정 점검: 이도겸/loss/always_out.early_signal(첫 30분 기록이 모두 범위 밖 & 중앙값이 범위에서 2℃ 넘게 떨어짐)
    → 채널마다 '설정 점검' 1건(출발 30분). 그 뒤 이 채널의 이탈 경보는 관리자 대기열로(관제 실시간 경보에서 뺌, 따로 셈)
②  안정 칸 조기 경보(1안 A·B, 2단계): 안정 칸 = 직전 60분 범위 밖 5분 이하 & 이탈 시작 1번 이하
    A 예고 = 그래디언트 부스팅(인과 특징, 학습 구간으로 학습) — 문턱은 검증 구간에서 1안 기준 '센서 100시간당 불필요 경보 10건'
    B 지속 = 1안 강한 규칙(범위 밖 경과 ≥ k분) — k는 검증 구간 안정 칸 짧은 이탈 오경보 10%(1안 기준)
③  누적 노출: 이탈 사건(5분 안 복귀 병합) 안에서 공기 ℃·분(팀 단위)이 예산을 넘을 때마다 1건(넘은 만큼 다음 예산까지 = 위험이 커질 때만 재알림)
    예산은 검증 구간에서 정함(③ 10시간당 경보가 목표 이하가 되는 가장 작은 예산). 예산-포착 곡선을 함께 낸다
④  받는 사람 나누기: 차량 N대(10~100) 관제 부하(10분당 경보)를 ISA-18.2/EEMUA 191 기준과 비교, 기사 할 일 카드 표
⑤  재알림: 같은 촉발(이탈 기록) 위에서 고정 20분(차량·채널) 대 ℃·분이 S만큼 늘 때만 재알림
감시 시작: ②③은 예냉이 끝난 뒤(범위 안 5분 연속을 처음 채운 분, 또는 냉장 30·냉동 50분 경과)부터. 예냉 중 문제는 ①이 맡는다.

실행(저장소 루트): PYTHONPATH=. .venv\Scripts\python -m 이도겸.alarm.run            # 학습·검증(0~80%)만
                  PYTHONPATH=. .venv\Scripts\python -m 이도겸.alarm.run --sealed   # 봉인(80~100%) 한 번 열기 — 사전 등록 뒤에만
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from coldeye.config import Config
from coldeye.core.evaluate import current_rule
from 이도겸.alarm import data as D
from 이도겸.risk import long_exc as le

PARAMS = os.path.join(D.OUT, "params.json")
BUDGETS = [5, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 500]
RATE3 = 2.0          # ③ 고정 소량 목표: 10시간당 2건(기준선의 약 1/8). 검증 구간에서 이 이하가 되는 가장 작은 예산
STEPS5 = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
EPISODE_CALM = 30   # ⑤ 30분 넘게 범위 밖 기록이 없다가 다시 나오면 새 에피소드(첫 기록에 바로 알림)
MERGE_DISP = 10      # 관제 화면: 같은 채널 10분 안 여러 경보는 1건으로(1안 A 재경보 간격과 같음)
ISA_OK, ISA_FLOOD = 1.0, 10.0   # ISA-18.2/EEMUA 191: 10분당 1건 이하 = 감당 가능(평상), 10건 초과 = 경보 홍수


# ---------------------------------------------------------------- ① 설정 점검
def setup_signal(ids):
    """team_def 로 읽은 채널 운행 표에 always_out.early_signal(W=30) — (trip, ch) → 신호, 내내 범위 밖 여부."""
    from 이도겸.loss.always_out import channel_table, early_signal
    from 이도겸.loss.team_def import classify, load_long
    Lt = load_long()
    Lt = Lt[Lt.trip.isin(ids)]
    T, C = channel_table(classify(Lt))
    s = early_signal(C, 30.0).reindex(T.index).fillna(False)
    always = ~T.anyin & (T.n > 0)
    return pd.DataFrame(dict(signal=s, always=always, dev=T.dev, usage=T.usage))


def setup_alerts(S, G):
    m0 = G.groupby(["trip", "ch"]).m.agg(["min", "max"])
    x = S[S.signal].join(m0, how="inner")
    return pd.DataFrame(dict(trip=x.index.get_level_values(0), ch=x.index.get_level_values(1),
                             t=np.minimum(x["min"] + 30, x["max"]).to_numpy(), typ="① 설정 점검"))


def route(A, setup):
    """① 신호가 켜진 채널은 설정 점검 시각 이후 경보를 관리자 대기열로. 반환 (관제, 관리자)."""
    if not len(A) or not len(setup):
        return A, A.iloc[:0]
    ts = setup.set_index(["trip", "ch"]).t
    t0 = ts.reindex(pd.MultiIndex.from_arrays([A.trip, A.ch])).to_numpy()
    mgr = np.isfinite(t0) & (A.t.to_numpy() >= t0) & (A.typ.to_numpy() != "① 설정 점검")
    return A[~mgr], A[mgr]


# ---------------------------------------------------------------- ② 안정 칸 A·B
def train_A(Gtr):
    m = Gtr.a_row & Gtr.stable & Gtr.active
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
    return clf.fit(Gtr.loc[m, D.FEATS_A], Gtr.loc[m, "yA"])


def score_A_rows(clf, G):
    s = np.full(len(G), -1.0)
    m = (G.a_row & G.stable & G.active).to_numpy()
    s[m] = clf.predict_proba(G.loc[m, D.FEATS_A])[:, 1]
    return s


def alerts_A(G, s, thr):
    """1안 A와 같은 경보 규칙: 문턱 이상이면 경보, 같은 채널 10분 안 재경보 없음."""
    th = np.where(G.kind.to_numpy() == "frozen", thr["frozen"], thr["chilled"])
    c = np.flatnonzero(G.a_row.to_numpy() & (s >= th))
    rows = []
    tr, ch, m = G.trip.to_numpy(), G.ch.to_numpy(), G.m.to_numpy()
    last = {}
    for i in c:
        k = (tr[i], ch[i])
        if m[i] - last.get(k, -1e9) >= le.LEAD:
            rows.append((tr[i], ch[i], m[i])); last[k] = m[i]
    return pd.DataFrame(rows, columns=["trip", "ch", "t"]).assign(typ="② A 예고")


def stable_events(E, G):
    X = D.event_minutes(E[~E.precool], G)
    return X.assign(stable0=G.stable.to_numpy()[X.i0.to_numpy()], active0=G.active.to_numpy()[X.i0.to_numpy()])


def alerts_B(G, Es, thrB):
    """강한 규칙: 지금 범위 밖이고 경과 ≥ k(냉장·냉동 따로). 사건 시작 때 안정 칸이었던 사건만, 사건당 1건."""
    k = G.k.to_numpy(float); ev = G.ev.to_numpy()
    th = np.where(G.kind.to_numpy() == "frozen", thrB["frozen"], thrB["chilled"])
    c = (ev >= 0) & G.out.to_numpy() & G.active.to_numpy() & (k >= th)
    X = G.loc[c, ["trip", "ch", "ev", "m"]].groupby(["trip", "ch", "ev"]).m.min().reset_index()
    ok = Es[Es.stable0].set_index(["trip", "ch", "ev"]).index
    X = X[pd.MultiIndex.from_frame(X[["trip", "ch", "ev"]]).isin(ok)]
    return pd.DataFrame(dict(trip=X.trip, ch=X.ch, t=X.m, typ="② B 지속"))


def thr_B_stable(G, Es):
    s = le.rule_B_scores(G)
    E2 = Es[Es.stable0].drop(columns=["i0", "i1", "cmin", "stable0", "active0"])
    return le.thr_B(G, E2, s, 0.10)


# ---------------------------------------------------------------- ③ 누적 노출 / ⑤ 위험 증가 재알림
def _seg(G, merge=le.MERGE, active_only=True):
    """이탈 분마다 사건 번호(같은 채널, 직전 범위 밖 분과 merge분 이하 간격이면 같은 사건)와 사건 안 누적 ℃·분."""
    o = G.out.to_numpy()
    if active_only:
        o = o & G.active.to_numpy()
    i = np.flatnonzero(o)
    key = G.key.to_numpy()[i]; m = G.m.to_numpy()[i]; dev = G.dev.to_numpy()[i]
    new = np.r_[True, (key[1:] != key[:-1]) | (np.diff(m) > merge)]
    seg = np.cumsum(new)
    cum = pd.Series(dev).groupby(seg).cumsum().to_numpy()
    return i, seg, cum


def alerts_cum(G, budget, typ="③ 누적 노출"):
    i, seg, cum = _seg(G)
    b = np.where(G.kind.to_numpy()[i] == "frozen", budget["frozen"], budget["chilled"])
    n = np.floor(cum / b)
    prev = pd.Series(n).groupby(seg).shift(1).fillna(0).to_numpy()
    a = i[n > prev]
    return pd.DataFrame(dict(trip=G.trip.to_numpy()[a], ch=G.ch.to_numpy()[a], t=G.m.to_numpy()[a], typ=typ))


def alerts_growth(G, step, calm=EPISODE_CALM):
    """⑤ 위험이 커질 때만 재알림. 촉발은 기준선과 같다(이탈 기록, 예냉 포함).
    채널마다 '에피소드'(범위 밖 기록 사이가 calm분 이하면 같은 에피소드 = 30분 넘게 조용했다가 다시 나오면 새 에피소드)의
    첫 이탈 기록에 1건, 그 뒤엔 에피소드 누적 ℃·분이 step, 3·step, 7·step …(지난 경보 뒤 필요한 증가가 두 배씩)을 넘을 때만 다시 알린다.
    시간이 지났다는 이유만으로는 다시 알리지 않는다."""
    o = G.out.to_numpy()
    i = np.flatnonzero(o)
    key = G.key.to_numpy()[i]; dev = G.dev.to_numpy()[i]; m = G.m.to_numpy()[i]
    new = np.r_[True, (key[1:] != key[:-1]) | (np.diff(m) > calm)]
    ep = np.cumsum(new)
    cum = pd.Series(dev).groupby(ep).cumsum().to_numpy()
    lev = np.floor(np.log2(cum / step + 1.0))
    prev = pd.Series(lev).groupby(ep).shift(1).fillna(-1).to_numpy()
    a = i[new | (lev > prev)]
    return pd.DataFrame(dict(trip=G.trip.to_numpy()[a], ch=G.ch.to_numpy()[a], t=G.m.to_numpy()[a], typ="⑤ 위험 증가 재알림"))


def baseline(L, ids, per="vehicle", gap=None, setup=None):
    """현행 규칙. setup을 주면 ① 신호 채널의 설정 점검 시각 이후 기록은 촉발에서 뺀다(관리자 대기열로 간 뒤의 현행 규칙)."""
    cfg = Config() if gap is None else Config(realert_vehicle_min=gap, realert_channel_min=gap)
    X = L[L.vid.isin(ids)]
    if setup is not None and len(setup):
        t0 = setup.set_index(["trip", "ch"]).t.reindex(pd.MultiIndex.from_arrays([X.vid, X.ch])).to_numpy()
        X = X[~(np.isfinite(t0) & (np.round(X.t_min.to_numpy()) >= t0))]
    al = current_rule(X, cfg, per)
    A = pd.DataFrame(dict(trip=al.vid, ch=al.ch, t=np.round(al.t_meas.to_numpy()), typ="기준선", primary=True))
    if per != "vehicle" or not len(A):
        return A
    # 사전 등록 변경 9(봉인 전): 차량 단위 알림은 '그 순간 범위 밖인 칸 전부'에 붙인다(포착 계산용).
    # 전에는 같은 분에 여러 칸이 밖이면 정렬 순서로 한 칸에만 붙어 포착률이 64~76%로 흔들렸다(독립 재계산에서 발견).
    # 경보 수는 그대로 알림 1건(primary=True 행만 센다).
    O = X[X.out.astype(bool)][["vid", "ch", "t_min"]].assign(t=lambda d: np.round(d.t_min.to_numpy()))
    E = A[["trip", "t"]].merge(O.rename(columns={"vid": "trip"})[["trip", "ch", "t"]], on=["trip", "t"])
    E = E.merge(A[["trip", "ch", "t"]], on=["trip", "ch", "t"], how="left", indicator=True)
    E = E[E._merge == "left_only"].drop(columns="_merge").drop_duplicates()
    return pd.concat([A, E.assign(typ="기준선", primary=False)], ignore_index=True)


def primary(A):
    """경보 수를 셀 때 쓰는 행(차량 단위 알림 1건 = 1행)."""
    return A[A.primary.astype(bool)] if "primary" in A else A


def dispatch_merge(A, gap=MERGE_DISP):
    """관제 화면 표시: 같은 채널 gap분 안의 여러 경보는 첫 건만(유형은 첫 건)."""
    if not len(A):
        return A
    A = A.sort_values(["trip", "ch", "t"]).reset_index(drop=True)
    keep, last = [], {}
    for r in A.itertuples():
        k = (r.trip, r.ch)
        if r.typ == "① 설정 점검" or r.t - last.get(k, -1e9) >= gap:
            keep.append(r.Index)
            if r.typ != "① 설정 점검":
                last[k] = r.t
    return A.loc[keep]


# ---------------------------------------------------------------- ④ 관제 부하
def fleet_load(A, L, ids, Ns=range(10, 101, 10), reps=100, horizon=600, seed=0):
    """차량 N대가 10시간 동안 운행을 연달아 한다고 보고(운행은 그 구간에서 무작위로 뽑음, 첫 운행은 무작위 위상),
    10분 칸마다 관제가 받는 경보 수. 실데이터에 날짜·시각이 없어 출발이 몰리는 효과는 못 본다(평균은 같고 꼬리는 과소)."""
    rng = np.random.default_rng(seed)
    x = L[L.vid.isin(ids)].groupby("vid").t_min.agg(["min", "max"])
    dur = (x["max"] - x["min"]).clip(lower=1.0)
    off = {}
    if len(A):
        a = A.assign(o=A.t.to_numpy() - x["min"].reindex(A.trip).to_numpy())
        off = a.groupby("trip").o.apply(np.asarray).to_dict()
    vids = dur.index.to_numpy(); dv = dur.to_numpy()
    rows = []
    for N in Ns:
        bins = np.zeros((reps, horizon // 10))
        for r in range(reps):
            for _ in range(N):
                t = -rng.uniform(0, 1) * dv[rng.integers(len(vids))]
                while t < horizon:
                    j = rng.integers(len(vids)); o = off.get(vids[j])
                    if o is not None:
                        tt = t + o[(o >= 0) & (o <= dv[j])]
                        tt = tt[(tt >= 0) & (tt < horizon)]
                        np.add.at(bins[r], (tt // 10).astype(int), 1)
                    t += dv[j]
        b = bins.ravel()
        rows.append(dict(차량수=N, 평균_10분당=b.mean(), p95_10분당=np.quantile(b, .95), 최대_10분당=b.max(),
                         칸비율_1건초과=(b > ISA_OK).mean(), 칸비율_홍수10건초과=(b > ISA_FLOOD).mean()))
    return pd.DataFrame(rows)


ACTION_CARDS = pd.DataFrame([
    ("① 설정 점검", "출발 30분", "관리자(배차) + 기사", "설정 확인: 냉동기 설정온도·운전 모드(냉장/냉동)를 화물 범위와 맞춘다. 범위가 잘못 걸렸으면 관리자가 범위 수정",
     "내내 범위 밖 칸의 다수가 설정·모드 불일치(always_out 유형표)"),
    ("② A 예고(안정 칸)", "곧 이탈 예상(10분 안)", "기사", "문 닫기·문 연 시간 줄이기, 정차 중 시동 유지",
     "1안 A: 안정 칸에서 긴 이탈 시작 10분 전 예고. 짧은 이탈 대부분은 문 개방(1번 팀 가정, 결정 H)"),
    ("② B 지속(안정 칸)", "이탈이 k분 이어짐", "기사 → 안 풀리면 관제", "냉동기 작동 확인(송풍·설정), 시동 유지, 문 닫힘 확인",
     "1안 B 강한 규칙: 냉장 약 15·냉동 약 16~19분 지속이면 긴 이탈 가능성 높음"),
    ("③ 누적 노출", "이탈 ℃·분이 예산을 넘음(넘을 때마다)", "관제(위험 순위) + 기사", "냉동기 확인, 배송 순서 조정·가까운 거점 회차 검토(관제)",
     "공기 ℃·분 = 손실 공식 단위(결정 1). 화물 ℃·분·원 번역은 결정 L 표"),
    ("하한 아래(과냉)", "냉장 칸이 하한 아래", "기사", "설정온도 올리기(동결 위험) — 문 문제가 아님",
     "냉장 짧은 이탈 중 하한 아래 몫(H(다))"),
    ("관리자 대기열", "① 이후 같은 칸 이탈", "관리자(실시간 아님)", "운행 뒤 설정·범위 정리, 반복 칸 점검 목록",
     "내내 범위 밖 = 손실 아님(결정 3), 사전 예방 대상"),
    ("화주 리포트", "운행 뒤", "화주", "공기 ℃·분 → 화물 ℃·분 → 원, 누가 내나(결정 L)", "실시간 경보 아님"),
], columns=["경보 유형", "언제", "받는 사람", "할 일(카드 문구)", "근거"])


# ---------------------------------------------------------------- 실행
def evaluate_part(part, ids, L, E, G, P, clf, S):
    """정해진 값(P)으로 한 구간의 모든 방식을 채점. 반환: 비교 표, 경보 묶음."""
    h = D.trip_hours(L, ids)
    Es = stable_events(E, G)
    setup = setup_alerts(S, G)
    A = alerts_A(G, score_A_rows(clf, G), P["thrA"])
    B = alerts_B(G, Es, P["thrB"])
    Ball = alerts_B(G, Es.assign(stable0=True), P["thrB_all"])
    C3 = alerts_cum(G, P["budget3"])
    C3m = alerts_cum(G, P["budget3_match"])
    base = baseline(L, ids)
    rows, streams = [], {}

    def add(name, al, note="", mgr=None):
        r, _ = D.score(al, E, G, h)
        r = dict(구간=part, 방식=name, **r, 관리자대기열_10h=(10 * len(mgr) / h) if mgr is not None else np.nan, 비고=note)   # 관리자대기열_10h = 병합 전 행 수(실험 감사 8-1). 병합 뒤 값은 h1_test의 대기열_10h
        rows.append(r); streams[name] = al
        if mgr is not None:                                   # 감사 6-4: 관리자 대기열(병합 뒤)도 남겨 H1 옆에 '대기열 포함 감소율'을 낸다
            streams["_mgr_" + name] = dispatch_merge(mgr) if len(mgr) else mgr

    add("기준선: 이탈 기록 즉시 + 같은 차량 20분", base, "회사 서면 회신 규칙")
    b_set = route(base.assign(typ="기준선"), setup)
    add("① 설정 점검 알림(출발 30분, 1회)", setup, f"기준선 경보 중 ① 칸에서 설정 점검 뒤 나온 몫 {len(primary(b_set[1])) / max(len(primary(base)), 1):.1%}")
    dA, mA = route(A, setup); dB, mB = route(B, setup); dBa, mBa = route(Ball, setup)
    add("② A 예고만(안정 칸)", dA, "", mA)
    add("② B 지속만(안정 칸)", dB, "", mB)
    dAB = dispatch_merge(pd.concat([dA, dB]))
    add("② 안정 칸 조기 경보(A+B)", dAB, "", pd.concat([mA, mB]))
    add("참고: B 지속을 모든 칸에(안정 여부 무관)", dBa, "1안 강한 규칙, 짧은 이탈 오경보 10%. ① 칸의 설정 점검 뒤 경보는 관리자 대기열로 빼고 셈", mBa)
    d3, m3 = route(C3, setup)
    add(f"③ 누적 노출(예산 {P['budget3']['chilled']} ℃·분, 10시간당 {RATE3:.0f}건 목표)", d3, "", m3)
    d3m, m3m = route(C3m, setup)
    add(f"③ 누적 노출(예산 {P['budget3_match']['chilled']} ℃·분, 기준선 경보 수 맞춤)", d3m, "", m3m)
    allp = dispatch_merge(pd.concat([setup, dA, dB, d3]))
    add("제안 체계 ①+②+③(관제 화면, 같은 칸 10분 병합)", allp, "② = 안정 칸만", pd.concat([mA, mB, m3]))
    allq = dispatch_merge(pd.concat([setup, dA, dBa, d3]))
    add("제안 체계 변형 ①+A(안정 칸)+B(모든 칸)+③", allq, "B를 안정 칸에 한정하지 않음", pd.concat([mA, mBa, m3]))
    bR = baseline(L, ids, setup=setup)
    add("⑤ 고정 20분(같은 차량, ① 분리 뒤)", bR, "기준선 촉발에서 ① 칸만 뺌")
    g5, m5 = route(alerts_growth(G, P["step5"]), setup)
    add(f"⑤ 위험 증가 때만 재알림(첫 {P['step5']} ℃·분, 그 뒤 두 배씩, ① 분리 뒤)", g5, "기준선 촉발, 시간 재알림 없음", m5)
    streams["_setup"] = setup
    return pd.DataFrame(rows), streams


def choose(Gv, Ev, L, ids_v, clf, setup_v):
    """검증 구간에서 값 고르기: A 문턱(1안 기준), B k(1안 기준), ③ 예산, ⑤ 단계. 곡선 표도 낸다."""
    h = D.trip_hours(L, ids_v)
    sA = score_A_rows(clf, Gv)
    thrA = le.thr_A(Gv, sA, 10.0)
    Es = stable_events(Ev, Gv)
    thrB = thr_B_stable(Gv, Es)
    thrB_all = le.thr_B(Gv, Ev, le.rule_B_scores(Gv), 0.10)
    base = baseline(L, ids_v)
    rb, _ = D.score(base, Ev, Gv, h)
    keys = ("경보_10h", "포착률", "포착률_등록", "포착률_냉장", "포착률_냉동", "리드_중앙", "평균이득", "℃분_덮음", "긴이탈_관련경보_비율")
    curve3 = []
    for b in BUDGETS:
        d, m = route(alerts_cum(Gv, {"chilled": b, "frozen": b}), setup_v)
        r, _ = D.score(d, Ev, Gv, h)
        curve3.append(dict(**{"예산_℃분": b}, **{k: r[k] for k in keys}, 관리자대기열_10h=10 * len(m) / h))
    curve3 = pd.DataFrame(curve3)
    ok = curve3[curve3.경보_10h <= RATE3]
    b3 = int(ok["예산_℃분"].min()) if len(ok) else int(curve3["예산_℃분"].max())
    b3m = int(curve3.loc[(curve3.경보_10h - rb["경보_10h"]).abs().idxmin(), "예산_℃분"])
    curve5 = [dict(방식="기준선(같은 차량 20분)", 단계=np.nan, **{k: rb[k] for k in keys})]
    for nm, al in (("고정 20분(같은 차량, ① 분리 뒤)", baseline(L, ids_v, setup=setup_v)),
                   ("고정 20분(같은 채널)", baseline(L, ids_v, "channel", 20.0)),
                   ("고정 30분(같은 채널)", baseline(L, ids_v, "channel", 30.0)),
                   ("고정 60분(같은 채널)", baseline(L, ids_v, "channel", 60.0))):
        r, _ = D.score(al, Ev, Gv, h)
        curve5.append(dict(방식=nm, 단계=np.nan, **{k: r[k] for k in keys}))
    for st in STEPS5:
        d, _ = route(alerts_growth(Gv, st), setup_v)
        r, _ = D.score(d, Ev, Gv, h)
        curve5.append(dict(방식="위험 증가 때만(같은 채널, ① 분리 뒤)", 단계=st, **{k: r[k] for k in keys}))
    curve5 = pd.DataFrame(curve5)
    g = curve5[(curve5.방식.str.startswith("위험 증가")) & (curve5.포착률 >= rb["포착률"])]
    s5 = int(g.단계.max()) if len(g) else int(STEPS5[0])          # 기준선만큼 잡으면서 경보가 가장 적은 단계
    P = dict(thrA={k: float(v) for k, v in thrA.items()}, thrB={k: float(v) for k, v in thrB.items()},
             thrB_all={k: float(v) for k, v in thrB_all.items()},
             budget3={"chilled": b3, "frozen": b3}, budget3_match={"chilled": b3m, "frozen": b3m}, step5=s5, rate3_target=RATE3)
    return P, curve3, curve5


SELECTED = "제안 체계 변형 ①+A(안정 칸)+B(모든 칸)+③"     # 사전 등록 변경 1에서 규칙으로 고른 체계
BASE = "기준선: 이탈 기록 즉시 + 같은 차량 20분"


def h1_test(streams, E, G, L, ids, n=2000, seed=0):
    """사전 등록 H1 판정: 운행 단위 부트스트랩(같은 운행 표본으로 두 방식 짝).
    (a) 경보 감소율 = 1 − 제안/기준(10시간당): 점추정 ≥ 30% 이고 95% 구간 하한 > 0
    (b) 포착률(등록 정의) 차이 = 제안 − 기준: 95% 구간 하한 > −5%p
    p값(Holm용): (a) 감소율 ≤ 0 인 부트스트랩 비율, (b) 차이 ≤ −0.05 비율, H1 p = 둘 중 큰 값(둘 다 만족해야 하므로)."""
    hrs = L[L.vid.isin(ids)].groupby("vid").t_min.agg(lambda s: s.max() - s.min()).clip(lower=1.0) / 60.0
    trips = hrs.index.to_numpy()
    per = {}
    for nm in (BASE, SELECTED):
        al = streams[nm]
        _, X = D.score(al, E, G, float(hrs.sum()))
        lg = X[X.long]
        per[nm] = dict(al=primary(al).groupby("trip").size().reindex(trips, fill_value=0).to_numpy(float),
                       n=lg.groupby("trip").size().reindex(trips, fill_value=0).to_numpy(float),
                       c=lg.groupby("trip").cap2.sum().reindex(trips, fill_value=0).to_numpy(float))
    h = hrs.to_numpy()
    b, s = per[BASE], per[SELECTED]

    def stat(w):
        H = (w * h).sum()
        red = 1 - (w * s["al"]).sum() / H / max((w * b["al"]).sum() / H, 1e-12)
        N = max((w * b["n"]).sum(), 1e-12)
        return red, (w * s["c"]).sum() / N - (w * b["c"]).sum() / N
    pt = stat(np.ones(len(trips)))
    rng = np.random.default_rng(seed)
    B = np.array([stat(np.bincount(rng.integers(0, len(trips), len(trips)), minlength=len(trips)).astype(float)) for _ in range(n)])
    pa, pb = float((B[:, 0] <= 0).mean()), float((B[:, 1] <= -0.05).mean())
    res = dict(경보감소율=pt[0], 감소율_하=np.quantile(B[:, 0], .025), 감소율_상=np.quantile(B[:, 0], .975),
               포착차이=pt[1], 포착차이_하=np.quantile(B[:, 1], .025), 포착차이_상=np.quantile(B[:, 1], .975),
               p_a=pa, p_b=pb, p_H1=max(pa, pb), 운행수=len(trips), 부트스트랩=n)
    # 감사 6-4(변경 24, 보고만 — 판정 규칙 아님): 관리자 대기열(병합 뒤)까지 센 감소율, ① 칸을 뺀 현행 규칙(⑤ 고정 20분) 대비 감소율
    # 실험 감사 8-2: 기준선은 차량 단위 알림(같은 차량 20분), 대기열은 칸 단위 10분 병합 — 단위가 다른 수를 더한 근사
    mq = streams.get("_mgr_" + SELECTED)
    r5n = next((k for k in streams if k.startswith("⑤ 고정 20분")), None)
    if mq is not None and r5n:
        mgr_n = (mq.groupby("trip").size() if len(mq) else pd.Series(dtype=float)).reindex(trips, fill_value=0).to_numpy(float)
        r5_n = primary(streams[r5n]).groupby("trip").size().reindex(trips, fill_value=0).to_numpy(float)
        def stat2(w):
            H = (w * h).sum(); bb = (w * b["al"]).sum() / H
            return 1 - ((w * s["al"]).sum() + (w * mgr_n).sum()) / H / max(bb, 1e-12), 1 - (w * s["al"]).sum() / max((w * r5_n).sum(), 1e-12)
        q0 = stat2(np.ones(len(trips)))
        rng2 = np.random.default_rng(seed + 1)
        Q = np.array([stat2(np.bincount(rng2.integers(0, len(trips), len(trips)), minlength=len(trips)).astype(float)) for _ in range(n)])
        res.update({"감소율_대기열포함": q0[0], "대기열포함_하": float(np.quantile(Q[:, 0], .025)), "대기열포함_상": float(np.quantile(Q[:, 0], .975)),
                    "대기열_10h": float(10 * mgr_n.sum() / h.sum()), "감소율_설정칸뺀기준선대비": q0[1],
                    "설정칸뺀기준선대비_하": float(np.quantile(Q[:, 1], .025)), "설정칸뺀기준선대비_상": float(np.quantile(Q[:, 1], .975))})
    res["통과_a"] = bool(res["경보감소율"] >= 0.30 and res["감소율_하"] > 0)
    res["통과_b"] = bool(res["포착차이_하"] > -0.05)
    res["통과"] = res["통과_a"] and res["통과_b"]
    return res


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed", action="store_true", help="봉인 구간(운행번호 80~100%)을 params.json 값 그대로 한 번 채점")
    a = ap.parse_args(argv)
    raw, L, R = D.load()
    ids = D.split_ids(raw, L)
    os.makedirs(D.OUT, exist_ok=True)
    Etr, Gtr = D.grid_part(L, ids["학습"], "학습")
    fm = os.path.join(D.CACHE, "modelA.pkl")
    if os.path.exists(fm):
        clf = pickle.load(open(fm, "rb"))
    else:
        clf = train_A(Gtr); pickle.dump(clf, open(fm, "wb"))
    if a.sealed and not os.path.exists(os.path.join(D.ROOT, "이도겸", "data", "봉인_열기기록.json")):   # 감사 5-24: 봉인 구간은 open_sealed 로만
        raise SystemExit("봉인 열기 기록이 없다 — 봉인 구간은 python -m 이도겸.open_sealed 로만 연다")
    if a.sealed and os.path.exists(os.path.join(D.OUT, "H1_판정_봉인.json")):   # 감사 6-3: 봉인 결과를 조용히 덮어쓰지 않는다
        raise SystemExit("H1 봉인 판정은 이미 했다. 다시 하지 않는다.")
    if a.sealed:
        P = json.load(open(PARAMS, encoding="utf-8"))
        Es_, Gs_ = D.grid_part(L, ids["봉인"], "봉인")
        tab, st = evaluate_part("봉인", ids["봉인"], L, Es_, Gs_, P, clf, setup_signal(ids["봉인"]))
        tab.round(4).to_csv(os.path.join(D.OUT, "경보비교_봉인.csv"), index=False, encoding="utf-8-sig")
        t1 = h1_test(st, Es_, Gs_, L, ids["봉인"])
        json.dump({k: (float(v) if not isinstance(v, (bool, int)) else v) for k, v in t1.items()}, open(os.path.join(D.OUT, "H1_판정_봉인.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("H1 판정(봉인):", t1)
        print(tab[["방식", "경보_10h", "포착률", "리드_중앙", "℃분_덮음"]].round(3).to_string(index=False))
        return
    Ev, Gv = D.grid_part(L, ids["검증"], "검증")
    S_tr, S_v = setup_signal(ids["학습"]), setup_signal(ids["검증"])
    P, curve3, curve5 = choose(Gv, Ev, L, ids["검증"], clf, setup_alerts(S_v, Gv))
    json.dump(P, open(PARAMS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("고른 값(검증):", P, flush=True)
    curve3.round(4).to_csv(os.path.join(D.OUT, "③누적노출_예산곡선_검증.csv"), index=False, encoding="utf-8-sig")
    curve5.round(4).to_csv(os.path.join(D.OUT, "⑤재알림_비교_검증.csv"), index=False, encoding="utf-8-sig")
    tabs, streams = [], {}
    for part, E, G, S in (("학습", Etr, Gtr, S_tr), ("검증", Ev, Gv, S_v)):
        t, st = evaluate_part(part, ids[part], L, E, G, P, clf, S)
        tabs.append(t); streams[part] = st
    tab = pd.concat(tabs)
    tab.round(4).to_csv(os.path.join(D.OUT, "경보비교_0-80.csv"), index=False, encoding="utf-8-sig")
    t1 = h1_test(streams["검증"], Ev, Gv, L, ids["검증"])          # 판정 코드 미리 돌려 보기(검증 구간, 판정 아님)
    json.dump({k: (float(v) if not isinstance(v, (bool, int)) else v) for k, v in t1.items()}, open(os.path.join(D.OUT, "H1_판정_검증_예행.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("H1 판정 예행(검증):", t1, flush=True)
    print(tab[["구간", "방식", "경보_10h", "포착률", "리드_중앙", "평균이득", "℃분_덮음", "관리자대기열_10h", "비고"]].round(3).to_string(index=False), flush=True)
    # ① 성능(내내 범위 밖 칸 재현율·정밀도)
    r1 = []
    for part, S in (("학습", S_tr), ("검증", S_v)):
        tp = int((S.signal & S.always).sum()); fp = int((S.signal & ~S.always).sum())
        r1.append(dict(구간=part, 채널운행=len(S), 내내범위밖=int(S.always.sum()), 신호=int(S.signal.sum()), 재현율=tp / max(S.always.sum(), 1),
                       정밀도=tp / max(tp + fp, 1), 재현율_벗어난양=S.dev[S.signal & S.always].sum() / max(S.dev[S.always].sum(), 1e-9)))
    pd.DataFrame(r1).round(4).to_csv(os.path.join(D.OUT, "①설정점검_성능.csv"), index=False, encoding="utf-8-sig")
    print(pd.DataFrame(r1).round(3).to_string(index=False))
    # ④ 관제 부하(검증 구간 경보로 차량 N대 모의)
    st = streams["검증"]
    base_name = [k for k in st if k.startswith("기준선")][0]
    props = [k for k in st if k.startswith("제안 체계")]
    prop_name = props[-1]                                           # 변형(B 모든 칸)을 대표로
    fl = pd.concat([fleet_load(primary(st[base_name]), L, ids["검증"]).assign(방식="기준선(같은 차량 20분)")] +
                   [fleet_load(st[k], L, ids["검증"]).assign(방식=k) for k in props])
    fl.round(3).to_csv(os.path.join(D.OUT, "④관제부하_차량수_검증.csv"), index=False, encoding="utf-8-sig")
    print(fl.round(2).to_string(index=False))
    ACTION_CARDS.to_csv(os.path.join(D.OUT, "④기사_할일카드.csv"), index=False, encoding="utf-8-sig")
    # 경보 유형별 1대당 기사 부하(검증)
    h = D.trip_hours(L, ids["검증"])
    pa = st[prop_name]
    pd.DataFrame(dict(경보유형=pa.typ.value_counts().index, 경보_10h=10 * pa.typ.value_counts().to_numpy() / h)).round(3).to_csv(
        os.path.join(D.OUT, "④제안체계_유형별_경보_검증.csv"), index=False, encoding="utf-8-sig")
    print(pa.typ.value_counts().div(h).mul(10).round(2).to_dict())


if __name__ == "__main__":
    main()
