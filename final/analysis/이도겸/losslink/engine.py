"""손실 번역 공통 엔진 (결정 L·C①·H(가), 2026-11-29).

공기 ℃·분(팀 정의) → 화물 ℃·분(상자 겉면·속) → 원. 기존 코드는 고치지 않고 불러 쓴다.
  - 팀 손실 정의: 이도겸/loss/team_def.py (측정마다 ① 운행 중 / ② 종료 직전 / 시작 전 / 내내 범위 밖)
  - 긴·짧은 이탈(1안 정의): 이도겸/risk/long_exc.py (5분 병합, 냉장 30·냉동 60분 이상 = 긴 이탈)
  - 제품 반응·손실 경로·금액: 이도겸/loss/evidence_model.py (item_outcome, _two_node, _prep_series)

예전 손실 모델과 맞춘 점(정렬):
  - 인계 시각에 마지막 30분을 넣는다(include_end=True). 대신 ② 종료 직전 이탈이 만든 손실을 따로 떼어 보고한다.
  - 내내 범위 밖 칸은 손실 표에서 빼고 따로 보고한다.

귀속 방법(제거 반사실): 어떤 이탈 묶음 c의 손실 = 실제 공기로 낸 손실 − 그 묶음의 범위 밖 측정을 가장 가까운 허용 경계로
  눌렀을 때의 손실. 모든 이탈을 누른 값 = '범위 안 노출'이 만든 손실(예: 급식 육류 5℃ 검수, 유통기한 소모).
  묶음별 손실의 합과 전체의 차이는 '상호작용'으로 따로 적는다.

데이터 분할: 운행번호(trip)를 정렬해 0~60% 학습, 60~80% 검증, 80~100% 봉인. 기본은 0~80%만 쓴다.
"""
import os

import numpy as np
import pandas as pd
from scipy.signal import lfilter

import 이도겸.loss.evidence_model as em
from 이도겸.loss.team_def import CATS, classify, load_long
from 이도겸.risk import long_exc as lx

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "losslink")
CARGO = sum(em.CARGO_VALUE_WON) / 2            # 운행당 화물 가치 445만 원(중간값)
ITEMS = list(em.ITEMS)
PATHS = ("A_검수반품", "B_안전폐기", "C_해동", "D_동결피해", "E_유통기한단축")
# 누가 내나: loss/ledger_run.py 의 PAY 와 같다
PAY = {"A_검수반품": "공급사(화주)", "B_안전폐기": "수령처", "C_해동": "운송인(클레임)", "D_동결피해": "운송인(클레임)", "E_유통기한단축": "수령처(숨은 손실)"}
PAYERS = ("공급사(화주)", "운송인(클레임)", "수령처", "수령처(숨은 손실)")
# 이탈 묶음(측정 단위 표시). 팀 분류 × 1안 길이
CLS = ("①긴", "①짧은", "①기타", "②긴", "②짧은·길이모름", "시작전")
CLS_NOTE = {"①긴": "① 운행 중 · 긴 이탈(냉장 30·냉동 60분 이상)", "①짧은": "① 운행 중 · 짧은 이탈(길이 앎)",
            "①기타": "① 운행 중 · 예냉 중이거나 길이 모름", "②긴": "② 종료 직전 · 긴 이탈", "②짧은·길이모름": "② 종료 직전 · 짧거나 길이 모름",
            "시작전": "시작 전 이탈(팀 정의상 손실 아님)"}
SCEN = {False: "일반 거래처", True: "검수형 급식"}
# 민감도 범위: loss/sensitivity_run.py 와 같다(마지막 30분 포함 여부는 정렬로 고정했으므로 뺀다)
RANGES = {"tau_scale": (0.5, 2.0), "inner_mult": (2.3, 10.0), "position_offset": (-1.5, 3.0), "T0_chilled": (1.0, 5.0),
          "freeze_frac": (0.1, 0.6), "q10_leafy": (2.5, 3.0), "q10_poultry": (3.0, 4.7), "thaw_c": (-3.0, -1.0)}


# ------------------------------------------------------------------ 빠른 2단 지연(같은 식, 반복문 대신 선형 필터)
def fast_two_node(Ta, tau_s, tau_c, T0):
    """evidence_model._two_node 와 같은 점화식: s ← s + (Ta−s)a_s, c ← c + (s_new−c)a_c. Ts[k]·Tc[k]는 갱신 전 값."""
    Ta = np.asarray(Ta, float)
    a_s, a_c = 1 - np.exp(-1.0 / tau_s), 1 - np.exp(-1.0 / tau_c)
    y, _ = lfilter([a_s], [1.0, -(1 - a_s)], Ta, zi=[(1 - a_s) * T0])        # y[k] = s 갱신 뒤 값
    z, _ = lfilter([a_c], [1.0, -(1 - a_c)], y, zi=[(1 - a_c) * T0])
    return np.r_[T0, y[:-1]], np.r_[T0, z[:-1]]


def patch():
    """이 프로세스 안에서만 evidence_model 의 _two_node 를 같은 결과의 빠른 함수로 바꾼다(파일은 그대로)."""
    em._two_node = fast_two_node


# ------------------------------------------------------------------ 분할
def split_ids(trips):
    ids = np.sort(pd.unique(trips)); n = len(ids)
    return {"학습": ids[: int(n * .6)], "검증": ids[int(n * .6): int(n * .8)], "봉인": ids[int(n * .8):]}


def pick_trips(trips, sealed=False):
    sp = split_ids(trips)
    if sealed:
        # 봉인 구간은 사전 등록 뒤 한 번만 연다(결정 M). 이 작업에서는 돌리지 않는다.
        if os.environ.get("LOSSLINK_OPEN_SEALED") != "yes" or not os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "봉인_열기기록.json")):   # 변경 25: 열기 기록도 필요
            raise SystemExit("봉인 구간(80~100%)은 열지 않는다. 사전 등록 뒤 LOSSLINK_OPEN_SEALED=yes 와 --sealed 로만.")
        return sp["봉인"], sp
    return np.r_[sp["학습"], sp["검증"]], sp


# ------------------------------------------------------------------ 데이터 준비: 측정마다 팀 분류 + 1안 사건
def prepare(sealed=False):
    C = classify(load_long())
    use, sp = pick_trips(C.trip, sealed)
    C = C[C.trip.isin(use)].copy()
    C["part"] = np.where(C.trip.isin(sp["학습"]), "학습", np.where(C.trip.isin(sp["검증"]), "검증", "봉인"))
    C["m"] = np.round(C.el / 60.0).astype(int)
    C["cls"] = ""
    ev_rows = []
    cls = np.full(len(C), "", dtype=object); ev_of = np.full(len(C), -1)
    for (tr, ch), g in C.groupby(["trip", "ch"], sort=False):
        L = pd.DataFrame(dict(t_min=g.el.to_numpy() / 60.0, T=g["T"].to_numpy(), lower=g.lo.to_numpy(), upper=g.hi.to_numpy()))
        r = lx.grid(L)
        idx = g.index.to_numpy()
        pos = C.index.get_indexer(idx)
        out = g.dev.to_numpy() > 0
        if r is None or not out.any():
            continue
        m, T, lo, hi = r
        ev, _ = lx.channel(m, T, lo, hi)
        st = np.array([m[x["s"]] for x in ev], int); en = np.array([m[x["e"]] for x in ev], int)
        gm = g.m.to_numpy(); cat = g.cat.to_numpy()
        j = np.searchsorted(st, gm, "right") - 1
        inside = (j >= 0) & (gm <= en[np.clip(j, 0, None)]) if len(st) else np.zeros(len(gm), bool)
        for k in np.flatnonzero(out):
            c = cat[k]
            if c == CATS[3]:
                lab = "내내"
            elif c == CATS[2]:
                lab = "시작전"
            else:
                x = ev[j[k]] if inside[k] else None
                if c == CATS[0]:
                    lab = "①기타" if x is None or x["precool"] or x["censored"] else ("①긴" if x["long"] else "①짧은")
                else:
                    lab = "②긴" if (x is not None and x["long"]) else "②짧은·길이모름"
            cls[pos[k]] = lab
            ev_of[pos[k]] = j[k] if inside[k] else -1
        # 사건 표: 시작 측정의 팀 분류로 ①/② 를 정한다
        for e, x in enumerate(ev):
            k0 = np.flatnonzero(inside & (j == e) & out)
            c0 = cat[k0[0]] if len(k0) else ""
            ev_rows.append(dict(trip=tr, ch=ch, ev=e, start_m=int(st[e]), end_m=int(en[e]), length=x["length"], long=x["long"],
                                censored=x["censored"], precool=x["precool"], kind=x["kind"], dir_hi=x["dir_hi"], team_cat=c0,
                                air_cmin=float(g.dev.to_numpy()[k0].sum())))
    C["cls"] = cls; C["ev"] = ev_of
    E = pd.DataFrame(ev_rows)
    # 채널 표
    g = C.groupby(["trip", "ch"], sort=False)
    H = pd.DataFrame(dict(usage=g.usage.first(), lo=g.lo.first(), hi=g.hi.first(), anyin=g.inr.max(), nmeas=g.meas.sum(),
                          part=g.part.first(), hours=(g.el.max() - g.el.min()) / 3600.0)).reset_index()
    H["always"] = ~H.anyin & (H.nmeas > 0)
    H["n_ch_trip"] = H.groupby("trip").ch.transform("size")       # 운행의 칸 수(화물 가치를 칸마다 같게 나눔, ledger_run 과 같다)
    trip_h = C.groupby("trip").el.agg(lambda s: (s.max() - s.min()) / 3600.0)
    return C, E, H, trip_h, sp


# ------------------------------------------------------------------ 한 칸 운행 계산
NI = len(ITEMS)
# 결과 벡터 배치: KRW[school 2][item 7][path 5] | prod_dev[item][pos 2][node 2] | prod_dose[item][pos][node] | air_dev_h, air_dose_h
O_KRW, O_PDEV, O_PDOSE, O_AIR = 0, 2 * NI * 5, 2 * NI * 5 + NI * 4, 2 * NI * 5 + NI * 8
NV = O_AIR + 2


def krw_idx(school, it, pa):
    return O_KRW + (int(school) * NI + it) * 5 + pa


def pdev_idx(it, pos, node, dose=False):
    return (O_PDOSE if dose else O_PDEV) + it * 4 + pos * 2 + node


def channel_zone(t, T, usage):
    grid, Ta = em._prep_series(t, T)
    if grid is None:
        return None
    med = float(np.nanmedian(Ta))
    kind = "frozen" if usage == "냉동" else "chilled"
    # channel_loss 와 같은 규칙: 칸의 실제 운행 수준이 반대 온도대면 품목을 바꾼다
    return "frozen" if (kind == "frozen" and med < -5) or (kind == "chilled" and med <= -5) else "chilled"


def eval_variant(t, T, lo, hi, zone, w_trip, p):
    """한 칸 운행의 한 가지 공기 기록(T) → 결과 벡터. w_trip = 이 칸이 맡은 화물 가치(원) = 445만 / 운행의 칸 수."""
    v = np.zeros(NV)
    grid, Ta = em._prep_series(t, T)
    if grid is None:
        return v
    n = len(Ta)
    if n <= 30:
        return v                                   # item_outcome 과 같은 규칙: 30분 이하 운행은 인계 없음
    hs = np.arange(30, n, 10)                      # 인계 시각(마지막 30분 포함 = include_end=True)
    dev_a = np.maximum.reduce([lo - Ta, np.zeros(n), Ta - hi])
    v[O_AIR] = np.cumsum(dev_a)[hs].mean()
    v[O_AIR + 1] = np.cumsum(Ta)[hs].mean()
    pp = dict(p); pp["include_end"] = True
    items = [(i, it) for i, it in enumerate(ITEMS) if em.ITEMS[it][0] == zone]
    wsum = sum(em.ITEMS[it][1] for _, it in items)
    Toff = Ta + pp.get("position_offset", 0.0)
    for i, it in items:
        zone_i, w, tau_s, tau_c = em.ITEMS[it][:4]
        share = w / wsum * w_trip
        for school in (False, True):
            o, _, _ = em.item_outcome(grid, Ta, it, school, pp)
            for pa, k in enumerate(PATHS):
                v[krw_idx(school, i, pa)] = o[k] * share
        T0 = -18.0 if zone_i == "frozen" else pp.get("T0_chilled", 3.0)
        ts = tau_s * pp.get("tau_scale", 1.0); tc = tau_c * pp.get("tau_scale", 1.0)
        for pos, mult in enumerate((1.0, pp.get("inner_mult", 4.0))):
            Ts, Tc = fast_two_node(Toff, ts * mult, tc, T0)
            for node, X in enumerate((Ts, Tc)):
                d = np.maximum.reduce([lo - X, np.zeros(n), X - hi])
                v[pdev_idx(i, pos, node)] = np.cumsum(d)[hs].mean()
                v[pdev_idx(i, pos, node, True)] = np.cumsum(X)[hs].mean()
    return v


def clamp(T, lo, hi, mask):
    T2 = T.copy()
    T2[mask] = np.clip(T[mask], lo, hi)
    return T2
