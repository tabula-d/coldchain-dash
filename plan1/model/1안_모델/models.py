"""ColdEye 시연용 모델 연결 (위밋 9번 1안: 긴 이탈 조기경보).

server.py 의 State 만 보고 학습 때와 같은 특징을 계산해 점수를 낸다.
  score_A(state): 시작 예보 — 지금 범위 안인데 1~10분 안에 '긴 이탈'(냉장 ≥30분, 냉동 ≥60분)이 시작될 점수.
                  m1_L(HGB) 과 ce_L_hist(coldeye 3단 구조 HGB + 이력 특징) 의 종류별 순위(ECDF) 평균.
  score_B(state): 지속 예보 — 진행 중인 이탈이 D분 이상 갈 점수. [v2] B3 = m1_B(HGB) 와 DL_B_ens(딥러닝 5구조
                  tcn·gru·lstm·trf·inc × 씨드 3 평균, dl_numpy.py 로 numpy 계산) 의 종류별 순위(ECDF) 평균.
  observe(state): [v2] 매분 호출(server.decide) — DL 순환 상태(gru·lstm·inc)와 최근 120분 창(tcn·trf)을 1분씩 갱신.
  threshold(state, "A"|"B"): 종류(냉장/냉동)별 기준값 (models/calib.json).
특징 정의: real/excursion_model.features(FEATS), coldeye.features.compute(BASE·CORR1·CTX2·CORR2), ex2/bfeat.event_state(B_CORE)
를 1분 격자 한 채널 기준으로 다시 쓴 것. 외기·GPS·정차 정보는 학습 때와 같이 0, 다른 채널이 없으면 결측.
"""
import json
import math
import os

import joblib
import numpy as np
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
NAME = "A: m1_L+ce_L_hist 순위평균 / B: B3 = m1_B + DL_B_ens(5구조x3씨드) 순위평균, 전체 운행 학습"

_M1L = joblib.load(os.path.join(_D, "m1_L_np.joblib"))
_CE = joblib.load(os.path.join(_D, "ce_L_hist_np.joblib"))
_M1B = joblib.load(os.path.join(_D, "m1_B_np.joblib"))
_DL = joblib.load(os.path.join(_D, "dl_B_np.joblib"))      # [v2] DL 15개 가중치(numpy 배열)·표준화 통계
import dl_numpy as _DN  # noqa: E402
CALIB = json.load(open(os.path.join(_D, "calib.json"), encoding="utf-8"))
MERGE = 5

# 기본 기준(A: 불필요 경보 10/100h, B: 짧은 이탈 오경보 10%). server.py 가 CFG.update(THRESHOLDS) 로 읽음.
THRESHOLDS = {f"th{t}_{k}": float(CALIB[t]["th"][k]) for t in ("A", "B") for k in ("chilled", "frozen")}


def kind_of(cfg):
    """학습 데이터와 같은 규칙: 상한 ≤ -10℃ 이면 냉동. cfg['kind'] 로 강제할 수 있음."""
    k = cfg.get("kind")
    if k in ("chilled", "frozen"):
        return k
    return "frozen" if cfg["hi"] <= -10 else "chilled"


def threshold(st, which):
    """종류별 기준. cfg['budgetA'] ∈ {10,20,50}(100시간당 불필요 경보), cfg['faB'] ∈ {0.1,0.2}(짧은 이탈 오경보 비율)
    로 민감도를 바꿀 수 있음(시연용). 기본 10 / 0.1."""
    k = kind_of(st.cfg)
    if which == "A":
        bud = str(int(st.cfg.get("budgetA") or 10))
        return float(CALIB["A"]["by_budget"][bud][k]["th"])
    fa = str(float(st.cfg.get("faB") or 0.1))
    return float(CALIB["B"]["by_fa_ratio"][fa][k]["th"])


# ---------------------------------------------------------------- 공통: State → 배열
def _arrays(st):
    """(분 번호, 온도) 배열. 처음 관측 전의 빈 분은 버린다(학습 격자는 첫 기록에서 시작)."""
    T = np.array([np.nan if v is None else float(v) for v in st.temps], float)
    m = np.arange(st.minute - len(T) + 1, st.minute + 1)
    ok = np.flatnonzero(~np.isnan(T))
    if not len(ok):
        return m[:0], T[:0], None
    T, m = T[ok[0]:], m[ok[0]:]
    oth = getattr(st, "other_temps", None)          # 검증용(두 번째 채널). 시연 키트에는 없음 → 결측
    if oth is not None:
        # None = 그 분에 다른 채널 기록 구간 밖, nan = 구간 안 결측 (학습 격자의 merge 와 같게 구분)
        cov = np.array([v is not None for v in oth], bool)
        O = np.array([np.nan if v is None else float(v) for v in oth], float)
        if len(O) >= len(T):
            O, cov = O[len(O) - len(T):], cov[len(cov) - len(T):]
        else:
            pad = len(T) - len(O)
            O, cov = np.r_[np.full(pad, np.nan), O], np.r_[np.zeros(pad, bool), cov]
        orng = getattr(st, "other_range", None) or (st.cfg["lo"], st.cfg["hi"])
        oth = (O, cov, (float(orng[0]), float(orng[1])))
    return m, T, oth


def _lagd(T, k):
    """k 분 전 값(1분 격자)."""
    return T[-1 - k] if len(T) > k else np.nan


def _roll(x, w, minp):
    """pandas rolling(w, min_periods) 의 마지막 값: (mean, std(ddof=1), max, min)."""
    v = x[-w:]
    v = v[~np.isnan(v)]
    if len(v) < minp:
        return (np.nan,) * 4
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
    return float(v.mean()), sd, float(v.max()), float(v.min())


def _out(T, lo, hi):
    return ~np.isnan(T) & ((T > hi) | (T < lo))


def _feats_m1(m, T, oth, lo, hi, frozen):
    """excursion_model.features 의 마지막 행(FEATS)."""
    f = {}
    t = T[-1]
    f["T"] = t; f["margin_up"] = hi - t; f["margin_lo"] = t - lo; f["frozen"] = frozen
    for k in (1, 3, 5, 10, 15, 30):
        f[f"s{k}"] = (t - _lagd(T, k)) / k
    R = {w: _roll(T, w, max(2, w // 3)) for w in (5, 15, 30, 60)}
    for w in (5, 15, 30, 60):
        f[f"mean{w}"], f[f"sd{w}"] = R[w][0], R[w][1]
        f[f"dev{w}"] = t - R[w][0]
        f[f"maxup{w}"] = hi - R[w][2]
    f["min30"], f["min60"] = R[30][3], R[60][3]
    # s1 의 최근 5분 최대(min_periods=1)
    s1 = np.r_[np.nan, T[1:] - T[:-1]]
    v = s1[-5:]; v = v[~np.isnan(v)]
    f["s1max5"] = float(v.max()) if len(v) else np.nan
    f["accel"] = f["s1"] - f["s5"]
    f["elapsed"] = float(m[-1] - m[0])
    o = _out(T, lo, hi)
    f["out_frac_sofar"] = o.sum() / (f["elapsed"] + 1)
    f["out_60"] = float(o[-60:].mean())
    start = o & ~np.r_[False, o[:-1]]
    f["n_exc_sofar"] = float(start.sum())
    io = np.flatnonzero(o)
    f["since_out"] = float(min(m[-1] - m[io[-1]], 240)) if len(io) else np.nan
    f["gap_now"] = float(np.isnan(T[-10:]).sum())
    if oth is None or not oth[1][-1]:
        f["o_T"] = f["o_s5"] = f["o_margin_up"] = f["o_out"] = np.nan
    else:
        olo, ohi = oth[2]
        oth = oth[0]; ot = oth[-1]
        f["o_T"] = ot; f["o_s5"] = (ot - _lagd(oth, 5)) / 5; f["o_margin_up"] = ohi - ot   # 다른 채널 자기 범위 기준
        f["o_out"] = float(not np.isnan(ot) and (ot > ohi or ot < olo))
    return f


# ---------------------------------------------------------------- coldeye 특징(관측 기록 기준, 시간 창)
def _tsp(lo, hi):
    return (lo + hi) / 2 if hi - lo < 30 else hi - 4.0


def _feats_ce(m, T, oth, lo, hi, frozen):
    ob = ~np.isnan(T)
    t, x = m[ob].astype(float), T[ob]
    n = len(t); now = t[-1]; xn = x[-1]
    f = dict(stopped=0.0, stop_elapsed=0.0, spd_congest=0.0, spd_highway=0.0, amb_diff=0.0, amb_rate30=0.0,
             stop_rise=0.0, amb_day_anom=0.0, is_frozen=frozen)
    f["margin_up"] = hi - xn; f["margin_lo"] = min(xn - lo, 50.0)

    def lagv(arr_t, arr_x, lag):
        i = np.searchsorted(arr_t, arr_t - lag, side="right") - 1
        v = np.where(i >= 0, arr_x[np.clip(i, 0, None)], np.nan)
        age = arr_t - np.where(i >= 0, arr_t[np.clip(i, 0, None)], -1e9)
        return np.where(age <= lag + 2, v, np.nan)

    s1_all = (x - lagv(t, x, 1)) / 1
    for k in (1, 5, 15):
        i = np.searchsorted(t, now - k, side="right") - 1
        v = x[i] if i >= 0 and now - t[i] <= k + 2 else np.nan
        f[f"s{k}"] = (xn - v) / k
    # coldeye._window_stats 와 같은 누적합 식(운행 시작부터 누적) — 분산 0 근처 반올림까지 같게
    j = np.searchsorted(t, now - 5.0, side="left")
    c1 = np.concatenate([[0], np.cumsum(x)]); c2 = np.concatenate([[0], np.cumsum(x * x)])
    cnt = n - j
    mu = (c1[n] - c1[j]) / cnt; var = max((c2[n] - c2[j]) / cnt - mu ** 2, 0.0)
    f["ma5_dev"] = xn - mu; f["vol5"] = math.sqrt(var)
    f["gap_before"] = float(t[-1] - t[-2]) if n > 1 else 0.0
    f["ch_diff"] = np.nan if oth is None else xn - oth[0][-1]
    # 차량별 냉각 특성(온라인 추정): cool_rate, past_exc
    tsp = _tsp(lo, hi); c = np.nan
    outv = (x > hi) | (x < lo)
    on = last = None; closed = []
    for k in range(n):
        if np.isfinite(s1_all[k]) and x[k] > tsp + 1 and s1_all[k] < 0:
            c = -s1_all[k] if np.isnan(c) else 0.95 * c + 0.05 * (-s1_all[k])
        if on is not None and t[k] - last > MERGE:
            closed.append(last - on); on = last = None
        if outv[k]:
            if on is None:
                on = t[k]
            last = t[k]
    f["cool_rate"] = c
    f["past_exc"] = float(np.mean(closed)) if closed else np.nan
    return f


# ---------------------------------------------------------------- B 사건 상태(bfeat.event_state 의 마지막 행)
def _feats_bcore(m, T, lo, hi, s5_hist):
    o = _out(T, lo, hi)
    n = len(T)
    io = np.flatnonzero(o)
    if not len(io):
        return None
    # 사건 시작: 범위 밖이고 직전 범위 밖 분과 간격 > MERGE (또는 처음)
    gaps = np.diff(m[io])
    starts = io[np.r_[True, gaps > MERGE]]
    s = starts[-1]
    last_out = m[io[-1]]
    if m[-1] - last_out > MERGE:
        return None                                   # 사건이 이미 끝남
    seg = slice(s, n)
    Ts = T[seg]
    exc = np.where(~np.isnan(Ts), np.maximum(Ts - hi, lo - Ts), np.nan)
    e = m[-1] - m[s] + 1
    T_on = T[s]; t = T[-1]
    nout = float(o[seg].sum())
    f = dict(e=float(e), exc_now=float(exc[-1]),
             peak_exc=float(np.nanmax(exc)) if not np.isnan(exc[-1]) else np.nan,
             out_frac_ev=nout / e, n_out_ev=nout, since_last_out=float(m[-1] - last_out),
             dT_on=t - T_on, slope_ev=(t - T_on) / max(e - 1, 1) if e > 1 else np.nan,
             area_ev=float(np.clip(np.nan_to_num(exc), 0, None).sum()),
             dir_hi=float(T_on > hi), T_on_exc=max(T_on - hi, lo - T_on), s5_on=s5_hist[s])
    return f


# ---------------------------------------------------------------- 점수
def _ecdf(x, k, model):
    e = CALIB["A"]["ecdf"][k][model]
    return float(np.interp(x, e["x"], e["p"], left=0.0, right=1.0))


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _logit_clip(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def features_A(st):
    """(FEATS dict, coldeye dict) — 현재 분이 관측되고 범위 안일 때만, 아니면 None."""
    m, T, oth = _arrays(st)
    if not len(T) or np.isnan(T[-1]):
        return None
    lo, hi = float(st.cfg["lo"]), float(st.cfg["hi"])
    fr = 1.0 if kind_of(st.cfg) == "frozen" else 0.0
    f1 = _feats_m1(m, T, oth, lo, hi, fr)
    fc = _feats_ce(m, T, oth, lo, hi, fr)
    for c in ("out_frac_sofar", "out_60", "n_exc_sofar", "since_out"):
        fc[c] = float(np.float32(f1[c]))   # 학습 때 이 4개는 float32 캐시(ex2 base.pkl)에서 왔음 → 같은 반올림(트리 경계값 일치)
    return f1, fc


def raw_scores_A(st):
    r = features_A(st)
    if r is None:
        return None
    f1, fc = r
    x = np.array([[f1[c] for c in _M1L["feats"]]], np.float32)
    p1 = float(np.mean([mm.predict_proba(x)[0, 1] for mm in _M1L["models"]]))
    X0 = np.array([[fc[c] for c in _CE["X0"]]], float)
    X1r = np.array([[fc[c] for c in _CE["X1"]]], float)
    X2r = np.array([[fc[c] for c in _CE["X2"]]], float)
    ps = []
    for m0, m1, m2 in _CE["stages"]:
        z0 = _logit_clip(m0.predict_proba(X0)[:, 1])
        z1 = _logit_clip(m1.predict_proba(np.c_[z0, X1r])[:, 1])
        z2 = _logit_clip(m2.predict_proba(np.c_[z1, X2r])[:, 1])
        ps.append(float(_sig(z2)[0]))
    p2 = float(np.mean(ps))
    return p1, p2


def score_A(st):
    """결합 점수(0~1, 종류별 OOF 분포 안의 평균 순위). 판단 불가(결측·범위 밖)면 0."""
    if not st.temps or st.out_of_range(st.temps[-1]):
        return 0.0
    r = raw_scores_A(st)
    if r is None:
        return 0.0
    k = kind_of(st.cfg)
    return 0.5 * (_ecdf(r[0], k, "m1_L") + _ecdf(r[1], k, "ce_L_hist"))


def features_B(st):
    m, T, oth = _arrays(st)
    if not len(T) or np.isnan(T[-1]):
        return None
    lo, hi = float(st.cfg["lo"]), float(st.cfg["hi"])
    fr = 1.0 if kind_of(st.cfg) == "frozen" else 0.0
    f1 = _feats_m1(m, T, oth, lo, hi, fr)
    s5h = np.r_[np.full(min(5, len(T)), np.nan), (T[5:] - T[:-5]) / 5] if len(T) > 5 else np.full(len(T), np.nan)
    fb = _feats_bcore(m, T, lo, hi, s5h)
    if fb is None:
        return None
    f1.update(fb)
    return f1


def _ecdf_B(x, k, model):
    e = CALIB["B"]["ecdf"][k][model]
    return float(np.interp(x, e["x"], e["p"], left=0.0, right=1.0))


class _DLRunner:
    """한 운행(서버 State 하나)의 DL 입력·상태. 학습 시퀀스 = 첫 관측 분부터의 1분 격자(ex4/dlprep.make_inputs 와 같은 10채널)."""
    def __init__(self):
        self.on = _DN.Online(_DL["nets"])
        self.upto = None          # 처리한 마지막 분
        self.started = False
        self.prevT = float("nan")
        self.o_seen = False

    def catch_up(self, st):
        temps = st.temps; first_m = st.minute - len(temps) + 1
        start = first_m if self.upto is None else max(self.upto + 1, first_m)
        lo, hi = float(st.cfg["lo"]), float(st.cfg["hi"])
        oth = getattr(st, "other_temps", None)          # 검증용(두 번째 채널). 시연 키트에는 없음
        orng = getattr(st, "other_range", None) or (lo, hi)
        for m in range(start, st.minute + 1):
            v = temps[m - first_m]
            t = float("nan") if v is None else float(v)
            if not self.started:
                if math.isnan(t):
                    continue
                self.started = True
                first = True
            else:
                first = False
            if oth is not None:
                j = len(oth) - 1 - (st.minute - m)
                ov = oth[j] if 0 <= j < len(oth) else None
                cov = ov is not None
                oT = float("nan") if ov is None else float(ov)
                self.o_seen = self.o_seen or cov or bool(getattr(st, "other_started", False))
                args = (np.array([oT] if first else [float("nan"), oT]), np.array([cov] if first else [False, cov]),
                        float(orng[0]), float(orng[1]))
            else:
                args = ()
            Tv = np.array([t] if first else [self.prevT, t])
            xr = _DN.raw_channels(Tv, lo, hi, *args)[-1:]
            xr[0, 9] = np.float32(self.o_seen)
            self.on.step(_DN.norm_x(xr, _DL["ch_stats"])[0].astype(np.float64))
            self.prevT = t
        self.upto = st.minute


def observe(st):
    """매분 server.decide 가 부름: DL 상태를 현재 분까지 갱신."""
    r = getattr(st, "_dlr", None)
    if r is None:
        r = st._dlr = _DLRunner()
    r.catch_up(st)
    return r


_F32 = lambda v: float(np.float32(v))      # 학습 캐시(float32) 와 같은 반올림


def dl_prob_B(st, f):
    """DL_B_ens 확률: 구조별 씨드 평균 → 5구조 평균. f = features_B(st)."""
    r = observe(st)
    if not r.started:
        return None
    v7 = (_F32(f["frozen"]), f["elapsed"], _F32(f["out_frac_sofar"]), _F32(f["out_60"]), f["n_exc_sofar"], _F32(f["since_out"]))
    bc = [_F32(f[c]) for c in _DN.B_CORE]
    s = _DN.scalar_row(v7, bc, _DL["scalar_mean"], _DL["scalar_sd"], _DL["nan_cols"]).astype(np.float64)
    p = 1.0 / (1.0 + np.exp(-r.on.logits(s)))
    arch = [n["arch"] for n in _DL["nets"]]
    return float(np.mean([np.mean([pp for pp, a in zip(p, arch) if a == A]) for A in _DL["archs"]]))


def scores_B(st):
    """(m1_B 확률, DL_B_ens 확률, B3 결합 점수). 사건 없음·결측 분이면 None."""
    f = features_B(st)
    if f is None:
        observe(st)
        return None
    x = np.array([[f[c] for c in _M1B["feats"]]], np.float32)
    p1 = float(np.mean([mm.predict_proba(x)[0, 1] for mm in _M1B["models"]]))
    p2 = dl_prob_B(st, f)
    if p2 is None:
        return None
    k = kind_of(st.cfg)
    return p1, p2, 0.5 * (_ecdf_B(p1, k, "m1_B") + _ecdf_B(p2, k, "DL_B_ens"))


def score_B(st):
    """[v2] B3 결합 점수(0~1, 종류별 OOF 분포 안의 평균 순위): 진행 중 이탈이 D분 이상 갈 가능성의 순위. 결측 분·사건 없음이면 0."""
    r = scores_B(st)
    return 0.0 if r is None else float(r[2])
