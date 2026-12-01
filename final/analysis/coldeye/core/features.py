"""특징량 계산 (968 설명 S211~S213, S221~S223, S231~S233에 대응).

모든 특징은 '그 기록의 측정 시각까지' 데이터만 쓴다(미래 정보 금지).
기록 간격이 불규칙해도 되도록 '최근 N분'처럼 시간 기준으로 계산한다.
"""
import numpy as np
import pandas as pd

from coldeye.core.excursion import Tracker
from coldeye.loss.product import TAU_MIN, initial_product_temp, product_temp

ANNUAL_MEAN_C = 13.0   # 계절 보정 기준선(국내 연평균 기온 근사, 가정)

BASE = ["margin_up", "margin_lo", "s1", "s5", "s15", "ma5_dev", "vol5", "is_frozen"]          # 기본: 온도만
CORR1 = ["stopped", "stop_elapsed", "spd_congest", "spd_highway", "gap_before",                # 1차 보정: 주행 상황·외기
         "amb_diff", "amb_rate30", "ch_diff"]
# 2차 보정: 차량별 냉각 특성(과거 기록에서 온라인 추정)·계절(그날 평균 기온). CTX2는 2차 단계가 함께 보는 현재 상황.
CORR2 = ["cool_rate", "stop_rise", "past_exc", "amb_day_anom"]
CTX2 = ["stopped", "stop_elapsed", "margin_up", "margin_lo"]
# 원인 분류용 패턴 특징(출원 #8·#3 대응). 시뮬레이터의 제상 주기를 외우지 않도록 t_min 대신 출발 초기 여부만 쓴다.
PATTERN = ["stop_frac15", "since_stop_end", "rise30", "s1max5", "accel", "s30", "other_s5", "t_early",
           "floor60", "moving_s15"]
CAUSE_X = BASE + ["stopped", "stop_elapsed", "spd_congest", "spd_highway", "amb_diff", "ch_diff", "cool_rate"] + PATTERN
# 물리 추정기(조사 A 3.1 ①): 문 닫힌 주행 구간에서 dT/dt = -(T - T∞)/τ를 최근 5분으로 회귀
PHYS = ["tau_hat", "tinf_margin", "t_star"]
# 2차(중대 사건 확률) 모델 입력: 확률 모델 특징 + 지금 이탈이 이어진 시간·최근 상승 모양 + 물리 추정 + 제품온도
PERSIST_X_V1 = list(dict.fromkeys(BASE + CORR1 + CTX2 + CORR2 + ["out_elapsed", "floor60", "rise30", "s30",
                                                               "since_stop_end", "tp_margin"] + PHYS))
# 2차 고도화(2026-11-24, 팀 전처리 EDA와 합친 신호). 시작 전: 시작 전 30분 상한 여유, 직전 이탈 후 경과, 앞선 이탈 수.
# 시작 후: 지난 이탈들의 회복 속도, 운행 최저점 대비 상승, 다른 채널 동시 이탈. 모두 그 시각까지의 기록만 쓴다.
HIST_X = ["pre_margin30", "since_exc", "n_exc", "rec_prev", "rise_from_min", "other_out", "both_on"]
PERSIST_X = PERSIST_X_V1 + HIST_X
PERSIST_SETS = {"v1": PERSIST_X_V1, "v2": PERSIST_X}


def _lag_value(t, x, lag):
    """각 시각 t에서 t-lag 이전의 가장 최근 값. 너무 오래된 값(lag+2분 초과)이면 NaN."""
    i = np.searchsorted(t, t - lag, side="right") - 1
    v = np.where(i >= 0, x[np.clip(i, 0, None)], np.nan)
    age = t - np.where(i >= 0, t[np.clip(i, 0, None)], -1e9)
    return np.where(age <= lag + 2, v, np.nan)


def _window_stats(t, x, w):
    j = np.searchsorted(t, t - w, side="left")
    c1 = np.concatenate([[0], np.cumsum(x)]); c2 = np.concatenate([[0], np.cumsum(x * x)])
    n = np.arange(1, len(t) + 1) - j
    mean = (c1[1:] - c1[j]) / n
    var = np.maximum((c2[1:] - c2[j]) / n - mean ** 2, 0)
    return mean, np.sqrt(var)


def _vehicle_history(t, T, tsp, moving, s1, out, merge_gap=5.0, bridge=False):
    """차량(채널)별 특성을 그 시각까지의 기록만으로 온라인 추정한다(968 S231~S233의 차량별 냉각 특성).
    cool_rate : 주행 중 설정온도보다 높을 때 내려가는 속도의 지수이동평균(℃/분) — 냉동기 능력
    stop_rise : 정차 중 오르는 속도의 지수이동평균(℃/분) — 단열·문 개방 열 유입
    past_exc  : 지금까지 끝난 이탈 사건들의 평균 지속시간(분) — 이 채널이 이탈하면 얼마나 가는지
    out_elapsed: 진행 중인 이탈 사건이 시작된 뒤 지난 시간(분), 없으면 0
    사건 정의는 excursion.Tracker(감시 흐름·평가와 같은 규칙)."""
    n = len(t); cr = np.full(n, np.nan); sr = np.full(n, np.nan); pe = np.full(n, np.nan); oe = np.zeros(n)
    c = s = np.nan; trk = Tracker(merge_gap, bridge)
    for k in range(n):
        if np.isfinite(s1[k]):
            if moving[k] and T[k] > tsp + 1 and s1[k] < 0:
                c = -s1[k] if np.isnan(c) else 0.95 * c + 0.05 * (-s1[k])
            elif not moving[k]:
                s = s1[k] if np.isnan(s) else 0.98 * s + 0.02 * s1[k]
        trk.update(t[k], out[k])
        cr[k], sr[k] = c, s
        pe[k] = trk.past_mean(); oe[k] = trk.elapsed(t[k])
    return cr, sr, pe, oe


def _exc_history(t, T, out, lower, upper, m30, merge_gap=5.0, bridge=False):
    """이탈 이력 특징(온라인, excursion.Tracker와 같은 사건 묶음 규칙).
    since_exc   : 직전 이탈이 끝난 뒤 지난 시간(분). 이탈 중이면 '직전 이탈 끝 → 이번 이탈 시작' 간격. 이력 없으면 NaN
    n_exc       : 이번 채널 운행에서 앞서 끝난 이탈 수
    pre_margin30: 이탈 중이면 이번 이탈 시작 직전 30분의 평균 상한 여유, 아니면 지금까지 30분 평균(m30)
    rec_prev    : 지난 이탈들의 회복 속도 평균(최대 초과폭 ÷ 최고점에서 범위로 돌아온 첫 기록까지 시간, ℃/분)"""
    n = len(t)
    since = np.full(n, np.nan); nprev = np.zeros(n); prem = np.full(n, np.nan); rec = np.full(n, np.nan)
    exc = np.maximum(T - upper, lower - T)
    on = last = last_end = tpk = None; cnt = 0; rsum = 0.0; rn = 0; pk = 0.0; was_out = False
    on_since = on_prem = np.nan
    for k in range(n):
        tk = t[k]
        if on is not None and tk - last > merge_gap and not (bridge and out[k] and was_out):
            last_end = last; cnt += 1; on = None
        if np.isfinite(T[k]):
            if out[k]:
                if on is None:
                    on = tk; on_since = tk - last_end if last_end is not None else np.nan
                    on_prem = m30[k - 1] if k else np.nan
                last = tk
                if not was_out or exc[k] > pk:          # 범위 밖 구간의 최고점
                    pk, tpk = exc[k], tk
                was_out = True
            else:
                if was_out and tpk is not None:          # 범위로 돌아온 첫 기록
                    rsum += pk / max(tk - tpk, 1.0); rn += 1; tpk = None
                was_out = False
        nprev[k] = cnt
        if on is not None:
            since[k], prem[k] = on_since, on_prem
        else:
            since[k] = tk - last_end if last_end is not None else np.nan
            prem[k] = m30[k]
        if rn:
            rec[k] = rsum / rn
    return since, nprev, prem, rec


def detect_stops(obs, radius_m=50.0, min_dur_min=2.0):
    """위경도가 있으면 GPS로 정차·속도를 검출해 stopped·speed를 바꾼다(반영요청 C 1.1). 차량마다 한 번 계산해
    두 채널에 같은 값을 붙인다(같은 행 = 같은 idx)."""
    from coldeye.core.stops import detect
    if "lat" not in obs or obs["lat"].isna().all():
        return obs
    key = "idx" if "idx" in obs else "step"
    first = obs[obs.ch == obs.groupby("vid").ch.transform("min")].sort_values(["vid", "t_min"])
    parts = []
    for vid, g in first.groupby("vid", sort=False):
        arr = g["arrived"].values if "arrived" in g else None
        st, sp = detect(g.t_min.values, g.lat.values, g.lon.values, arr, radius_m, min_dur_min)
        parts.append(pd.DataFrame({"vid": vid, key: g[key].values, "stopped_det": st, "speed_det": sp}))
    det = pd.concat(parts)
    obs = obs.merge(det, on=["vid", key], how="left")
    obs["stopped"] = obs.stopped_det.fillna(False).astype(bool)
    obs["speed"] = obs.speed_det.fillna(0.0)
    return obs.drop(columns=["stopped_det", "speed_det"])


def compute(d, horizon_min=10.0, merge_gap=5.0, gps_stops=True, radius_m=50.0, bridge=False, label_gap_min=2.0):
    """d: 채널별 기록(long). 서버에 도착한 기록(arrival_min이 있는 것)만 특징을 만든다.
    학습 정답 y(지금 범위 안 → horizon 안에 이탈 시작)는 전체 기록(결측 포함)의 기록계 값으로 만든다.
    gps_stops: 위경도가 있으면 정차를 GPS로 검출해 쓴다(실제 데이터에는 속도 칸이 없음).
    bridge: 기록 공백을 사이에 둔 이탈을 한 사건으로 이음(excursion.segments 참조).
    y_gap: 정답을 보는 창(지금 ~ horizon분 뒤) 안에 label_gap_min분 넘는 기록 공백이 있음 = 정답이 불확실(학습에서 뺄 수 있게 표시)."""
    tcol = "t_true" if "t_true" in d else "t_min"
    d = d.sort_values(["vid", "ch", tcol]).reset_index(drop=True)
    # 정답(기록 기준, 시간 순서는 진짜 시각)
    fut = np.zeros(len(d), bool); ygap = np.zeros(len(d), bool)
    for _, g in d.groupby(["vid", "ch"]).indices.items():
        t = d[tcol].values[g]; o = d.out.values[g]
        if len(t) > 1:
            gs = t[:-1][np.diff(t) > label_gap_min]                    # 공백이 시작되는 기록 시각
            if len(gs):
                j = np.searchsorted(gs, t, side="left")
                ygap[g] = np.where(j < len(gs), gs[np.minimum(j, len(gs) - 1)] - t, np.inf) < horizon_min
        nxt = np.searchsorted(t, t + horizon_min, side="right")
        co = np.concatenate([[0], np.cumsum(o)])
        fut[g] = (co[nxt] - co[np.arange(len(g)) + 1]) > 0
    d["y"] = ((~d.out) & fut).astype(int)
    d["y_gap"] = ygap
    obs = d[d.arrival_min.notna()].copy()
    if gps_stops:
        obs = detect_stops(obs, radius_m)
    obs = obs.sort_values(["vid", "ch", "t_min"])
    feats = []
    for (vid, ch), g in obs.groupby(["vid", "ch"], sort=False):
        t = g.t_min.values; T = g["T"].values
        f = pd.DataFrame(index=g.index)
        f["margin_up"] = g.upper.values - T
        f["margin_lo"] = np.minimum(T - g.lower.values, 50)
        for m in (1, 5, 15):
            f[f"s{m}"] = (T - _lag_value(t, T, m)) / m
        mean5, sd5 = _window_stats(t, T, 5.0)
        f["ma5_dev"] = T - mean5; f["vol5"] = sd5
        f["is_frozen"] = (g.kind.values == "frozen").astype(float)
        st = g.stopped.values.astype(bool)
        run = np.cumsum(np.r_[True, st[1:] != st[:-1]])
        start = pd.Series(t).groupby(run).transform("first").values
        f["stopped"] = st.astype(float)
        f["stop_elapsed"] = np.where(st, t - start, 0.0)
        sp = g.speed.values
        f["spd_congest"] = ((~st) & (sp < 20)).astype(float)
        f["spd_highway"] = (sp > 70).astype(float)
        f["gap_before"] = np.r_[0, np.diff(t)]
        Ta = g.Ta.values
        f["amb_diff"] = Ta - T
        f["amb_rate30"] = (Ta - _lag_value(t, Ta, 30)) / 30
        f["amb_day_anom"] = (g.Ta_day.values if "Ta_day" in g else np.full(len(g), np.nan)) - ANNUAL_MEAN_C
        # 설정온도는 실제 데이터에 없으므로 범위로 정한 대리값을 쓴다(냉장: 범위 중앙, 냉동: 상한 - 4℃)
        sp_proxy = initial_product_temp(g.lower.values[0], g.upper.values[0])
        f["cool_rate"], f["stop_rise"], f["past_exc"], f["out_elapsed"] = _vehicle_history(
            t, T, sp_proxy, ~st, f["s1"].values, g.out.values, merge_gap, bridge)
        # 패턴 특징: 정차와 겹친 정도, 정차 후 경과, 최근 상승폭, 상승 모양(가속·감속), 다른 채널 동반 상승
        f["stop_frac15"] = _window_stats(t, st.astype(float), 15.0)[0]
        last_stop = np.maximum.accumulate(np.where(st, t, -np.inf))
        f["since_stop_end"] = np.where(st, 0.0, np.clip(t - last_stop, 0, 120))
        ti = pd.to_timedelta(t, unit="min")
        f["rise30"] = T - pd.Series(T, index=ti).rolling("30min").min().values
        f["s1max5"] = pd.Series(f["s1"].values, index=ti).rolling("5min").max().values
        f["accel"] = f["s1"] - f["s5"]
        f["s30"] = (T - _lag_value(t, T, 30)) / 30
        f["t_early"] = np.minimum(t, 90.0)
        # 냉동기 이상 단서: 지난 60분 동안 설정온도 근처로 한 번도 못 내려옴, 주행 중인데도 오름
        f["floor60"] = pd.Series(T, index=ti).rolling("60min").min().values - sp_proxy
        f["moving_s15"] = np.where(st, np.nan, f["s15"].values)
        # 가상 제품온도(반영요청 B 6번): 기록 온도를 1차 지연으로 거름. 초기값은 범위로 정함(설정온도는 데이터에 없음)
        lo, up = g.lower.values[0], g.upper.values[0]
        kind = g.kind.values[0]
        f["tp_hat"] = product_temp(t, T, TAU_MIN[kind], initial_product_temp(lo, up))
        f["tp_margin"] = up - f["tp_hat"].values
        # 물리 추정기(조사 A 3.1 ①): 주행 중이고 정차 끝난 지 2분 넘은 구간만. s1 ≈ a + b·T → τ = -1/b, T∞ = -a/b
        ok = (~st) & (f["since_stop_end"].values >= 2) & np.isfinite(f["s1"].values)
        x = pd.Series(np.where(ok, T, np.nan), index=ti); yv = pd.Series(np.where(ok, f["s1"].values, np.nan), index=ti)
        mx, my = x.rolling("5min", min_periods=12).mean(), yv.rolling("5min", min_periods=12).mean()
        cov = (x * yv).rolling("5min", min_periods=12).mean() - mx * my
        var = (x * x).rolling("5min", min_periods=12).mean() - mx * mx
        b = (cov / var.where(var > 0.02)).values
        good = ok & np.isfinite(b) & (b < -1 / 240) & (b > -1.0)
        tau = np.where(good, -1 / np.where(good, b, -1), np.nan)
        tinf = np.where(good, mx.values - my.values / np.where(good, b, -1), np.nan)
        f["tau_hat"] = tau
        f["tinf_margin"] = up - tinf                                   # 음수면 냉각이 한계 아래로 못 내린다
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (T - tinf) / (up - tinf)
            ts = np.where(T <= up, 0.0, np.where((tinf < up) & (ratio > 1), tau * np.log(ratio), 240.0))
        f["t_star"] = np.where(good, np.clip(ts, 0, 240), np.nan)    # 상한으로 돌아오기까지 남은 시간(분)
        # 판정 엔진 E5(설정 오류)·E9(평탄) 통계: 최근 60분
        out_o = g.out.values.astype(float)
        f["out_frac60"] = _window_stats(t, out_o, 60.0)[0]
        f["sd60"] = _window_stats(t, T, 60.0)[1]
        f["s60"] = (T - _lag_value(t, T, 60)) / 60
        f["stop_frac60"] = _window_stats(t, st.astype(float), 60.0)[0]
        # E5a(범위 설정 오류, 30분 판정): 최근 30분 이탈 비율·변동·중앙값
        f["out_frac30"] = _window_stats(t, out_o, 30.0)[0]
        f["sd30"] = _window_stats(t, T, 30.0)[1]
        f["med30"] = pd.Series(T, index=ti).rolling("30min").median().values
        # 이번 운행에서 지금까지 자기 범위 안에 '연속으로' 머문 최장 시간(분). E5와 냉각 이상을 가르는 단서:
        # 범위를 유지하던 채널이 다른 온도대로 옮겨 평평해졌다면 설정 오류가 아니라 냉각 이상이다(실데이터, 반영 ③)
        inr = (T >= g.lower.values) & (T <= g.upper.values)
        seg_id = np.cumsum(np.r_[True, inr[1:] != inr[:-1]])
        seg_start = pd.Series(t).groupby(seg_id).transform("first").values
        f["ok_hold"] = np.maximum.accumulate(np.where(inr, t - seg_start, 0.0))
        # 이번 운행 최저점에서 지금까지 올라온 폭(℃): 냉각하던 채널이 크게 따뜻해졌다면 설정 오류보다 냉각 이상
        f["rise_from_min"] = T - np.fmin.accumulate(np.where(np.isfinite(T), T, np.inf))
        # 이탈 이력(2차 고도화): 시작 전 상한 여유·직전 이탈 후 경과·앞선 이탈 수·지난 이탈 회복 속도
        m30 = _window_stats(t, g.upper.values - T, 30.0)[0]
        f["since_exc"], f["n_exc"], f["pre_margin30"], f["rec_prev"] = _exc_history(
            t, T, g.out.values.astype(bool), g.lower.values, g.upper.values, m30, merge_gap, bridge)
        feats.append(f)
    F = pd.concat(feats)
    obs = obs.drop(columns=["stopped"]).join(F)
    # 채널 간 편차(같은 차량의 다른 채널, 같은 측정 시각): 968의 '인접 기기 편차'에 해당
    key = "idx" if "idx" in obs else "step"
    other = obs[["vid", key, "ch", "T", "s5", "out", "out_elapsed"]].copy(); other["ch"] = 3 - other["ch"]
    obs = obs.merge(other.rename(columns={"T": "T_other", "s5": "other_s5", "out": "_o_out", "out_elapsed": "_o_el"}),
                    on=["vid", key, "ch"], how="left")
    obs["ch_diff"] = obs["T"] - obs["T_other"]
    # 두 채널 동시 이탈: 다른 채널이 지금 이탈 중(other_out), 두 이탈이 3분 안에 함께 시작(both_on, 지금까지 아는 값)
    o_el = obs["_o_el"].fillna(0).values; s_el = obs["out_elapsed"].values
    o_in = (o_el > 0) | obs["_o_out"].fillna(False).astype(bool).values
    s_in = (s_el > 0) | obs["out"].astype(bool).values
    obs["other_out"] = o_in.astype(float)
    obs["both_on"] = (s_in & o_in & (np.abs(s_el - o_el) <= 3)).astype(float)
    obs = obs.drop(columns=["_o_out", "_o_el"])
    return d, obs
