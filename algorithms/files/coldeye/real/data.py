"""위밋 실데이터(temperature_3months.csv, 2026-11-24 수신) 읽기·정제·진단.

파일 형식: 운행(trip)별 1분 간격 기록. 열 = 운행번호, 운행시간_초, 경과시간_초, 채널1·2 용도/온도/최저·최고 허용, 온도상태.
없는 것: 측정 날짜·시각, 차량 ID, GPS·속도, 서버 수신 시각, 실제 경보 이력.

이 모듈은 실데이터를 프레임워크의 채널별 행(long) 형식으로 바꾸고, 실데이터와 시뮬레이터에 '같은 함수'로
같은 지표(채널 운행 분류, 이탈 구간, 현행 규칙 경보 수)를 계산해 둘이 어디서 어긋나는지 보여 준다.
어긋남을 어떻게 맞추는지는 docs/결과/실데이터_정합성_2026-11-24.md.
"""
import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.core.evaluate import current_rule
from coldeye.core.excursion import out_flag, segments, sensor_error
from coldeye.core.sources import kind_from_range

COLUMNS = {"운행번호": "trip", "운행시간_초": "dur_s", "경과시간_초": "t_s",
           "채널1_용도": "label1", "채널1_온도": "T1", "채널1_최저허용": "lower1", "채널1_최고허용": "upper1",
           "채널2_용도": "label2", "채널2_온도": "T2", "채널2_최저허용": "lower2", "채널2_최고허용": "upper2",
           "온도상태": "status"}
PLAUSIBLE = (-40.0, 50.0)     # 적재함 공기 온도로 볼 만한 범위(팀 전처리와 같은 가정). 회사 '이상'(-300 미만·100 초과)보다 좁다

# 팀 전처리(preprocess.py, 콜드아이_전처리결과.xlsx) 규칙. 우리는 지우지 않고 '표시'만 한다.
# 값 단위(1→5 차례, 앞에서 걸린 값은 다음 단계에서 보지 않음): 결측, 센서 이상, 비현실 값, 스파이크, 값 고정
# 채널 운행 단위(6→8): 짧은 운행(남은 유효 기록 30개 미만), 설정 불일치 의심, 긴 운행(6시간 초과, 표시만)
# 운행 데이터 전체에 적용한 건수가 팀 결과와 같다(값 단위 5개 채널별 일치, 짧은 운행 236/417, 설정 불일치 639/44).
PREP_SPIKE_C, PREP_SPIKE_GAP_S, PREP_FLAT_S, PREP_SHORT_N, PREP_LONG_S = 10.0, 150.0, 3600.0, 30, 6 * 3600.0


def prep_flags(raw):
    """팀 전처리 규칙을 원본 행 순서 그대로 적용한다. 반환: {채널: 값 단위 사유 배열('' = 그대로 사용)},
    채널 운행 판정 표(trip, ch, prep_run: '' / 짧은 운행 / 설정 불일치 의심 / 긴 운행(표시만)).
    raw는 read_raw 결과(운행·경과시간 순 정렬)여야 한다."""
    reasons, runs = {}, []
    t = raw.t_s.values.astype(float); trip = raw.trip.values
    for ch in (1, 2):
        used = (raw[f"label{ch}"] != "미사용").values
        T = raw[f"T{ch}"].values.astype(float)
        r = np.where(~used, "미사용", np.where(np.isnan(T), "결측", "")).astype(object)
        ok = r == ""
        for nm, bad in (("센서 이상", (T < -300) | (T > 100)), ("비현실 값", (T < PLAUSIBLE[0]) | (T > PLAUSIBLE[1]))):
            b = ok & bad; r[b] = nm; ok &= ~b
        # 스파이크: 앞 기록보다 10℃ 넘게 튀고 다음 기록에서 반대로 10℃ 넘게 돌아온 단발 값(앞뒤 간격 150초 이내)
        i = np.flatnonzero(ok); Ti, ti, tr = T[i], t[i], trip[i]
        same = tr[1:] == tr[:-1]; dT = np.diff(Ti); dt = np.diff(ti)
        prev_ok = np.r_[False, same & (dt <= PREP_SPIKE_GAP_S)]; next_ok = np.r_[same & (dt <= PREP_SPIKE_GAP_S), False]
        dp, dn = np.r_[0.0, dT], np.r_[dT, 0.0]
        spk = prev_ok & next_ok & (((dp > PREP_SPIKE_C) & (dn < -PREP_SPIKE_C)) | ((dp < -PREP_SPIKE_C) & (dn > PREP_SPIKE_C)))
        spk = spk[:len(i)]                                              # 유효 값이 없을 때 길이 맞춤
        r[i[spk]] = "스파이크"; ok[i[spk]] = False
        # 값 고정: 같은 값이 60분 이상(첫 기록~마지막 기록) 이어짐
        i = np.flatnonzero(ok); Ti, ti, tr = T[i], t[i], trip[i]
        rid = np.cumsum(np.r_[True, (Ti[1:] != Ti[:-1]) | (tr[1:] != tr[:-1])])[:len(i)]
        span = pd.Series(ti).groupby(rid).transform(lambda x: x.max() - x.min()).values
        fl = span >= PREP_FLAT_S
        r[i[fl]] = "값 고정"; ok[i[fl]] = False
        reasons[ch] = r
        # 채널 운행 단위
        d = pd.DataFrame(dict(trip=trip, t=t, T=T, ok=ok, up=raw[f"upper{ch}"].values))[used]
        g = d.groupby("trip", sort=False)
        n_ok = g.ok.sum(); up = g.up.first(); span_all = g.t.max() - g.t.min()
        v = d[d.ok].groupby("trip").T
        mn, mx = v.min().reindex(n_ok.index), v.max().reindex(n_ok.index)
        short = n_ok < PREP_SHORT_N
        frozen = up <= -10
        setting = ~short & ((frozen & (mn > -10)) | (~frozen & (mx < 0)))
        long_ = ~short & ~setting & (span_all > PREP_LONG_S)
        lab = np.where(short, "짧은 운행", np.where(setting, "설정 불일치 의심", np.where(long_, "긴 운행(표시만)", "")))
        runs.append(pd.DataFrame(dict(trip=n_ok.index, ch=ch, prep_run=lab)))
    return reasons, pd.concat(runs, ignore_index=True)


def read_raw(path):
    """원본 CSV를 읽어 열 이름을 바꾼다(한글 이름 앞부분 기준, 괄호 안 영문은 버림)."""
    raw = pd.read_csv(path, encoding="utf-8-sig")
    raw.columns = [COLUMNS.get(c.split("(")[0], c) for c in raw.columns]
    return raw.sort_values(["trip", "t_s"]).reset_index(drop=True)


def to_long(raw, keep_zero=False):
    """채널별 행 형식. vid = 운행번호(차량 ID가 없어 운행을 차량처럼 다룬다).
    - 용도 '미사용' 채널과 값이 늘 0.0℃인 채널은 뺀다(sources.load_coldeye_csv와 같은 규칙)
    - 판정용 용도(kind)는 범위로 정한다(상한 -10℃ 이하 = 냉동). 라벨과 다르면 label_mismatch
    - out = 이 채널만 본 이탈(회사 '온도상태'는 두 채널을 합친 행 단위라 한 채널이 '이상'이면 다른 채널 이탈이 가려진다)
    - 서버 수신 시각이 없어 arrival_min = t_min(늦은 도착 없음)
    - prep = 팀 전처리 값 단위 사유(스파이크·값 고정 등, 표시만), prep_run = 채널 운행 판정(prep_flags)
    - keep_zero=True면 '사용'인데 온도가 늘 비었거나 0.0℃인 채널(센서 미연결 추정, 68개 = 전부 결측 63 + 늘 0.0℃ 5)도
      남기고 zero_ch=True로 표시한다. 현행 경보 재현에만 쓴다(값이 있으면 지금 규칙으로 알림이 나갈 수 있으므로. 실데이터에서는 1건).
      학습·엔진 평가·손실에는 넣지 않는다"""
    reasons, prun = prep_flags(raw)
    prun = prun.set_index(["trip", "ch"]).prep_run
    rows = []
    for ch in (1, 2):
        d = raw[(raw[f"label{ch}"] != "미사용") & raw[f"upper{ch}"].notna()]
        if not len(d):                                                  # 파일 전체에서 이 채널을 안 씀
            continue
        zero = d.groupby("trip")[f"T{ch}"].transform(lambda x: bool((x.fillna(0) == 0).all())).astype(bool)
        if not keep_zero:
            d, zero = d[~zero], zero[~zero]
        rows.append(pd.DataFrame(dict(
            vid=d.trip.values, ch=ch, t_min=d.t_s.values / 60.0, dur_min=d.dur_s.values / 60.0,
            T=d[f"T{ch}"].values, lower=d[f"lower{ch}"].values, upper=d[f"upper{ch}"].values,
            label=d[f"label{ch}"].values, status_row=d.status.values,
            prep=reasons[ch][d.index.values],
            prep_run=prun.reindex(pd.MultiIndex.from_arrays([d.trip.values, np.full(len(d), ch)])).fillna("").values,
            zero_ch=zero.values)))
    L = pd.concat(rows, ignore_index=True)
    L["arrival_min"] = L.t_min
    L["kind"] = kind_from_range(L.lower.values, L.upper.values)
    L["label_mismatch"] = (L.label == "냉동").values != (L.kind == "frozen").values
    L["missing"] = L["T"].isna()
    L["sensor_err"] = sensor_error(L["T"].fillna(0).values)
    L["implausible"] = L["T"].notna() & ~L.sensor_err & ((L["T"] < PLAUSIBLE[0]) | (L["T"] > PLAUSIBLE[1]))
    L["out"] = out_flag(L["T"].values, L.lower.values, L.upper.values) & ~L.missing
    L = L.sort_values(["vid", "ch", "t_min"]).reset_index(drop=True)
    L["precool"] = precool_flag(L)
    return L


# 출발 예냉 구간: 첫 유효 기록이 상한보다 따뜻하면, 처음 범위에 들어올 때까지(최대 냉장 30·냉동 50분)는
# 이탈 사고가 아니라 '식히는 중'으로 표시한다. 상한은 config.precool_min과 같다(실데이터 예냉 분석, 엔진 문서 3.3).
PRECOOL_CAP_MIN = {"chilled": 30.0, "frozen": 50.0}


def precool_flag(L):
    """채널 운행마다 출발 예냉 구간 기록을 True로. L은 (vid, ch, t_min) 순 정렬."""
    flag = np.zeros(len(L), bool)
    ok = (~L.missing & ~L.sensor_err & ~L.implausible).values
    T, up, t = L["T"].values, L.upper.values, L.t_min.values
    for (vid, ch), idx in L.groupby(["vid", "ch"], sort=False).indices.items():
        v = idx[ok[idx]]
        if not len(v) or not T[v[0]] > up[v[0]]:
            continue
        t0 = t[v[0]]; cap = PRECOOL_CAP_MIN[L.kind.iat[v[0]]]
        inside = np.flatnonzero(T[v] <= up[v])
        t_end = min(t[v[inside[0]]] if len(inside) else np.inf, t0 + cap)
        flag[idx[(t[idx] >= t0) & (t[idx] < t_end)]] = True
    return flag


def resample_sim(d, step_min=1.0):
    """시뮬레이터 결과를 실데이터처럼 만든다: 서버에 도착한 기록만, 1분 칸마다 첫 기록, 측정 시각 순서."""
    d = d[d.arrival_min.notna()].copy()
    d["m"] = np.floor(d.t_min / step_min).astype(int)
    L = d.sort_values("t_min").groupby(["vid", "ch", "m"], as_index=False).first()
    L["t_min"] = L.m * step_min
    L["arrival_min"] = L.t_min
    L["missing"] = L["T"].isna()
    L["sensor_err"] = sensor_error(L["T"].fillna(0).values)
    L["implausible"] = False
    L["label_mismatch"] = (L.label == "냉동").values != (L.kind == "frozen").values
    L["out"] = out_flag(L["T"].values, L.lower.values, L.upper.values) & ~L.missing
    return L.sort_values(["vid", "ch", "t_min"]).reset_index(drop=True)


def _slope(t, T):
    ok = np.isfinite(T)
    if ok.sum() < 3 or np.ptp(t[ok]) == 0:
        return 0.0
    return float(np.polyfit(t[ok], T[ok], 1)[0])


def channel_runs(L, cfg=Config()):
    """채널 운행(운행 × 채널)마다 요약하고 분류한다.
    cls: clean(이탈 없음) / episodic(가끔 이탈) / chronic(유효 기록의 cfg.e5_out_frac 이상이 이탈)
    band(실제 운영 온도대, 중앙값 기준): frozen ≤ -10 < between < -3 ≤ chilled < 12 ≤ ambient
    stable: 표준편차 < 3×cfg.e5_sd_c 이고 |기울기| < cfg.e5_slope_c (냉동기가 어떤 설정온도로 제어되고 있다는 뜻)
    chronic_type(상시 이탈의 추정 유형, 팀 규칙. 위에서부터 먼저 맞는 것):
      no_cooling     중앙값 12℃ 이상 = 냉각이 안 되거나, 쓰지 않는 채널에 범위만 걸림
      mode_mismatch  안정적으로 제어되는데 운영 온도대가 범위와 다름(냉동 범위인데 냉장 온도대, 또는 그 반대)
                     = 화물·설정온도는 바뀌었는데 범위(와 라벨)를 그대로 둠. 라벨은 범위·실제 중 어느 쪽과도 맞을 수 있다
      setpoint_high  냉동 범위·냉동~중간 온도대에서 안정, 상한보다 조금 높음(예: -15℃ 운영) = 설정온도가 범위보다 높음
      too_cold       냉장 범위인데 하한 아래 중간 온도대에서 안정 = 과냉(동결 위험)
      unstable       그 밖(변동이 크거나 계속 오름 = 실제 냉각 문제 후보)"""
    out = []
    for (vid, ch), g in L.groupby(["vid", "ch"], sort=False):
        v = g[~g.missing & ~g.sensor_err]
        t = v.t_min.values; T = v["T"].values
        n = len(v); share = float(v.out.mean()) if n else np.nan
        med = float(np.median(T)) if n else np.nan
        sd = float(np.std(T)) if n else np.nan
        slope = _slope(t, T)
        lower, upper, kind = g.lower.iat[0], g.upper.iat[0], g.kind.iat[0]
        band = ("" if n == 0 else "frozen" if med <= -10 else "between" if med < -3 else
                "chilled" if med < 12 else "ambient")
        stable = bool(n) and sd < 3 * cfg.e5_sd_c and abs(slope) < cfg.e5_slope_c
        mode_mismatch = stable and band in ("frozen", "chilled") and band != kind
        cls = "no_data" if n == 0 else "clean" if share == 0 else "chronic" if share >= cfg.e5_out_frac else "episodic"
        ctype = ""
        if cls == "chronic":
            if band == "ambient":
                ctype = "no_cooling"
            elif mode_mismatch:
                ctype = "mode_mismatch"
            elif kind == "frozen" and band in ("frozen", "between") and med > upper and stable:
                ctype = "setpoint_high"
            elif kind == "chilled" and band in ("between", "chilled") and med < lower and stable:
                ctype = "too_cold"
            else:
                ctype = "unstable"
        out.append(dict(vid=vid, ch=ch, kind=kind, label=g.label.iat[0] if "label" in g else "",
                        lower=lower, upper=upper, n=len(g), n_valid=n,
                        hours=(g.t_min.max() - g.t_min.min()) / 60 if len(g) else 0.0,
                        t_first=g.t_min.min(), out_share=share, T_med=med, T_sd=sd, slope=slope,
                        band=band, stable=stable, mode_mismatch=mode_mismatch,
                        missing=int(g.missing.sum()), sensor_err=int(g.sensor_err.sum()),
                        implausible=int(g.implausible.sum()), label_mismatch=bool(g.label_mismatch.iat[0]),
                        cls=cls, chronic_type=ctype,
                        prep_run=g.prep_run.iat[0] if "prep_run" in g else "",
                        n_spike=int((g.prep == "스파이크").sum()) if "prep" in g else 0,
                        # 스파이크 방향(표시만): 위로 튐 = 짧은 문 개방 추정, 아래로 튐 = 센서 오류 추정. 처리는 위밋 답(1분 값 생성 방식) 뒤에 정한다
                        n_spike_up=int(((g.prep == "스파이크") & (g["T"] > g["T"].shift(1))).sum()) if "prep" in g else 0,
                        n_flat=int((g.prep == "값 고정").sum()) if "prep" in g else 0,
                        precool_min=float(g.precool.sum()) if "precool" in g else 0.0,
                        # 표시만: 기록 공백, 앞뒤 잘림(첫 기록 10분 넘게 늦음 / 마지막 기록이 운행시간보다 10분 넘게 이름)
                        gap2=int((np.diff(g.t_min.values) > 2).sum()), max_gap=float(np.diff(g.t_min.values).max()) if len(g) > 1 else 0.0,
                        cut_start=bool(g.t_min.min() > 10),
                        cut_end=bool("dur_min" in g and g.dur_min.iat[0] - g.t_min.max() > 10)))
    R = pd.DataFrame(out)
    R["train_excl"] = train_exclude(R, "team")
    R["train_excl_refined"] = train_exclude(R, "refined")
    return R


# 학습에서만 빼는 채널 운행. 경보 평가·손실 계산에는 모두 넣는다(운행은 실제로 있었고,
# 설정 불일치로 묶인 채널에 냉각 실패·손실이 섞여 있기 때문).
TRAIN_EXCLUDE = ("짧은 운행", "설정 불일치 의심")
SETTING_TYPES = ("mode_mismatch", "setpoint_high", "no_cooling", "too_cold")


def train_exclude(runs, mode="team"):
    """학습 제외 채널 운행(bool 배열).
    none    : 빼지 않음(예전 방식)
    team    : 팀 전처리 판정 그대로(짧은 운행 + 설정 불일치 의심)
    refined : 짧은 운행 + '안정적으로 제어되는' 설정 문제만. 팀 규칙에 걸려도 흔들리거나 계속 오르면(냉각 실패 후보) 남기고,
              팀 규칙에 안 걸려도 우리 분류의 설정 문제 4유형(운영 온도대 불일치·설정온도 높음·냉각 안 됨·과냉)은 뺀다"""
    if mode == "none":
        return np.zeros(len(runs), bool)
    short = (runs.prep_run == "짧은 운행").values
    team_set = (runs.prep_run == "설정 불일치 의심").values
    if mode == "team":
        return short | team_set
    ours = ((runs.cls == "chronic") & runs.chronic_type.isin(SETTING_TYPES)).values
    return short | (team_set & runs.stable.values.astype(bool)) | ours


def episodes(L, runs, cfg=Config(), keep_types=("episodic",)):
    """이탈 구간(사건) 표. 정의는 excursion.segments(merge_gap 5분)와 같다. 상시 이탈 채널 운행은 뺀다.
    dur = 마지막 이탈 기록 - 첫 이탈 기록 + 1분(1분 간격 기록 1개 = 1분으로 셈).
    peak = 한계를 벗어난 최대 폭(℃), dm = 한계 초과 온도 × 분의 합(degree-minutes), side = 상한/하한.
    peak3·peak5·peak10 = 시작 후 3·5·10분 안의 최대 폭(그 시점에 알 수 있는 값), pre_s5 = 시작 직전 5분 기울기(℃/분),
    rec_rate = 최고점에서 범위로 돌아온 첫 기록까지의 하강 속도(℃/분, 돌아오지 못하면 NaN), t_from_start = 운행 시작 후 경과(분).
    keep_types: 대상 채널 운행 유형(cls 또는 상시 이탈의 chronic_type)."""
    typ = np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)
    keep = runs.loc[np.isin(typ, keep_types), ["vid", "ch"]]
    keep = set(map(tuple, keep.values))
    rows = []
    for (vid, ch), g in L.groupby(["vid", "ch"], sort=False):
        if (vid, ch) not in keep:
            continue
        g = g[~g.missing & ~g.sensor_err]
        t = g.t_min.values; T = g["T"].values; lo, up = g.lower.iat[0], g.upper.iat[0]
        exc = np.maximum(T - up, lo - T)
        for a, b in segments(t, g.out.values, cfg.merge_gap_min):
            seg = exc[a:b + 1]; pos = seg > 0; tt = t[a:b + 1]
            pk = lambda k: float(seg[tt <= t[a] + k].max())
            ip = a + int(np.argmax(seg))
            rec = (T[ip] - T[b + 1]) / max(t[b + 1] - t[ip], 1e-9) if b + 1 < len(t) else np.nan
            j5 = np.searchsorted(t, t[a] - 5)
            pre = (T[a - 1] - T[j5]) / max(t[a - 1] - t[j5], 1e-9) if a >= 1 and j5 < a - 1 else np.nan
            side = "하한" if (T[a:b + 1][pos] < lo).mean() > 0.5 else "상한"
            rows.append(dict(vid=vid, ch=ch, kind=g.kind.iat[0], on=t[a], dur=t[b] - t[a] + 1.0,
                             peak=float(seg.max()), dm=float(np.clip(seg, 0, None).sum()), side=side,
                             peak3=pk(3), peak5=pk(5), peak10=pk(10), pre_s5=pre,
                             rec_rate=rec if side == "상한" else -rec, t_from_start=t[a] - g.t_min.min(),
                             n_out=int(pos.sum()), at_start=a == 0, at_end=b == len(t) - 1))
    return pd.DataFrame(rows)


def replay_current(L, runs, cfg=Config(), L_cur=None):
    """현행 규칙 재현: 차량 20분(회신)·채널 10분(책자 p.34). 실데이터는 차량 ID가 없어 '차량' = 운행이다.
    센서 이상·결측 기록은 알림 대상이 아니다. 상시 이탈 채널 운행에서 나온 알림 비중도 낸다.
    L_cur(to_long(keep_zero=True))를 주면 늘 0.0℃인 채널(센서 미연결 추정)의 알림도 센다(출처 'no_sensor')."""
    if L_cur is not None:
        L = L_cur
    hours = runs.groupby("vid").hours.max().clip(lower=1 / 60).sum()
    chronic = set(map(tuple, runs.loc[runs.cls == "chronic", ["vid", "ch"]].values))
    typ = runs.assign(t=np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)).set_index(["vid", "ch"]).t
    res = {}
    for per in ("vehicle", "channel"):
        al = current_rule(L, cfg, per=per)
        from_chronic = np.mean([(v, c) in chronic for v, c in zip(al.vid, al.ch)]) if len(al) else np.nan
        by = (typ.reindex(pd.MultiIndex.from_arrays([al.vid, al.ch])).fillna("no_sensor").value_counts()
              if len(al) else pd.Series(dtype=int))
        res[per] = dict(alerts=len(al), per_hour=len(al) / hours, from_chronic=float(from_chronic),
                        by_type=(by / max(len(al), 1)).round(3).to_dict())
    return res


def profile(L, cfg=Config()):
    """실데이터·시뮬레이터 공통 지표. 둘을 같은 표에 놓고 비교한다."""
    runs = channel_runs(L, cfg)
    ev = episodes(L, runs, cfg)
    v = L[~L.missing & ~L.sensor_err]
    q = lambda s: [round(float(x), 1) for x in s.quantile([.05, .25, .5, .75, .95])] if len(s) else []
    rp = replay_current(L, runs, cfg)
    trip_h = runs.groupby("vid").hours.max()
    return {
        "운행 수": int(L.vid.nunique()), "채널 운행 수": len(runs),
        "운행 길이 중앙값(시간)": round(float(trip_h.median()), 2),
        "이탈 기록 비율(채널 기준)": round(float(v.out.mean()), 3),
        "냉동 온도 5·25·50·75·95%": q(v.loc[v.kind == "frozen", "T"]),
        "냉장 온도 5·25·50·75·95%": q(v.loc[v.kind == "chilled", "T"]),
        "냉장 하한 아래 기록 비율": round(float((v.loc[v.kind == "chilled", "T"] < v.loc[v.kind == "chilled", "lower"]).mean()), 3),
        "채널 운행: 이탈 없음": round(float((runs.cls == "clean").mean()), 3),
        "채널 운행: 가끔 이탈": round(float((runs.cls == "episodic").mean()), 3),
        "채널 운행: 상시 이탈": round(float((runs.cls == "chronic").mean()), 3),
        **{f"  상시 이탈 유형 {k}": round(float(v), 3) for k, v in
           runs.loc[runs.cls == "chronic", "chronic_type"].value_counts(normalize=False).div(len(runs)).items()},
        "평탄(30분 이상·표준편차 0.05℃ 미만) 채널 운행": round(float(((runs.n_valid >= 30) & (runs.T_sd < cfg.e9_sd_c)).mean()), 3),
        "가끔 이탈 채널의 이탈 구간 수(채널 운행 시간당)": round(len(ev) / max(runs.loc[runs.cls == "episodic", "hours"].sum(), 1e-9), 2),
        "이탈 구간 길이 중앙값(분)": float(ev.dur.median()) if len(ev) else np.nan,
        "이탈 구간 5분 이하 비율": round(float((ev.dur <= 5).mean()), 3) if len(ev) else np.nan,
        "이탈 구간 30분 초과 비율": round(float((ev.dur > 30).mean()), 3) if len(ev) else np.nan,
        "5분 이하 구간 중 0.5℃ 미만으로만 벗어난 비율": round(float((ev[ev.dur <= 5].peak < 0.5).mean()), 3) if len(ev) else np.nan,
        "이탈 구간 하한 쪽 비율": round(float((ev.side == "하한").mean()), 3) if len(ev) else np.nan,
        "현행(차량 20분) 알림/운행시간": round(rp["vehicle"]["per_hour"], 2),
        "현행(채널 10분) 알림/운행시간": round(rp["channel"]["per_hour"], 2),
        "현행(차량 20분) 알림 중 상시 이탈 채널 비중": round(rp["vehicle"]["from_chronic"], 3),
        "현행(차량 20분) 알림 출처": rp["vehicle"]["by_type"],
    }, runs, ev


def quality(raw, L):
    """데이터 안에서 서로 맞지 않는 곳(회사 라벨·운행 시간·결측). 숫자는 docs/실데이터_정합성에 옮긴다."""
    e = [sensor_error(raw[f"T{c}"].fillna(0).values) for c in (1, 2)]
    o = [out_flag(raw[f"T{c}"].values, raw[f"lower{c}"].values, raw[f"upper{c}"].values) for c in (1, 2)]
    g = raw.groupby("trip")
    tmin, tmax, dur = g.t_s.min(), g.t_s.max(), g.dur_s.first()
    step = g.t_s.diff()
    return {
        "행 수": len(raw), "운행 수": int(raw.trip.nunique()),
        "회사 '이상' 행": int((raw.status == "이상").sum()),
        "'이상' 행 중 다른 채널이 이탈인 행(행 단위 상태에 가려짐)": int(((raw.status == "이상") & ((o[0] & ~e[0]) | (o[1] & ~e[1]))).sum()),
        "회사 '정상'인데 범위 밖 행": int(((raw.status == "정상") & (o[0] | o[1])).sum()),
        "회사 기준 정상값인데 물리적으로 의심(±50℃ 밖) 행": int(sum(((raw[f"T{c}"].abs() > 50) & ~e[i]).sum() for i, c in enumerate((1, 2)))),
        "사용 채널인데 온도 결측 행": int(sum(((raw[f"label{c}"] != "미사용") & raw[f"T{c}"].isna()).sum() for c in (1, 2))),
        "사용 채널인데 늘 0.0℃인 채널 운행": int(sum(
            raw[raw[f"label{c}"] != "미사용"].groupby("trip")[f"T{c}"].apply(lambda x: bool((x.fillna(0) == 0).all())).sum()
            for c in (1, 2))),
        "용도 라벨-범위 불일치 채널 운행": int(L.groupby(["vid", "ch"]).label_mismatch.first().sum()),
        "경과시간이 0에서 시작하지 않는 운행": int((tmin > 0).sum()),
        "시작이 10분 넘게 늦은 운행": int((tmin > 600).sum()),
        "끝 기록이 운행시간보다 2분 넘게 이른 운행": int((tmax < dur - 120).sum()),
        "2분 넘는 기록 공백(건)": int((step > 120).sum()), "공백이 있는 운행": int(raw.loc[step > 120, "trip"].nunique()),
        "가장 긴 공백(분)": round(float(step.max() / 60), 1),
        "12시간 넘는 운행": int((dur > 12 * 3600).sum()),
        "기록 5개 이하 운행": int((g.size() <= 5).sum()),
    }


def sim_long(scenario="real", n=300, seed=0):
    from coldeye.sim.sim import make_fleet, simulate
    return resample_sim(simulate(make_fleet(n, seed, scenario=scenario), seed=seed))


def main(argv=None):
    """python -m coldeye.real.data <csv> [--out out/real] [--sim-n 300]
    out/real/에 품질 점검(quality.json), 실데이터·시뮬레이터 비교(compare.csv), 채널 운행·이탈 구간 표를 쓴다.
    out/은 git에 올리지 않는다(회사 데이터에서 나온 표)."""
    import argparse, json, os
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="out/real"); ap.add_argument("--sim-n", type=int, default=300)
    a = ap.parse_args(argv)
    from coldeye.paths import raw_csv
    a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    cfg = Config()
    raw = read_raw(a.csv); L = to_long(raw)
    qa = quality(raw, L)
    json.dump(qa, open(os.path.join(a.out, "quality.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    prof, runs, ev = profile(L, cfg)
    runs.to_csv(os.path.join(a.out, "runs.csv"), index=False, encoding="utf-8-sig")
    ev.to_csv(os.path.join(a.out, "episodes.csv"), index=False, encoding="utf-8-sig")
    cols = {"실데이터": prof}
    for sc in ("real", "enriched"):
        cols[f"시뮬레이터({sc})"] = profile(sim_long(sc, a.sim_n), cfg)[0]
    cmp_ = pd.DataFrame(cols)
    cmp_.to_csv(os.path.join(a.out, "compare.csv"), encoding="utf-8-sig")
    ch = runs[runs.cls == "chronic"]
    types = ch.groupby(["kind", "chronic_type"]).size().rename("채널 운행").reset_index()
    types.to_csv(os.path.join(a.out, "chronic_types.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("[품질]\n" + "\n".join(f"{k}: {v}" for k, v in qa.items()))
        f.write("\n\n[비교]\n" + cmp_.to_string())
        f.write("\n\n[상시 이탈 유형]\n" + types.to_string(index=False))
    return qa, cmp_, runs, ev


if __name__ == "__main__":
    main()
