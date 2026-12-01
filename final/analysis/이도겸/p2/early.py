"""P2 조기 발견 감지기(2026-11-27) — 엔진(coldeye) 알림에 얹는 추가 관리자 알림 'E8 냉각 이상 의심'.

엔진의 관리자 알림(2차)은 '이미 길게 이어진 이탈'에서 나가서 냉동기 정지·고장·성능 저하를 늦게 잡거나 놓친다
(가상데이터 v2.2 enriched: 고장 13%, 성능 저하 9%). 온도 1분 기록만으로, 지난 기록만 써서(인과적) 세 가지를 본다.

R1 냉각 정지 의심: 12분 동안 1.5℃ 넘게 꾸준히 오르고(10분 기울기 ≥ s1), 압축기 사이클 흔들림(1분 변화의 15분 표준편차)이
   그 채널 평소의 c1배 아래로 줄었고, 이 추세면 H분 안에 상한을 넘거나 이미 넘었을 때.
   - 근거: 냉동기가 꺼지면 온오프 톱니가 사라지고 매끈하게 오른다(조사 A·통합 4.9 '사이클 진동이 사라지고 완만히 상승').
     문 개방은 1분 변화가 커서 흔들림이 오히려 크고, 제상은 1~10분으로 짧다.
R2 두 칸 동시 상승: 같은 운행의 두 채널이 ±3분 안에 R1의 완화 조건(r2)을 함께 만족 → 차량 냉동기 문제(정지·고장) 의심.
   - 근거: 실데이터에서 냉동 동시 이탈은 지속 14분·폭 8.3℃로 혼자 시작한 이탈(4분·2.1℃)보다 크고 길다(통합 9.8).
R3 냉각 능력 저하 의심: 30분 기울기가 꾸준히 양(+)이고(≥ s3), 흔들림이 평소의 c3배 아래이며, 이 추세면 H3분 안에 상한을 넘을 때.
   - 근거: 성능 저하는 '설정 대비 느린 상승'과 '사이클 하강 기울기 감소'로 나타난다(G 13.1-6, Jedermann 2019, H28).

출발 예냉 구간(precool 표시)과 이미 운행 내내 범위 밖인 설정 문제 채널(첫 30분 대부분 범위 밖이면서 안정)은 보지 않는다(E4·E5 몫).
알림은 채널마다 한 번 나가면, 온도가 그 상승이 시작한 수준 + 0.5℃ 아래로 돌아오거나 60분이 지나야 다시 나갈 수 있다.
"""
import numpy as np
import pandas as pd

DEFAULT = dict(a1=1.5, w1=12, s1=0.10, c1=0.5, H=30.0, persist=2,
               r2_a=1.0, r2_s=0.07, r2_c=0.6, r2_win=3.0,
               s3=0.03, c3=0.7, a3=1.0, H3=60.0, m3=99.0, p3=2,
               rearm_min=60.0, use=("R1", "R2", "R3"))
LEVEL = "E8 냉각 이상 의심"


def _channel_feats(t, T):
    """1분 격자로 맞춘 뒤 인과적 특징. 반환: 격자 시각, x, 10분 기울기, 30분 기울기, 12분 상승량, 흔들림 비율."""
    t0 = int(np.floor(t.min())); t1 = int(np.ceil(t.max()))
    grid = np.arange(t0, t1 + 1, 1.0)
    s = pd.Series(T, index=np.round(t).astype(int)).groupby(level=0).first().reindex(grid.astype(int))
    x = s.interpolate(limit=3, limit_area="inside")
    sm = x.rolling(3, min_periods=1).mean()
    d = x.diff()
    slope10 = (sm - sm.shift(10)) / 10.0
    slope30 = (sm - sm.shift(30)) / 30.0
    rise12 = sm - sm.rolling(12, min_periods=6).min()
    cyc = d.rolling(15, min_periods=10).std()
    # 평소 흔들림: 지금 창보다 앞선 기록의 흔들림 중앙값(15분 앞부터 확장 창, 최소 20분)
    ref = cyc.shift(15).expanding(min_periods=20).median()
    ratio = cyc / ref
    return grid, x.to_numpy(), slope10.to_numpy(), slope30.to_numpy(), rise12.to_numpy(), ratio.to_numpy()


def features(L):
    """채널마다 특징을 한 번 계산한다(임계값을 바꿔 가며 여러 번 쓰도록). 반환: 채널별 dict 목록."""
    out = []
    for (vid, ch), g in L.groupby(["vid", "ch"], sort=False):
        g = g.sort_values("t_min")
        bad = np.zeros(len(g), bool)
        for c in ("missing", "sensor_err", "implausible"):
            if c in g:
                bad |= g[c].to_numpy(bool)
        v = g[~bad & g["T"].notna().to_numpy()]
        if len(v) < 40:
            continue
        up = float(v.upper.iat[0]); lo = float(v.lower.iat[0])
        early = v[v.t_min <= v.t_min.min() + 30]
        if len(early) and ((early["T"] > up) | (early["T"] < lo)).mean() > 0.8 and early["T"].std() < 1.5:
            continue                                            # 설정 문제 채널(E5 몫)
        pc_end = float(v.loc[v.precool.astype(bool), "t_min"].max()) if "precool" in v and v.precool.any() else -1.0
        grid, x, s10, s30, r12, ratio = _channel_feats(v.t_min.to_numpy(float), v["T"].to_numpy(float))
        margin = up - x
        with np.errstate(divide="ignore", invalid="ignore"):
            proj10 = np.where(s10 > 0, margin / s10, np.inf)
            proj30 = np.where(s30 > 0, margin / s30, np.inf)
        rise30 = x - np.r_[np.full(30, np.nan), x[:-30]] if len(x) > 30 else np.full(len(x), np.nan)
        out.append(dict(vid=vid, ch=ch, grid=grid, x=x, s10=s10, s30=s30, r12=r12, ratio=ratio, margin=margin,
                        proj10=proj10, proj30=proj30, rise30=rise30, ok=(grid > pc_end + 5) & np.isfinite(x)))
    return out


def _pers(m, k):
    if k <= 1:
        return m
    return pd.Series(m.astype(int)).rolling(k).sum().to_numpy() >= k


def detect(L, p=None, feats=None):
    """L: real.data.to_long 형식. feats를 주면 다시 계산하지 않는다. 반환: 알림 표(vid, ch, t_meas, t_alert, level, rule)."""
    p = dict(DEFAULT, **(p or {}))
    F = feats if feats is not None else features(L)
    rows, cand2 = [], {}
    with np.errstate(invalid="ignore"):
        for f in F:
            ok, x, grid = f["ok"], f["x"], f["grid"]
            r1 = ok & (f["r12"] >= p["a1"]) & (f["s10"] >= p["s1"]) & (f["ratio"] <= p["c1"]) & ((f["proj10"] <= p["H"]) | (f["margin"] < 0))
            r3 = (ok & (f["s30"] >= p["s3"]) & (f["ratio"] <= p["c3"]) & (f["rise30"] >= p["a3"])
                  & ((f["proj30"] <= p["H3"]) | (f["margin"] < 0)) & (f["margin"] <= p["m3"]))
            r1, r3 = _pers(r1, p["persist"]), _pers(r3, p["p3"])
            if "R1" not in p["use"]:
                r1 = np.zeros(len(x), bool)
            if "R3" not in p["use"]:
                r3 = np.zeros(len(x), bool)
            hits = np.flatnonzero(r1 | r3)
            last, base = -1e9, np.inf
            for k in hits:
                if grid[k] - last < p["rearm_min"] and x[k] > base + 0.5:
                    continue
                rows.append((f["vid"], f["ch"], float(grid[k]), float(grid[k]), LEVEL, "R1" if r1[k] else "R3"))
                last = grid[k]; base = np.nanmin(x[max(0, k - 12):k + 1])
            if "R2" in p["use"]:
                r2c = ok & (f["r12"] >= p["r2_a"]) & (f["s10"] >= p["r2_s"]) & (f["ratio"] <= p["r2_c"])
                idx = np.flatnonzero(r2c)
                if len(idx):
                    cand2.setdefault(f["vid"], []).append((f["ch"], grid[idx]))
    for vid, lst in cand2.items():
        if len(lst) < 2:
            continue
        (c1_, t1_), (c2_, t2_) = lst[0], lst[1]
        for tt in t1_:
            near = t2_[(t2_ >= tt - p["r2_win"]) & (t2_ <= tt + p["r2_win"])]
            if len(near):
                tm = float(max(tt, near[0]))
                rows += [(vid, c1_, tm, tm, LEVEL, "R2"), (vid, c2_, tm, tm, LEVEL, "R2")]
                break
    A = pd.DataFrame(rows, columns=["vid", "ch", "t_meas", "t_alert", "level", "rule"])
    if len(A):   # 같은 채널에서 10분 안에 겹치면 먼저 난 것만
        A = A.sort_values(["vid", "ch", "t_alert"]).reset_index(drop=True)
        keep = A.groupby(["vid", "ch"]).t_alert.diff().fillna(1e9) >= 10
        A = A[keep.values].reset_index(drop=True)
    return A
