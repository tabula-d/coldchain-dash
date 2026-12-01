"""1안(긴 이탈 조기경보)과 같은 정의·채점을 가상데이터와 실데이터에 똑같이 적용한다 (2026-11-29).

정의(1안 결과 보고서 1·2장, 1안_모델/models.py):
  칸 종류      상한 ≤ −10℃ 이면 냉동, 아니면 냉장
  격자         채널 운행의 첫 관측 분부터 1분 격자. 빈 분·±100℃ 밖은 결측(범위 밖 아님)
  이탈 사건    범위 밖 분. 직전 범위 밖 분과 간격이 MERGE(5)분 이하면 같은 사건(잠깐 복귀 병합)
  길이         마지막 범위 밖 분 − 첫 범위 밖 분 + 1
  긴 이탈      길이 ≥ D(냉장 30·냉동 60분)
  길이 모름    D 미만인데 사건이 운행 끝(마지막 관측 분에서 MERGE분 안)까지 이어짐 → 짧은지 알 수 없음
  예냉 제외    처음으로 범위 안 5분 연속이 되기 전 구간. 그 안에서 시작한 사건과 그 안의 분은 평가에서 뺀다
A 예고  정답: 지금 범위 안(관측)인 분 m에서 m+1~m+LEAD(10)분 안에 긴 이탈이 시작되는가
        채점: 점수 ≥ 문턱이면 경보, 같은 채널 10분 안 재경보 없음. 긴 이탈 시작 전 LEAD분 안에 경보가 있으면 맞힘.
              그 뒤 LEAD분 안에 긴 이탈 시작이 없는 경보 = 불필요 경보. 문턱은 냉장·냉동 따로 '센서 100시간당 불필요 경보 10건'.
B 지속  정답: 사건 시작 뒤 경과 k분(1 ≤ k < D)마다 '이 사건이 D분 이상 가나'
        채점: 사건마다 첫 경보 경과 k. 긴 이탈은 이득 = D − k(경보 없으면 0), 길이를 아는 짧은 이탈에 경보 = 오경보.
              문턱은 냉장·냉동 따로 '짧은 이탈 중 오경보 10%'. 지표 = 긴 이탈 1건당 평균 이득(분).
        비교 규칙(강한 규칙): 지금 범위 밖이고 경과 ≥ k 면 경보(k는 오경보 10%가 되게).
"""
import numpy as np
import pandas as pd

MERGE, LEAD, PRECOOL_RUN = 5, 10, 5
D = {"chilled": 30, "frozen": 60}


def kind_of(upper):
    return "frozen" if upper <= -10 else "chilled"


def grid(g):
    """한 채널 운행(t_min, T, lower, upper) → 1분 격자 배열(m, T, lo, hi). 첫 관측 분부터."""
    t = np.round(g.t_min.to_numpy(float)).astype(int)
    T = g["T"].to_numpy(float).copy()
    T[~np.isfinite(T) | (np.abs(T) >= 100)] = np.nan
    ok = np.flatnonzero(np.isfinite(T))
    if not len(ok):
        return None
    t0, t1 = t[ok[0]], t.max()
    m = np.arange(t0, t1 + 1)
    G = np.full(len(m), np.nan)
    sel = t >= t0
    G[t[sel] - t0] = T[sel]                     # 같은 분이 겹치면 마지막 값
    lo, hi = float(g.lower.iloc[0]), float(g.upper.iloc[0])
    return m, G, lo, hi


def channel(m, T, lo, hi):
    """격자 한 채널 → (사건 목록, 분 정보). 사건 = dict(s, e 격자 위치, length, long, censored, precool)."""
    kind = kind_of(hi)
    Dk = D[kind]
    obs = np.isfinite(T)
    out = obs & ((T > hi) | (T < lo))
    inr = obs & ~out
    # 예냉: 처음으로 범위 안 5분 연속이 끝나는 위치까지
    run = np.convolve(inr.astype(int), np.ones(PRECOOL_RUN, int), mode="full")[:len(inr)]
    first = np.flatnonzero(run >= PRECOOL_RUN)
    pc_end = first[0] - PRECOOL_RUN + 1 if len(first) else len(T)       # 이 위치부터 예냉 끝(그 5분의 첫 분)
    io = np.flatnonzero(out)
    ev = []
    if len(io):
        br = np.flatnonzero(np.diff(io) > MERGE)
        for a, b in zip(np.r_[0, br + 1], np.r_[br, len(io) - 1]):
            s, e = io[a], io[b]
            length = int(e - s + 1)
            last_obs = np.flatnonzero(obs)[-1]
            cens = length < Dk and (last_obs - e) <= MERGE
            ev.append(dict(s=int(s), e=int(e), length=length, long=length >= Dk, censored=bool(cens and length < Dk),
                           precool=bool(s < pc_end), kind=kind, D=Dk, dir_hi=bool(T[s] > hi)))
    return ev, dict(kind=kind, D=Dk, obs=obs, out=out, inr=inr, pc_end=pc_end)


def build(L, keep_cols=()):
    """long 표(trip, ch, t_min, T, lower, upper[, keep_cols]) → (E 사건 표, A 분 표, B 분 표, 격자 표).
    격자 표 = 채널 운행마다 1분 격자(trip, ch, m, T, lo, hi, kind, obs, out, a_row, yA, keep_cols…) — 모델 입력용."""
    E, Gs = [], []
    for (tr, ch), g in L.sort_values(["trip", "ch", "t_min"]).groupby(["trip", "ch"], sort=False):
        r = grid(g)
        if r is None:
            continue
        m, T, lo, hi = r
        ev, info = channel(m, T, lo, hi)
        n = len(m)
        # A 정답: 범위 안 관측 분 & 예냉 끝 뒤. 긴 이탈(예냉 밖) 시작이 1~LEAD분 뒤
        long_st = np.array([x["s"] for x in ev if x["long"] and not x["precool"]], int)
        yA = np.zeros(n)
        for s in long_st:
            yA[max(0, s - LEAD):s] = 1
        a_row = info["inr"] & (np.arange(n) >= info["pc_end"])
        # B: 사건 진행 중 분(예냉 밖, 길이 모름 제외는 채점에서) — 사건 번호와 경과
        ev_id = np.full(n, -1); ev_k = np.zeros(n, int)
        for j, x in enumerate(ev):
            if x["precool"]:
                continue
            ks = np.arange(1, x["D"])                          # 경과 1 … D-1분
            pos = x["s"] + ks - 1
            pos = pos[pos < n]
            ev_id[pos] = j; ev_k[pos] = ks[:len(pos)]
        ls = np.zeros(n, bool); ls[long_st] = True
        G = pd.DataFrame(dict(trip=tr, ch=ch, m=m, T=T, lo=lo, hi=hi, kind=info["kind"], obs=info["obs"], out=info["out"],
                              a_row=a_row, yA=yA, long_start=ls, ev=ev_id, k=ev_k))
        for c in keep_cols:
            if c in g:
                src = pd.Series(g[c].to_numpy(), index=np.round(g.t_min.to_numpy()).astype(int))
                src = src[~src.index.duplicated(keep="last")]
                G[c] = src.reindex(m).to_numpy()
        Gs.append(G)
        for j, x in enumerate(ev):
            E.append(dict(trip=tr, ch=ch, ev=j, start_m=int(m[x["s"]]), end_m=int(m[x["e"]]), **{k: v for k, v in x.items() if k not in ("s", "e")}))
    G = pd.concat(Gs, ignore_index=True)
    E = pd.DataFrame(E)
    key = E.set_index(["trip", "ch", "ev"])
    b = G.ev >= 0
    idx = pd.MultiIndex.from_arrays([G.trip[b], G.ch[b], G.ev[b]])
    G["yB"] = np.nan; G["b_row"] = False
    lab = key.reindex(idx)
    G.loc[b, "yB"] = lab["long"].astype(float).to_numpy()
    G.loc[b, "b_row"] = (~lab["censored"].astype(bool)).to_numpy() & G.loc[b, "obs"].to_numpy()   # 길이 모름 사건 제외, 결측 분은 판단 안 함
    return E, G


# ---------------------------------------------------------------- 채점
def score_A(G, s, thr):
    """A: 문턱(냉장·냉동 dict) → 맞힌 긴 이탈 수, 불필요 경보/100시간, 리드."""
    out = {}
    for kind in ("chilled", "frozen"):
        Gk = G[G.kind == kind]
        hit = fa = n_long = 0; hours = Gk.a_row.sum() / 60.0; leads = []
        for (_, _), g in Gk.groupby(["trip", "ch"], sort=False):
            m = g.m.to_numpy(); sc = s[g.index.to_numpy()]; ar = g.a_row.to_numpy()
            al, last = [], -1e9
            for i in np.flatnonzero(ar & (sc >= thr[kind])):
                if m[i] - last >= LEAD:
                    al.append(m[i]); last = m[i]
            al = np.array(al)
            st = m[g.long_start.to_numpy(bool)]
            n_long += len(st)
            for x in st:
                w = al[(al < x) & (al >= x - LEAD)]
                if len(w):
                    hit += 1; leads.append(x - w.min())
            for a in al:
                if not ((st > a) & (st <= a + LEAD)).any():
                    fa += 1
        out[kind] = dict(긴이탈=n_long, 맞힘=hit, 불필요경보_100h=100 * fa / max(hours, 1e-9), 리드_중앙=float(np.median(leads)) if leads else np.nan)
    return out


def thr_A(G, s, target=10.0):
    """냉장·냉동 따로 불필요 경보 100시간당 target 에 가장 가까운 문턱(분위 이분 탐색)."""
    thr = {}
    for kind in ("chilled", "frozen"):
        Gk = G[(G.kind == kind) & G.a_row]
        v = s[Gk.index.to_numpy()]
        a, b, best = 0.5, 0.99999, (np.inf, None)
        for _ in range(18):
            q = (a + b) / 2; t = np.quantile(v, q)
            r = score_A(G[G.kind == kind], s, {kind: t, ("frozen" if kind == "chilled" else "chilled"): np.inf})[kind]["불필요경보_100h"]
            if abs(r - target) < best[0]:
                best = (abs(r - target), t)
            a, b = (q, b) if r > target else (a, q)
        thr[kind] = best[1]
    return thr


def first_alarm(G, s, thr):
    """B: 사건마다 첫 경보 경과 k(없으면 nan). b_row 분만."""
    B = G[G.b_row].assign(sc=s[G.index[G.b_row]])
    B = B.assign(th=B.kind.map(thr))
    al = B[B.sc >= B.th].groupby(["trip", "ch", "ev"]).k.min()
    return al


def score_B(G, E, s, thr):
    al = first_alarm(G, s, thr)
    X = E[~E.precool & ~E.censored].set_index(["trip", "ch", "ev"])
    X = X.assign(k=al.reindex(X.index))
    out = {}
    for kind in ("chilled", "frozen"):
        x = X[X.kind == kind]
        lg, sh = x[x.long], x[~x.long]
        gain = np.where(lg.k.notna(), lg.D - lg.k, 0.0)
        out[kind] = dict(긴이탈=len(lg), 짧은이탈=len(sh), 평균이득_분=float(gain.mean()) if len(lg) else np.nan,
                         포착률=float(lg.k.notna().mean()) if len(lg) else np.nan, 오경보율=float(sh.k.notna().mean()) if len(sh) else np.nan)
    return out


def thr_B(G, E, s, fa=0.10):
    """냉장·냉동 따로 짧은 이탈 오경보 비율 = fa 가 되는 문턱: 짧은 이탈마다 최고 점수의 (1−fa) 분위."""
    B = G[G.b_row].assign(sc=s[G.index[G.b_row]])
    mx = B.groupby(["trip", "ch", "ev"]).sc.max()
    X = E[~E.precool & ~E.censored & ~E.long].set_index(["trip", "ch", "ev"])
    thr = {}
    for kind in ("chilled", "frozen"):
        v = mx.reindex(X[X.kind == kind].index).dropna().to_numpy()
        thr[kind] = float(np.quantile(v, 1 - fa)) + 1e-12 if len(v) else np.inf
    return thr


def rule_B_scores(G):
    """강한 규칙 점수: 지금 범위 밖이면 경과 k, 아니면 0 → 문턱이 k 기준이 된다."""
    return np.where(G.out.to_numpy() & G.b_row.to_numpy(), G.k.to_numpy(float), 0.0)
