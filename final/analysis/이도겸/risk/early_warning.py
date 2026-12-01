"""이탈 조기 경보 — 실데이터 평가 구간으로 채점 (2026-11-28). 과제 아웃풋 2 '손실 위험 예측 모델'·4 '사전 경보'.

정답(분 단위, synth/labels.py와 같은 정의, 기록값 기준): 지금 범위 안인 분에서 앞으로 H분 안에 이탈이 시작되는가.
  y30   : 30분 안 어떤 이탈이든
  y30_5 : 30분 안에 5분 이상 이어지는 이탈(1분짜리 튐 제외) — 대응할 만한 이탈
특징(지금까지의 기록만, 인과적): 지금 온도·상한까지 여유·하한까지 여유, 5·10·30분 기울기, 15분 흔들림(톱니), 10분 최대 상승,
  운행 경과, 지난 이탈 횟수·마지막 이탈 뒤 지난 분, 지금까지 범위 밖 비율, 칸 종류. (도착 예정·상황 정보는 실데이터에 없어 쓰지 않는다)
학습: ① 가상데이터(v2.7 real-rate 학습 배경)만 ② 실데이터 학습 구간만 ③ 둘 다. 조정: 실데이터 검증 구간. 보고: 실데이터 평가 구간.
비교 규칙: 여유만(상한까지 여유가 작을수록 위험), 기울기 외삽(10분 기울기로 30분 뒤 온도가 상한을 넘으면 — REP IP AG 특허의 경로 예측 단순형).
채점: PR-AUC·ROC-AUC(분 단위), 그리고 경보 운영 지표 — 시간당 경보 1회 수준 문턱에서 이탈 포착률(이탈 시작 전 30분 안에 경보가 있었나)·
  평균 앞선 시간·경보 정밀도. 재알림은 10분 안에 다시 내지 않는다(위밋 재알림 주기 기본 10분).
실행: SYNTH_WORK=<작업 폴더> python -m 이도겸.risk.early_warning
"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from 이도겸.synth.labels import from_real, minute_labels

FEATS = ["T", "m_up", "m_lo", "s5", "s10", "s30", "sd15", "rise10", "elapsed", "n_exc", "since_exc", "out_frac", "frozen"]
FEATS_P = FEATS + ["Ts_est", "m_prod"]          # 손실 기반 경보: 지금까지의 공기 기록으로 계산한 상자 겉면 추정값(실시간 계산 가능)
# 손실 기반 정답의 대표 상자(근거: loss/evidence_model.py): 냉장 = 적색육 바깥 상자 겉면 τ 90분, 한계 10℃(식품공전 냉장 상한)
#  냉동 = 냉동식품 바깥 상자 겉면 τ 150분, 한계 −15℃(EU 89/108 운송). 시작 제품 온도 냉장 3℃·냉동 −18℃
PROD = {"chilled": (90.0, 10.0, 3.0), "frozen": (150.0, -15.0, -18.0)}


def features(D):
    """분 단위 정답 표(trip, ch, kind, t_min, T, lower, upper, out_now, min_to_next_out) → 특징 + 정답."""
    out = []
    for (tr, ch), g in D.groupby(["trip", "ch"], sort=False):
        g = g.sort_values("t_min")
        T = g["T"].ffill(limit=15).to_numpy(float)        # 점검: 직선 보간은 빈칸 뒤 '미래 값'을 써서 누출 → 직전 값으로만(인과적)
        s = pd.Series(T)
        f = pd.DataFrame(index=g.index)
        f["T"] = T; f["m_up"] = g.upper.to_numpy() - T; f["m_lo"] = T - g.lower.to_numpy()
        for w in (5, 10, 30):
            f[f"s{w}"] = (s - s.shift(w)).to_numpy() / w
        f["sd15"] = s.diff().rolling(15, min_periods=5).std().to_numpy()
        f["rise10"] = (s - s.rolling(10, min_periods=3).min()).to_numpy()
        f["elapsed"] = g.t_min.to_numpy() - g.t_min.min()
        o = g.out_now.to_numpy(bool)
        start = o & ~np.r_[False, o[:-1]]
        f["n_exc"] = np.cumsum(start)
        last_end = pd.Series(np.where(~o & np.r_[False, o[:-1]], g.t_min.to_numpy(), np.nan)).ffill().to_numpy()
        f["since_exc"] = np.where(np.isfinite(last_end), g.t_min.to_numpy() - last_end, 999.0)
        f["out_frac"] = np.cumsum(o) / np.arange(1, len(o) + 1)
        f["frozen"] = float(g.kind.iat[0] == "frozen")
        # 정답: 30분 안 이탈 시작 / 30분 안 5분 이상 이어지는 이탈 시작
        t = g.t_min.to_numpy(); inr = np.isfinite(g["T"].to_numpy()) & ~o
        st_t = t[start]
        run_len = np.zeros(len(st_t))
        for j, k in enumerate(np.flatnonzero(start)):
            e = k
            while e + 1 < len(o) and o[e + 1]:
                e += 1
            run_len[j] = t[e] - t[k] + 1
        def nxt_within(mask_st):
            tt = st_t[mask_st]
            if not len(tt):
                return np.zeros(len(t), bool)
            jj = np.searchsorted(tt, t, side="right")
            ok = jj < len(tt)
            d = np.full(len(t), np.inf); d[ok] = tt[jj[ok]] - t[ok]
            return d <= 30
        f["y30"] = np.where(inr, nxt_within(np.ones(len(st_t), bool)), np.nan)
        f["y30_5"] = np.where(inr, nxt_within(run_len >= 5), np.nan)
        f["trip"] = tr; f["ch"] = ch; f["t_min"] = t
        f["start"] = start
        # 대응할 만한 이탈 시작: 5분 이상 이어짐 / 새 이탈 = 그 직전 30분(운행 시작 30분 안이면 시작부터) 동안 범위 안
        s5 = np.zeros(len(t), bool); s5[np.flatnonzero(start)[run_len >= 5]] = True
        prev_out_t = pd.Series(np.where(o, t, np.nan)).shift(1).ffill().to_numpy()
        fresh = start & ((~np.isfinite(prev_out_t)) & (t - t[0] >= 30) | (np.isfinite(prev_out_t) & (t - prev_out_t >= 30)))
        f["start5"] = s5; f["start_fresh5"] = s5 & fresh
        # 손실 기반: 상자 겉면이 한계를 넘기 시작하는가(30분 안)
        tau, lim, T0 = PROD[g.kind.iat[0]]
        a = 1 - np.exp(-1.0 / tau); x = T0; Ts = np.empty(len(T))
        for k in range(len(T)):
            Ts[k] = x
            if np.isfinite(T[k]):
                x += (T[k] - x) * a
        pout = Ts > lim
        pstart = pout & ~np.r_[False, pout[:-1]]
        f["Ts_est"] = Ts; f["m_prod"] = lim - Ts
        pst = t[pstart]
        jj = np.searchsorted(pst, t, side="right"); okp = jj < len(pst)
        dp = np.full(len(t), np.inf); dp[okp] = pst[jj[okp]] - t[okp]
        f["y_prod30"] = np.where(~pout, (dp <= 30).astype(float), np.nan)
        f["start_prod"] = pstart
        # 2단계 경보용 '안정 칸' 표시: 최근 60분 범위 밖 기록 5분 이하이고 이탈 시작 1번 이하
        oo = pd.Series(o.astype(float)); ss = pd.Series(start.astype(float))
        f["stable"] = ((oo.rolling(60, min_periods=1).sum() <= 5) & (ss.rolling(60, min_periods=1).sum() <= 1)).to_numpy()
        out.append(f)
    return pd.concat(out, ignore_index=True)


def synth_minutes(d):
    from 이도겸.synth import realism as rz
    X = rz.read(os.path.join(d, "synthetic_trips.csv"))
    parts = []
    for c in ("1", "2"):
        x = X[["trip", "el", "u" + c, "t" + c, "lo" + c, "hi" + c]].copy()
        x.columns = ["trip", "el", "usage", "T", "lower", "upper"]; x["ch"] = int(c)
        parts.append(x[x.usage.isin(list(rz.KIND))])
    L = pd.concat(parts); L["kind"] = L.usage.map(rz.KIND); L["t_min"] = L.el / 60.0
    return minute_labels(L)


def alert_metrics(F, score, thr, rearm=10.0, start_col="start"):
    """경보 운영 지표: 문턱 이상이면 경보, 같은 칸에서 10분 안 재경보 없음. 이탈 시작마다 직전 30분 안 경보가 있었나."""
    F = F.assign(sc=score)
    n_alert, caught, lead, tp_alert, n_start = 0, 0, [], 0, 0
    for _, g in F.groupby(["trip", "ch"], sort=False):
        t = g.t_min.to_numpy(); s = g.sc.to_numpy(); valid = np.isfinite(s)
        al = []; last = -1e9
        for k in np.flatnonzero(valid & (s >= thr)):
            if t[k] - last >= rearm:
                al.append(t[k]); last = t[k]
        al = np.array(al); n_alert += len(al)
        st = t[g[start_col].to_numpy(bool)]
        n_start += len(st)
        for x in st:
            m = (al < x) & (al >= x - 30)
            if m.any():
                caught += 1; lead.append(x - al[m].min())
        for a in al:
            if ((st > a) & (st <= a + 30)).any():
                tp_alert += 1
    hours = F.groupby(["trip", "ch"]).t_min.agg(lambda x: x.max() - x.min()).sum() / 60
    return dict(시간당_경보=n_alert / hours, 이탈_포착률=caught / max(n_start, 1), 앞선시간_중앙분=float(np.median(lead)) if lead else np.nan,
                경보_정밀도=tp_alert / max(n_alert, 1))


def find_threshold(F, score, target_rate, lo_q=0.5, hi_q=0.9995, it=12):
    """시간당 경보가 target_rate에 가장 가까운 문턱(분위 이분 탐색). 문턱이 높을수록 경보가 준다."""
    s = score.to_numpy(float); s = s[np.isfinite(s)]
    a, b = lo_q, hi_q
    best = (np.inf, np.nanquantile(s, (a + b) / 2))
    for _ in range(it):
        q = (a + b) / 2; thr = np.nanquantile(s, q)
        r = alert_metrics(F, score, thr)["시간당_경보"]
        if abs(r - target_rate) < best[0]:
            best = (abs(r - target_rate), thr)
        if r > target_rate:
            a = q
        else:
            b = q
    return best[1]


def main():
    from 이도겸.sealguard import require_open; require_open("risk/early_warning.py")   # 사전 등록 변경 25
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    S = os.environ.get("SYNTH_WORK", ".")
    OUT = os.path.join("이도겸", "data", "risk")
    raw, L, R = pickle.load(open(os.path.join(S, "out", "real_raw_L_runs.pkl"), "rb"))
    ids = np.sort(L.vid.unique()); n = len(ids)
    part = {"학습": ids[: int(n * .6)], "검증": ids[int(n * .6): int(n * .8)], "평가": ids[int(n * .8):]}
    F = {k: features(from_real(L[L.vid.isin(v) & ~L.missing.astype(bool)])) for k, v in part.items()}
    Fs = features(synth_minutes(os.path.join(S, "out", "v27_splits", "train", "real-rate")))
    print("분 수: 실 학습", len(F["학습"]), "실 검증", len(F["검증"]), "실 평가", len(F["평가"]), "가상", len(Fs), flush=True)
    rows, alerts = [], []
    for target in ("y30", "y30_5"):
        tr_sets = {"① 가상데이터만": Fs, "② 실데이터 학습 구간": F["학습"], "③ 가상+실데이터": pd.concat([Fs, F["학습"]])}
        ev, va = F["평가"], F["검증"]
        evm, vam = ev[target].notna(), va[target].notna()
        y = ev.loc[evm, target].to_numpy()
        scores = {"규칙: 여유만": -ev["m_up"].where(ev.frozen == 0, ev["m_up"] / 2),
                  "규칙: 기울기 외삽(30분 뒤 상한)": (ev["T"] + 30 * ev["s10"].clip(lower=0)) - (ev["T"] + ev["m_up"])}
        for name, Tr in tr_sets.items():
            m = Tr[target].notna()
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0)
            clf.fit(Tr.loc[m, FEATS], Tr.loc[m, target])
            scores[name] = pd.Series(np.nan, index=ev.index); scores[name][evm] = clf.predict_proba(ev.loc[evm, FEATS])[:, 1]
            # 경보 문턱: 검증 구간에서 시간당 경보 1회가 되는 문턱(조정은 검증, 보고는 평가)
            sv = pd.Series(np.nan, index=va.index); sv[vam] = clf.predict_proba(va.loc[vam, FEATS])[:, 1]
            scores[name + "|val"] = sv
        for name, sc in scores.items():
            if name.endswith("|val"):
                continue
            s = sc[evm].to_numpy(float)
            s = np.where(np.isfinite(s), s, np.nanmin(s))          # 규칙 점수의 앞 몇 분(기울기 계산 전)은 가장 낮은 위험으로
            sc = pd.Series(np.nan, index=ev.index); sc[evm] = s
            rows.append(dict(정답=target, 방법=name, PR_AUC=average_precision_score(y, s), ROC_AUC=roc_auc_score(y, s), 양성비율=y.mean()))
            print(rows[-1], flush=True)
            # 경보 운영 지표(모델은 검증 구간에서 정한 문턱, 규칙은 평가 점수 분위로 같은 경보량)
            sval = scores.get(name + "|val")
            for target_rate in (0.5, 1.0, 2.0):
                # 경보는 범위 안인 분에서만 낼 수 있다(점수 = 빈 값이면 경보 없음). 이탈 시작(범위 밖 분)을 세려면 전체 분으로 평가
                if sval is not None:
                    best = find_threshold(va, sval, target_rate)
                else:
                    best = find_threshold(ev, sc, target_rate)
                for sc_name, col in (("모든 이탈", "start"), ("5분 이상 이탈", "start5"), ("새로 시작한 5분 이상 이탈", "start_fresh5")):
                    if target == "y30_5" and col == "start":
                        continue
                    am = alert_metrics(ev, sc, best, start_col=col)
                    alerts.append(dict(정답=target, 방법=name, 목표_시간당경보=target_rate, 채점_이탈=sc_name, 이탈수=int(ev[col].sum()), **am))
    # ── 손실 기반 경보(상자 겉면이 30분 안에 법정 한계를 넘는가) ──
    ev, va = F["평가"], F["검증"]
    tgt = "y_prod30"; evm, vam = ev[tgt].notna(), va[tgt].notna(); y = ev.loc[evm, tgt].to_numpy()
    psc = {"규칙: 상자 겉면 여유만": -ev["m_prod"]}
    for name, Tr in {"① 가상데이터만": Fs, "② 실데이터 학습 구간": F["학습"]}.items():
        m = Tr[tgt].notna()
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(Tr.loc[m, FEATS_P], Tr.loc[m, tgt])
        e = pd.Series(np.nan, index=ev.index); e[evm] = clf.predict_proba(ev.loc[evm, FEATS_P])[:, 1]
        v = pd.Series(np.nan, index=va.index); v[vam] = clf.predict_proba(va.loc[vam, FEATS_P])[:, 1]
        psc[name] = e; psc[name + "|val"] = v
    for name, sc in psc.items():
        if name.endswith("|val"):
            continue
        s_ = sc[evm].to_numpy(float); s_ = np.where(np.isfinite(s_), s_, np.nanmin(s_))
        rows.append(dict(정답=tgt, 방법=name, PR_AUC=average_precision_score(y, s_), ROC_AUC=roc_auc_score(y, s_), 양성비율=y.mean()))
        sval = psc.get(name + "|val")
        best = find_threshold(va, sval, 1.0) if sval is not None else find_threshold(ev, sc, 1.0)
        am = alert_metrics(ev, sc, best, start_col="start_prod")
        alerts.append(dict(정답=tgt, 방법=name, 목표_시간당경보=1.0, 채점_이탈="상자 겉면 한계 초과 시작", 이탈수=int(ev["start_prod"].sum()), **am))
        print(rows[-1], alerts[-1], flush=True)
    # ── 2단계 경보: 안정 칸에서만 조기 경보(상시로 한계 근처인 칸은 관리자 알림으로) ──
    for tgt in ("y30_5",):
        Tr = F["학습"]; m = Tr[tgt].notna()
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=0).fit(Tr.loc[m, FEATS], Tr.loc[m, tgt])
        e = pd.Series(np.nan, index=ev.index); e[ev[tgt].notna()] = clf.predict_proba(ev.loc[ev[tgt].notna(), FEATS])[:, 1]
        v = pd.Series(np.nan, index=va.index); v[va[tgt].notna()] = clf.predict_proba(va.loc[va[tgt].notna(), FEATS])[:, 1]
        for mode in ("한 단계(모든 칸)", "두 단계(안정 칸만)"):
            ee, vv = (e, v) if mode.startswith("한") else (e.where(ev.stable), v.where(va.stable))
            for rate in (0.5, 1.0):
                best = find_threshold(va, vv, rate)
                for sc_name, col in (("5분 이상 이탈", "start5"), ("새로 시작한 5분 이상 이탈", "start_fresh5")):
                    am = alert_metrics(ev, ee, best, start_col=col)
                    alerts.append(dict(정답=tgt, 방법="② 실데이터 학습 — " + mode, 목표_시간당경보=rate, 채점_이탈=sc_name, 이탈수=int(ev[col].sum()), **am))
                    print(alerts[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "조기경보_성능_평가구간.csv"), index=False, encoding="utf-8-sig")
    A = pd.DataFrame(alerts).round(3); A.to_csv(os.path.join(OUT, "조기경보_운영지표_평가구간.csv"), index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(A.to_string(index=False))


if __name__ == "__main__":
    main()
