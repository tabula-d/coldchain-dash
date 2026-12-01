"""손실률 예측(2단계의 예측 부분): 두 시점에서 '손실이 날지, 얼마나'를 미리 맞힌다.
python -m coldeye.real.lossrisk <csv> [--out out/real_lossrisk] [--item 조리식품]

정답은 실제 클레임이 아니라 온도 기록으로 계산한 손실(coldeye.real.loss, 기본 시나리오)이다. 그래서 이 모듈이 하는 일은
'온도 기반 손실 추정치를 그 시점에 미리 맞히는 것'이다. 앞으로의 온도는 모르므로 예측 문제다.

시점 A — 출발 30분 뒤(채널 운행 단위)
  입력: 첫 기록부터 30분 동안의 기록만. 정답: 그 채널 운행이 끝났을 때의 손실 등급(없음·부분·전손)과 손실률.
  정답의 화물 종류는 해석 B(운영 온도대 불일치 채널은 실제 온도대, real_loss.cargo_kind 'band').
시점 B — 이탈 시작 10분 뒤(이탈 사건 단위)
  대상: 10분 넘게 이어진 이탈('가끔 이탈'·'불안정' 채널. 설정 문제 채널은 설정 확인 알림이 맡는다).
  입력: 그 순간까지의 기록만. 정답: 이탈 시작 직전 대비 '이탈 종료 + 60분' 시점에 손실 등급이 나빠졌는가, 얼마나.
비교 기준(같은 손실 판정식을 쓰는 단순 계산)
  지금 멈추면: 그 시점까지 쌓인 노출만으로 판정
  지금 온도 유지: 지금 공기온도가 시점 A는 60분, 시점 B는 학습 데이터의 '남은 이탈 시간' 중앙값만큼 이어진 뒤 설정 기준으로
                 돌아간다고 보고 판정(지금 엔진의 2차 통지 손실 추정과 같은 방식)
누수 방지: '운행시간(초)'은 운행이 끝나야 아는 값이라 쓰지 않는다. 운행 유형(상시 이탈 분류)은 운행 전체로 정한 값이라
           특징으로 쓰지 않고 결과를 나눠 보는 데만 쓴다.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.engine.model import pr_auc, roc_auc
from coldeye.loss.product import (TAU_MIN, excess_consumption, hours_above, initial_product_temp, loss_fraction, product_temp,
                      project_exposure, tphc_threshold)
from coldeye.real.data import channel_runs, episodes, read_raw, to_long
from coldeye.paths import raw_csv
from coldeye.real.loss import FREEZE_MARGIN_C, item_lower

DISC = 0.2                    # 기본 시나리오 부분 손실 할인율(config.loss_scenarios['기본'])
FROZEN_ITEM = "냉동식품"
SETTING_TYPES = ("mode_mismatch", "setpoint_high", "no_cooling", "too_cold")


def _valid(L):
    return L[~L.missing & ~L.sensor_err & ~L.implausible]


def _expo(kind, item, t, T, base):
    """가상 제품온도와 누적 노출(유통기한 초과 소모 dF, 기준+2℃ 초과 시간 h5, 제품온도 누적 최고·최저)."""
    tp = product_temp(t, T, TAU_MIN[kind], base)
    if kind == "chilled":
        dF = excess_consumption(t, tp, item, base); h5 = hours_above(t, tp, tphc_threshold(base))
    else:
        dF = np.zeros(len(t)); h5 = np.zeros(len(t))
    return tp, dF, h5, np.maximum.accumulate(tp), np.minimum.accumulate(tp)


def _frac(kind, item, dF, tpmax, tpmin, h5):
    """기본 시나리오 손실 비율(real_loss와 같은 판정 + 동결 손상 팀 가정)."""
    f, _ = loss_fraction(kind, dF, tpmax, h5, DISC)
    if kind == "chilled" and f < 1.0 and tpmin < item_lower(item) - FREEZE_MARGIN_C:
        f = max(f, DISC)
    return float(f)


def _grade(f):
    return 0 if f <= 0 else (2 if f >= 1 else 1)


def _slope(t, T):
    return float(np.polyfit(t, T, 1)[0]) if len(t) > 2 and np.ptp(t) > 0 else 0.0


def dataset_A(L, runs, labels, item_chilled="조리식품", window=30.0, min_recs=20):
    lab = labels[(labels.scenario == "기본") & labels.item.isin([item_chilled, FROZEN_ITEM])].set_index(["vid", "ch"])
    rinfo = runs.set_index(["vid", "ch"])
    rows = []
    for (vid, ch), g in _valid(L).groupby(["vid", "ch"], sort=False):
        if (vid, ch) not in lab.index:
            continue
        t = g.t_min.values; T = g["T"].values; t0 = t[0]
        w = t <= t0 + window
        if w.sum() < min_recs or t[-1] <= t0 + window:
            continue
        tw, Tw = t[w], T[w]
        lo, up, kind = g.lower.iat[0], g.upper.iat[0], g.kind.iat[0]
        item = item_chilled if kind == "chilled" else FROZEN_ITEM
        base = initial_product_temp(lo, up)
        tp, dF, h5, tpmax, tpmin = _expo(kind, item, tw, Tw, base)
        outw = (Tw > up) | (Tw < lo)
        inr = np.flatnonzero(~outw)
        last10 = tw >= tw[-1] - 10
        f_now = _frac(kind, item, dF[-1], tpmax[-1], tpmin[-1], h5[-1])
        pe = project_exposure(kind, item, tp[-1], Tw[-1], 60.0, TAU_MIN[kind], base)
        f_keep = _frac(kind, item, dF[-1] + pe["dF"], max(tpmax[-1], pe["tp_max"]), tpmin[-1], h5[-1] + pe["h_above5"])
        lr = lab.loc[(vid, ch)]; r = rinfo.loc[(vid, ch)]
        y = float(lr.frac)
        rows.append(dict(
            vid=vid, ch=ch, kind=kind, run_type=(r.chronic_type if r.cls == "chronic" else r.cls), label_item=lr["item"],
            is_frozen=float(kind == "frozen"), upper=up, lower=lo, T_last=Tw[-1], T_mean=Tw.mean(), T_min=Tw.min(),
            T_max=Tw.max(), T_sd=Tw.std(), slope30=_slope(tw, Tw), slope10=_slope(tw[last10], Tw[last10]),
            out_share=outw.mean(), starts=float(np.sum(np.diff(np.r_[0, outw.astype(int)]) == 1)),
            exceed_last=max(Tw[-1] - up, lo - Tw[-1]), margin_up=up - Tw[-1], margin_lo=Tw[-1] - lo,
            med_margin=up - np.median(Tw), started_out=float(Tw[0] > up), entered=float(len(inr) > 0),
            t_enter=(tw[inr[0]] - t0) if len(inr) else window + 1, tp=tp[-1],
            tp_margin=(tp[-1] + 10.0) if kind == "frozen" else tp[-1] - tphc_threshold(base), dF=dF[-1], h5=h5[-1],
            rise=Tw[-1] - Tw.min(), t0=t0, label_mismatch=float(g.label_mismatch.iat[0]),
            f_now=f_now, f_keep=f_keep, y=y, cls=_grade(y)))
    return pd.DataFrame(rows)


FEAT_A = ["is_frozen", "upper", "lower", "T_last", "T_mean", "T_min", "T_max", "T_sd", "slope30", "slope10", "out_share",
          "starts", "exceed_last", "margin_up", "margin_lo", "med_margin", "started_out", "entered", "t_enter", "tp",
          "tp_margin", "dF", "h5", "rise", "t0", "label_mismatch"]


def dataset_B(L, runs, cfg, item_chilled="조리식품", wait=10.0, keep_types=("episodic", "unstable")):
    ev = episodes(L, runs, cfg, keep_types=keep_types)
    V = _valid(L)
    groups = {k: g for k, g in V.groupby(["vid", "ch"], sort=False)}
    ons = {k: g.on.values for k, g in ev.groupby(["vid", "ch"])}
    typ = runs.assign(t=np.where(runs.cls == "chronic", runs.chronic_type, runs.cls)).set_index(["vid", "ch"]).t
    rows = []
    for (vid, ch), e in ev.groupby(["vid", "ch"], sort=False):
        g = groups.get((vid, ch))
        if g is None or len(g) < 2:            # 센서 의심(±50℃ 밖) 값만 남은 채널: 손실 계산 불가
            continue
        t = g.t_min.values; T = g["T"].values
        lo, up, kind = g.lower.iat[0], g.upper.iat[0], g.kind.iat[0]
        item = item_chilled if kind == "chilled" else FROZEN_ITEM
        base = initial_product_temp(lo, up)
        tp, dF, h5, tpmax, tpmin = _expo(kind, item, t, T, base)
        fr = lambda i: _frac(kind, item, dF[i], tpmax[i], tpmin[i], h5[i]) if i >= 0 else 0.0
        other = ons.get((vid, 3 - ch), np.array([]))
        prev_off, n_prev, prev_rec = None, 0, []
        for r in e.sort_values("on").itertuples():
            off = r.on + r.dur - 1.0
            if r.dur >= wait:
                tc = r.on + wait
                ic = np.searchsorted(t, tc, side="right") - 1
                ib = np.searchsorted(t, r.on, side="left") - 1
                ie = np.searchsorted(t, off + 60.0, side="right") - 1
                f_before, f_after, f_now = fr(ib), fr(ie), fr(ic)
                seg = (t >= r.on) & (t <= tc)
                exc = np.maximum(T[seg] - up, lo - T[seg])
                pre = (t >= r.on - 30) & (t < r.on)
                k5 = np.searchsorted(t, tc - 5)
                rows.append(dict(
                    vid=vid, ch=ch, kind=kind, on=r.on, dur=r.dur, run_type=typ.get((vid, ch), ""),
                    is_frozen=float(kind == "frozen"), low_side=float(r.side == "하한"), upper=up, lower=lo,
                    exceed_now=max(T[ic] - up, lo - T[ic]), peak10=r.peak10, dm10=float(np.clip(exc, 0, None).sum()),
                    slope5=(T[ic] - T[k5]) / max(t[ic] - t[k5], 1e-9), pre_margin30=float(np.mean(up - T[pre])) if pre.any() else np.nan,
                    pre_s5=r.pre_s5, since_last=(r.on - prev_off) if prev_off is not None else 999.0, n_prev=float(n_prev),
                    prev_rec=float(np.mean(prev_rec)) if prev_rec else np.nan, t_from_start=r.t_from_start,
                    tp=tp[ic], tp_margin=(tp[ic] + 10.0) if kind == "frozen" else tp[ic] - tphc_threshold(base),
                    dF=dF[ic], h5=h5[ic], tpmax=tpmax[ic], rise=T[ic] - T[:ic + 1].min(),
                    inrange_before=float(np.mean((T[:max(ib, 0) + 1] >= lo) & (T[:max(ib, 0) + 1] <= up))),
                    dual=float(np.any(np.abs(other - r.on) <= 3.0)) if len(other) else 0.0,
                    f_before=f_before, f_now=f_now, T_now=T[ic], tp_now=tp[ic], dF_now=dF[ic], h5_now=h5[ic],
                    tpmax_now=tpmax[ic], tpmin_now=tpmin[ic], base=base, item=item,
                    y=max(f_after - f_before, 0.0), cls=(0 if f_after <= f_before else (2 if f_after >= 1 else 1))))
            prev_off, n_prev = off, n_prev + 1
            if np.isfinite(r.rec_rate):
                prev_rec.append(r.rec_rate)
    return pd.DataFrame(rows)


FEAT_B = ["is_frozen", "low_side", "upper", "lower", "exceed_now", "peak10", "dm10", "slope5", "pre_margin30", "pre_s5",
          "since_last", "n_prev", "prev_rec", "t_from_start", "tp", "tp_margin", "dF", "h5", "tpmax", "rise",
          "inrange_before", "dual", "f_before"]


def keep_baseline_B(D, remain):
    """지금 온도 유지: 지금 공기온도가 remain분 더 이어진 뒤 기준으로 돌아간다고 보고 판정한 손실 증가."""
    out = np.zeros(len(D))
    for i, r in enumerate(D.itertuples()):
        pe = project_exposure(r.kind, r.item, r.tp_now, r.T_now, remain, TAU_MIN[r.kind], r.base)
        f = _frac(r.kind, r.item, r.dF_now + pe["dF"], max(r.tpmax_now, pe["tp_max"]), r.tpmin_now, r.h5_now + pe["h_above5"])
        out[i] = max(f - r.f_before, 0.0)
    return out


def split(vids, how="order", seed=0, fr=(0.6, 0.2)):
    u = np.unique(vids) if how == "order" else np.random.default_rng(seed).permutation(np.unique(vids))
    a, b = int(len(u) * fr[0]), int(len(u) * (fr[0] + fr[1]))
    return set(u[:a]), set(u[a:b]), set(u[b:])


def _fit_predict(Xtr, ytr, Xte):
    """등급(없음·부분·전손) 분류 → 손실 날 확률과 기대 손실률(부분 = 할인율, 전손 = 1)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=0).fit(Xtr, ytr)
    P = m.predict_proba(Xte); cl = list(m.classes_)
    p1 = P[:, cl.index(1)] if 1 in cl else 0.0
    p2 = P[:, cl.index(2)] if 2 in cl else 0.0
    return p1 + p2, p1 * DISC + p2 * 1.0, p2


def metrics(y_rate, y_cls, score_any, rate_pred, name):
    yb = (np.asarray(y_cls) > 0).astype(int)
    n, pos = len(yb), int(yb.sum())
    o = np.argsort(-np.asarray(score_any, float))
    top = lambda q: float(yb[o[:max(1, int(round(n * q)))]].sum() / max(pos, 1))
    return dict(방식=name, 대상=n, 손실발생=pos, 기저율=round(pos / max(n, 1), 4),
                ROC_AUC=round(roc_auc(yb, score_any), 3) if 0 < pos < n else np.nan,
                PR_AUC=round(pr_auc(yb, score_any), 3) if pos else np.nan,
                상위5퍼센트_포착=round(top(0.05), 3), 상위10퍼센트_포착=round(top(0.10), 3),
                손실률_평균절대오차_pp=round(float(np.mean(np.abs(np.asarray(rate_pred) - np.asarray(y_rate)))) * 100, 3),
                예측합_대_실제합=round(float(np.sum(rate_pred) / max(np.sum(y_rate), 1e-9)), 2))


def evaluate(D, feats, how="order", seed=0, subsets=None, extra_baselines=None):
    tr, va, te = split(D.vid.values, how, seed)
    Dtr = D[D.vid.isin(tr | va)]; Dte = D[D.vid.isin(te)].copy()
    anyp, ratep, totp = _fit_predict(Dtr[feats].values, Dtr.cls.values, Dte[feats].values)
    Dte["p_any"], Dte["p_rate"], Dte["p_total"] = anyp, ratep, totp
    bl = {"비교: 지금 멈추면": Dte.f_now.values - (Dte.f_before.values if "f_before" in Dte else 0)}
    if "f_keep" in Dte:
        bl["비교: 지금 온도 유지(60분)"] = Dte.f_keep.values
    if extra_baselines:
        for k, fn in extra_baselines.items():
            bl[k] = fn(Dtr, Dte)
    rows = []
    for sname, mask in (subsets or {"전체": np.ones(len(Dte), bool)}).items():
        m = mask(Dte) if callable(mask) else mask
        sub = Dte[m]
        if not len(sub):
            continue
        rows.append(dict(metrics(sub.y, sub.cls, sub.p_any, sub.p_rate, "모델"), 나눔=f"{how}{'' if how == 'order' else seed}", 부분=sname))
        for k, v in bl.items():
            vv = np.clip(np.asarray(v)[m], 0, None)
            rows.append(dict(metrics(sub.y, sub.cls, vv, vv, k), 나눔=f"{how}{'' if how == 'order' else seed}", 부분=sname))
    return pd.DataFrame(rows), Dte


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="out/real_lossrisk")
    ap.add_argument("--item", default="조리식품"); ap.add_argument("--labels", default="out/real_loss/run_losses_band.csv")
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    cfg = Config(act_def="v3")
    L = to_long(read_raw(a.csv)); runs = channel_runs(L, cfg)
    labels = pd.read_csv(a.labels)
    A = dataset_A(L, runs, labels, a.item); A.to_csv(os.path.join(a.out, f"A_{a.item}.csv"), index=False, encoding="utf-8-sig")
    B = dataset_B(L, runs, cfg, a.item); B.to_csv(os.path.join(a.out, f"B_{a.item}.csv"), index=False, encoding="utf-8-sig")
    subA = {"전체": lambda d: np.ones(len(d), bool),
            "설정 문제 아닌 채널": lambda d: ~d.run_type.isin(SETTING_TYPES),
            "가끔 이탈 채널": lambda d: d.run_type == "episodic",
            "설정 문제 채널": lambda d: d.run_type.isin(SETTING_TYPES)}
    subB = {"전체": lambda d: np.ones(len(d), bool), "가끔 이탈 채널": lambda d: d.run_type == "episodic",
            "불안정 채널": lambda d: d.run_type == "unstable"}

    def keepB(Dtr, Dte):
        remain = float(np.median(Dtr.dur.values - 10.0))
        return keep_baseline_B(Dte, remain)
    RA, RB, preds = [], [], {}
    for how, seed in (("order", 0), ("random", 0), ("random", 1), ("random", 2)):
        ra, pa = evaluate(A, FEAT_A, how, seed, subA); RA.append(ra)
        rb, pb = evaluate(B, FEAT_B, how, seed, subB, {"비교: 지금 온도 유지(남은 이탈 중앙값)": keepB}); RB.append(rb)
        if how == "order":
            pa.to_csv(os.path.join(a.out, f"A_pred_order_{a.item}.csv"), index=False, encoding="utf-8-sig")
            pb.to_csv(os.path.join(a.out, f"B_pred_order_{a.item}.csv"), index=False, encoding="utf-8-sig")
    RA, RB = pd.concat(RA), pd.concat(RB)
    RA.to_csv(os.path.join(a.out, f"A_eval_{a.item}.csv"), index=False, encoding="utf-8-sig")
    RB.to_csv(os.path.join(a.out, f"B_eval_{a.item}.csv"), index=False, encoding="utf-8-sig")
    info = dict(A_대상=len(A), A_손실=int((A.cls > 0).sum()), A_전손=int((A.cls == 2).sum()),
                B_대상=len(B), B_손실악화=int((B.cls > 0).sum()), B_전손으로=int((B.cls == 2).sum()), item=a.item)
    with open(os.path.join(a.out, f"summary_{a.item}.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n\n[시점 A: 출발 30분 뒤]\n" + RA.to_string(index=False) +
                "\n\n[시점 B: 이탈 시작 10분 뒤]\n" + RB.to_string(index=False))
    print(info)


if __name__ == "__main__":
    main()


# ---------------- 특징 중요도(뒤섞기 중요도) ----------------
LABEL_A = {"is_frozen": "냉동 칸 여부", "upper": "허용 상한", "lower": "허용 하한", "T_last": "30분 시점 온도",
           "T_mean": "30분 평균 온도", "T_min": "30분 최저 온도", "T_max": "30분 최고 온도", "T_sd": "온도 흔들림",
           "slope30": "30분 기울기", "slope10": "최근 10분 기울기", "out_share": "범위 밖 기록 비율",
           "starts": "이탈 시작 횟수", "exceed_last": "지금 범위 초과폭", "margin_up": "상한까지 여유",
           "margin_lo": "하한까지 여유", "med_margin": "평소 온도의 상한 여유", "started_out": "상한 밖에서 출발",
           "entered": "범위에 들어왔나", "t_enter": "범위 진입까지 시간", "tp": "가상 제품온도",
           "tp_margin": "제품온도의 손실 기준 여유", "dF": "유통기한 초과 소모", "h5": "고온 누적 시간",
           "rise": "30분 최저점 대비 상승", "t0": "기록 시작 지연", "label_mismatch": "라벨-범위 불일치"}
LABEL_B = {"is_frozen": "냉동 칸 여부", "low_side": "하한 쪽 이탈", "upper": "허용 상한", "lower": "허용 하한",
           "exceed_now": "지금 범위 초과폭", "peak10": "처음 10분 최대 초과폭", "dm10": "처음 10분 누적 초과",
           "slope5": "최근 5분 기울기", "pre_margin30": "시작 전 30분 평균 여유", "pre_s5": "시작 직전 5분 기울기",
           "since_last": "직전 이탈 후 경과", "n_prev": "앞선 이탈 횟수", "prev_rec": "앞선 이탈 회복 속도",
           "t_from_start": "출발 후 경과", "tp": "가상 제품온도", "tp_margin": "제품온도의 손실 기준 여유",
           "dF": "유통기한 누적 소모", "h5": "고온 누적 시간", "tpmax": "지금까지 제품온도 최고",
           "rise": "운행 최저점 대비 상승", "inrange_before": "이탈 전 범위 안 비율", "dual": "다른 칸 동시 이탈",
           "f_before": "이탈 전 손실 등급"}


def permutation_auc(D, feats, how="order", seed=0, repeats=20):
    """뒤섞기 중요도: 평가 데이터에서 한 입력의 순서만 섞었을 때 손실 여부 정확도(AUC)가 얼마나 떨어지나."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr, va, te = split(D.vid.values, how, seed)
    Dtr = D[D.vid.isin(tr | va)]; Dte = D[D.vid.isin(te)]
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                       random_state=0).fit(Dtr[feats].values, Dtr.cls.values)
    cl = list(m.classes_)
    def p_any(X):
        P = m.predict_proba(X)
        return sum(P[:, cl.index(k)] for k in (1, 2) if k in cl)
    X = Dte[feats].values.copy(); y = (Dte.cls.values > 0).astype(int)
    base = roc_auc(y, p_any(X))
    rng = np.random.default_rng(seed)
    rows = []
    for j, f in enumerate(feats):
        drops = []
        for _ in range(repeats):
            Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc(y, p_any(Xp)))
        rows.append(dict(feature=f, drop=float(np.mean(drops)), sd=float(np.std(drops))))
    return base, pd.DataFrame(rows).sort_values("drop", ascending=False)


def plot_importance(panels, path, top=10, note=""):
    """panels: [(제목, 기준 AUC, DataFrame(label, drop, sd))] → 2×2 막대 그림. 값 = 섞었을 때 AUC 하락."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in have] + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, INK, INK2, GRID, SURF = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    nrows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(13, 4.6 * nrows), facecolor=SURF, squeeze=False)
    for ax, (title, base, R) in zip(axes.ravel(), panels):
        R = R.dropna(subset=["drop"]).sort_values("drop", ascending=False).head(top).iloc[::-1]
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        y = np.arange(len(R))
        ax.barh(y, R["drop"].clip(lower=0), color=BLUE, height=0.62, edgecolor=SURF, linewidth=1.5)
        ax.errorbar(R["drop"].clip(lower=0), y, xerr=R["sd"], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
        for yi, v, e in zip(y, R["drop"], R["sd"].fillna(0)):
            ax.text(max(v, 0) + e + R["drop"].max() * 0.03, yi, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y); ax.set_yticklabels(R["label"], fontsize=9, color=INK)
        ax.tick_params(axis="x", colors=INK2, labelsize=8.5)
        ax.set_xlim(0, (R["drop"] + R["sd"].fillna(0)).max() * 1.22)
        ax.set_title(f"{title}\n기준 정확도(AUC) {base:.2f}", fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("이 입력을 뒤섞었을 때 정확도(AUC) 하락", fontsize=8.8, color=INK2)
    fig.suptitle("각 모델이 무엇을 보고 판단하나 — 뒤섞기 중요도(상위 10개)", fontsize=12.5, color=INK, x=0.01, ha="left")
    if note:
        fig.text(0.01, 0.005, note, fontsize=8.5, color=INK2, ha="left", va="bottom")
    bottom = 0.05 if nrows > 1 else 0.10
    fig.tight_layout(rect=(0, bottom, 1, 0.93 if nrows == 1 else 0.96)); fig.savefig(path, dpi=150, facecolor=SURF); plt.close(fig)
