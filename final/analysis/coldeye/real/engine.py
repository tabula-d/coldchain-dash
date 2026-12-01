"""실데이터로 엔진을 학습하고 현행 규칙과 비교한다(재현 비교, replay).

python -m coldeye.real.engine <csv> [--out out/real_engine] [--model auto|gb|lr] [--frac 1.0] [--split order|random]
                                     [--feats v1|v2] [--excl none|team|refined] [--drop-precool]

- 운행 단위로 학습 60% · 검증 20% ·평가 20%로 나눈다(같은 운행이 학습과 평가에 섞이지 않게).
  기본은 운행번호 순서(앞 60% 학습 → 마지막 20% 평가, 팀 전처리 EDA와 같음). 무작위 나눔 반복은 안정성 확인용.
- 학습·검증에서는 팀 전처리가 '짧은 운행'·'설정 불일치 의심'으로 표시한 채널 운행을 뺀다(real.train_exclude, --excl).
  평가에는 모든 채널 운행을 넣는다(실제로 경보가 나가는 대상이므로). --excl none이면 학습에도 다 넣는다(예전 방식),
  refined면 안정적인 설정 문제만 뺀다. --drop-precool이면 출발 예냉 구간 기록을 학습 행에서 뺀다.
- 정답은 같은 데이터의 '그 뒤'로 만든다(자기지도): 이탈 시작 정답 y(10분 안 이탈), 중대 사건 정답(act_def v3, 온도만).
- 실데이터 조건: GPS 없음(cfg.gps=False), 1분 기록(cfg.confirm_min=2분 = 1분 기록 3개), 외기·날짜 없음.
- 우리 엔진에서는 센서 이상·결측·물리적으로 의심스러운 값(±50℃ 밖)을 기록이 안 들어온 것으로 본다.
  현행 규칙 재현에는 회사 정의를 그대로 쓴다(지금 실제로 알림이 나가는 값, docs/실데이터_정합성 A3).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import Config
from coldeye.core.evaluate import current_rule, events, summarize
from coldeye.core.features import compute
from coldeye.engine.monitor import run
from coldeye.engine.pipeline import train_on_sim
from coldeye.loss.product import TAU_MIN, excess_consumption, initial_product_temp, product_temp
from coldeye.real.data import channel_runs, read_raw, to_long, train_exclude
from coldeye.paths import raw_csv

SETTING_TYPES = ("mode_mismatch", "setpoint_high", "no_cooling", "too_cold")


def real_config(**kw):
    base = dict(act_def="v3", gps=False, confirm_min=2.0, precool_min={"chilled": 30.0, "frozen": 50.0},
                chatter_c={"chilled": 0.5, "frozen": 1.0}, precool_driver="report")
    base.update(kw)
    return Config(**base)


def prepare(L):
    """real.to_long 결과에 엔진이 쓰는 열을 붙인다. 정차·속도·외기·위치는 없으므로 비우거나 '모름'으로 둔다."""
    d = L.copy()
    bad = d.missing | d.sensor_err | d.implausible
    d["T"] = np.where(bad, np.nan, d["T"])
    d["arrival_min"] = np.where(bad, np.nan, d.t_min)
    d["out"] = d.out & ~bad
    d["step"] = np.round(d.t_min * 60).astype(int)                 # 같은 행의 두 채널을 잇는 열(채널 간 편차)
    d["stopped"] = False; d["speed"] = np.nan; d["Ta"] = np.nan; d["Ta_day"] = np.nan
    d["lat"] = np.nan; d["lon"] = np.nan; d["dist_km"] = 0.0; d["status"] = "운행중"; d["cause"] = ""
    d["product"] = np.where(d.kind == "frozen", "냉동", "냉장 일반")
    d["item"] = np.where(d.kind == "frozen", "냉동식품", "조리식품")    # 품목 미지정: monitor와 같은 기본값
    # 가상 제품온도 추정(관측 온도로, 평가용 '제품 노출' 판정): 유효 기록으로 계산하고 빈 칸은 앞 값으로 채운다
    d["Tp_est"] = np.nan; d["dF_est"] = np.nan
    v = d[d.arrival_min.notna()]
    for (vid, ch), g in v.groupby(["vid", "ch"], sort=False):
        kind = g.kind.iat[0]; base = initial_product_temp(g.lower.iat[0], g.upper.iat[0])
        tp = product_temp(g.t_min.values, g["T"].values, TAU_MIN[kind], base)
        d.loc[g.index, "Tp_est"] = tp
        d.loc[g.index, "dF_est"] = excess_consumption(g.t_min.values, tp, g["item"].iat[0], base)
    d[["Tp_est", "dF_est"]] = d.groupby(["vid", "ch"])[["Tp_est", "dF_est"]].ffill()
    return d


def split_trips(vids, seed=0, fr=(0.6, 0.2), order=False):
    """운행 단위 학습·검증·평가 나눔. order=True면 운행번호 순서(앞 60% 학습, 다음 20% 검증, 마지막 20% 평가):
    운행번호가 시간 순이라면 '과거로 학습해 미래를 평가'하는 것과 같다(팀원 EDA 방식)."""
    v = np.unique(vids) if order else np.random.default_rng(seed).permutation(np.unique(vids))
    a, b = int(len(v) * fr[0]), int(len(v) * (fr[0] + fr[1]))
    return set(v[:a]), set(v[a:b]), set(v[b:])


def split_features(d, sets, cfg, bridge=False):
    """나눔마다 특징을 한 번 만든다(운행 전체로 계산해 다른 채널 신호가 끊기지 않게). 반환: {tr|va|te: (d, F)}, 0으로 둔 열.
    실데이터에 없는 정보(외기 등)로 만든 특징은 학습 데이터에서 전부 비어 있다 → 상수 0(정보 없음)으로 둔다."""
    parts = {}
    for nm, s_ in zip(("tr", "va", "te"), sets):
        dd, FF = compute(d[d.vid.isin(s_)], cfg.horizon_min, cfg.merge_gap_min, gps_stops=False, bridge=bridge)
        parts[nm] = (dd[dd.arrival_min.notna()].reset_index(drop=True), FF)
    empty = [c for c in parts["tr"][1].columns if parts["tr"][1][c].dtype.kind == "f" and parts["tr"][1][c].isna().all()]
    for nm in parts:
        parts[nm][1][empty] = 0.0
    return parts, empty


def train_parts(parts, runs, excl_mode="team", drop_precool=False, drop_unknown=False, cfg=None):
    """학습·검증 데이터만 거른다(평가는 그대로).
    excl_mode: real.train_exclude 방식(none/team/refined)으로 채널 운행을 뺀다(기록·특징 모두).
    drop_precool: 출발 예냉 구간 기록을 학습 행에서 뺀다(사건 정의용 기록 d는 그대로 둬 사건이 쪼개지지 않게).
    drop_unknown: 정답을 모르는 학습 행을 뺀다 — ① 정답 창(10분) 안에 2분 넘는 기록 공백(y_gap)
                  ② 끝 잘림 운행에서 마지막 기록까지 이어진 사건 중 아직 중대가 아닌 것(결말 모름, evaluate.events censored).
                  잘리기 전에 이미 중대가 된 사건은 결과를 알므로 남긴다.
    반환: (d_tr, F_tr, d_va, F_va), 뺀 채널 운행·예냉 행 수."""
    ex = runs.loc[train_exclude(runs, excl_mode), ["vid", "ch"]]
    excl = set(map(tuple, ex.values))
    out, info = [], {}
    for nm in ("tr", "va"):
        dd, FF = parts[nm]
        if excl:
            kd = np.array([(v, c) not in excl for v, c in zip(dd.vid, dd.ch)], bool)
            kf = np.array([(v, c) not in excl for v, c in zip(FF.vid, FF.ch)], bool)
            info[f"{nm}_제외채널"] = int(len(set(zip(dd.vid[~kd], dd.ch[~kd]))))
            dd, FF = dd[kd].reset_index(drop=True), FF[kf].reset_index(drop=True)
        if drop_precool and "precool" in FF:
            pc = FF.precool.fillna(False).astype(bool).values
            info[f"{nm}_예냉행"] = int(pc.sum())
            FF = FF[~pc].reset_index(drop=True)
        if drop_unknown:
            unk = FF.y_gap.fillna(False).astype(bool).to_numpy(copy=True) if "y_gap" in FF else np.zeros(len(FF), bool)
            ev = events(dd, cfg)
            cz = ev[ev.censored & ~ev.act] if len(ev) and "censored" in ev else ev.iloc[:0]
            info[f"{nm}_정답공백행"] = int(unk.sum()); info[f"{nm}_결말모름사건"] = len(cz)
            if len(cz):
                key = pd.MultiIndex.from_arrays([FF.vid.values, FF.ch.values])
                t = FF.t_min.values
                for e in cz.itertuples():
                    ix = np.flatnonzero(key.isin([(e.vid, e.ch)]))
                    unk[ix[t[ix] >= e.on - cfg.horizon_min]] = True
            FF = FF[~unk].reset_index(drop=True)
        out += [dd, FF]
    return tuple(out), info


def _alerts(A, levels):
    if not len(A):
        return A
    return A[A.level.isin(levels)]


def compare(L_te, d_te, F_te, B, cfg, runs_te, seed=0):
    """평가 운행에서 현행 규칙 2개와 우리 엔진을 같은 사건(v3)·같은 규칙(summarize)으로 센다."""
    ev = events(d_te[d_te.arrival_min.notna()], cfg)
    hours = (d_te.groupby("vid").t_min.max() - d_te.groupby("vid").t_min.min()).clip(lower=1).sum() / 60
    A = pd.DataFrame(run(F_te, cfg, seed=seed, durations=B["dt"])[0])
    rows = [summarize("현행: 차량 20분", ev, current_rule(L_te, cfg, "vehicle"), hours, cfg.eval_before_min),
            summarize("현행: 채널 10분", ev, current_rule(L_te, cfg, "channel"), hours, cfg.eval_before_min)]
    # 단순 지속시간 규칙(기준선): 이탈이 k분 이어지면 관리자 알림 1건. 엔진 2차가 이것보다 나은지 본다
    for k in (5, 10, 20, 30):
        al = ev[ev.dur >= k].assign(t_alert=lambda x: x.on + k)[["vid", "ch", "t_alert"]]
        rows.append(summarize(f"규칙: {k}분 지속", ev, al, hours, cfg.eval_before_min))
    for name, lv in (("엔진: 기사 1차", ["1차(기사)"]), ("엔진: 관리자 2차", ["2차(관리자)"]),
                     ("엔진: E5 설정 확인", ["E5 설정 오류"]), ("엔진: E7 공백", ["E7 공백"]),
                     ("엔진: 보내는 알림 전체", ["1차(기사)", "2차(관리자)", "E5 설정 오류", "E7 공백"]),
                     ("엔진: 2차 + E5", ["2차(관리자)", "E5 설정 오류"])):
        rows.append(summarize(name, ev, _alerts(A, lv), hours, cfg.eval_before_min))
    T = pd.DataFrame(rows)
    # 사건을 채널 운행 유형으로 나눠 다시 센다: 설정 문제 채널 / 그 밖
    typ = runs_te.assign(t=np.where(runs_te.cls == "chronic", runs_te.chronic_type, runs_te.cls)).set_index(["vid", "ch"]).t
    ev["run_type"] = typ.reindex(pd.MultiIndex.from_arrays([ev.vid, ev.ch])).values
    ev["setting"] = ev.run_type.isin(SETTING_TYPES)
    sub = []
    for flag, nm in ((False, "설정 문제 아닌 채널"), (True, "설정 문제 채널")):
        e = ev[ev.setting == flag]
        keys = set(map(tuple, e[["vid", "ch"]].drop_duplicates().values))
        pick = lambda al: al[[(v, c) in keys for v, c in zip(al.vid, al.ch)]] if len(al) else al
        for name, al in (("현행: 차량 20분", current_rule(L_te, cfg, "vehicle")),
                         ("엔진: 보내는 알림 전체", _alerts(A, ["1차(기사)", "2차(관리자)", "E5 설정 오류", "E7 공백"])),
                         ("엔진: 2차 + E5", _alerts(A, ["2차(관리자)", "E5 설정 오류"]))):
            s = summarize(name, e.reset_index(drop=True), pick(al), hours, cfg.eval_before_min)
            s["대상"] = nm; s["사건 수"] = len(e); s["중대 사건 수"] = int(e.act.sum()); sub.append(s)
    # E5: 설정 문제 채널 운행 중 E5가 나간 비율과 시각, 설정 문제 아닌 채널의 E5(오판)
    e5 = _alerts(A, ["E5 설정 오류"])
    fired = e5.groupby(["vid", "ch"]).t_meas.min() if len(e5) else pd.Series(dtype=float)
    r = runs_te.set_index(["vid", "ch"])
    st = r.cls.eq("chronic") & r.chronic_type.isin(SETTING_TYPES)
    hit = fired.reindex(r.index[st])
    e5s = dict(설정문제_채널운행=int(st.sum()), E5_발송=int(hit.notna().sum()),
               E5_발송비율=round(float(hit.notna().mean()), 3) if st.any() else None,
               E5_시각_중앙값_분=round(float(hit.median()), 1) if hit.notna().any() else None,
               설정문제_아닌데_E5=int(fired.reindex(r.index[~st]).notna().sum()),
               불안정_채널운행=int((r.chronic_type == "unstable").sum()),
               불안정인데_E5=int(fired.reindex(r.index[r.chronic_type == "unstable"]).notna().sum()))
    by_type = (A.groupby("level").size().rename("건수").reset_index() if len(A) else pd.DataFrame())
    return T, pd.DataFrame(sub), e5s, by_type, ev, A


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="out/real_engine")
    ap.add_argument("--model", default="auto"); ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="order", choices=["random", "order"])
    ap.add_argument("--feats", default="v2", choices=["v1", "v2"]); ap.add_argument("--excl", default="team", choices=["none", "team", "refined"])
    ap.add_argument("--drop-precool", action="store_true"); ap.add_argument("--drop-unknown", action="store_true")
    ap.add_argument("--bridge-gaps", action="store_true")
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    cfg = real_config(persist_feats=a.feats, bridge_gaps=a.bridge_gaps)
    raw = read_raw(a.csv)
    L, L_cur = to_long(raw), to_long(raw, keep_zero=True)     # L_cur: 현행 경보 재현용(늘 0.0℃ 채널 포함)
    if a.frac < 1:
        keep = np.random.default_rng(a.seed).permutation(L.vid.unique())[:int(L.vid.nunique() * a.frac)]
        L, L_cur = L[L.vid.isin(keep)], L_cur[L_cur.vid.isin(keep)]
    tr, va, te = split_trips(L.vid.values, a.seed, order=a.split == "order")
    d = prepare(L)
    parts, empty = split_features(d, (tr, va, te), cfg, a.bridge_gaps)
    data, n_ex = train_parts(parts, channel_runs(L, cfg), a.excl, a.drop_precool, a.drop_unknown, cfg)
    print(f"[특징] 학습·검증에서 뺀 것: {n_ex} · 데이터에 없어 0으로 둔 열: {empty}", flush=True)
    B = train_on_sim(cfg, data=data, cause=False, model=a.model, log=print)
    print(f"[θ1] 알림 예산 {cfg.alert_budget_10h}/10h → θ1={cfg.theta1}", flush=True)
    from coldeye.engine.pipeline import score
    from coldeye.core.evaluate import act_labels
    from coldeye.engine.model import pr_auc, roc_auc
    d_te, F_te = parts["te"]
    score(F_te, B)
    ev_te0 = events(d_te, cfg)
    y2 = act_labels(F_te, ev_te0, cfg.horizon_min); inr = ~F_te.out.values
    skill = dict(이탈시작_ROC=round(roc_auc(F_te.y.values[inr], F_te.p.values[inr]), 3),
                 이탈시작_PR=round(pr_auc(F_te.y.values[inr], F_te.p.values[inr]), 3),
                 이탈시작_기저율=round(float(F_te.y.values[inr].mean()), 3),
                 중대사건_ROC=round(roc_auc(y2, F_te.p2.values), 3), 중대사건_PR=round(pr_auc(y2, F_te.p2.values), 3),
                 중대사건_기저율=round(float(y2.mean()), 3), theta1=cfg.theta1, theta2=cfg.theta2, model=B["m"].kind,
                 split=a.split, feats=a.feats, excl=a.excl, drop_precool=a.drop_precool, drop_unknown=a.drop_unknown,
                 bridge_gaps=a.bridge_gaps, train_excluded=n_ex)
    runs_te = channel_runs(L[L.vid.isin(te)], cfg)
    T, S, e5s, by_type, ev, A = compare(L_cur[L_cur.vid.isin(te)], d[d.vid.isin(te)], F_te, B, cfg, runs_te, a.seed)
    T.to_csv(os.path.join(a.out, "compare.csv"), index=False, encoding="utf-8-sig")
    S.to_csv(os.path.join(a.out, "compare_by_run_type.csv"), index=False, encoding="utf-8-sig")
    by_type.to_csv(os.path.join(a.out, "engine_levels.csv"), index=False, encoding="utf-8-sig")
    ev.to_csv(os.path.join(a.out, "events_test.csv"), index=False, encoding="utf-8-sig")
    A.drop(columns=[c for c in ("scenarios", "loss_range") if c in A]).to_csv(
        os.path.join(a.out, "alerts_test.csv"), index=False, encoding="utf-8-sig")
    runs_te.to_csv(os.path.join(a.out, "runs_test.csv"), index=False, encoding="utf-8-sig")
    if B.get("theta_table") is not None:
        B["theta_table"].to_csv(os.path.join(a.out, "theta1_table.csv"), index=False, encoding="utf-8-sig")
    json.dump(dict(skill=skill, e5=e5s, 사건=dict(전체=len(ev), 중대=int(ev.act.sum()),
                                                  중대_사유=ev[ev.act].act_reason.value_counts().to_dict())),
              open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(skill, ensure_ascii=False) + "\n" + json.dumps(e5s, ensure_ascii=False) + "\n\n")
        f.write(T.to_string(index=False) + "\n\n" + S.to_string(index=False) + "\n\n" + by_type.to_string(index=False))
        if B.get("theta_table") is not None:
            f.write("\n\n" + B["theta_table"].to_string(index=False))
    print(open(os.path.join(a.out, "summary.txt"), encoding="utf-8").read())


# 민감도 분석(반영 ①): 중대 사건 정의(v3)의 가정값을 바꿔 학습·평가를 다시 한다
VARIANTS = {
    "기본(냉장30·냉동60, 하한1℃)": {},
    "유예 20분(둘 다)": dict(grace_resume_min={"chilled": 20.0, "frozen": 20.0}),
    "유예 30분(둘 다)": dict(grace_resume_min={"chilled": 30.0, "frozen": 30.0}),
    "유예 45분(둘 다)": dict(grace_resume_min={"chilled": 45.0, "frozen": 45.0}),
    "유예 60분(둘 다)": dict(grace_resume_min={"chilled": 60.0, "frozen": 60.0}),
    "하한 1℃ + 2분 이상": dict(low_act_min=2.0),
}
# 고도화 비교(ablation): (2차 신호 묶음, 학습 제외 방식, 예냉 구간 학습 제외, 결말 모르는 정답 학습 제외, 공백 잇기)
#   신호 v1 = 예전, v2 = 이탈 이력·동시 이탈 추가. 제외 none = 다 넣음, team = 팀 전처리 판정, refined = 안정적인 설정 문제만
#   모름: 정답 창의 기록 공백·끝 잘림 사건(결말 모름) 학습 제외. 잇기: 공백 앞뒤가 이탈이면 한 사건(사건 정의가 바뀌므로 평가도 바뀜)
ARMS = {"v1+전체": ("v1", "none", False), "v1+제외": ("v1", "team", False),
        "v2+전체": ("v2", "none", False), "v2+제외": ("v2", "team", False),
        "v2+제외개선": ("v2", "refined", False), "v2+제외+예냉": ("v2", "team", True),
        "v2+제외개선+예냉": ("v2", "refined", True)}
for _base in list(ARMS):
    if _base.startswith("v2+"):
        ARMS[_base + "+모름"] = ARMS[_base] + (True, False)
        ARMS[_base + "+모름+잇기"] = ARMS[_base] + (True, True)
ARMS = {k: (v + (False, False))[:5] for k, v in ARMS.items()}
KEY_METHODS = ["현행: 차량 20분", "현행: 채널 10분", "규칙: 5분 지속", "규칙: 10분 지속", "규칙: 20분 지속",
               "엔진: 기사 1차", "엔진: 2차 + E5", "엔진: 보내는 알림 전체"]


def sweep(argv=None):
    """python -m coldeye.real.engine --sweep <csv> [--seeds 0 1 2 3 4] [--variants 기본 ...] [--out out/real_sweep]
    seed마다 운행을 다르게 나누고(반영 ②), 정의 변형마다(반영 ①) 학습·평가한다. 결과는 한 표(long)로 쌓는다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="out/real_sweep")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--model", default="auto")
    ap.add_argument("--split", default="random", choices=["random", "order"])
    ap.add_argument("--arms", nargs="+", default=["v2+제외"], choices=list(ARMS))
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    if a.split == "order":
        a.seeds = [0]
    os.makedirs(a.out, exist_ok=True)
    raw = read_raw(a.csv)
    L, L_cur = to_long(raw), to_long(raw, keep_zero=True)     # L_cur: 현행 경보 재현용(늘 0.0℃ 채널 포함)
    del raw
    if a.frac < 1:
        keep = np.random.default_rng(0).permutation(L.vid.unique())[:int(L.vid.nunique() * a.frac)]
        L, L_cur = L[L.vid.isin(keep)], L_cur[L_cur.vid.isin(keep)]
    d = prepare(L)
    runs_all = channel_runs(L, real_config())
    rows, e5rows = [], []
    path = os.path.join(a.out, "sweep.csv")
    from coldeye.core.evaluate import act_labels
    from coldeye.engine.model import pr_auc
    from coldeye.engine.pipeline import score
    for seed in a.seeds:
        tr, va, te = split_trips(L.vid.values, seed, order=a.split == "order")
        feat_cache = {}
        L_te = L_cur[L_cur.vid.isin(te)]
        runs_te = channel_runs(L[L.vid.isin(te)], real_config())
        for arm in a.arms:
            feats, excl, drop_pc, drop_unk, bridge = ARMS[arm]
            if bridge not in feat_cache:
                feat_cache[bridge] = split_features(d, (tr, va, te), real_config(bridge_gaps=bridge), bridge)[0]
            parts = feat_cache[bridge]
            data, info = train_parts(parts, runs_all, excl, drop_pc, drop_unk, real_config(bridge_gaps=bridge))
            print(f"[sweep] seed {seed} · {arm} 학습 거름: {info}", flush=True)
            for vname in a.variants:
                cfg = real_config(persist_feats=feats, bridge_gaps=bridge, **VARIANTS[vname])
                B = train_on_sim(cfg, data=data, cause=False, model=a.model, log=lambda *x: None)
                F_te = parts["te"][1].copy(); score(F_te, B)
                y2 = act_labels(F_te, events(parts["te"][0], cfg), cfg.horizon_min)
                T, S, e5s, by_type, ev, A = compare(L_te, d[d.vid.isin(te)], F_te, B, cfg, runs_te, seed)
                T = T[T["방식"].isin(KEY_METHODS)].assign(seed=seed, 정의=vname, arm=arm, 중대사건=int(ev.act.sum()),
                                                          사건=len(ev), 중대사건_PR=round(pr_auc(y2, F_te.p2.values), 3))
                rows.append(T); e5rows.append(dict(seed=seed, 정의=vname, arm=arm, **e5s))
                pd.concat(rows).to_csv(path, index=False, encoding="utf-8-sig")
                pd.DataFrame(e5rows).to_csv(os.path.join(a.out, "sweep_e5.csv"), index=False, encoding="utf-8-sig")
                print(f"[sweep] seed {seed} · {arm} · {vname} 완료", flush=True)
    R = pd.concat(rows)
    R["포착"] = R["대응필요_포착"].str.rstrip("%").astype(float)
    R["튐알림"] = R["일시상승에_알림"].str.rstrip("%").astype(float)
    agg = R.groupby(["arm", "정의", "방식"]).agg(알림_평균=("알림_10시간당_대당", "mean"), 알림_최소=("알림_10시간당_대당", "min"),
                                         알림_최대=("알림_10시간당_대당", "max"), 포착_평균=("포착", "mean"),
                                         포착_최소=("포착", "min"), 포착_최대=("포착", "max"),
                                         지연_중앙=("포착_지연_중앙값_분", "median"), 튐알림_평균=("튐알림", "mean"),
                                         PR_2차=("중대사건_PR", "mean"), n=("seed", "nunique")).round(3).reset_index()
    agg.to_csv(os.path.join(a.out, "sweep_summary.csv"), index=False, encoding="utf-8-sig")
    # seed마다 엔진(2차+E5)과 비교 방식의 차이(포착 %p, 알림 수): 나눔에 따라 순위가 뒤집히는가
    P = R.pivot_table(index=["arm", "정의", "seed"], columns="방식", values=["포착", "알림_10시간당_대당"])
    diffs = []
    for other in ("현행: 차량 20분", "규칙: 5분 지속"):
        dc = P["포착"]["엔진: 2차 + E5"] - P["포착"][other]
        da = P["알림_10시간당_대당"]["엔진: 2차 + E5"] - P["알림_10시간당_대당"][other]
        diffs.append(pd.DataFrame({"비교": other, "포착차_pp": dc, "알림차": da}).reset_index())
    D = pd.concat(diffs)
    D.to_csv(os.path.join(a.out, "sweep_diffs.csv"), index=False, encoding="utf-8-sig")
    Dg = D.groupby(["arm", "정의", "비교"]).agg(포착차_평균=("포착차_pp", "mean"), 포착차_최소=("포착차_pp", "min"),
                                        포착차_최대=("포착차_pp", "max"), 알림차_평균=("알림차", "mean"),
                                        알림차_최대=("알림차", "max")).round(2).reset_index()
    Dg.to_csv(os.path.join(a.out, "sweep_diffs_summary.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        sep = chr(10) * 2
        f.write(agg.to_string(index=False) + sep + Dg.to_string(index=False) + sep +
                pd.DataFrame(e5rows).to_string(index=False))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--sweep":
        sweep(sys.argv[2:])
    else:
        main()


# ---------------- 엔진 모델 특징 중요도(뒤섞기 중요도) ----------------
LABEL_ENGINE = {"margin_up": "상한까지 여유", "margin_lo": "하한까지 여유", "s1": "1분 기울기", "s5": "5분 기울기",
                "s15": "15분 기울기", "s30": "30분 기울기", "ma5_dev": "5분 평균과의 차이", "vol5": "최근 5분 흔들림",
                "is_frozen": "냉동 칸 여부", "gap_before": "직전 기록 간격", "ch_diff": "다른 칸과의 온도 차",
                "cool_rate": "냉각 속도 추정", "past_exc": "과거 이탈 지속시간", "out_elapsed": "지금 이탈이 이어진 시간",
                "floor60": "최근 60분 최저(기준 대비)", "rise30": "최근 30분 상승폭", "tp_margin": "가상 제품온도 여유",
                "since_stop_end": "정차 끝난 뒤 경과", "stopped": "정차 중", "stop_elapsed": "정차 경과",
                "spd_congest": "정체", "spd_highway": "고속", "amb_diff": "외기와의 차이", "amb_rate30": "외기 변화율",
                "amb_day_anom": "계절(그날 기온)", "stop_rise": "정차 중 상승 속도", "tau_hat": "냉각 시간상수 추정",
                "tinf_margin": "냉각 도달 온도 여유", "t_star": "상한 복귀 예상 시간"}


def engine_importance(csv=None, n_sample=60000, repeats=5, seed=0, model="auto"):
    """엔진의 두 모델(이탈 시작 확률·중대 이탈 확률)을 운행번호 순서 나눔(앞 60% 학습)으로 학습하고,
    평가 운행에서 뽑은 기록으로 뒤섞기 중요도(AUC 하락)를 잰다. 실데이터에서 비어 있는(상수) 입력은 결과에서 뺀다."""
    from coldeye.core.evaluate import act_labels
    from coldeye.core.features import BASE, CORR1, CORR2, CTX2, PERSIST_X
    from coldeye.engine.model import PersistModel, StagedExcursionModel, roc_auc
    cfg = real_config()
    L = to_long(read_raw(csv or raw_csv()))
    tr, va, te = split_trips(L.vid.values, seed, order=True)
    d = prepare(L)
    parts = {}
    for nm, s_ in (("tr", tr), ("te", te)):
        dd, FF = compute(d[d.vid.isin(s_)], cfg.horizon_min, cfg.merge_gap_min, gps_stops=False)
        parts[nm] = (dd[dd.arrival_min.notna()].reset_index(drop=True), FF)
    empty = [c for c in parts["tr"][1].columns if parts["tr"][1][c].dtype.kind == "f" and parts["tr"][1][c].isna().all()]
    for nm in parts:
        parts[nm][1][empty] = 0.0
    (d_tr, F_tr), (d_te, F_te) = parts["tr"], parts["te"]
    trn = F_tr[~F_tr.out]
    m = StagedExcursionModel(model).fit(trn, trn.y.values)
    pm = PersistModel(model).fit(F_tr, act_labels(F_tr, events(d_tr, cfg), cfg.horizon_min))
    rng = np.random.default_rng(seed)
    out = {}
    for name, pred, Fsrc, ycol, feats in (
            ("이탈 시작 확률(1차)", lambda F: m.predict(F)[2], F_te[~F_te.out], "y", list(dict.fromkeys(BASE + CORR1 + CTX2 + CORR2))),
            ("중대 이탈 확률(2차)", pm.predict, F_te, "act", PERSIST_X)):
        S = Fsrc.sample(min(n_sample, len(Fsrc)), random_state=seed).reset_index(drop=True)
        y = S.y.values if ycol == "y" else act_labels(S, events(d_te, cfg), cfg.horizon_min)
        base = roc_auc(y, pred(S))
        rows = []
        for f in feats:
            if S[f].nunique(dropna=False) <= 1:
                rows.append(dict(feature=f, drop=np.nan, sd=np.nan, constant=True)); continue
            drops = []
            for _ in range(repeats):
                P = S.copy(); P[f] = rng.permutation(P[f].values)
                drops.append(base - roc_auc(y, pred(P)))
            rows.append(dict(feature=f, drop=float(np.mean(drops)), sd=float(np.std(drops)), constant=False))
        R = pd.DataFrame(rows).sort_values("drop", ascending=False)
        R["label"] = R.feature.map(LABEL_ENGINE).fillna(R.feature)
        out[name] = (base, R)
    return out
