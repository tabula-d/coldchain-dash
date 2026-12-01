"""시뮬레이터로 엔진 모델을 학습하고(학습·검증 분리, 확률 보정, 1차 임계 선택) 기록에 점수를 붙인다.
demo와 run_company가 함께 쓴다."""
import numpy as np
import pandas as pd

from coldeye.engine.cause import CauseModel, event_labels
from coldeye.config import Config
from coldeye.core.evaluate import act_labels, events, summarize
from coldeye.core.features import CAUSE_X, compute
from coldeye.loss.loss import DurationTable
from coldeye.engine.model import Calibrator, PersistModel, StagedExcursionModel
from coldeye.engine.monitor import run
from coldeye.sim.sim import make_fleet, simulate


def sim_data(n, seed, cfg, scenario="enriched", dates=None, amb=None):
    return compute(simulate(make_fleet(n, seed, dates, scenario), ambient=amb, seed=seed),
                   cfg.horizon_min, cfg.merge_gap_min)


def train_on_sim(cfg, n_train=150, n_val=75, seed=0, model="auto", cause=True, dates=None, amb=None,
                 choose_theta1=True, data=None, log=print):
    """반환: 모델 묶음 dict. data=(d_tr, F_tr, d_va, F_va)를 주면 시뮬레이션을 다시 하지 않는다."""
    if data is None:
        d_tr, F_tr = sim_data(n_train, seed, cfg, "enriched", dates, amb)
        d_va, F_va = sim_data(n_val, seed + 50, cfg, "enriched", dates, amb)
    else:
        d_tr, F_tr, d_va, F_va = data
    tr = F_tr[~F_tr.out]
    m = StagedExcursionModel(model).fit(tr, tr.y.values)
    va = F_va[~F_va.out]
    cal = Calibrator().fit(m.predict(va)[2], va.y.values)
    ev_tr, ev_va = events(d_tr, cfg), events(d_va, cfg)
    pm = PersistModel(model, getattr(cfg, "persist_feats", "v2")).fit(F_tr, act_labels(F_tr, ev_tr, cfg.horizon_min))
    cal2 = Calibrator().fit(pm.predict(F_va), act_labels(F_va, ev_va, cfg.horizon_min))
    dt = DurationTable().fit(ev_tr, cfg)
    cm = None
    if cause:
        try:
            cm = CauseModel(CAUSE_X, seed=seed).fit(F_tr, event_labels(F_tr, ev_tr, cfg.horizon_min))
        except ImportError:
            log("[원인 모델] scikit-learn을 불러오지 못해 규칙 기반으로 대체")
    B = dict(m=m, cal=cal, pm=pm, cal2=cal2, dt=dt, cm=cm, ev_tr=ev_tr, ev_va=ev_va, theta_table=None)
    score(F_va, B)
    if choose_theta1:
        hours = d_va.groupby("vid").t_min.max().sum() / 60
        rows = []
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            c2 = Config(**{**cfg.__dict__, "theta1": th})
            A = pd.DataFrame(run(F_va, c2, seed=seed, durations=dt)[0])
            drv = A[A.level == "1차(기사)"] if len(A) else A
            s = summarize(f"θ1={th}", ev_va, drv, hours, cfg.eval_before_min); s["θ1"] = th; rows.append(s)
        T1 = pd.DataFrame(rows)
        ok = T1[T1["알림_10시간당_대당"] <= cfg.alert_budget_10h]
        cfg.theta1 = float(ok["θ1"].iloc[0]) if len(ok) else float(T1["θ1"].iloc[-1])
        B["theta_table"] = T1
    return B


def score(F, B):
    """확률(보정), 중대 사건 확률(보정), 원인 예측을 붙인다."""
    F["p_raw"] = B["m"].predict(F)[2]; F["p"] = B["cal"](F.p_raw.values)
    F["p2_raw"] = B["pm"].predict(F); F["p2"] = B["cal2"](F.p2_raw.values)
    if B.get("cm") is not None:
        F["cause_pred"] = B["cm"].predict(F)[0]
    return F
