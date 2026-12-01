"""E8 조기 발견 감지기·공백 평가 시험(가짜 데이터)."""
import numpy as np
import pandas as pd

from 이도겸.p2.early import detect
from 이도겸.synth.gap_eval import apply_arrival, segments


def _long(T, vid=1, ch=1, upper=10.0, lower=0.0):
    t = np.arange(len(T), dtype=float)
    return pd.DataFrame(dict(vid=vid, ch=ch, t_min=t, T=T, upper=upper, lower=lower, kind="chilled",
                             missing=False, sensor_err=False, implausible=False, precool=False))


def test_e8_fires_on_smooth_rise_after_cycling_but_not_on_cycling():
    rng = np.random.default_rng(0)
    cyc = 4 + 1.5 * np.sign(np.sin(np.arange(120) / 2.0)) + rng.normal(0, 0.1, 120)    # 압축기 톱니(흔들림 큼)
    rise = cyc[-1] + 0.25 * np.arange(1, 41) + rng.normal(0, 0.02, 40)                 # 냉동기 꺼짐: 매끈한 상승
    A_rise = detect(_long(np.r_[cyc, rise]), dict(use=("R1",)))
    A_flat = detect(_long(np.r_[cyc, cyc[:40]]), dict(use=("R1",)))
    assert len(A_rise) >= 1 and A_rise.t_alert.min() >= 120
    assert len(A_flat) == 0


def test_arrival_delays_alert_inside_backfill():
    arr = pd.DataFrame(dict(trip=[1, 1, 1], ch=[1, 1, 1], t_min=[10.0, 11.0, 12.0], arrival_min=[20.0, 20.0, 20.0]))
    seg = segments(arr)
    al = pd.DataFrame(dict(vid=[1, 1], ch=[1, 1], t_meas=[11.0, 30.0], t_alert=[11.0, 30.0]))
    out = apply_arrival(al, seg)
    assert out.t_alert.tolist() == [20.0, 30.0]
