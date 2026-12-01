"""가상데이터 생성기 시험(가짜 배경·가짜 외기만 사용, 회사 데이터 없음)."""
import numpy as np
import pandas as pd

from coldeye.real.data import channel_runs, read_raw, to_long
from 이도겸.synth import physics as ph
from 이도겸.synth.generate import backgrounds, run
from 이도겸.synth.problems import EVENTS, PROBLEMS


def _fake_raw(tmp_path, n_trips=10, minutes=240, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for trip in range(1, n_trips + 1):
        for m in range(minutes):
            t1 = 4.0 + 0.4 * np.sin(m / 7) + rng.normal(0, 0.15)
            t2 = -21.0 + 0.6 * np.sin(m / 9) + rng.normal(0, 0.2)
            rows.append([trip, minutes * 60, m * 60, "냉장", round(t1, 1), 0.0, 10.0, "냉동", round(t2, 1), -25.0, -18.0, "정상"])
    cols = ["운행번호(trip_id)", "운행시간_초(trip_duration_sec)", "경과시간_초(elapsed_sec)", "채널1_용도(ch1_usage)", "채널1_온도(ch1_temp)",
            "채널1_최저허용(ch1_min_temp)", "채널1_최고허용(ch1_max_temp)", "채널2_용도(ch2_usage)", "채널2_온도(ch2_temp)",
            "채널2_최저허용(ch2_min_temp)", "채널2_최고허용(ch2_max_temp)", "온도상태(temp_status)"]
    p = tmp_path / "fake.csv"
    pd.DataFrame(rows, columns=cols).to_csv(p, index=False, encoding="utf-8-sig")
    return p


def _fake_weather(days=20):
    t = pd.date_range("2026-07-01", periods=24 * days, freq="h")
    h = t.hour.values
    return pd.DataFrame(dict(time=t, T=27 + 5 * np.sin((h - 9) / 24 * 2 * np.pi), RH=75.0,
                             solar=np.clip(800 * np.sin((h - 6) / 12 * np.pi), 0, None), site="가짜", source="test"))


def test_problem_table_consistent():
    assert len(PROBLEMS) == 9
    for typ, (group, probs) in EVENTS.items():
        assert all(p in PROBLEMS for p in probs), typ


def test_door_opening_warms_air_and_unit_recovers():
    rng = np.random.default_rng(1)
    box = ph.sample_box("chilled", rng)
    n = 360; t = np.arange(n) * 10.0
    door = np.zeros(n); door[60:90] = 1.0                       # 10분에 5분 개방
    one = np.ones(n); zero = np.zeros(n)
    drv = ph.Drivers(t=t, T_amb=np.full(n, 30.0), RH=np.full(n, 70.0), solar=zero, door=door, unit_on=one,
                     cap_mult=one, heat_kw=zero, part_ua=zero, T_other=zero)
    Ta, Tc, F = ph.simulate(box, drv, T_sp=4.0)
    assert abs(Ta[59] - 4.0) < 1e-6                              # 사건 전에는 편차 0
    assert Ta[89] > 4.5                                          # 개방 중 상승
    assert Ta[-1] < Ta[89]                                       # 닫은 뒤 회복
    assert F[-1] > 0                                             # 습한 공기 → 성에


def test_unit_off_rises_slower_than_door():
    rng = np.random.default_rng(2)
    box = ph.sample_box("frozen", rng)
    n = 180; t = np.arange(n) * 10.0; zero = np.zeros(n); one = np.ones(n)
    base = dict(t=t, T_amb=np.full(n, 30.0), RH=np.full(n, 60.0), solar=zero, cap_mult=one, heat_kw=zero, part_ua=zero, T_other=zero)
    off, _, _ = ph.simulate(box, ph.Drivers(door=zero, unit_on=zero, **base), T_sp=-20.0)
    dr, _, _ = ph.simulate(box, ph.Drivers(door=one, unit_on=one, **base), T_sp=-20.0)
    assert off[-1] > -20.0 and dr[-1] > off[-1]


def test_to_minutes_rules():
    t = np.arange(12) * 10.0; x = np.arange(12, dtype=float)
    assert ph.to_minutes(t, x, "first").tolist() == [0.0, 6.0]
    assert ph.to_minutes(t, x, "max").tolist() == [5.0, 11.0]
    assert ph.to_minutes(t, x, "mean").tolist() == [2.5, 8.5]


def test_generate_roundtrip(tmp_path):
    L = to_long(read_raw(_fake_raw(tmp_path)))
    runs = channel_runs(L)
    assert len(backgrounds(L, runs)) > 0
    out = tmp_path / "synth"
    S, E, T, meta = run(n=6, seed=3, mode="enriched", out_dir=str(out), L=L, runs=runs, W=_fake_weather())
    assert len(T) == 6 and len(E) > 0
    assert set(E.type) <= set(EVENTS)
    Ls = to_long(read_raw(out / "synthetic_trips.csv"))          # 실데이터와 같은 함수로 다시 읽힌다
    assert Ls.vid.min() >= 900000
    assert {"door_open", "defrost"} & set(E.type)
    assert (E.onset_min <= E.end_min).all()
    assert {"detectable", "overlap", "scored", "max_delta_c"} <= set(E.columns)          # v2 라벨 열
    assert not E[E.type.isin(["bg_episode", "data_gap"])].scored.any()


def test_v27_cycle_calibration_and_labels(tmp_path):
    """v2.7: 배경 차량의 냉각 사이클에서 켜짐 비율·꺼짐 상승 속도를 잰다, 새 라벨 열, v2.6도 계속 돈다."""
    from 이도겸.synth.generate import real_cycles
    L = to_long(read_raw(_fake_raw(tmp_path)))
    runs = channel_runs(L)
    cyc, pool = real_cycles(L, runs, set(L.vid.unique()))
    assert cyc and all(0 < d < 1 and r > 0 for d, r in cyc.values())
    S, E, T, meta = run(n=4, seed=2, mode="enriched", L=L, runs=runs, W=_fake_weather(), policy="v2.7")
    assert {"co_causes", "alert_once_trip", "needs_action_range", "out_type", "out_longest_min"} <= set(E.columns)
    assert not (E.needs_action_range & ~E.needs_action).any()          # 범위 이탈 기준은 2℃ 포함 기준의 부분집합
    assert S["T_clean"].dropna().between(-50, 70).all()                  # 정답 온도는 물리적으로 가능한 범위(발산 방지)
    assert not E[E.type.eq("tamper_unit_off")].detectable.any()          # 똑딱이 = 온도 기록만으로는 관측 불가
    assert {"ch1_duty", "ch1_r_up"} & set(T.columns) or {"ch2_duty", "ch2_r_up"} & set(T.columns)
    S6, E6, T6, meta6 = run(n=2, seed=2, mode="real-rate", L=L, runs=runs, W=_fake_weather(), policy="v2.6")
    assert "co_causes" not in E6.columns


def test_cycle_estimate_recovers_known_sawtooth():
    """v2.7: 톱니 구간 추정이 켜짐 비율·꺼짐 상승 속도를 알고 있는 인공 톱니에서 맞고, 순수 잡음에는 값을 내지 않는다."""
    from 이도겸.synth.generate import cycle_estimate
    rng = np.random.default_rng(0); t = np.arange(400)
    for on in (0.25, 0.5):
        ph = t % 12; on_m = on * 12
        y = np.where(ph < on_m, 1.2 - ph * 1.2 / on_m, (ph - on_m) * 1.2 / (12 - on_m))
        d, r = cycle_estimate(np.round(5 + y + rng.normal(0, 0.05, len(t)), 1))
        assert abs(d - on) < 0.07 and abs(r / (1.2 / (12 - on_m)) - 1) < 0.2
    assert cycle_estimate(np.round(5 + rng.normal(0, 0.08, 300), 1)) is None


def test_frozen_latent_heat_slows_thaw():
    """v2.7: 언 식품은 −10℃ 위에서 녹으며 열을 흡수해 늦게 데워진다(겉보기 비열)."""
    from 이도겸.synth.cargo import _ode, latent_mult
    assert latent_mult(-18) == 1.0 and latent_mult(-5) > 3 and latent_mult(-2) > 15 and latent_mult(3) < 2
    t = np.arange(0, 241, 1.0); Ta = np.full(len(t), 10.0)
    s0, _ = _ode(t, Ta, 30, 600, -18, -18)
    s1, _ = _ode(t, Ta, 30, 600, -18, -18, latent=True)
    assert s1[120] < -0.5 < s0[120]


def test_v1_policy_still_runs(tmp_path):
    L = to_long(read_raw(_fake_raw(tmp_path)))
    runs = channel_runs(L)
    S, E, T, meta = run(n=3, seed=1, mode="real-rate", L=L, runs=runs, W=_fake_weather(), policy="v1")
    assert meta["policy"] == "v1" and len(T) == 3


def test_probe_starts_at_initial_deviation():
    # v2 버그 수정: 출발부터 +10℃ 다르면 센서도 첫 값부터 +10℃(v1은 0에서 차올랐다)
    y = ph.probe(np.full(30, 10.0), 1.0, 2.0)
    assert abs(y[0] - 10.0) < 1e-9 and abs(y[-1] - 10.0) < 1e-9


def test_decompose_and_bg_episodes():
    from 이도겸.synth.generate import bg_episodes, decompose, _hits
    T = np.r_[np.tile([4.0, 5.0, 6.0, 5.0], 10)]
    base, cyc = decompose(T)
    assert np.allclose(base + cyc, T)
    g = pd.DataFrame(dict(t_min=np.arange(10.0), out=[0, 0, 1, 1, 0, 0, 0, 1, 0, 0]))
    eps = bg_episodes(g)
    assert eps == [(2.0, 4.0), (7.0, 8.0)]
    assert _hits(10, 12, eps) and not _hits(30, 40, eps)


def test_minute_quality_labels():
    """분 단위 기록 상태: 기록만 보고 아는 rec_state(실데이터에도)와 정답 사건으로 아는 quality_state(가상, 오류 학습용)."""
    from 이도겸.synth.labels import attach_quality, minute_labels
    t = np.arange(0.0, 20.0)
    T = np.full(len(t), 5.0); T[3] = -8888.0; T[4] = np.nan; T[12] = 12.0
    L = pd.DataFrame(dict(trip=1, ch=1, kind="chilled", t_min=t, T=T, lower=0.0, upper=10.0))
    D = minute_labels(L)
    assert list(D.rec_state.iloc[2:5]) == ["정상", "이상값", "결측"]
    assert D.will_out_10.isna().iloc[3] and D.will_out_10.iloc[2] == 1      # 이상값 분은 정답 없음, 그 전 분은 12분 이탈 시작을 본다
    E = pd.DataFrame(dict(trip=[1, 1, 1, 1], ch=[1, 1, 1, 2], type=["sensor_error", "sensor_drift", "tamper_flat", "tamper_flat"],
                          onset_min=[3, 2, 8, 0], end_min=[3, 15, 10, 19]))
    Q = attach_quality(D, E)
    st = dict(zip(Q.t_min, Q.quality_state))
    assert st[0.0] == "정상" and st[3.0] == "이상값" and st[5.0] == "치우침" and st[9.0] == "조작" and st[16.0] == "정상"
    assert "sensor_drift" in Q.quality_events.iloc[3] and "sensor_error" in Q.quality_events.iloc[3]
    assert (Q.quality_state == "조작").sum() == 3                         # 2채널 사건은 1채널 분에 안 붙는다
