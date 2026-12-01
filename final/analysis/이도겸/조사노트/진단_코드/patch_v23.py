import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100])
    s = s.replace(a, b)


# v2.3 = v2.2 + 공백 모델(정차·휴게에 몰림, 긴 공백은 냉동기 정지 동반, 유실/백필)
rep('    v22 = policy == "v2.2"', '    v22 = policy in ("v2.2", "v2.3")\n    v23 = policy == "v2.3"')
rep("    cap = np.ones(n)\n", '''    # v2.3 공백 계획(물리 계산 전에 정한다: 긴 공백은 기사 휴게·시동 끔과 겹쳐 냉동기도 꺼질 수 있다 — 조사 K4·K5).
    #  실데이터 학습 구간: 2분 넘는 공백 운행당 0.54건, 60분 넘는 공백 뒤 온도 중앙 +1.05℃(40%가 +2℃ 이상), 공백은 하역·휴게와 겹침.
    #  배경 운행에 실제 공백이 이미 있으므로 주입은 gap_rate만큼만(기본 0.25/운행) 하고, 길이는 실데이터 공백 분포에서 뽑는다.
    #  종류: 유실(앱 꺼짐 → 기록 없음) / 백필(메모리 링커 → 기록은 있지만 재연결 때 한꺼번에 도착). 비율은 위밋 확인 필요(기본 50%).
    gaps_plan = []
    if v23:
        pool = rates.get("gap_pool")
        for _ in range(rng.poisson(rates.get("gap_rate", 0.25))):
            d = float(rng.choice(pool)) if pool is not None and len(pool) else float(min(rng.lognormal(np.log(4), 1.2), 300.0))
            d = min(d, max(dur_min - 10, 1.0))
            if stops and rng.random() < 0.6:
                s0, e0, _k = stops[rng.integers(len(stops))]; s_ = rng.uniform(s0, max(e0, s0 + 0.1))
            else:
                s_ = rng.uniform(5, max(dur_min - d - 2, 6))
            if _hits(s_, s_ + d, mask_all):
                continue
            off = bool(d >= 20 and drive != "EV" and rng.random() < rates.get("gap_off_p", 0.6))
            if off:
                unit_on[tidx(s_):tidx(s_ + d)] = 0
            kind_g = "gap_backfill" if rng.random() < rates.get("backfill_share", 0.5) else "data_gap"
            gaps_plan.append((s_, s_ + d, kind_g, off))
    cap = np.ones(n)
''')
rep('''    # 기록 공백: 운행당 평균 0.5건, 길이 lognormal(중앙 4분), 60%는 정차 중
    for _ in range(rng.poisson(rates["gaps_per_trip"])):''', '''    # v2.3: 미리 정한 공백을 적용(유실 = 기록 삭제, 백필 = 기록 유지 + 도착 시각 = 재연결 시각)
    G["arrival_min"] = G["t_min"]
    for s_, e_, kind_g, off in gaps_plan:
        m = (G.t_min > s_) & (G.t_min < e_)
        if kind_g == "data_gap":
            G = G[~m]
        else:
            G.loc[m, "arrival_min"] = e_
        ev.append(("all", kind_g, s_, e_, dict(minutes=round(e_ - s_, 1), unit_off=off)))
    # 기록 공백(v1·v2·v2.2): 운행당 평균 0.5건, 길이 lognormal(중앙 4분), 60%는 정차 중
    for _ in range(0 if v23 else rng.poisson(rates["gaps_per_trip"])):''')
rep('''    rates.update(real_targets(runs))''', '''    rates.update(real_targets(runs))
    if policy == "v2.3" and "gap_pool" not in rates:
        rates["gap_pool"] = real_gap_pool(L)''')
rep('''        E.to_csv(os.path.join(out_dir, "events.csv"), index=False, encoding="utf-8-sig")''',
    '''        E.to_csv(os.path.join(out_dir, "events.csv"), index=False, encoding="utf-8-sig")
        if "arrival_min" in S:   # v2.3 백필 기록의 도착 시각(위밋 형식 CSV에는 없는 정보 — 평가 전용)
            bf = S[S.arrival_min > S.t_min + 1e-9][["vid", "ch", "t_min", "arrival_min"]]
            bf.rename(columns={"vid": "trip"}).to_csv(os.path.join(out_dir, "arrivals.csv"), index=False, encoding="utf-8-sig")''')
rep('choices=["v1", "v2", "v2.2"], help="v1 = v1.1 재현, v2 = v2.1, v2.2 = 기본")',
    'choices=["v1", "v2", "v2.2", "v2.3"], help="v1 = v1.1 재현, v2 = v2.1, v2.2, v2.3 = v2.2 + 공백 모델(기본)")')
rep('POLICY = "v2.2"', 'POLICY = "v2.3"')
rep('''def real_targets(runs):''', '''def real_gap_pool(L, train_frac=0.6):
    """실데이터 학습 구간의 공백 길이(분, 2분 넘는 기록 간격 − 1)."""
    trips = np.sort(L.vid.unique()); train = set(trips[: int(len(trips) * train_frac)])
    out = []
    for (_v, _c), g in L[L.vid.isin(train)].groupby(["vid", "ch"], sort=False):
        dt = np.diff(g.t_min.to_numpy())
        out += list(dt[dt > 2.0] - 1.0)
    return np.array(out)


def real_targets(runs):''')
open(p, "w", encoding="utf-8").write(s)
print("patched")
