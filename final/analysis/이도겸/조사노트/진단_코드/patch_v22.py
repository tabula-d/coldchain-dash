import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100])
    s = s.replace(a, b)


rep('# 예냉 부족(실데이터, 경과 0부터 기록 있는 채널)', '''# ───────── v2.2: 배송 유형 7개(조사 D·F, 2026-11-27) ─────────
# 위밋의 '운행'은 하루 근무가 아니라 배송 구간 하나로 보인다(운행 길이 중앙 2.9시간, 72%가 2~4시간) → 정차는 '운행 시간당'으로 준다.
# 값: (비중, 운행 시간당 정차 범위, 1.0, 정차 중앙(분), 정차당 문 열림 평균, 1회 개방 중앙(분), 미사용 — 출발 시각대는 START_V22)
# 비중은 위밋 고객 대수(2,414대, 2025-09) 기준 추정(F 0-3), 정차·시각은 2026 1톤 냉탑 구인 공고 약 150건(D 0장)과 F 0-2.
ROUTES_V22 = {
    "T1 외식 식자재": (0.38, (2.0, 4.0), 1.0, 10.0, 1.5, 5.0, None),
    "T2 급식 납품": (0.18, (1.0, 2.0), 1.0, 20.0, 1.5, 7.0, None),
    "T3 프랜차이즈": (0.20, (2.0, 4.0), 1.0, 10.0, 2.0, 4.0, None),
    "T4 편의점": (0.05, (4.0, 6.0), 1.0, 3.0, 1.5, 1.5, None),
    "T5 새벽배송": (0.02, (8.0, 10.0), 1.0, 5.0, 1.0, 1.2, None),
    "T6 3PL 간선": (0.14, (0.2, 0.5), 1.0, 40.0, 1.0, 15.0, None),
    "T7 축산·육가공": (0.03, (2.0, 3.0), 1.0, 8.0, 1.5, 4.0, None),
}
START_V22 = {"T1 외식 식자재": [(0.34, (21, 24)), (0.33, (24, 27)), (0.33, (28, 30))],
             "T2 급식 납품": [(1.0, (3.5, 5.0))],
             "T3 프랜차이즈": [(0.55, (16, 24)), (0.20, (3, 5)), (0.25, (7, 12))],
             "T4 편의점": [(0.5, (5, 6)), (0.5, (15, 19))],
             "T5 새벽배송": [(1.0, (23, 25))],
             "T6 3PL 간선": [(0.7, (22, 27)), (0.3, (8, 16))],
             "T7 축산·육가공": [(0.5, (20, 26)), (0.5, (4, 8))]}
P2COMP_V22 = {"T1 외식 식자재": 0.45, "T2 급식 납품": 0.3, "T3 프랜차이즈": 0.6, "T4 편의점": 0.7, "T5 새벽배송": 0.3,
              "T6 3PL 간선": 0.1, "T7 축산·육가공": 0.1}              # 칸막이 2칸 비율(F 0-3, 추정)
CENTER_WAIT_V22 = {"T6 3PL 간선": (0.4, 60.0, 480.0)}               # 센터·도크 대기(확률, 최소, 최대 분; D: 1~8시간)
CHILLED_MIX_V22 = {"T1 외식 식자재": {"조리식품": .25, "엽채류": .30, "가금육": .20, "우유": .15, "진공 적색육": .10},
                   "T2 급식 납품": {"엽채류": .40, "가금육": .20, "진공 적색육": .10, "우유": .15, "조리식품": .15},
                   "T3 프랜차이즈": {"가금육": .45, "조리식품": .30, "우유": .25},
                   "T4 편의점": {"조리식품": .55, "우유": .35, "엽채류": .10},
                   "T5 새벽배송": {"엽채류": .30, "조리식품": .30, "우유": .20, "가금육": .20},
                   "T6 3PL 간선": {"우유": .35, "조리식품": .25, "진공 적색육": .20, "가금육": .20},
                   "T7 축산·육가공": {"진공 적색육": .60, "가금육": .40}}
# 하차 뒤 인계까지 지상 대기(분)와 포장 보호 배수(E 5.3, 추정): 급식 대면 검수 5~20, 직입고 1~5, 편의점 3~15, 새벽배송 문 앞(보냉 포장)
STAGE_V22 = {"T1 외식 식자재": ((1, 5), 1.0), "T2 급식 납품": ((5, 20), 1.0), "T3 프랜차이즈": ((1, 5), 1.0),
             "T4 편의점": ((3, 15), 1.0), "T5 새벽배송": ((60, 480), 4.0), "T6 3PL 간선": ((10, 30), 1.0),
             "T7 축산·육가공": ((1, 5), 1.0)}
PROBE_V22 = {"F": 0.60, "M": 0.15, "RT": 0.25}      # 센서 위치: 냉각기 근처(저온 편향)·중앙·문 쪽 위(규정형). 비율은 위밋 확인 필요(E 7장)
PROBE_GAIN = {"F": (0.3, 0.6), "M": (0.6, 0.9), "RT": (0.9, 1.2)}
PRECOOL_CAP_MIN = {"chilled": 30.0, "frozen": 50.0}   # 이 안에 범위로 들어오면 '식히는 중'(정상), 못 들어오면 '예냉 실패'(엔진 E4와 같은 기준)
# 예냉 부족(실데이터, 경과 0부터 기록 있는 채널)''')

rep("def _stops(rng, route, dur_min):\n    share, drops, day_h, stop_med, door_lam, door_med, _ = ROUTES[route]",
    "def _stops(rng, route, dur_min, table=None):\n    table = table or ROUTES\n    share, drops, day_h, stop_med, door_lam, door_med, _ = table[route]")
rep('''    if route == "3PL 간선·지선" and rng.random() < 0.15 and dur_min > 120:     # 센터 하차 대기 1~4시간(일부만)
        s = rng.uniform(dur_min * 0.3, dur_min * 0.7); d = min(rng.uniform(60, 240), dur_min - s - 5)''',
    '''    cw = CENTER_WAIT_V22.get(route) if table is ROUTES_V22 else ((0.15, 60.0, 240.0) if route == "3PL 간선·지선" else None)
    if cw and rng.random() < cw[0] and dur_min > 120:     # 센터 하차 대기(v1·v2: 3PL 15%·1~4시간, v2.2: T6 40%·1~8시간)
        s = rng.uniform(dur_min * 0.3, dur_min * 0.7); d = min(rng.uniform(cw[1], cw[2]), dur_min - s - 5)''')
rep("def _doors(rng, route, stops):\n    _, _, _, _, lam, med, _ = ROUTES[route]",
    "def _doors(rng, route, stops, table=None):\n    _, _, _, _, lam, med, _ = (table or ROUTES)[route]")

rep('''    route = rng.choice(list(ROUTES), p=[v[0] for v in ROUTES.values()])
    site = rng.choice(sites)
    wsite = W[W.site == site]
    days = wsite.time.dt.normalize().unique()
    day = pd.Timestamp(rng.choice(days[:-1]))
    h0, h1 = ROUTES[route][6]
    start = day + pd.Timedelta(hours=float(rng.uniform(h0, h1)))''',
    '''    v22 = policy == "v2.2"
    two_comp0 = len(set(kinds.values())) == 2
    if v22:
        # 칸 구성은 실제 배경 그대로이므로, 유형은 '이 칸 구성일 때의 유형 확률'로 뽑는다: P(유형|칸) ∝ 비중 × P(칸|유형)
        TAB = ROUTES_V22
        pw = np.array([v[0] * (P2COMP_V22[k] if two_comp0 else 1 - P2COMP_V22[k]) for k, v in TAB.items()])
        route = rng.choice(list(TAB), p=pw / pw.sum())
    else:
        TAB = ROUTES
        route = rng.choice(list(ROUTES), p=[v[0] for v in ROUTES.values()])
    site = rng.choice(sites)
    wsite = W[W.site == site]
    days = wsite.time.dt.normalize().unique()
    day = pd.Timestamp(rng.choice(days[:-2] if v22 else days[:-1]))      # v2.2: 자정 넘는 출발(최대 30시) 대비
    if v22:
        mixs = START_V22[route]
        h0, h1 = mixs[rng.choice(len(mixs), p=[m[0] for m in mixs])][1]
    else:
        h0, h1 = ROUTES[route][6]
    start = day + pd.Timedelta(hours=float(rng.uniform(h0, h1)))''')

rep('''    stops = _stops(rng, route, dur_min)
    if v2:''', '''    stops = _stops(rng, route, dur_min, TAB)
    stops_sched = [x[:] for x in stops]                       # v2.2 화물 층용: 주입으로 솎기 전 전체 일정
    if v2:''')
rep("    doors = _doors(rng, route, stops)\n", "    doors = _doors(rng, route, stops, TAB)\n")
rep('''    for s, e, deg in doors:
        target = "all" if not two_comp else rng.choice(["chilled", "frozen", "all"], p=[0.5, 0.3, 0.2])
        ev.append((target, "door_open", s, e, dict(degree=deg, minutes=round(e - s, 1))))''',
    '''    # v2.2: 문 열기 전에 냉동기를 끄는 것은 제조사 권장 절차(TK V-Series, GCCA; 국내 하역 관찰 — 조사 A·D·E) → 정상 운영(문 개방의 일부).
    #       기사마다 그렇게 하는 비율이 다르다. 문을 닫은 채 정차 내내 끄는 습관(off_habit)만 '정차 중 냉동기 정지'(대응 필요)로 남긴다.
    p_unload_off = float(rng.uniform(0.3, 0.9)) if (v22 and drive != "EV") else 0.0
    for s, e, deg in doors:
        target = "all" if not two_comp else rng.choice(["chilled", "frozen", "all"], p=[0.5, 0.3, 0.2])
        uoff = bool(v22 and rng.random() < p_unload_off)
        if uoff:
            unit_on[tidx(s):tidx(e)] = 0
        ev.append((target, "door_open", s, e, dict(degree=deg, minutes=round(e - s, 1), **({"unit_off": True} if uoff else {}))))''')

rep("            gain = rng.uniform(0.5, 1.0) if j == 0 else rng.uniform(0.3, 0.9)",
    '''            if v22:
                pzone = rng.choice(list(PROBE_V22), p=list(PROBE_V22.values())) if j == 0 else ("RT" if probe_zone.get(comp_chs[0]) == "F" else "F")
                probe_zone[ch] = str(pzone)
                gain = rng.uniform(*PROBE_GAIN[pzone])
            else:
                gain = rng.uniform(0.5, 1.0) if j == 0 else rng.uniform(0.3, 0.9)''')
rep("    info_ch, out_rows = {}, []", "    info_ch, out_rows = {}, []\n    probe_zone, cool_w = {}, {}")
rep('''        w_min = ph.to_minutes(t_s, ph.probe(w_cool, 1.0, 1.5, DT), "mean")''',
    '''        w_min = ph.to_minutes(t_s, ph.probe(w_cool, 1.0, 1.5, DT), "mean")
        cool_w[comp] = w_min''')
rep('''            ev.append((comp, "precool", 0.0, end, dict(start_excess=round(T_a0 - up, 1))))''',
    '''            ev.append((comp, "precool", 0.0, end, dict(start_excess=round(T_a0 - up, 1),
                                                        recovered_in_cap=bool(end <= PRECOOL_CAP_MIN[comp]))))''')
rep("    return G, rows, info\n", '''    if v22:
        info["probe_zones"] = ",".join(f"ch{c}:{z}" for c, z in sorted(probe_zone.items()))
        info["_ctx"] = dict(route=route, dur_min=dur_min, probe_zone=probe_zone,
                            drops=[(a, b) for a, b, k in stops_sched if k == "drop"],
                            doors=[(a, b) for a, b, _d in _doors(np.random.default_rng([rates.get("_seed", 0), i, 7]), route, stops_sched, TAB)],
                            T_amb_min=ph.to_minutes(t_s, T_amb, "mean"), cool_w_min=cool_w,
                            items={"chilled": CHILLED_MIX_V22[route], "frozen": {"냉동식품": 1.0}},
                            stage_min=STAGE_V22[route][0], pack_mult=STAGE_V22[route][1],
                            single_evap=bool(two_comp and np.random.default_rng([rates.get("_seed", 0), i, 8]).random() < 0.3))
    return G, rows, info
''')
rep('''            mix = CHILLED_ITEM_MIX[route]''', '''            mix = CHILLED_MIX_V22[route] if v22 else CHILLED_ITEM_MIX[route]''')
open(p, "w", encoding="utf-8").write(s)
print("patched")
