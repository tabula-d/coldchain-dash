import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100])
    s = s.replace(a, b)


rep('POLICY = "v2"', 'POLICY = "v2.2"          # v1 = v1.1 재현, v2 = v2.1(센서 신호 사실감 보완), v2.2 = v2.1 + 배송 유형·센서 위치·하역 중 OFF·화물 층')
rep('VERSION = "synth-v2.1 (2026-11-27, v2 + 공기-화물·내벽 결합 100~400 W/K: 사건 뒤 회복 속도를 실데이터에 맞춤)"',
    'VERSION = "synth-v2.2 (2026-11-27, v2.1 + 배송 유형 7개·센서 위치·하역 중 냉동기 OFF·화물 층(적재 위치·품목 노출)·예냉/대응 필요 정답)"')
rep('''    used = []
    for i in range(n):
        j = rng.choice(len(bgs), p=w) if pick is None else pick[i]
        used.append(j)
        bg = by_vid[bgs[j]]
        G, ev, info = make_trip(i, bg, rng, W, sites, rates, agg, donors, policy)
        Ls.append(G); E += ev; T.append(info)
    pick = used''', '''    used, C = [], []
    rates["_seed"] = seed
    for i in range(n):
        j = rng.choice(len(bgs), p=w) if pick is None else pick[i]
        used.append(j)
        bg = by_vid[bgs[j]]
        G, ev, info = make_trip(i, bg, rng, W, sites, rates, agg, donors, policy)
        ctx = info.pop("_ctx", None)
        if ctx is not None:                                   # v2.2 화물 층(센서 신호와 다른 난수 → 센서 데이터는 그대로)
            from 이도겸.synth import cargo
            C += cargo.simulate_trip(G, ctx, np.random.default_rng([seed, i, 9]))
        Ls.append(G); E += ev; T.append(info)
    pick = used''')
rep('''        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)''',
    '''        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if C:
            from 이도겸.synth import cargo
            Cd = pd.DataFrame(C)
            Cd.to_csv(os.path.join(out_dir, "cargo.csv"), index=False, encoding="utf-8-sig")
            head, tabs = cargo.summarize(Cd)
            with open(os.path.join(out_dir, "cargo_summary.txt"), "w", encoding="utf-8") as f:
                f.write("[화물 층: 위치를 반영한 손실 vs 센서만 본 손실(같은 상자)]\\n" + json.dumps(head, ensure_ascii=False) + "\\n")
                for k, v in tabs.items():
                    f.write(f"\\n[{k}]\\n" + v.to_string(index=False) + "\\n")
            meta["cargo"] = head''')
# needs_action
rep('''    E["scored"] = ~E.type.isin(["bg_episode", "data_gap"]) & ~E.overlap''',
    '''    E["scored"] = ~E.type.isin(["bg_episode", "data_gap"]) & ~E.overlap
    # v2.2 '대응이 실제로 필요했나'(반사실 근사, 조사 B 3장): 알림 필요 사건 중
    #  - 예냉: 냉장 30·냉동 50분 안에 범위로 못 들어옴(엔진 E4 기준) / 식히는 중이면 정상
    #  - 그 밖: 범위 밖으로 나갔거나 배경 대비 2℃ 이상 벌어짐(관측 가능 기준 1℃보다 엄격)
    rec = E.params.apply(lambda p: json.loads(p).get("recovered_in_cap") if isinstance(p, str) else None)
    E["needs_action"] = E.type.isin(list(SHOULD_ALERT)) & np.where(
        E.type.eq("precool"), rec.eq(False), E.caused_out.astype(bool) | (E.max_delta_c >= 2.0))''')
rep('choices=["v1", "v2"], help="v1 = 동결된 이전 생성 규칙(재현용)")', 'choices=["v1", "v2", "v2.2"], help="v1 = v1.1 재현, v2 = v2.1, v2.2 = 기본")')
rep("        rates.update(RATES_V2[mode])", "        rates.update(RATES_V2[mode])            # v2와 v2.2가 같이 쓴다")
open(p, "w", encoding="utf-8").write(s)
print("patched")
