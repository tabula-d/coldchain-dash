"""근거 기반 손실 금액 모델 (이도겸, 2026-11-28). 손실 금액 시나리오(과제 최종 결과물 ②)의 본 계산.

원칙: 단계마다 가장 강한 근거를 쓰고, 근거가 없는 값은 [가정]으로 표시하고 범위로 흔든다. 가상데이터를 거치지 않는다.
  손실 = 실데이터 공기 온도(노출) → 제품 온도(문헌 반응 속도) → 피해(문헌·법령 기준) → 손실 경로·부담 주체 → 화물 가치 대비 %
근거 노트: 이도겸/조사노트/P_손실금액_근거_2026-11-28.md (조사 다섯 갈래 요약)

1) 노출: 위밋 실데이터 채널 운행의 기록 온도(±100℃ 밖 제거, 15분 이하 빈칸은 직선으로 잇고 더 긴 빈칸은 직전 값 유지 [가정]).
   센서 하나가 칸 공기를 대표한다고 본다. 위치 차이는 position_offset(℃)으로 민감도(So 2021: 0.5톤 탑차 위·아래 > 3℃).
2) 제품 온도: 겉면 → 속 2단계 지연(Jedermann 2013, 1차 지연은 안 맞고 2차가 맞음). 상자 겉면 τs·속 τc(분), 바깥 상자 기준.
   안쪽 상자는 겉면 τ × inner_mult(문헌 위치 차이 4~20배 이상, 기본 4). 냉동의 τ는 잠열이 섞인 겉보기 값이라 잠열 배수를 따로 곱하지 않는다.
3) 시작 제품 온도: 냉장품 3℃, 냉동품 −18℃(창고에서 적정 온도로 상차, HACCP 별표1 '적정 온도 유지 후 상차') [가정: 냉장 ±2℃].
4) 인계 시각: 배송지마다 내리므로 30분 뒤 ~ 운행 끝 사이 10분 간격에 고르게 평균한다 [가정: 착지 고른 분포].
5) 손실 경로(상자 단위, 인계 시점):
   A 검수 반품(검수형 거래처: 급식 등) — 겉면 온도 > 한계: 냉장 10℃(식품공전 냉장 상한, 학교급식 검수 냉장 10℃), 급식 육류·생선 5℃,
     냉동 −15℃(EU 89/108 운송 중 +3℃). 전량 반품, 부담 = 공급사(화주). 검수 없는 거래처는 이 경로가 없다.
   B 안전 폐기 — 바로 먹는 식품(조리식품·우유)만: 속 > 5℃ 누적 4시간(FDA Food Code 3-501.19, FSANZ 2h/4h). 부담 = 수령처(또는 클레임 시 운송인).
     생육·채소·생선은 조리 전 가열하므로 이 규칙을 쓰지 않는다(근거 조사: 5~10℃ 4시간은 리스테리아 지연기 38~104시간보다 훨씬 짧다).
   C 해동 — 냉동품 겉면 > 초기 동결점(육류 −1℃, 아이스크림류 −3℃): 해동품의 냉동 유통·재냉동 금지(식품공전) → 전손. 부담 = 수령처 클레임 → 운송인(상법 135조 과실 추정).
   D 동결 피해 — 엽채 겉면 < −0.3℃(상추·시금치 동결점, 피해는 시간보다 '얼었는가'로 정해짐: Levitt 1980) → 겉잎 피해 부분 손실 freeze_frac [가정 0.3].
   E 유통기한 단축(숨은 손실) — 속 온도로 계산한 유통기한 초과 소모 dF(기준 온도 대비, Q10 모델) × 상자 가치. 수령처가 판매 기간을 잃는다.
     검수로 드러나지 않아 운송사·공급사는 모른다. 'dF 10%면 전손' 같은 문턱은 근거가 없어 쓰지 않는다(소모한 만큼 가치가 준다고 본다:
     품질 저하를 비용으로 보는 배송 최적화 문헌 Stellingwerf 2021 등의 방식).
   한 상자에 여러 경로가 걸리면 앞 순서(A > C > B > D > E)의 하나만 센다(이중 계산 방지).
6) 화물 구성(금액 비중): 외식업체 식재료비 구성(농식품부·KREI 「2025 외식업체 경영실태 조사」 표 105, 상온 품목 제외 후 재정규화)
   가공 37·육류 29·채소 16·수산 13·과일 5%. 하위 분할은 [가정]: 가공 = 조리식품·유제품(냉장) 50 / 냉동식품 50, 육류 = 적색육 70 / 가금 30,
   채소 = 엽채 40 / 과채·근채 60, 과일 = 과채와 같은 모델. 냉장 칸에는 냉장 품목만, 냉동 칸에는 냉동 품목만 싣는다
   (칸의 실제 운행 수준이 반대 온도대면 품목을 바꾼다: 냉장 칸 중앙 ≤ −5℃면 냉동품, 냉동 칸 중앙 ≥ −5℃면 냉장품).
7) 화물 가치(분모·금액 환산): 1톤 탑차 운행당 적재 600~700 kg(소형 화물차 적재율 58%, 국가교통조사) × 혼합 단가 약 6,800원/kg(같은 보고서 표 148·149)
   ≈ 410만~480만 원. 단가는 외식업체 구매가 = 도착지 가격(상법 137조 배상 기준과 같다).
"""
import numpy as np
import pandas as pd

# 품목 모델: 금액 비중(외식 기준, 냉장/냉동 각각 안에서 다시 정규화), 겉면 τ(분, 바깥 상자), 속 τ(분), 유통기한 기준온도·기준 유통기한(h)·Q10,
#  바로 먹는 식품 여부(안전 4시간 규칙), 동결점(냉장품, 동결 피해) 또는 초기 동결점(냉동품, 해동), 검수 한계(급식/일반)
ITEMS = {
    # name: (온도대, 비중, τs, τc, T_ref, SL_h, Q10, RTE, 동결점, 급식 한계, 일반 한계)
    "조리식품·유제품": ("chilled", 0.37 * 0.5, 60, 360, 5.0, 168.0, 3.5, True, None, 10.0, 10.0),   # 조리식품 5℃ 168h(FDA 3-501.17), 우유 Q10 8~10은 민감도
    "적색육(진공)": ("chilled", 0.29 * 0.7, 90, 600, 2.0, 696.0, 3.5, False, None, 5.0, 10.0),      # Mack 2014, Rood(돼지 −0.5℃ 82일)
    "가금육": ("chilled", 0.29 * 0.3, 90, 600, 4.0, 156.0, 4.7, False, None, 5.0, 10.0),            # Albrecht 2019, Bruckner 2013(Q10 3~4.7)
    "엽채류": ("chilled", 0.16 * 0.4, 45, 240, 5.0, 336.0, 2.9, False, -0.3, 10.0, 10.0),           # Kornienko 2020 겉면 τ≈45분, Q10 2.8~3.0
    "과채·근채·과일": ("chilled", 0.16 * 0.6 + 0.05, 90, 480, 5.0, 336.0, 2.5, False, -0.5, 10.0, 10.0),   # [가정] 엽채 유통기한 차용
    "수산(냉장)": ("chilled", 0.13, 120, 600, 0.0, 288.0, 3.0, False, -1.0, 5.0, 10.0),             # 냉장 생선 0℃ 약 12일 [가정 범위 10~15일]
    "냉동식품": ("frozen", 0.37 * 0.5 + 0.29 * 0.0, 150, 1200, None, None, None, False, -1.0, -15.0, -15.0),   # CSIRO 2007 겉면 2~2.7h, 속 16~30h
}
TAU_LIT = {                                                       # 문헌 측정 범위(분): (겉면 τs 범위, 속 τc 범위). 측정 없는 쪽은 넓게 둠
    "엽채류": ((45, 45), (0, 1e9)),                              # Kornienko 2020 겉면 τ≈45분(한 값)
    "냉동식품": ((120, 162), (960, 1800)),                       # CSIRO 2007 겉면 2~2.7h, 속 16~30h
}
CARGO_VALUE_WON = (4_100_000, 4_800_000)


def _prep_series(t, T, gap_lin=15.0):
    t = np.asarray(t, float); T = np.asarray(T, float)
    T = np.where(np.abs(T) < 100, T, np.nan)
    ok = np.isfinite(T)
    if ok.sum() < 10:
        return None, None
    grid = np.arange(np.floor(t[ok].min()), np.ceil(t[ok].max()) + 1, 1.0)
    s = pd.Series(np.interp(grid, t[ok], T[ok]))
    # 15분 넘는 빈칸은 직선 대신 직전 값 유지
    tok = t[ok]
    gaps = np.flatnonzero(np.diff(tok) > gap_lin)
    for g in gaps:
        a, b = tok[g], tok[g + 1]
        m = (grid > a) & (grid < b)
        s[m] = T[ok][g]
    return grid, s.to_numpy()


def _two_node(Ta, tau_s, tau_c, T0):
    n = len(Ta); Ts = np.empty(n); Tc = np.empty(n); s = c = float(T0)
    a_s, a_c = 1 - np.exp(-1.0 / tau_s), 1 - np.exp(-1.0 / tau_c)
    for k in range(n):
        Ts[k] = s; Tc[k] = c
        s += (Ta[k] - s) * a_s
        c += (s - c) * a_c
    return Ts, Tc


def item_outcome(grid, Ta, item, school=False, p=None):
    """한 칸 운행 × 한 품목: 인계 시각마다 경로별 손실 비율을 내고 평균한다(상자 바깥·안쪽 반반)."""
    p = p or {}
    zone, w, tau_s, tau_c, T_ref, SL, Q10, rte, fz, lim_sch, lim_gen = ITEMS[item]
    tau_s = tau_s * p.get("tau_scale", 1.0); tau_c = tau_c * p.get("tau_scale", 1.0)
    if p.get("tau_lit_clamp") and item in TAU_LIT:              # 변경 21(보고만): 반응 시간 흔들기를 측정값이 있는 품목은 문헌 범위 안으로
        (s0, s1), (c0, c1) = TAU_LIT[item]
        tau_s = min(max(tau_s, s0), s1); tau_c = min(max(tau_c, c0), c1)
    if item == "엽채류":
        Q10 = p.get("q10_leafy", Q10)
    if item == "가금육":
        Q10 = p.get("q10_poultry", Q10)
    T0 = -18.0 if zone == "frozen" else p.get("T0_chilled", 3.0)
    Ta = Ta + p.get("position_offset", 0.0)
    lim = lim_sch if school else lim_gen
    PATHS = ("A_검수반품", "B_안전폐기", "C_해동", "D_동결피해", "E_유통기한단축")
    SEGS = ("출발 30분", "운송 중", "도착 30분")
    out = {k: 0.0 for k in PATHS}
    seg_out = {(k, sg): 0.0 for k in PATHS for sg in SEGS}           # 손실이 '어느 구간에서 생겼나'(운행 시간 구간)
    rej_any = np.zeros(0)
    n = len(Ta)
    seg_of = np.where(np.arange(n) < 30, 0, np.where(np.arange(n) >= n - 30, 2, 1))
    # 점검: 마지막 30분은 마지막 하역 뒤(운행 종료 처리)일 수 있어 기본은 인계 시각에서 뺀다(include_end=True면 포함, 민감도)
    end_cut = 0 if p.get("include_end", False) else 30
    hs = np.arange(30, max(n - end_cut, 31), 10)
    ho = p.get("handover")                                  # 시뮬레이터: 실제 정차(하역) 시각(분) 목록 — 고른 분포 가정 대신(사전 등록 변경 6)
    if ho is not None:
        hs = np.clip(np.asarray(ho, int), 0, n - 1)
        if not len(hs):
            return out, seg_out, np.zeros(0)
    elif not len(hs) or n - end_cut <= 30:
        return out, seg_out, np.zeros(0)
    pol = p.get("policy", {})
    hpos = np.arange(len(hs))                                # 검토 8: 인계 시각의 원래 위치(정책으로 잘라도 반품 착지 위치를 맞게)
    n_full = len(hs)
    if item in pol.get("early", ()):                       # 정책: 이 품목을 운행 앞쪽 배송지에서(인계 시각 앞 절반)
        hpos = hpos[: max(1, len(hs) // 2)]; hs = hs[: max(1, len(hs) // 2)]
    elif pol.get("early") and pol.get("late_others", True):  # 다른 품목은 그만큼 뒤로 밀린다(배송지 수는 그대로)
        hpos = hpos[len(hs) // 2:] if len(hs) > 1 else hpos; hs = hs[len(hs) // 2:] if len(hs) > 1 else hs
    w_pos = pol.get("pos_weight", {}).get(item, (0.5, 0.5))   # (바깥, 안쪽) 비중. 현행 반반
    if item == "엽채류" and pol.get("leafy_off_evap"):
        Ta = Ta + pol.get("leafy_off_evap", 0.0)            # 냉각기 앞을 피하면 그만큼 덜 차다(So 2021: 위치 차이 수 ℃, 크기는 민감도)
    rej_any = np.zeros(n_full if ho is not None else len(np.arange(30, max(n - end_cut, 31), 10)))                              # 전체 인계 시각 격자 기준(정책으로 품목마다 인계 시각이 달라도 맞춰 세기)
    for (pos, mult), wp in zip((("바깥", 1.0), ("안쪽", p.get("inner_mult", 4.0))), w_pos):
        if wp <= 0:
            continue
        Ts, Tc = _two_node(Ta, tau_s * mult, tau_c, T0)
        cumhot = np.cumsum(Tc > p.get("rte_limit", 5.0)) / 60.0  # 속 5℃ 초과 누적 시간(h). rte_limit: 국내 냉장 기준(10℃) 민감도(변경 13-2)
        if zone == "chilled":
            rate = Q10 ** ((Tc - T_ref) / 10.0) / SL
            dF = np.cumsum(np.maximum(rate - 1.0 / SL, 0.0) / 60.0)    # 기준 온도 대비 초과 소모(기준보다 차가운 시간은 0으로)
            frozen_inj = np.cumsum(Ts < fz) > 0 if fz is not None else np.zeros(len(Ts), bool)
        if zone == "chilled":
            dinc = np.r_[dF[0], np.diff(dF)]
        for j, h in enumerate(hs):
            k = int(h)
            if school and Ts[k] > lim:
                out["A_검수반품"] += wp; seg_out[("A_검수반품", SEGS[seg_of[k]])] += wp; rej_any[hpos[j] if ho is not None else (k - 30) // 10] = 1.0; continue
            if zone == "frozen":
                above = np.flatnonzero(Ts[: k + 1] > p.get("thaw_c", fz))
                if len(above):
                    out["C_해동"] += wp; seg_out[("C_해동", SEGS[seg_of[above[0]]])] += wp
                continue
            if rte and cumhot[k] >= 4.0:
                k4 = int(np.argmax(cumhot >= 4.0))
                out["B_안전폐기"] += wp; seg_out[("B_안전폐기", SEGS[seg_of[k4]])] += wp; continue
            if frozen_inj[k]:
                kf = int(np.argmax(frozen_inj))
                ff = wp * p.get("freeze_frac", 0.3)
                out["D_동결피해"] += ff; seg_out[("D_동결피해", SEGS[seg_of[kf]])] += ff; continue
            e = wp * min(float(dF[k]), 1.0)
            out["E_유통기한단축"] += e
            if dF[k] > 0:
                part = np.bincount(seg_of[: k + 1], weights=dinc[: k + 1], minlength=3)
                part = part / max(part.sum(), 1e-12)
                for si, sg in enumerate(SEGS):
                    seg_out[("E_유통기한단축", sg)] += e * part[si]
    return {k: v / len(hs) for k, v in out.items()}, {k: v / len(hs) for k, v in seg_out.items()}, rej_any


def channel_loss(t, T, kind, school=False, p=None):
    """한 칸 운행: 품목 구성(금액 비중)으로 가중한 '화물 가치 대비 손실 비율'과 경로별 몫."""
    grid, Ta = _prep_series(t, T)
    if grid is None:
        return None
    med = float(np.nanmedian(Ta))
    zone = "frozen" if (kind == "frozen" and med < -5) or (kind == "chilled" and med <= -5) else "chilled"
    mix = (p or {}).get("mix")                                  # v2: 유형별 품목 구성(조사 F, 비중 A). 없으면 외식 구성(기존)
    items = {k: (v if not mix else (v[0], mix.get(k, 0.0)) + tuple(v[2:])) for k, v in ITEMS.items() if v[0] == zone}
    items = {k: v for k, v in items.items() if v[1] > 0} or {k: v for k, v in ITEMS.items() if v[0] == zone}
    wsum = sum(v[1] for v in items.values())
    res = {k: 0.0 for k in ("A_검수반품", "B_안전폐기", "C_해동", "D_동결피해", "E_유통기한단축")}
    segs, rej = {}, None
    for it, v in items.items():
        o, so, ra = item_outcome(grid, Ta, it, school, p)
        for k in res:
            res[k] += v[1] / wsum * o[k]
        for k, val in so.items():
            segs[k] = segs.get(k, 0.0) + v[1] / wsum * val
        rej = ra if rej is None else np.maximum(rej, ra)
    res["합계"] = sum(res.values())
    for (path, sg), val in segs.items():
        res[f"구간|{path}|{sg}"] = val
    res["반품_착지비율"] = float(rej.mean()) if rej is not None and len(rej) else 0.0   # 배송지 중 한 품목이라도 반품되는 비율(재배송 필요)
    res["goods_zone"] = zone; res["median_air"] = round(med, 2); res["hours"] = round(len(Ta) / 60, 2)
    return res


def run_real(L, school=False, p=None, channels=None):
    """실데이터 long 표(vid, ch, kind, t_min, T, missing)의 모든 칸 운행. 반환: 칸 운행별 손실 표."""
    rows = []
    X = L[~L["missing"].astype(bool)] if "missing" in L else L
    for (v, ch), g in X.sort_values(["vid", "ch", "t_min"]).groupby(["vid", "ch"], sort=False):
        if channels is not None and (v, ch) not in channels:
            continue
        r = channel_loss(g.t_min.values, g["T"].values, g.kind.iat[0], school, p)
        if r is not None:
            rows.append(dict(vid=v, ch=ch, kind=g.kind.iat[0], **r))
    return pd.DataFrame(rows)
