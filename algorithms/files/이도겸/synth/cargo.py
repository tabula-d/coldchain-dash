"""화물 층(v2.2, 2026-11-27): 적재 위치·하역 순서·품목별 겉면/속 온도 → 품목 단위 노출·손실.

센서 신호(synthetic_trips.csv)는 바꾸지 않는다. 그 위에 '같은 칸 안에서도 상자마다 받는 온도가 다르다'를 얹는다.
근거는 research_notes/위밋 가상데이터 보완 조사/E_적재위치_하역관행_품목온도.md(0·5장)이고, 값은 대부분 추정이다.

- 구역: 앞(냉각기)·중·뒤(문) × 위·아래 = 6구역. 구역 공기 = 센서 값 − 센서 구역 오프셋 + 그 구역 오프셋 + 문 개방 노출.
  국내 탑차 8대 실측에서 같은 칸 구역 차이는 냉장 평균 2.4℃(최대 5.35), 가장 따뜻한 곳은 문 쪽 중앙(박명수·박경진 2017).
  기록계 센서는 냉각기 흡기구 쪽이라 공간온도보다 모두 낮게 기록됐다(같은 논문) → 센서 구역 F형이 기본(60%, 추정).
- 적재: 마지막 거래처를 가장 안쪽(앞)에, 첫 거래처를 문 쪽에(역순). 무거운 품목은 아래, 가벼운 품목은 위. 20%는 규칙을 어김.
  드롭마다 남은 상자의 깊이를 다시 매긴다(하역 프론트가 문 쪽으로 다가옴).
- 하역: 각 드롭에서 그 거래처 상자가 내려지고, 지상 대기(staging) 동안 외기에 노출된 뒤 인계된다.
  인계 시점 겉면온도를 학교급식 검수 기준(냉장 10℃, 육류 5℃, 냉동은 '냉동 상태' = −12℃ 이하로 둠)과 비교한다.
- 상차: 출발 전 20~60분 문을 연 채 싣는다(냉동기 OFF 또는 ON). 먼저 실은 상자(마지막 거래처)가 오래 노출된다.
  제품 초기온도 = 기준 + Δ(80%: 0~2℃, 20%: 2~6℃).
- 제품온도: 겉면 Ts는 구역 공기로 τs, 속 Tc는 겉면으로 τc. 겉면·모서리 상자는 τs×0.5, 안쪽은 ×2.5.
- 손실: 유통기한 초과 소모(dF)와 4시간 규칙은 속온도(Tc)로, 동결은 겉면(엽채류 −0.8℃, 우유 −0.55℃ 아래 누적 30분)으로,
  냉동은 겉면 최고값으로(−10℃ 초과 부분, −2℃ 초과 = 겉면 해동 전손, 추정). 출발 제품온도는 품목 목표 쪽(ITEM_BASE). 같은 상자를 '센서 값 하나'로 계산한 손실도 나란히 낸다
  (지금 손실 시나리오가 쓰는 방식 = 칸 전체가 센서 온도, τ 냉장 120·냉동 150분).
"""
import numpy as np
import pandas as pd

from coldeye.loss.product import (TAU_MIN, excess_consumption, hours_above, initial_product_temp, loss_fraction,
                                  product_temp, tphc_threshold)

ZONES = ["FT", "FB", "MT", "MB", "RT", "RB"]
# 냉동기 가동 중 구역 오프셋(℃, 칸 평균 대비) 범위 — E 5.1(추정, 박명수·So·Jedermann·Kornienko 방향)
OFF_ON = {"FT": (-3.0, -1.0), "FB": (-1.5, -0.5), "MT": (-0.3, 0.3), "MB": (-0.3, 0.3), "RT": (0.5, 2.0), "RB": (1.0, 3.0)}
# 문 개방 노출: (이득 g, 반응 시간상수 분) — 문 쪽 위는 2분 안에 외기, 아래는 지연(Kornienko 2020), 앞쪽은 작게(추정)
DOOR_G = {"RT": (1.0, 1.0), "RB": (0.9, 7.0), "MT": (0.7, 4.0), "MB": (0.6, 5.0), "FT": (0.35, 6.0), "FB": (0.3, 7.0)}
DOOR_DECAY_MIN = 3.0                       # 문 닫은 뒤 구역 노출이 빠지는 시간상수(실데이터 상승 사건 절반 회복 2분)
PROBE_ZONE = {"F": "FT", "M": "MT", "RT": "RT"}
# 품목: (겉면 τs 분 범위, 속 τc 분 범위, 무거움, 동결점 ℃ 또는 None, 인계 검수 한계 ℃) — E 4·5.5(근거 등급은 노트)
ITEM = {"엽채류": ((40, 90), (120, 240), False, -0.8, 10.0),
        "우유": ((120, 240), (300, 600), True, -0.55, 10.0),
        "가금육": ((30, 90), (240, 900), True, None, 5.0),
        "진공 적색육": ((30, 90), (240, 900), True, None, 5.0),
        "조리식품": ((20, 60), (120, 360), False, None, 10.0),
        # v2.5 국산 과채·근채(무·오이·대파·고추 등): 동결점 −0.5℃(H42 박종우 외 2016 17종 중 채소 −0.3~−0.7의 중앙).
        #  엽채류보다 무겁고 덩어리가 커서 반응이 느리다(τ 추정). 유통기한 소모는 coldeye 품목표에 없어 엽채류 값을 빌린다(SL_ALIAS)
        "국산 과채·근채": ((60, 150), (180, 480), True, -0.5, 10.0),
        "냉동식품": ((120, 180), (600, 1200), True, None, -12.0),
        "냉동식품(혼적)": ((120, 180), (600, 1200), True, None, -12.0)}   # v2.5: 냉장 칸에 같이 실은 냉동식품(H48)
FREEZE_MIN = 30.0
# 품목별 출발 제품온도(℃, 추정): 범위 중앙(5℃)에서 출발하면 육류는 조금만 올라도 인계 기준 5℃를 넘는다 → 품목 목표 쪽으로.
ITEM_BASE = {"가금육": 2.0, "진공 적색육": 1.5, "우유": 3.5, "엽채류": 4.0, "조리식품": 3.5, "국산 과채·근채": 4.0}
SL_ALIAS = {"국산 과채·근채": "엽채류"}      # 유통기한 모델(coldeye.loss.product.ITEMS)에 없는 품목의 대리 품목
ITEM_BASE["냉동식품(혼적)"] = -18.0                 # 냉동 상태로 상차(냉장 칸 기준 온도보다 낮게 시작)
FROZEN_SURF_PARTIAL, FROZEN_SURF_TOTAL = -10.0, -2.0   # 냉동 겉면: −10℃ 초과 부분 손실, −2℃ 초과 = 겉면 해동(식품공전 '해동 금지') 전손(추정)


def item_base(kind, item, lo, up):
    base = initial_product_temp(lo, up)
    return base if kind == "frozen" else min(base, ITEM_BASE.get(item, base))


# v2.5 채소 호흡열(2차 조사): 브로콜리 CO₂ 0℃ 20~22, 5℃ 32~36, 10℃ 76~86 mg/kg·h(USDA Handbook 66, Toivonen & Forney) →
#  10℃ 약 0.24 W/kg, 0→10℃ 약 3.9배. 비열 3.9 kJ/kg·K로 속 온도 상승 속도(℃/분) = A·exp(B·T). 대표값(브로콜리)을 엽채·국산 채소에 쓴다(가정)
RESP_B = np.log(3.9) / 10.0
RESP_A = 0.24 / 3900.0 * 60.0 / np.exp(RESP_B * 10.0)
RESP_ITEMS = {"엽채류", "국산 과채·근채"}


# v2.7 냉동품 잠열(2026-11-28 점검): 언 식품은 −10℃ 위로 가면 얼음이 녹으며 열을 흡수해 잘 안 데워진다.
#  겉보기 비열 c(T) ≈ c_f + L·w·|T_f| / T² (Schwartzberg형, c_f 1.8 kJ/kg·K, 잠열 L 334 kJ/kg, 수분 w 0.7, 초기 동결점 T_f −1℃)
#  → −18℃ 대비 −10℃ 1.6배, −5℃ 4.4배, −3℃ 약 11배, −2℃ 약 24배(상한 25배). 시간상수 τ를 이 배수만큼 늘린다(τ ∝ 열용량).
#  이전에는 −18℃의 τ 그대로 데워져 냉동 겉면 해동(−2℃ 초과 = 전손) 판정이 과대였다.
LATENT_CF, LATENT_LW, LATENT_TF, LATENT_CAP = 1.8, 334.0 * 0.7, -1.0, 25.0


def latent_mult(T):
    if float(T) > LATENT_TF:                        # 점검(v2.7 3차): 동결점(−1℃) 위는 녹은 상태
        return 1.4                                  # 녹은 뒤: 녹은 식품 비열 약 3.5 ÷ 언 식품(−18℃) 2.5
    T = min(float(T), LATENT_TF - 0.5)
    c = LATENT_CF + LATENT_LW * abs(LATENT_TF) / (T * T)
    c18 = LATENT_CF + LATENT_LW * abs(LATENT_TF) / (18.0 * 18.0)
    return float(min(max(c / c18, 1.0), LATENT_CAP))


def _ode(t, T_air, tau_s, tau_c, T0s, T0c, resp=False, latent=False):
    """겉면·속 2절점. t 분(오름차순). 구간마다 겉면을 먼저 지수 갱신하고 그 값으로 속을 갱신하는 순차식(1분 간격이면 오차 작음).
    resp=True면 속 절점에 호흡열. 기준선(dF의 base)에는 호흡열을 넣지 않는다(가정: 정상 운송의 속 온도 상승 약 0.4℃는 손실로 셈)."""
    Ts = np.empty(len(t)); Tc = np.empty(len(t)); s, c = T0s, T0c
    for k in range(len(t)):
        if k:
            dt = max(t[k] - t[k - 1], 0.0)
            ms = latent_mult(s) if latent else 1.0
            mc = latent_mult(c) if latent else 1.0
            s += (T_air[k - 1] - s) * (1 - np.exp(-dt / (tau_s * ms)))
            c += (s - c) * (1 - np.exp(-dt / (tau_c * mc)))
            if resp:
                c += dt * RESP_A * np.exp(RESP_B * min(c, 30.0))
        Ts[k] = s; Tc[k] = c
    return Ts, Tc


def _loss(kind, item, t, Tc, Ts, base, surface_rule=True):
    if kind == "frozen" or item == "냉동식품(혼적)":
        if surface_rule:                                       # 상자 겉면 기준(위치 반영 모델)
            m = float(np.nanmax(Ts))
            if m > FROZEN_SURF_TOTAL:
                return 1.0, "전손(냉동 겉면 해동)", 0.0
            if m > FROZEN_SURF_PARTIAL:
                return 0.2, "부분 손실(냉동 겉면 -10℃ 초과)", 0.0
            return 0.0, "손실 없음", 0.0
        if kind != "frozen":                                  # 냉장 칸 센서만 보는 지금 방식은 혼적 냉동식품을 모른다
            return np.nan, "판단 불가(혼적, 센서만으로 모름)", np.nan     # 독립 점검(8): 0으로 두면 '센서가 놓친 손실'이 구조적으로 부푼다
        f, g = loss_fraction("frozen", tp_max=float(np.nanmax(Tc)))   # 지금 방식(가상 제품온도 하나)
        return f, g, 0.0
    dF = float(excess_consumption(t, Tc, SL_ALIAS.get(item, item), base)[-1])
    h5 = float(hours_above(t, Tc, tphc_threshold(base))[-1])
    f, g = loss_fraction("chilled", dF=dF, h_above5=h5)
    fz = ITEM[item][3]
    if fz is not None:
        dt = np.r_[0, np.diff(t)]
        if float(np.sum(dt * (Ts < fz))) >= FREEZE_MIN:
            return 1.0, "전손(동결)", dF
    return f, g, dF


def zone_air(T_sensor, cool_w, door_open, T_amb, probe_zone, offs, kind):
    """칸 센서 값(분 단위) → 6구역 공기. cool_w: 냉동기 냉각 가중(0~1), door_open: 0/1(문 열림 정도)."""
    pz = PROBE_ZONE[probe_zone]
    out = {}
    n = len(T_sensor)
    # 문 개방 노출(구역별)과 센서 구역이 이미 본 몫
    ex = {}
    for z in ZONES + ["_probe"]:
        g, tau = DOOR_G[pz if z == "_probe" else z]
        e = np.zeros(n); cur = 0.0
        for k in range(n):
            gap = T_amb[k] - T_sensor[k]
            if door_open[k] > 0:
                cur += (g * door_open[k] * gap - cur) * (1 - np.exp(-1.0 / tau))
            else:
                cur *= np.exp(-1.0 / DOOR_DECAY_MIN)
            e[k] = cur
        ex[z] = e
    for z in ZONES:
        o = cool_w * offs[z] + (1 - cool_w) * (0.5 * offs[z] + (0.75 if z.endswith("T") else 0.0))
        o_p = cool_w * offs[pz] + (1 - cool_w) * (0.5 * offs[pz] + (0.75 if pz.endswith("T") else 0.0))
        out[z] = T_sensor - o_p + o + np.maximum(ex[z] - ex["_probe"], 0.0)
    return out


def simulate_trip(G, ctx, rng):
    """한 운행의 상자별 결과 행 목록. G: 생성기 long 행(vid, ch, t_min, T, kind, lower, upper), ctx: make_trip이 넘긴 정보."""
    rows = []
    drops = [d for d in ctx["drops"]] or [(ctx["dur_min"] - 5.0, ctx["dur_min"] - 1.0)]
    K = len(drops)
    for ch, g in G.groupby("ch"):
        g = g.sort_values("t_min")
        if ctx.get("truth") is not None:                       # 점검(2차): 공백으로 지운 구간도 정답 쪽은 실제 온도를 쓴다(보간하지 않음)
            gt = ctx["truth"]; gt = gt[gt.ch == ch].sort_values("t_min")
            g = g.set_index("t_min").reindex(gt.t_min.to_numpy()).reset_index()
            g["T_clean"] = gt.T_clean.to_numpy()
            for c_ in ("vid", "kind", "lower", "upper"):
                g[c_] = g[c_].ffill().bfill()
        t = g.t_min.to_numpy(float)
        # 독립 점검(1): 위치 반영 손실(정답)은 품질 층·센서 치우침·기록 조작 전 온도(T_clean)로, '센서만' 손실은 기록값으로 계산한다
        #  (기록값으로 정답을 내면 −4852 같은 센서 이상값이 '동결 전손'을 만들었다). 기록값의 ±100℃ 밖 값은 지운다(팀 전처리와 같은 뜻)
        T = (g["T_clean"] if "T_clean" in g else g["T"]).to_numpy(float)
        Trec = g["T"].to_numpy(float); Trec = np.where(np.abs(Trec) < 100, Trec, np.nan)
        ok = ~np.isnan(T)
        if ok.sum() < 10:
            continue
        T = np.interp(t, t[ok], T[ok])
        okr = ~np.isnan(Trec)
        Trec = np.interp(t, t[okr], Trec[okr]) if okr.sum() >= 2 else T
        kind = g.kind.iat[0]; lo, up = g.lower.iat[0], g.upper.iat[0]
        # v2.7 점검(독립): 냉장 온도대로 운행하는 '냉동' 칸(운영대 불일치)은 냉장품을 싣는다 → 제품 규칙(출발 온도·손실·잠열·검수)은 냉장 기준(0~10℃)
        gk = ctx.get("goods_kind", {}).get(ch, kind)
        if kind == "frozen" and ctx.get("frozen_as_chilled"):
            gk = "chilled"
        pk, plo, pup = (gk, lo, up) if gk == kind else ((gk, 0.0, 10.0) if gk == "chilled" else (gk, -25.0, -18.0))
        mi = np.clip(np.round(t).astype(int), 0, len(ctx["T_amb_min"]) - 1)
        T_amb = ctx["T_amb_min"][mi]
        cool = ctx["cool_w_min"][kind][np.clip(mi, 0, len(ctx["cool_w_min"][kind]) - 1)]
        door = np.zeros(len(t))
        for d_ in ctx["doors"]:
            s, e = d_[0], d_[1]
            deg = d_[2] if len(d_) > 2 else 1.0
            if len(d_) > 3 and d_[3] not in ("all", kind):
                continue                                          # 두 칸 차량: 다른 칸의 문
            w_ = (t >= s) & (t < e)
            door[w_] = np.maximum(door[w_], deg)
        door = door * ctx.get("door_mult", {}).get(kind, 1.0)        # v2.5: 문 커튼(상자 노출 ×0.75, Tso 2002 공기 상승 +24 대 +18℃).
        #  물리(센서) 쪽은 침기 유량 ×0.5(실데이터 상승 분포로 보정한 기존값)라 두 값이 다르다 — 가정 차이로 문서에 적는다(독립 점검 9)
        probe = ctx["probe_zone"].get(ch, "F")
        offs = {z: float(rng.uniform(*OFF_ON[z])) for z in ZONES}
        blk = float(rng.beta(1.5, 4.0))                     # 과적(공기 경로 막힘) 정도: 앞은 더 차고 뒤는 더 따뜻
        for z in ZONES:
            offs[z] *= (1 + blk)
        if ctx.get("single_evap") and kind == "chilled":    # 냉각기 1대 2칸: 칸막이 쪽 냉장 구역이 더 참(추정)
            offs["FT"] -= rng.uniform(1, 3); offs["FB"] -= rng.uniform(1, 3)
        Z = zone_air(T, cool, door, T_amb, probe, offs, kind)
        mix = ctx["items"][pk]                                       # v2.7: 칸 종류가 아니라 실제 운행 수준으로 정한 품목 구성
        if pk == "chilled" and ctx.get("mixed_frozen"):              # v2.5 혼적: 상자의 10%가 냉동식품(추정)
            mix = {k: v * 0.9 for k, v in mix.items()}; mix["냉동식품(혼적)"] = 0.1
        # 상자 만들기: 드롭마다 1 + Poisson(3)상자
        cases = []
        for k in range(K):
            for _ in range(1 + rng.poisson(3)):
                it = rng.choice(list(mix), p=list(mix.values()))
                heavy = ITEM[it][2]
                vert = ("B" if rng.random() < 0.7 else "T") if heavy else ("T" if rng.random() < 0.7 else "B")
                cases.append(dict(k=k, item=it, vert=vert, outer=rng.random() < 0.4, wrong=rng.random() < 0.2))
                if ctx.get("v25") and cases[-1]["wrong"]:
                    cases[-1]["wd"] = str(rng.choice(["F", "M", "R"]))   # 점검(2차): 잘못 실은 상자의 깊이는 한 번만 정한다
        # 상차: 출발 전 L분, 먼저 실은 상자(마지막 거래처)일수록 오래
        L_load = float(rng.uniform(20, 60)); door_frac = float(rng.uniform(0.5, 1.0)); unit_on_load = rng.random() < 0.5
        base0 = initial_product_temp(plo, pup)
        T_load_air = base0 + door_frac * (0.25 if unit_on_load else 0.5) * (T_amb[0] - base0)   # 상차 공기(추정: 칸 범위 중앙 기준)
        for c in cases:
            c["base"] = item_base(pk, c["item"], plo, pup)
            base = c["base"]
            d0 = rng.uniform(0, 2) if rng.random() < 0.8 else rng.uniform(2, 6)
            tau_s = rng.uniform(*ITEM[c["item"]][0]) * (0.5 if c["outer"] else 2.5); tau_c = rng.uniform(*ITEM[c["item"]][1])
            # 점검(2차): 역순 적재라 마지막 거래처(k=K−1) 상자를 먼저 싣는다 → 가장 오래 노출. v2.4까지는 순서가 거꾸로였다
            exp_min = L_load * (((c["k"] + 1) / max(K, 1)) if ctx.get("v25") else (1 - c["k"] / max(K, 1))) * rng.uniform(0.7, 1.0)
            lat = bool(ctx.get("latent_frozen")) and (pk == "frozen" or c["item"] == "냉동식품(혼적)")
            c["latent"] = lat
            if ctx.get("phase_exposure"):
                # v2.7 구간별 노출(상차·운송·인계): 상차 노출도 1분 간격 궤적으로 남긴다(구간별 손실 기여도 계산용)
                tl = np.r_[np.arange(0.0, exp_min, 1.0), exp_min] if exp_min > 0 else np.array([0.0])
                Ts0, Tc0 = _ode(tl, np.full(len(tl), T_load_air), tau_s, tau_c, base + d0, base + d0, latent=lat)
                c["load_traj"] = (tl, Ts0, Tc0)
            else:
                Ts0, Tc0 = _ode(np.array([0.0, exp_min]), np.array([T_load_air, T_load_air]), tau_s, tau_c, base + d0, base + d0, latent=lat)
            c.update(tau_s=tau_s, tau_c=tau_c, Ts0=float(Ts0[-1]), Tc0=float(Tc0[-1]), load_min=exp_min)
        # 운행 중: 구간마다(드롭 사이) 깊이를 다시 매긴다
        zone_series = {id(c): np.full(len(t), np.nan) for c in cases}   # 점검(v2.7): np.empty였을 때 하차 시각과 같은 기록 칸이 안 채워져 쓰레기 값(겉면 1만℃)이 들어갔다
        bounds = [0.0] + [d[1] for d in drops]
        for j in range(K):
            seg = (t >= bounds[j]) & (t < (bounds[j + 1] if j + 1 < len(bounds) else t[-1] + 1))
            remain = sorted({c["k"] for c in cases if c["k"] >= j})
            nrem = len(remain)
            for c in cases:
                if c["k"] < j:
                    continue
                r = remain.index(c["k"]) / max(nrem, 1)            # 0 = 다음 하차(문 쪽)
                depth = "R" if r < 1 / 3 else ("M" if r < 2 / 3 else "F")
                if c["wrong"]:
                    depth = c["wd"] if "wd" in c else rng.choice(["F", "M", "R"])
                if c["item"] == "냉동식품(혼적)":
                    depth = "F"                                       # 기사는 냉동식품을 냉각기 앞(가장 찬 곳)에 둔다(추정)
                zone_series[id(c)][seg] = Z[depth + c["vert"]][seg]
        stage_lo, stage_hi = ctx["stage_min"]
        for c in cases:
            s_drop, e_drop = drops[c["k"]]
            m = t <= e_drop
            if m.sum() < 2:
                m = t <= t[min(1, len(t) - 1)]
            tt = t[m]; za = pd.Series(zone_series[id(c)][m]).ffill().bfill().to_numpy()
            rsp = bool(ctx.get("respiration")) and c["item"] in RESP_ITEMS
            Ts, Tc = _ode(tt, za, c["tau_s"], c["tau_c"], c["Ts0"], c["Tc0"], resp=rsp, latent=c.get("latent", False))
            # 지상 대기(인계 전): 외기, 정지 공기라 겉면 τ ×1.5, 보냉 포장(새벽배송)은 ×4
            st = float(rng.uniform(stage_lo, stage_hi))
            pack = ctx.get("pack_mult", 1.0)
            ts2 = np.arange(0, st + 1e-9, 1.0) + tt[-1]
            Ta2 = np.full(len(ts2), float(T_amb[m][-1]))
            Ts2, Tc2 = _ode(ts2, Ta2, c["tau_s"] * 1.5 * pack, c["tau_c"] * pack, Ts[-1], Tc[-1], resp=rsp, latent=c.get("latent", False))
            tz = np.r_[tt, ts2[1:]]; Tsz = np.r_[Ts, Ts2[1:]]; Tcz = np.r_[Tc, Tc2[1:]]
            base = c["base"]
            lf, grade, dF = _loss(pk, c["item"], tz, Tcz, Tsz, base)
            # 센서만 본 손실(지금 방식): 같은 시간까지 칸 센서 값으로 1차 지연(τ 고정), 지상 대기는 모름
            Tp = product_temp(tt, Trec[m], TAU_MIN[pk], base)
            lfs, grs, dFs = _loss(pk, c["item"], tt, Tp, Tp, base, surface_rule=False)
            # 점검(2차): 냉동은 위치 반영(겉면 −10/−2℃)과 센서만(가상 제품 −10/−5℃)의 판정 규칙이 달라 규칙 차이가 '위치 효과'로 섞였다
            #  → 같은 규칙(속 온도에 센서만 규칙)으로 위치 반영 쪽을 한 번 더 낸다
            lf_same = (loss_fraction("frozen", tp_max=float(np.nanmax(Tcz)))[0]
                       if (kind == "frozen" and c["item"] == "냉동식품") else np.nan)
            lim = ITEM[c["item"]][4]
            lim_school = -15.0 if (ctx.get("inspect_by_route") and lim < 0) else lim   # 점검(v2.7 3차): 급식 비교 열도 냉동 −15℃
            if ctx.get("inspect_by_route") and not str(ctx.get("route", "")).startswith("T2"):
                # v2.7 점검(현실성): '육류 5℃ 이하'는 학교급식 검수 기준이다. 급식 납품이 아닌 배송은 법정 보관 기준
                #  (식품공전 냉장 식육·일반 냉장 10℃ 이하)으로, 냉동은 '언 상태'(−12℃)로 본다.
                #  전부에 급식 기준을 대면 실데이터 냉장 칸 공기(평균 5.6℃)에서 가금육 70%가 불합격이 되어 현실과 맞지 않았다
                lim = -15.0 if lim < 0 else 10.0
            if ctx.get("inspect_by_route") and lim < 0:
                # 냉동 '언 상태' 검수 한계(문헌): 식품공전 −18℃ 보관, EU 89/108 운송 중 짧은 상승 3℃까지(−15℃), 영국 실무 −15℃ 넘으면 반려
                #  → −15℃(급식도 같음). 이전 −12℃는 느슨한 쪽 참고값
                lim = -15.0
            ph_cols = {}
            if ctx.get("phase_exposure") and "load_traj" in c:
                # 구간별 노출: 겉면이 검수 한계를 넘은 '온도×분'(℃·분), 구간 끝 속 온도, 냉장품은 유통기한 소모(dF) 증가분
                tl, Tsl, Tcl = c["load_traj"]
                parts = {"상차": (tl, Tsl, Tcl), "운송": (tt, Ts, Tc), "인계": (ts2, Ts2, Tc2)}
                for nm, (tp_, ts_, tc_) in parts.items():
                    dtp = np.r_[0.0, np.diff(tp_)]
                    ph_cols[f"dm_{nm}"] = round(float(np.sum(np.maximum(ts_ - lim, 0.0) * dtp)), 2)
                    ph_cols[f"Ts_max_{nm}"] = round(float(np.max(ts_)), 2)
                if pk == "chilled" and c["item"] != "냉동식품(혼적)":
                    t_all_ = np.r_[tl, tl[-1] + tt[1:] - tt[0], tl[-1] + tt[-1] - tt[0] + ts2[1:] - ts2[0]]
                    tc_all = np.r_[Tcl, Tc[1:], Tc2[1:]]
                    cum = excess_consumption(t_all_, tc_all, SL_ALIAS.get(c["item"], c["item"]), base)
                    i1, i2 = len(tl) - 1, len(tl) - 1 + len(tt) - 1
                    ph_cols.update(dF_상차=round(float(cum[i1]), 5), dF_운송=round(float(cum[i2] - cum[i1]), 5), dF_인계=round(float(cum[-1] - cum[i2]), 5))
            bi = ctx.get("bg_info", {}).get(ch, {})
            rows.append(dict(trip=G.vid.iat[0], ch=ch, kind=kind, route=ctx["route"], probe_zone=probe, drop=c["k"] + 1, n_drops=K, **ph_cols,
                             **({"goods_kind": pk, "bg_class": bi.get("bg_class", ""), "bg_median": bi.get("bg_median", np.nan)} if ctx.get("bg_info") is not None else {}),
                             item=c["item"], vert=c["vert"], outer=c["outer"], wrong_place=c["wrong"],
                             load_min=round(c["load_min"], 1), stage_min=round(st, 1), t_handover=round(float(tz[-1]), 1),
                             Ts_handover=round(float(Tsz[-1]), 2), Ts_max=round(float(np.max(Tsz)), 2), Ts_min=round(float(np.min(Tsz)), 2),
                             Tc_max=round(float(np.max(Tcz)), 2), sensor_Tp_max=round(float(np.max(Tp)), 2),
                             inspect_fail=bool(Tsz[-1] > lim), **({"inspect_fail_school": bool(Tsz[-1] > lim_school)} if ctx.get("inspect_by_route") else {}),
                             dF_zone=round(dF, 4), loss_zone=lf, grade_zone=grade,
                             dF_sensor=round(dFs, 4), loss_sensor=lfs, grade_sensor=grs, loss_zone_samerule=lf_same))
    return rows


def summarize(C):
    """상자 결과 요약: 위치를 반영한 손실 vs 센서만 본 손실, 인계 검수 불합격, 드롭 순번별 노출."""
    if not len(C):
        return {}, pd.DataFrame()
    C = C.copy()
    C["drop_pos"] = pd.cut(C["drop"] / C.n_drops, [0, 1 / 3, 2 / 3, 1.0], labels=["앞 순번", "중간 순번", "뒤 순번"], include_lowest=True)
    by = C.groupby(["kind", "item"]).agg(상자=("item", "size"), 손실률_위치반영=("loss_zone", "mean"), 손실률_센서만=("loss_sensor", "mean"),
                                         동결=("grade_zone", lambda s: float((s == "전손(동결)").mean())),
                                         인계_검수불합격=("inspect_fail", "mean"), 겉면최고_중앙=("Ts_max", "median"),
                                         센서가상제품_최고_중앙=("sensor_Tp_max", "median")).round(4).reset_index()
    pos = C.groupby(["kind", "drop_pos"], observed=True).agg(상자=("item", "size"), 손실률_위치반영=("loss_zone", "mean"),
                                                              인계_검수불합격=("inspect_fail", "mean"),
                                                              겉면최고_중앙=("Ts_max", "median")).round(4).reset_index()
    pz = C.groupby(["kind", "probe_zone"]).agg(상자=("item", "size"), 손실률_위치반영=("loss_zone", "mean"),
                                               손실률_센서만=("loss_sensor", "mean")).round(4).reset_index()
    rt = C.groupby("route").agg(상자=("item", "size"), 손실률_위치반영=("loss_zone", "mean"), 손실률_센서만=("loss_sensor", "mean"),
                                인계_검수불합격=("inspect_fail", "mean"), 대기_중앙분=("stage_min", "median")).round(4).reset_index()
    head = dict(상자=len(C), 손실률_위치반영=round(float(C.loss_zone.mean()), 4), 손실률_센서만=round(float(C.loss_sensor.mean()), 4),
                손실_상자_위치반영=int((C.loss_zone > 0).sum()), 손실_상자_센서만=int((C.loss_sensor > 0).sum()),
                센서가_놓친_손실상자=int(((C.loss_zone > 0) & (C.loss_sensor == 0)).sum()),
                센서로_판단불가_손실상자_혼적=int(((C.loss_zone > 0) & C.loss_sensor.isna()).sum()),
                인계_검수불합격=round(float(C.inspect_fail.mean()), 4),
                **({"인계_검수불합격_급식기준을_전부에": round(float(C.inspect_fail_school.mean()), 4)} if "inspect_fail_school" in C else {}))
    return head, dict(품목별=by, 드롭순번별=pos, 센서위치별=pz, 배송유형별=rt)
