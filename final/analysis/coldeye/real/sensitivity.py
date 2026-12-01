"""손실 가정의 민감도와 범위 (정답 손실 기록이 없으므로 '가정에 따라 손실률이 얼마나 흔들리나'를 보인다).
python -m coldeye.real.sensitivity [csv] [--out out/real_sensitivity] [--mc 150] [--mc-frac 0.35]

손실 사슬: 공기온도 → 가상 제품온도(1차 지연) → 품질 저하(품목별 Q10·유통기한, 어는점, 냉동 기준) → 손실 등급 → 손실률.
같은 사슬을 가정값만 바꿔 다시 계산한다. 출력 지표는 '손실률'(손실액 ÷ 화물 가액)이라 화물 단가와 무관하다.
화물 종류는 해석 B(운영 온도대 불일치 채널은 실제 온도대, real_loss.cargo_kind 'band').

비교하는 가정(기본 = 지금 real_loss와 같은 값, 대안 = docs/조사/조사_손실률_2026-11-24.md 제안 또는 범위 끝)
  tau_c        냉장 제품 시간상수(분)         기본 120, 범위 45~360
  tau_f        냉동 제품 시간상수(분)         기본 150, 범위 150~720 (조사 제안 300)
  tau_s        표면 시간상수(분, 동결·해동 판정) 기본 '안 씀'(= 중심과 같음), 조사 제안 45 (범위 30~60)
  q10_scale    품목 Q10 배수                   기본 1, 범위 0.8~1.4
  sl_scale     기준 유통기한 배수              기본 1, 범위 0.4~1.2 (국내 우유 표시기한 10~14일이면 약 0.4)
  df_partial / df_total  유통기한 초과 소모 기준  기본 5%/10%, 범위 3~8% / +4~8%p
  time_rule    시간 규칙  'base4'(기본: 제품이 기준+2℃(최소 5℃)를 넘은 누적 4시간 → 전손)
                          'legal24'(대안: 제품이 품목 법정 상한을 넘은 누적 2시간 부분·4시간 전손. 조사의 호주·뉴질랜드
                          2/4시간 규칙을 한국 법정 상한(냉장 일반 10℃, 가금육 5℃)에 맞춰 적용 — 5℃를 그대로 쓰면 평소 5.6℃로
                          정상 운행하는 냉장 화물이 거의 다 손실이 되므로)
  frozen_rule  'current'(기본: 제품 -10℃ 초과 부분, -5℃ 초과 전손) / 'research'(중심 -12℃ 초과 부분, 표면 -2℃ 초과 전손)
  freeze_rule  'current'(기본: 품목 허용 하한 -1℃ 아래 부분) / 'item'(조사: 엽채류 표면 -0.5℃ 아래 부분·30분 넘으면 전손,
               우유 -1℃ 아래 부분, 육류 -3℃ 아래 부분, 조리식품은 -1℃) / 'off'
  discount     부분 손실 할인율  기본 0.2, 범위 0.1~0.3
  sensor_c     센서 위치 보정(℃, 공기온도에 더함; 센서가 냉각기 쪽이라 화물보다 차갑게 읽는 편향)  기본 0, 범위 0~1.0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import PRODUCTS, Config
from coldeye.paths import raw_csv
from coldeye.loss.product import ITEMS, NOMINAL_SP, initial_product_temp, product_temp
from coldeye.real.data import channel_runs, read_raw, to_long

ITEMS_C = ["조리식품", "엽채류", "가금육"]          # 냉장 대표 품목(기본 라벨·동결에 가장 약함·법정 상한 5℃)
ITEM_F = "냉동식품"
FREEZE_ITEM = {"엽채류": (-0.5, 30.0), "우유": (-1.0, None), "가금육": (-3.0, None), "진공 적색육": (-3.0, None),
               "조리식품": (-1.0, None)}        # (표면 온도 기준 ℃, 이 시간(분) 넘게 이어지면 전손)

BASE = dict(tau_c=120.0, tau_f=150.0, tau_s=None, q10_scale=1.0, sl_scale=1.0, df_partial=0.05, df_total=0.10,
            time_rule="base4", frozen_rule="current", freeze_rule="current", discount=0.2, sensor_c=0.0)
RESEARCH = dict(BASE, tau_f=300.0, tau_s=45.0, time_rule="legal24", frozen_rule="research", freeze_rule="item")

# 한 번에 하나씩 바꿀 값(낮은 쪽, 높은 쪽)
OAT = {
    "냉장 제품 시간상수(분)": ("tau_c", 45.0, 360.0),
    "냉동 제품 시간상수(분)": ("tau_f", 300.0, 720.0),
    "표면 시간상수 사용(분)": ("tau_s", 30.0, 60.0),
    "품목 Q10 배수": ("q10_scale", 0.8, 1.4),
    "기준 유통기한 배수": ("sl_scale", 0.4, 1.2),
    "유통기한 소모 기준(부분)": ("df_partial", 0.03, 0.08),
    "시간 규칙": ("time_rule", "legal24", "legal24"),
    "냉동 판정": ("frozen_rule", "research", "research"),
    "동결 손상 판정": ("freeze_rule", "off", "item"),
    "부분 손실 할인율": ("discount", 0.1, 0.3),
    "센서 위치 보정(℃)": ("sensor_c", 0.5, 1.0),
}


def item_limits(item):
    return PRODUCTS.get(ITEMS[item][3], (-99.0, 99.0))


def _rate(item, T, P):
    T_ref, sl, q10, _ = ITEMS[item]
    return (q10 * P["q10_scale"]) ** ((T - T_ref) / 10.0) / (sl * P["sl_scale"])


def prepare_runs(L, runs):
    """채널 운행별 배열을 한 번만 만든다(해석 B의 화물 종류와 설정 기준 온도 포함)."""
    from coldeye.real.loss import cargo_kind
    rinfo = runs.set_index(["vid", "ch"])
    out = []
    for (vid, ch), g in L[~L.missing & ~L.sensor_err & ~L.implausible].groupby(["vid", "ch"], sort=False):
        if (vid, ch) not in rinfo.index or len(g) < 2:
            continue
        r = rinfo.loc[(vid, ch)]
        kind = cargo_kind(r, "band")
        base = initial_product_temp(g.lower.iat[0], g.upper.iat[0]) if kind == r.kind else NOMINAL_SP[kind]
        rt = r.chronic_type if r.cls == "chronic" else r.cls
        out.append((vid, ch, kind, base, rt, g.t_min.values.astype(float), g["T"].values.astype(float)))
    return out


def _hours_above(t, x, c):
    dt = np.r_[0, np.diff(t)] / 60.0
    return float(np.sum((x > c) * dt))


def _longest_below_min(t, x, c):
    """x < c 가 연속으로 이어진 가장 긴 시간(분)."""
    m = x < c
    if not m.any():
        return 0.0
    best = cur = 0.0
    for i in range(1, len(t)):
        cur = cur + (t[i] - t[i - 1]) if (m[i] and m[i - 1]) else 0.0
        best = max(best, cur)
    return best


def loss_rates(prep, P, items_c=ITEMS_C):
    """채널 운행 × 품목의 손실 비율(0·할인율·1). P = 가정 묶음."""
    rows = []
    for vid, ch, kind, base, rt, t, T in prep:
        T = T + P["sensor_c"]
        if kind == "chilled":
            tp = product_temp(t, T, P["tau_c"], base)
            ts = product_temp(t, T, P["tau_s"], base) if P["tau_s"] else tp
            dt_h = np.r_[0, np.diff(t)] / 60.0
            for item in items_c:
                dF = float(np.sum((_rate(item, tp, P) - _rate(item, np.full(len(tp), base), P)) * dt_h))
                lo_i, hi_i = item_limits(item)
                if P["time_rule"] == "base4":
                    h = _hours_above(t, tp, max(5.0, base + 2.0)); h_part, h_tot = np.inf, 4.0
                else:
                    h = _hours_above(t, tp, hi_i); h_part, h_tot = 2.0, 4.0
                if dF > P["df_total"] or h >= h_tot:
                    f = 1.0
                elif dF > P["df_partial"] or h >= h_part:
                    f = P["discount"]
                else:
                    f = 0.0
                if f < 1.0 and P["freeze_rule"] != "off":
                    if P["freeze_rule"] == "current":
                        if ts.min() < lo_i - 1.0:
                            f = max(f, P["discount"])
                    else:
                        c, tot_min = FREEZE_ITEM.get(item, (lo_i - 1.0, None))
                        if ts.min() < c:
                            f = 1.0 if (tot_min is not None and _longest_below_min(t, ts, c) > tot_min) else max(f, P["discount"])
                rows.append((vid, ch, kind, rt, item, f))
        else:
            tp = product_temp(t, T, P["tau_f"], base)
            if P["frozen_rule"] == "current":
                mx = tp.max(); f = 1.0 if mx > -5.0 else (P["discount"] if mx > -10.0 else 0.0)
            else:
                ts = product_temp(t, T, P["tau_s"] or 45.0, base)
                f = 1.0 if ts.max() > -2.0 else (P["discount"] if tp.max() > -12.0 else 0.0)
            rows.append((vid, ch, kind, rt, ITEM_F, f))
    return pd.DataFrame(rows, columns=["vid", "ch", "kind", "run_type", "item", "frac"])


def summarize(R):
    g = R.groupby("item").frac
    return pd.DataFrame({"손실발생비율": g.apply(lambda x: (x > 0).mean()), "전손비율": g.apply(lambda x: (x >= 1).mean()),
                         "평균손실률": g.mean()})


def run_oat(prep):
    base = summarize(loss_rates(prep, BASE))
    rows = []
    for name, (key, lo, hi) in OAT.items():
        for side, val in (("낮은 쪽", lo), ("높은 쪽", hi)):
            if side == "높은 쪽" and hi == lo:
                continue
            P = dict(BASE, **{key: val})
            if key == "df_partial":
                P["df_total"] = val + 0.05
            s = summarize(loss_rates(prep, P))
            for item in s.index:
                rows.append(dict(가정=name, 쪽=side, 값=str(val), 품목=item,
                                 평균손실률=s.loc[item, "평균손실률"], 기본=base.loc[item, "평균손실률"],
                                 손실발생비율=s.loc[item, "손실발생비율"], 기본_발생=base.loc[item, "손실발생비율"]))
    T = pd.DataFrame(rows)
    T["변화_배"] = (T["평균손실률"] / T["기본"].where(T["기본"] > 0)).round(2)
    return base, T


def run_mc(prep, n=150, seed=0):
    rng = np.random.default_rng(seed)
    logu = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    rows = []
    for k in range(n):
        dp = rng.uniform(0.03, 0.08)
        P = dict(tau_c=logu(45, 360), tau_f=logu(150, 720), tau_s=rng.uniform(30, 60) if rng.random() < 0.5 else None,
                 q10_scale=rng.uniform(0.8, 1.4), sl_scale=rng.uniform(0.4, 1.2), df_partial=dp,
                 df_total=dp + rng.uniform(0.04, 0.08), time_rule=rng.choice(["base4", "legal24"]),
                 frozen_rule=rng.choice(["current", "research"]), freeze_rule=rng.choice(["current", "item", "off"]),
                 discount=rng.uniform(0.1, 0.3), sensor_c=rng.uniform(0, 1.0))
        s = summarize(loss_rates(prep, P))
        for item in s.index:
            rows.append(dict(회=k, 품목=item, **{c: s.loc[item, c] for c in s.columns},
                             **{f"p_{a}": (b if not isinstance(b, float) else round(b, 4)) for a, b in P.items()}))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None); ap.add_argument("--out", default="out/real_sensitivity")
    ap.add_argument("--mc", type=int, default=150); ap.add_argument("--mc-frac", type=float, default=0.35)
    a = ap.parse_args(argv); a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    L = to_long(read_raw(a.csv)); runs = channel_runs(L, Config())
    prep = prepare_runs(L, runs)
    base, oat = run_oat(prep)
    res = summarize(loss_rates(prep, RESEARCH))
    base.to_csv(os.path.join(a.out, "base.csv"), encoding="utf-8-sig")
    oat.to_csv(os.path.join(a.out, "oat.csv"), index=False, encoding="utf-8-sig")
    res.to_csv(os.path.join(a.out, "research_bundle.csv"), encoding="utf-8-sig")
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("[기본 가정]\n" + base.round(4).to_string() + "\n\n[조사 제안 묶음]\n" + res.round(4).to_string() +
                "\n\n[하나씩 바꾸기]\n" + oat.round(4).to_string(index=False) + "\n")
    print("OAT done", flush=True)
    if a.mc:
        rng = np.random.default_rng(1)
        sub = [p for p in prep if rng.random() < a.mc_frac]
        mc = run_mc(sub, a.mc)
        mc.to_csv(os.path.join(a.out, "mc.csv"), index=False, encoding="utf-8-sig")
        q = mc.groupby("품목")[["손실발생비율", "전손비율", "평균손실률"]].quantile([0.1, 0.5, 0.9]).unstack()
        with open(os.path.join(a.out, "summary.txt"), "a", encoding="utf-8") as f:
            f.write(f"\n[무작위 반복 {a.mc}회, 채널 운행 {len(sub)}개 표본: 하위 10%·중앙·상위 10%]\n" + q.round(4).to_string() + "\n")
        print("MC done", flush=True)


if __name__ == "__main__":
    main()
