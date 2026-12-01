"""2단계 결과물: 품목별 가이드라인 + 가정 단가로 만든 손실 금액 시나리오 (실데이터).

위밋과 정한 결과물(2026-11-24 회의): (1) 센서 패턴 기반 이탈 위험 예측, (2) 품목별 가이드라인과 가정 단가로 만든
손실 금액 시나리오. 이 모듈은 두 층으로 나뉜다.

(가) 손실 측정 — 알고리즘과 무관. 채널 운행(운행 × 채널)마다 실제 온도 기록 전체로 가상 제품온도를 만들고
    품목별 기준으로 손실 비율과 금액(하한·기본·상한)을 낸다. `run_losses`, `summarize_losses`.
(나) 회피 가능 손실 — 알림 방식에 따라 달라진다. 어떤 알림 묶음이든 넣으면 '그 알림으로 대응했다면 줄었을 손실'을
    계산한다. `avoided_loss`. 최종 숫자는 알고리즘 고도화 뒤에 낸다.

손실 판정(조사 A 4절, product.py): 공기온도 → 1차 지연(τ) → 가상 제품온도 Tp
  냉장: 설정온도에 있었을 때보다 더 쓴 유통기한 dF(Q10) 5% 미만 0, 5~10% 부분(할인율), 10% 초과 또는 Tp 5℃ 초과 4시간 전손
  냉동: Tp -10℃ 초과 부분, -5℃ 초과 전손
  + 동결 손상(팀 가정, 이번 추가): 냉장 품목의 Tp가 품목 허용 하한보다 1℃ 넘게 낮으면 부분 손실
    (식품공전 허용 하한: 냉장 일반 0℃, 식육·분쇄육·가금육 -2℃. 실데이터 냉장 이탈의 18%가 하한 쪽이라 빠뜨리면 안 된다)
시나리오(config.loss_scenarios): 제품 시간상수 τ × 0.5·1·2 중 하한 = 가장 작은 손실·할인 10%·재배송 없음,
  기본 = τ ×1·할인 20%·전손이면 재배송, 상한 = 가장 큰 손실·할인 30%·전손이면 재배송.
가액: 1t × 적재율 0.7 × 5,371원/kg ≈ 376만 원(조사 A 4.3, 추정). 재배송 11.5만 원(저신뢰). 운송 거리는 데이터에 없어 0.
품목·단가는 데이터에 없다 — 모든 운행이 한 품목이라고 가정하고 품목마다 따로 계산한다(품목별 시나리오).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from coldeye.config import PRODUCTS, Config
from coldeye.paths import raw_csv
from coldeye.loss.product import (CHILLED_ITEMS, ITEMS, NOMINAL_SP, TAU_MIN, excess_consumption, hours_above,
                      initial_product_temp, loss_fraction, product_temp, tphc_threshold)

FREEZE_MARGIN_C = 1.0     # 동결 손상: 품목 허용 하한보다 이만큼 넘게 낮은 제품온도(팀 가정)
SETTING_TYPES = ("mode_mismatch", "setpoint_high", "no_cooling", "too_cold")


def item_lower(item):
    """품목의 법정 허용 하한(config.PRODUCTS, 식품공전). 냉동은 하한 없음."""
    cat = ITEMS[item][3]
    return PRODUCTS.get(cat, (-99.0, 99.0))[0]


def cargo_kind(run, mode="range"):
    """화물 종류. mode='range': 설정 범위대로(냉동 범위면 냉동 화물), mode='band': 설정 문제 중 '운영 온도대 불일치'
    채널은 실제 운영 온도대를 화물 종류로 본다(냉동 범위인데 +5℃ 운영 → 냉장 화물). 어느 쪽이 맞는지는 회사 확인 사항
    (정합성 문서 6절 3번)이라 둘 다 낸다."""
    if mode == "band" and run.chronic_type == "mode_mismatch" and run.band in ("chilled", "frozen"):
        return run.band
    return run.kind


def run_losses(L, runs, cfg=Config(), mode="range"):
    """(가) 채널 운행 × 품목 × 시나리오(하한·기본·상한)의 손실. 반환: long 표."""
    rinfo = runs.set_index(["vid", "ch"])
    rows = []
    for (vid, ch), g in L[~L.missing & ~L.sensor_err & ~L.implausible].groupby(["vid", "ch"], sort=False):
        if (vid, ch) not in rinfo.index or len(g) < 2:
            continue
        r = rinfo.loc[(vid, ch)]
        kind = cargo_kind(r, mode)
        t = g.t_min.values; T = g["T"].values
        base = initial_product_temp(g.lower.iat[0], g.upper.iat[0]) if kind == r.kind else NOMINAL_SP[kind]
        items = CHILLED_ITEMS if kind == "chilled" else ["냉동식품"]
        tps = {m: product_temp(t, T, TAU_MIN[kind] * m, base) for m in cfg.tau_mults}     # 품목과 무관, 한 번만
        for item in items:
            lo_item = item_lower(item)
            res = {}
            for m, tp in tps.items():
                dF = float(excess_consumption(t, tp, item, base)[-1]) if kind == "chilled" else 0.0
                h5 = float(hours_above(t, tp, tphc_threshold(base))[-1]) if kind == "chilled" else 0.0
                res[m] = (dF, float(tp.max()), float(tp.min()), h5)
            for name, (pick, disc, redeliver) in cfg.loss_scenarios.items():
                cand = []
                for m, (dF, tmax, tmin, h5) in res.items():
                    frac, grade = loss_fraction(kind, dF, tmax, h5, disc)
                    if kind == "chilled" and frac < 1.0 and tmin < lo_item - FREEZE_MARGIN_C:
                        frac, grade = max(frac, disc), "부분 손실(동결 손상, 팀 가정)"
                    krw = cfg.unit_value_krw[kind] * frac
                    if frac >= 1.0 and redeliver:
                        krw += cfg.redelivery_base_krw
                    cand.append((krw, m, frac, grade, dF, tmax, tmin, h5))
                cand.sort(key=lambda x: x[0])
                c = cand[0] if pick == "min" else cand[-1] if pick == "max" else next(x for x in cand if x[1] == 1.0)
                rows.append(dict(vid=vid, ch=ch, kind=kind, range_kind=r.kind, item=item, scenario=name,
                                 run_type=r.chronic_type if r.cls == "chronic" else r.cls, hours=r.hours,
                                 loss_krw=c[0], tau_mult=c[1], frac=c[2], grade=c[3], dF=c[4], tp_max=c[5], tp_min=c[6],
                                 h_above5=c[7]))
    return pd.DataFrame(rows)


def summarize_losses(R, n_trips, months=3.0):
    """품목 × 시나리오별: 손실이 난 채널 운행 비율(부분·전손), 채널 운행당 평균 손실, 운행 1,000건당 손실, 월 손실(이 데이터 규모)."""
    out = []
    for (kind, item, sc), g in R.groupby(["kind", "item", "scenario"]):
        out.append(dict(화물=kind, 품목=item, 시나리오=sc, 채널운행=len(g),
                        손실_발생_비율=round(float((g.frac > 0).mean()), 4),
                        전손_비율=round(float((g.frac >= 1).mean()), 4),
                        동결손상_비율=round(float(g.grade.str.contains("동결").mean()), 4),
                        채널운행당_평균손실_원=round(float(g.loss_krw.mean())),
                        운행1000건당_손실_만원=round(float(g.loss_krw.sum()) / n_trips * 1000 / 1e4, 1),
                        월_손실_만원=round(float(g.loss_krw.sum()) / months / 1e4, 1)))
    order = {"하한": 0, "기본": 1, "상한": 2}
    return pd.DataFrame(out).sort_values(["화물", "품목", "시나리오"], key=lambda s: s.map(order) if s.name == "시나리오" else s)


def by_run_type(R, scenario="기본"):
    """손실이 어떤 채널 운행 유형에서 나오나(가끔 이탈·불안정·설정 문제)."""
    g = R[R.scenario == scenario]
    t = g.groupby(["kind", "item", "run_type"]).agg(채널운행=("loss_krw", "size"), 손실_발생=("frac", lambda x: int((x > 0).sum())),
                                                   손실합_만원=("loss_krw", lambda x: round(x.sum() / 1e4, 1)))
    t["손실_비중"] = (t["손실합_만원"] / t.groupby(level=[0, 1])["손실합_만원"].transform("sum")).round(3)
    return t.reset_index()


def avoided_loss(L, runs, alerts, cfg=Config(), item=None, response_min=30.0, p_resp=1.0, scenario="기본", mode="range"):
    """(나) 회피 가능 손실. alerts: vid·ch·t_alert(분) 표(어떤 방식이든). 채널 운행마다 첫 알림 + response_min분 뒤에
    대응해 공기온도가 설정 기준(base)으로 돌아갔다고 보고(팀 가정) 손실을 다시 계산한다. 기대 회피액 = p_resp × (실제 - 대응 시).
    p_resp는 방식마다 다르게 줄 수 있다(알림 정밀도가 낮으면 대응률이 떨어진다: config accept_a + accept_b × PPV).
    최종 숫자는 알고리즘 고도화 뒤의 알림으로 낸다(현재 엔진으로는 잠정)."""
    first = alerts.groupby(["vid", "ch"]).t_alert.min() if len(alerts) else pd.Series(dtype=float)
    sub_runs = runs.set_index(["vid", "ch"]).loc[[k for k in first.index if k in set(map(tuple, runs[["vid", "ch"]].values))]]
    if not len(sub_runs):
        return pd.DataFrame()
    keys = set(sub_runs.index)
    Lk = L[[k in keys for k in zip(L.vid, L.ch)]].copy()
    base_R = run_losses(Lk, sub_runs.reset_index(), cfg, mode)
    cf = []
    for (vid, ch), g in Lk.groupby(["vid", "ch"], sort=False):
        r = sub_runs.loc[(vid, ch)]
        kind = cargo_kind(r, mode)
        base = initial_product_temp(g.lower.iat[0], g.upper.iat[0]) if kind == r.kind else NOMINAL_SP[kind]
        g = g.copy()
        g.loc[g.t_min >= first[(vid, ch)] + response_min, "T"] = base        # 대응 뒤 공기온도 = 설정 기준(가정)
        cf.append(g)
    cf_R = run_losses(pd.concat(cf), sub_runs.reset_index(), cfg, mode)
    k = ["vid", "ch", "item", "scenario"]
    m = base_R.merge(cf_R[k + ["loss_krw"]].rename(columns={"loss_krw": "loss_cf"}), on=k)
    m = m[m.scenario == scenario]
    if item is not None:
        m = m[m.item == item]
    m["avoided"] = p_resp * (m.loss_krw - m.loss_cf).clip(lower=0)
    return m


def main(argv=None):
    """python -m coldeye.real.loss <csv> [--out out/real_loss]  — (가) 손실 측정만. (나)는 고도화 뒤 real_engine 결과로."""
    from coldeye.real.data import channel_runs, read_raw, to_long
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=None, help="원본 CSV(생략하면 coldeye.paths의 기본 위치)"); ap.add_argument("--out", default="out/real_loss")
    a = ap.parse_args(argv)
    a.csv = a.csv or raw_csv()
    os.makedirs(a.out, exist_ok=True)
    cfg = Config(act_def="v3")
    L = to_long(read_raw(a.csv)); runs = channel_runs(L, cfg)
    n_trips = int(L.vid.nunique())
    res = {}
    for mode in ("range", "band"):
        R = run_losses(L, runs, cfg, mode)
        R.to_csv(os.path.join(a.out, f"run_losses_{mode}.csv"), index=False, encoding="utf-8-sig")
        S = summarize_losses(R, n_trips); S.to_csv(os.path.join(a.out, f"summary_{mode}.csv"), index=False, encoding="utf-8-sig")
        B = by_run_type(R); B.to_csv(os.path.join(a.out, f"by_run_type_{mode}.csv"), index=False, encoding="utf-8-sig")
        res[mode] = (S, B)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        for mode, (S, B) in res.items():
            f.write(f"[화물 종류: {'설정 범위대로' if mode == 'range' else '운영 온도대 불일치 채널은 실제 온도대로'}]\n")
            f.write(S.to_string(index=False) + "\n\n" + B.to_string(index=False) + "\n\n")
    return res


if __name__ == "__main__":
    main()
