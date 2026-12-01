"""E2 냉각 반응 약함으로 냉동기 고장 감지 (2026-11-30, 사전 등록 변경 16, 탐색 — 시뮬레이터 개발 운행만).

팀원 모델의 '냉동기 상태 × 온도 반응'을 실서비스에서 쓸 수 있는 정보(센서 1분 기록 + 주행/정차 — 위치 정보로 앎)로 바꾼 규칙:
  주행 중(정차·대기·하역·휴게가 아닌 분)이 최근 w분 내내 이어지고, 그 w분 동안 1분 하강이 DROP℃를 넘은 적이 한 번도 없으며(냉각 흔적 없음),
  그 w분 최저 대비 지금 온도가 r℃ 이상 높으면 '냉동기 이상 의심'. (1차 규칙 = 상승만 보기는 정상 톱니 주기에 헛경보가 많아 바꿈 — 기록)
같은 운행을 정상(고장 없음)과 고장(운행 10~70% 시점, 재시동 실패 아닌 완전 고장)으로 짝지어 돌린다(같은 사건 난수).
  헛경보(주) = 정상 운행의 경보 수 ÷ 정상 운행 수 × 100. 보조 = (정상 운행 경보 + 고장 운행의 고장 전 경보) ÷ 그 노출 시간(운행 시간 합) × 100운행 평균 길이.
  (1차 계산은 고장 전 경보를 분자에만 더하고 분모는 정상 운행 수만 써 부풀렸다 — 11-30 점검에서 고침, 사전 등록 기록)
  감지 시간 = 고장 뒤 첫 경보까지 분(운행 끝까지 없으면 감지 못 함).
고르는 규칙(개발 운행에서): 헛경보 ≤ 100운행당 2건인 (r, w) 중 '의미 있는 고장(고장 뒤 참 공기가 상한을 넘음)'의 감지 시간 중앙이 가장 짧은 것.
결과의 감지 시간 중앙은 운행 중 대응 층(환적, 탐색)의 'rescue_detect_min'(지금 가정 20분)과 비교한다. 기본값은 바꾸지 않는다.
실행: python -m 이도겸.explore16.fail_detect → out/explore16/fail_detect.json
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

from 이도겸.routesim import fleet as FL, sim
from 이도겸.routesim.vehicles import OUT as ROUT, ROOT

OUT = os.path.join(ROOT, "out", "explore16")
RS = (1.0, 2.0, 3.0)
WS = (15, 20, 30)
DROP = 0.3          # 1분에 0.3℃ 넘게 내려간 적이 있으면 '냉각 흔적 있음'(정상 톱니 주기) — 1차 규칙이 정상 주기에 헛경보 168~336건/100운행이라 바꿈


def stop_mask(tl, n, k_dep):
    m = np.zeros(n, bool)
    for a, q, sv, w in zip(tl["arr"], tl["q"], tl["svc"], tl["wait"]):
        s0, s1 = int(a - w - k_dep), int(a + q + sv + 2 - k_dep)
        m[max(s0, 0):max(min(s1, n), 0)] = True
    for r0, rl, _ in tl.get("rests", []):
        m[max(int(r0 - k_dep), 0):max(min(int(r0 + rl - k_dep), n), 0)] = True
    return m


def alarms(rec, drive, r, w):
    out = []
    for k in range(w, len(rec)):
        if drive[k - w:k + 1].all() and np.isfinite(rec[k]):
            win = rec[k - w:k + 1]
            dd = np.diff(win)
            if np.isfinite(win).sum() >= w // 2 and rec[k] - np.nanmin(win) >= r and not (dd < -DROP).any():
                if not out or k - out[-1] > 30:              # 같은 운행 30분 안 재경보 없음
                    out.append(k)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    V = pickle.load(open(os.path.join(ROUT, "vehicle_calibrated.pkl"), "rb")); V = V[V.ok == True].reset_index(drop=True)
    cal = json.load(open(os.path.join(ROUT, "calib_events.json"), encoding="utf-8")); scale = {"door_scale": cal["door_scale"], "open_scale": cal["open_scale"]}
    trips = FL.make_fleet(80, seed=31, V=V)                     # 개발 운행(보정·검증 씨드와 다름)
    recs = []
    for i, t in enumerate(trips):
        ev0 = sim.sample_events(t["plan"], np.random.default_rng(t["seed"]), scale)
        ev0.update(fail_frac=None, fail_restart=False)
        frac = float(np.random.default_rng(t["seed"] + 5).uniform(0.1, 0.7))
        for mode, ev in (("정상", dict(ev0)), ("고장", dict(ev0, fail_frac=frac, fail_restart=False))):
            sc, rec, e = sim.run_trip(t["veh"], t["plan"], np.random.default_rng(t["seed"]), scale=scale, ev=ev)
            tl = e["_tl"]; k_dep = tl["origin_off"] + e.get("late_dep", 0.0)
            drive = ~stop_mask(tl, len(rec), k_dep)
            fmin = (tl["origin_off"] + frac * (tl["end"] - tl["origin_off"]) - k_dep) if mode == "고장" else None
            ta = np.asarray(sc["true_air_1min"], float)
            meaningful = bool(mode == "고장" and np.nanmax(ta[int(max(fmin, 0)):]) > float(t["veh"].hi)) if mode == "고장" else False
            recs.append(dict(mode=mode, kind=t["kind"], rec=np.asarray(rec, float), drive=drive, fmin=fmin, meaningful=meaningful))
    rows = []
    for r in RS:
        for w in WS:
            fa, fa_pre, delays, n_norm, dm, t_norm, t_pre = 0, 0, [], 0, [], 0.0, 0.0
            for x in recs:
                al = alarms(x["rec"], x["drive"], r, w)
                if x["mode"] == "정상":
                    fa += len(al); n_norm += 1; t_norm += len(x["rec"])
                else:
                    fa_pre += sum(1 for k in al if k < x["fmin"]); t_pre += max(x["fmin"], 0)
                    after = [k - x["fmin"] for k in al if k >= x["fmin"]]
                    if after:
                        delays.append(after[0])
                    if x["meaningful"]:
                        dm.append(after[0] if after else np.nan)
            n_fail = sum(1 for x in recs if x["mode"] == "고장")
            rows.append(dict(r=r, w=w, 헛경보_100운행=100 * fa / max(n_norm, 1),
                             헛경보_노출보정=100 * (fa + fa_pre) / max(t_norm + t_pre, 1) * (t_norm / max(n_norm, 1)), 감지율=len(delays) / max(n_fail, 1),
                             감지_중앙분=float(np.median(delays)) if delays else np.nan, 감지_90분=float(np.quantile(delays, .9)) if delays else np.nan,
                             의미고장_n=len(dm), 의미고장_감지율=float(np.mean(np.isfinite(dm))) if dm else np.nan,
                             의미고장_감지_중앙분=float(np.nanmedian(dm)) if dm and np.isfinite(dm).any() else np.nan))
    T = pd.DataFrame(rows)
    ok = T[T.헛경보_100운행 <= 2.0].sort_values(["의미고장_감지_중앙분", "헛경보_100운행"])
    pick = ok.iloc[0].to_dict() if len(ok) else None
    res = dict(운행=len(trips), 격자=T.round(3).to_dict("records"), 고른_규칙=pick, 비교_가정_rescue_detect_min=sim.ASSUME["rescue_detect_min"][0])
    json.dump(res, open(os.path.join(OUT, "fail_detect.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(T.round(2).to_string(index=False)); print("고른 규칙:", pick)


if __name__ == "__main__":
    main()
