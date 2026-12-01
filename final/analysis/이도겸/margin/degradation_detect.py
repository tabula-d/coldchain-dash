"""④ 성능 저하 강도별 감지 한계와 첫 긴 이탈 전 리드 — **시뮬레이터 기반** (2026-11-29).

실행: .venv\\Scripts\\python.exe -m 이도겸.margin.degradation_detect [--n 300] [--workers 8]   (PYTHONPATH=. 저장소 뿌리에서)

쓰는 모델: 경로·배차 시뮬레이터 열 모델 `이도겸/routesim/thermal.py`(켜짐/꺼짐 온도조절 + 3절점 공기·내벽·화물).
차량은 `out/routesim/vehicle_calibrated.pkl` 중 보정 통과(ok=True)만 쓴다. 이 표본은 실데이터 학습 구간(운행번호 순 0~60%)
'이탈 없음·가끔 이탈' 채널의 톱니(켜짐 비율·꺼짐 상승 속도·톱니 폭·흔들림)에 맞춘 것이다. 봉인 구간은 쓰지 않는다.

실험(차량마다 같은 외기·문 일정으로 짝 비교):
  운행 = 5시간, 외기·일사 = 캐시된 서울 시간별 실측(8~11월, 06~15시 출발 무작위), 문 열림 = 운행당 평균 5번 × 1~4분(가정)
  능력 손실 f ∈ {0, 5, 10, 15, 20, 30, 40, 50%} 를 운행 내내 일정하게(cap_mult = 1 − f, v2.7 저하 사건과 같은 방식)
  센서 = thermal.sensor(1차 지연·흔들림·0.1℃ 눈금·1분 기록)
  공기 온도만으로 만든 지표: ① 켜짐 비율(cycle_estimate) ② 운행 온도 90% 분위 − 설정 ③ 톱니 없음(통제 상실) 여부
  차량 기준선 = 건강한 운행 12번. 외기를 아는 경우(운행 시각 + 기상 자료, 오차 σ 2℃ 가정)는 기준선에서 지표 ~ 외기 직선을 맞추고,
  모르는 경우(지금 데이터: 날짜 없음)는 기준선 평균만 쓴다. 점수 = 두 지표 표준화 잔차의 최댓값.
  문턱: 건강한 시험 운행 10번(기준선과 다른 날)의 점수로 '차량-월 오경보 ≤ 1건'.
     운행마다 판정: 월 44운행(하루 2운행 × 22일, 가정) → 운행당 오경보 ≤ 1/44
     주간 판정(10운행 평균): 월 4.4번 → 판정당 오경보 ≤ 1/4.4
  감지 한계 = 차량의 80% 이상이 경보를 받는 가장 작은 f.
  첫 긴 이탈: 7~8월 오후(12~17시 출발) 실측 외기 5일 × 문 열림으로 1안 긴 이탈(냉장 30·냉동 60분)이 처음 생기는 f.
  리드 = 첫 긴 이탈 f − 감지 f (%p). 월로 바꿀 때는 능력 손실 진행 속도 1%p/월(가정; 냉매 연 20% 누설 → 능력 −12~20%/년, 조사 Z)
출력: 이도겸/data/margin/저하_감지율.csv, 저하_차량별.csv, 저하_감지한계_리드.csv
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from 이도겸.margin import common as cm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VEH = os.path.join(ROOT, "out", "routesim", "vehicle_calibrated.pkl")
FS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
RUN_MIN, DT = 300, 10.0
N_BASE, N_NULL, N_TEST, N_HOT = 12, 10, 10, 5
RUNS_PER_MONTH = 44
AMB_ERR = 2.0
LEAK_PP_PER_MONTH = 1.0


def _weather():
    from 이도겸.synth.weather import get_hourly
    W = get_hourly("openmeteo", sites=("서울",)).sort_values("time").reset_index(drop=True)
    return W


def _path(W, start_idx, rng_door):
    """시간별 외기 → 10초 간격 구동값(외기·일사 선형 보간) + 문 일정."""
    from 이도겸.synth import physics as ph
    n = int(RUN_MIN * 60 / DT)
    t = np.arange(n) * DT
    hrs = W.iloc[start_idx: start_idx + RUN_MIN // 60 + 2]
    x = np.arange(len(hrs)) * 3600.0
    Ta = np.interp(t, x, hrs["T"].to_numpy(float)); sol = np.interp(t, x, hrs.solar.to_numpy(float))
    RH = np.interp(t, x, hrs.RH.to_numpy(float))
    door = np.zeros(n)
    for _ in range(rng_door.poisson(5)):
        s = int(rng_door.uniform(30, RUN_MIN - 10) * 60 / DT); d = int(rng_door.uniform(1, 4) * 60 / DT)
        door[s:s + d] = 1.0
    z = np.zeros(n)
    return ph.Drivers(t=t, T_amb=Ta, RH=RH, solar=sol, door=door, unit_on=np.ones(n), cap_mult=np.ones(n),
                      heat_kw=z.copy(), part_ua=z.copy(), T_other=z.copy()), float(Ta.mean())


def _one(v, drv, f, seed):
    """한 운행 → 공기 온도만으로 만든 지표와 긴 이탈 수."""
    from 이도겸.routesim import thermal as th
    from 이도겸.risk import long_exc as le
    from 이도겸.synth.generate import cycle_estimate
    drv.cap_mult = np.full(len(drv.t), 1.0 - f)
    Ta, _, _, _ = th.simulate(v.box, drv, v.T_sp, v.band, T_a0=v.T_sp, T_c0=v.T_sp)
    rec, _ = th.sensor(Ta, DT, np.random.default_rng(seed), noise=float(v.noise), tau=float(v.tau))
    x = rec[cm.SKIP_MIN:]
    est = cycle_estimate(x)
    ev, _ = le.channel(np.arange(len(rec)), rec.astype(float), float(v.lo), float(v.hi))
    n_long = sum(1 for e in ev if e["long"] and not e["precool"])
    return dict(duty=np.nan if est is None else est[0], no_saw=est is None, p90=float(np.quantile(x, .9) - v.T_sp), n_long=n_long)


def vehicle_job(args):
    """한 차량: 기준선·건강 시험·저하 시험·여름 운행."""
    i, v, W_idx_aug, W_idx_hot, seed = args
    W = _WEATHER
    rng = np.random.default_rng(seed)
    out = []
    starts = rng.choice(W_idx_aug, N_BASE + N_NULL + N_TEST)
    for j, s in enumerate(starts):
        role = "base" if j < N_BASE else "null" if j < N_BASE + N_NULL else "test"
        fs = (0.0,) if role != "test" else FS
        for f in fs:
            drv, amb = _path(W, int(s), np.random.default_rng([seed, j]))
            r = _one(v, drv, f, seed * 1000 + j)
            out.append(dict(veh=i, kind=v.kind, role=role, run=j, f=f, amb=amb, **r))
    for j, s in enumerate(rng.choice(W_idx_hot, N_HOT)):
        for f in FS:
            drv, amb = _path(W, int(s), np.random.default_rng([seed, 999, j]))
            r = _one(v, drv, f, seed * 1000 + 500 + j)
            out.append(dict(veh=i, kind=v.kind, role="hot", run=j, f=f, amb=amb, **r))
    return out


_WEATHER = None


def _init():
    global _WEATHER
    _WEATHER = _weather()


def scores(R, known, rng):
    """차량마다 기준선으로 지표 예측 → 시험 운행의 표준화 잔차 최댓값(높을수록 '능력이 줄었다')."""
    out = []
    for veh, g in R.groupby("veh"):
        b = g[g.role == "base"]
        amb_obs = lambda a: a + rng.normal(0, AMB_ERR, len(a))
        zs = {}
        for col in ("duty", "p90"):
            bb = b[b[col].notna()]
            if len(bb) < 5:
                zs[col] = None; continue
            if known:
                A = np.c_[np.ones(len(bb)), amb_obs(bb.amb.to_numpy())]
                coef, *_ = np.linalg.lstsq(A, bb[col].to_numpy(), rcond=None)
                res = bb[col].to_numpy() - A @ coef
            else:
                coef = np.array([bb[col].mean(), 0.0]); res = bb[col].to_numpy() - coef[0]
            zs[col] = (coef, max(np.std(res, ddof=2 if known else 1), 0.02))
        t = g[g.role.isin(["null", "test"])].copy()
        a_obs = amb_obs(t.amb.to_numpy())
        z = np.full((len(t), 2), np.nan)
        for k, col in enumerate(("duty", "p90")):
            if zs[col] is None:
                continue
            coef, sd = zs[col]
            z[:, k] = (t[col].to_numpy() - (coef[0] + coef[1] * a_obs)) / sd
        sc = np.nanmax(np.where(np.isnan(z), -np.inf, z), axis=1)
        sc[~np.isfinite(sc)] = 0.0
        t["score"] = sc
        out.append(t)
    return pd.concat(out)


def evaluate(R, known, fa_month=1.0, seed=0):
    S = scores(R, known, np.random.default_rng(seed))
    rows, per_veh = [], []
    for kind, Sk in S.groupby("kind"):
        null = Sk[Sk.role == "null"]
        thr_run = float(np.quantile(null.score, 1 - fa_month / RUNS_PER_MONTH))
        wk_null = null.groupby("veh").score.mean()
        thr_wk = float(np.quantile(wk_null, 1 - fa_month / (RUNS_PER_MONTH / 10)))
        T = Sk[Sk.role == "test"]
        for f, Tf in T.groupby("f"):
            wk = Tf.groupby("veh").score.mean()
            rows.append(dict(외기=("앎" if known else "모름"), 오경보_차량월=round(fa_month, 2), 칸=kind, f=f, 운행당_감지율=(Tf.score > thr_run).mean(),
                             주간_감지차량비율=(wk > thr_wk).mean(), 차량수=Tf.veh.nunique()))
        wk = T.groupby(["veh", "f"]).score.mean().unstack()
        for veh, r in wk.iterrows():
            # 지속 감지: 그 f 와 더 큰 모든 f 에서 경보(저하는 되돌아가지 않으므로 한 번 우연히 넘은 것은 감지로 치지 않음)
            pos = [f for f in FS if f > 0]
            det = [f for k, f in enumerate(pos) if all(r[g] > thr_wk for g in pos[k:])]
            per_veh.append(dict(외기=("앎" if known else "모름"), 오경보_차량월=round(fa_month, 2), veh=veh, kind=kind, f_det_wk=min(det) if det else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(per_veh)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cm.sealed_guard(argv)
    n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 300
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 8
    os.makedirs(cm.OUT, exist_ok=True)
    P = pickle.load(open(VEH, "rb"))
    P = P[P.ok.astype(bool)].reset_index(drop=True)
    rng = np.random.default_rng(20261129)
    pick = pd.concat([P[P.kind == k].sample(min(n, (P.kind == k).sum()), random_state=1) for k in ("chilled", "frozen")])
    W = _weather()
    hh, mm = W.time.dt.hour, W.time.dt.month
    aug_idx = np.flatnonzero(mm.isin([8, 9, 10, 11]) & hh.between(6, 15) & (np.arange(len(W)) < len(W) - 8))
    hot_idx = np.flatnonzero(mm.isin([7, 8]) & hh.between(12, 13) & (np.arange(len(W)) < len(W) - 8))
    jobs = [(int(i), v, aug_idx, hot_idx, int(rng.integers(1e9))) for i, v in pick.iterrows()]
    cache = os.path.join(os.environ.get("TEMP", "."), "margin_degr_runs.pkl")
    if "--reuse" in argv and os.path.exists(cache):        # 시뮬레이션은 그대로 두고 판정만 다시
        R = pd.read_pickle(cache)
    else:
        rows = []
        with ProcessPoolExecutor(workers, initializer=_init) as ex:
            for k, r in enumerate(ex.map(vehicle_job, jobs, chunksize=4)):
                rows += r
                if k % 100 == 0:
                    print("차량", k, "/", len(jobs), flush=True)
        R = pd.DataFrame(rows)
        R.to_pickle(cache)
    out_rate, out_veh = [], []
    for known in (True, False):
      for fa in (1.0, 1 / 3):                 # 차량-월 1건(요청 기준), 차량-분기 1건(엄격)
        a, b = evaluate(R, known, fa)
        out_rate.append(a); out_veh.append(b)
    rate = pd.concat(out_rate); veh = pd.concat(out_veh)
    # 첫 긴 이탈 f(여름 오후 5일 중 하루라도)
    hot = R[R.role == "hot"].groupby(["veh", "f"]).n_long.sum().unstack()
    f_exc = hot.apply(lambda r: next((f for f in FS if r[f] > 0), np.nan), axis=1).rename("f_exc")
    veh = veh.merge(f_exc, left_on="veh", right_index=True, how="left")
    veh["건강해도_여름긴이탈"] = veh.f_exc == 0.0
    veh["리드_pp"] = 100 * (veh.f_exc - veh.f_det_wk)
    veh.to_csv(os.path.join(cm.OUT, "저하_차량별.csv"), index=False, encoding="utf-8-sig")
    rate.to_csv(os.path.join(cm.OUT, "저하_감지율.csv"), index=False, encoding="utf-8-sig")
    summ = []
    for (amb, fa, kind), g in veh.groupby(["외기", "오경보_차량월", "kind"]):
        rk = rate[(rate.외기 == amb) & (rate.오경보_차량월 == fa) & (rate.칸 == kind)].set_index("f")
        f80_wk = next((f for f in FS if f > 0 and rk.loc[f, "주간_감지차량비율"] >= 0.8), np.nan)
        f80_run = next((f for f in FS if f > 0 and rk.loc[f, "운행당_감지율"] >= 0.8), np.nan)
        cand = g[~g.건강해도_여름긴이탈 & g.f_exc.notna()]          # 건강할 때 여름 긴 이탈이 없고, 0.5 안에서 생기는 차량
        both = cand[cand.f_det_wk.notna()]
        summ.append(dict(외기=amb, 오경보_차량월=fa, 칸=kind, 차량=len(g), 감지한계_주간80=f80_wk, 감지한계_운행당80=f80_run, 건강차량_주간경보율=rk.loc[0.0, "주간_감지차량비율"],
                         건강해도_여름긴이탈_비율=g.건강해도_여름긴이탈.mean(), 저하50까지_여름긴이탈없음=g.f_exc.isna().mean(),
                         첫긴이탈f_중앙=cand.f_exc.median(),
                         이탈전_감지비율=float((both.f_det_wk < both.f_exc).sum() / max(len(cand), 1)),
                         리드_pp_중앙=both.리드_pp.median(), 리드_월_중앙_1pp가정=both.리드_pp.median() / LEAK_PP_PER_MONTH))
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(cm.OUT, "저하_감지한계_리드.csv"), index=False, encoding="utf-8-sig")
    print(rate.round(3).to_string()); print(S.round(3).to_string())


if __name__ == "__main__":
    main()
