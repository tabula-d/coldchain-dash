"""차량 표본 전체(실데이터 학습 구간, 이탈 없음·가끔 이탈)를 센서 기록 기준으로 보정해 저장한다(설계 3-1).
실행: python -m 이도겸.routesim.calibrate_all  → out/routesim/vehicle_calibrated.pkl (통과 여부 포함)"""
import os, pickle, sys
import numpy as np, pandas as pd
from 이도겸.routesim import vehicles as V, thermal as TH
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--tau", type=float, nargs=2, default=[1.0, 3.0]); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="vehicle_calibrated.pkl"); a = ap.parse_args()
    P = V.load_pool().reset_index(drop=True)
    if a.n:
        P = P.sample(a.n, random_state=0)                 # 수정 2 격자용 부분 표본
    out = []
    for i, v in P.iterrows():
        box, sp, band, tau, info = TH.calibrate(v, seed=int(i), tau_rng=tuple(a.tau))
        out.append(dict(i=int(i), kind=v.kind, cls=v.cls, lo=v.lo, hi=v.hi, noise=v.noise, box=box, T_sp=sp, band=band, tau=tau, **info))
        if i % 200 == 0:
            print(i, flush=True)
    X = pd.DataFrame(out)
    pickle.dump(X, open(os.path.join(V.OUT, a.out), "wb"))
    print(X.groupby(["kind", "cls"]).ok.mean().round(3).to_string())
