"""Tropical stress test: same seed, Korea (Open-Meteo) vs overseas weather; engine + current rule per event type."""
import sys, pickle, json, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
D = Path(__file__).parent
from 이도겸.synth.generate import run
from 이도겸.synth import engine_eval as ee
from coldeye.real.engine import real_config
from coldeye.real.data import read_raw, to_long
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
cfg = real_config(persist_feats="v2")
B, empty, th = pickle.load(open(D / "out/engine_B.pkl", "rb")); cfg.theta1, cfg.theta2 = th
Wk = pickle.load(open(D / "out/weather.pkl", "rb")); Wo = pd.read_pickle(D / "out/weather_overseas.pkl")
mode = sys.argv[1]
res = {}
for name, Wx in (("한국", Wk), ("동남아·대만", Wo)):
    out = D / f"out/stress/{mode}_{name}"
    S, E, T, meta = run(1500, 0, mode, "first", "auto", str(out), L, R, Wx)
    Ls = to_long(read_raw(out / "synthetic_trips.csv"))
    A = ee.engine_alerts(Ls, B, cfg, empty)
    tab, rate, H = ee.evaluate(Ls, E, A, cfg)
    tab.to_csv(out / "engine_by_event.csv", index=False, encoding="utf-8-sig")
    o = Ls.out.mean()
    ev = E.groupby("type").agg(n=("type", "size"), 이탈발생=("caused_out", "mean"), 최대폭=("max_excess_c", "median"))
    res[name] = dict(tab=tab, rate=rate, out=o, ev=ev, Tamb=T.T_amb_mean.mean())
    print(f"[{name}] 외기 평균 {T.T_amb_mean.mean():.1f}℃ | 이탈 기록 비율 {o:.3f} | 10시간당 알림 {rate}", flush=True)
k, o = res["한국"], res["동남아·대만"]
evc = k["ev"].join(o["ev"], lsuffix="_한국", rsuffix="_해외").round(2)
print("\n[사건 유형별 이탈 발생·최대 폭]\n" + evc.to_string())
m = k["tab"].merge(o["tab"], on=["type", "방식"], suffixes=("_한국", "_해외"))
m = m[m.방식.isin(["현행: 차량 20분", "엔진: 2차 + E5", "엔진: 보내는 알림 전체"])]
cols = ["type", "방식", "사건_한국", "사건_해외", "알림비율_한국", "알림비율_해외", "지연중앙_분_한국", "지연중앙_분_해외", "사건당_알림_한국", "사건당_알림_해외"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print("\n[엔진·현행 규칙: 한국 외기 vs 동남아·대만 외기]\n" + m[cols].round(2).to_string(index=False))
m[cols].to_csv(D / f"out/stress/{mode}_compare.csv", index=False, encoding="utf-8-sig")
