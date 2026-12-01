"""usage: python engine_run.py <synth dir> <out dir>  (cwd = worktree). Uses cached real L/runs; caches trained engine."""
import sys, os, pickle, json, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
D = Path(__file__).parent
from coldeye.real.engine import real_config
from coldeye.real.data import read_raw, to_long
from 이도겸.synth import engine_eval as ee
t0 = time.time()
cfg = real_config(persist_feats="v2")
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
bp = D / "out/engine_B.pkl"
if bp.exists():
    B, empty, th = pickle.load(open(bp, "rb")); cfg.theta1, cfg.theta2 = th
else:
    B, empty = ee.train_engine(L, R, cfg, log=lambda *a, **k: None)
    pickle.dump((B, empty, (cfg.theta1, cfg.theta2)), open(bp, "wb"))
print("engine ready", round(time.time() - t0), "s θ1", cfg.theta1, "θ2", cfg.theta2, flush=True)
sd, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
Ls = to_long(read_raw(sd / "synthetic_trips.csv"))
E = pd.read_csv(sd / "events.csv", encoding="utf-8-sig")
A = ee.engine_alerts(Ls, B, cfg, empty)
tab, rate, H = ee.evaluate(Ls, E, A, cfg)
P = ee.summary_by_problem(tab)
tab.to_csv(out / "engine_by_event.csv", index=False, encoding="utf-8-sig"); P.to_csv(out / "engine_by_problem.csv", index=False, encoding="utf-8-sig")
json.dump(dict(alerts_per_10h=rate, theta1=cfg.theta1, theta2=cfg.theta2), open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("운행 10시간당 알림:", rate); print(P.to_string(index=False)); print("done", round(time.time() - t0), "s")
