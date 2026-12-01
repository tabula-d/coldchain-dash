import sys, os, pickle, json, time, winreg
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
D = Path(__file__).parent; OUT = D / "out/p2"; OUT.mkdir(parents=True, exist_ok=True)
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
    os.environ["KMA_APIHUB_KEY"] = winreg.QueryValueEx(k, "KMA_APIHUB_KEY")[0]
from coldeye.real.engine import real_config, split_trips
from 이도겸.p2 import evaluate as ev
from 이도겸.p2.early import features, detect, DEFAULT
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
cfg = real_config(persist_feats="v2")
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
B, empty, th = pickle.load(open(D / "out/engine_B.pkl", "rb")); cfg.theta1, cfg.theta2 = th
# 1) 조정용 가상데이터 seed 1
s1 = Path("이도겸/data/v2.2s1/enriched")
if not (s1 / "synthetic_trips.csv").exists():
    from 이도겸.synth.generate import run
    from 이도겸.synth.weather import get_hourly
    run(1500, 1, "enriched", "first", "kma", str(s1), L, R, get_hourly("kma"))
log("seed1 ready")
MAIN = Path(r"C:\Users\works\workspace\projects\school\wemeet-mobility\wemeet-algo\이도겸\data\v2.2")
tr, va, te = split_trips(L.vid.values, 0, order=True)
cache = OUT / "sets.pkl"
if cache.exists():
    SETS = pickle.load(open(cache, "rb"))
else:
    SETS = {}
    SETS["RV"] = ev.real_set(L, va, B, cfg, empty); log("RV")
    SETS["RT"] = ev.real_set(L, te, B, cfg, empty); log("RT")
    SETS["SY"] = ev.synth_set(str(s1), B, cfg, empty); log("SY")
    SETS["ST"] = ev.synth_set(str(MAIN / "enriched"), B, cfg, empty); log("ST")
    SETS["ST2"] = ev.synth_set(str(MAIN / "real-rate"), B, cfg, empty); log("ST2")
    for k, S in SETS.items():
        S["F"] = features(S["L"])
    pickle.dump(SETS, open(cache, "wb")); log("features cached")
for S in SETS.values():
    S["cfg"] = cfg
# 2) 기본값 확인
log("=== 기본 임계값 ===")
print(ev.synth_report(SETS["SY"], detect(None, None, SETS["SY"]["F"])).T.to_string())
print(ev.real_report(SETS["RV"], detect(None, None, SETS["RV"]["F"]), cfg).to_string(index=False))
# 3) 조정(seed1 + 실데이터 검증 구간)
log("=== 조정 ===")
best, T = ev.tune(SETS["SY"], SETS["RV"], log=print)
T.to_csv(OUT / "tune_grid.csv", index=False, encoding="utf-8-sig")
json.dump(best, open(OUT / "best_params.json", "w", encoding="utf-8"), ensure_ascii=False)
log("best", best)
# 4) 보고(평가 세트)
log("=== 평가: 가상 seed0 enriched ===")
SR = ev.synth_report(SETS["ST"], detect(None, best, SETS["ST"]["F"])); print(SR.T.to_string()); SR.to_csv(OUT / "test_synth_enriched.csv", index=False, encoding="utf-8-sig")
log("=== 평가: 가상 seed0 real-rate ===")
SR2 = ev.synth_report(SETS["ST2"], detect(None, best, SETS["ST2"]["F"])); print(SR2.T.to_string()); SR2.to_csv(OUT / "test_synth_realrate.csv", index=False, encoding="utf-8-sig")
log("=== 평가: 실데이터 평가 구간 ===")
P = detect(None, best, SETS["RT"]["F"])
RR = ev.real_report(SETS["RT"], P, cfg); print(RR.to_string(index=False)); RR.to_csv(OUT / "test_real.csv", index=False, encoding="utf-8-sig")
print("E8 규칙별:", P.rule.value_counts().to_dict())
log("done")
