"""Final v2 generation + full validation. usage: python final_run.py <mode|v1check>  (cwd = worktree root)"""
import os, sys, pickle, time, filecmp, winreg
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:      # KMA key from user env (never printed)
    try:
        os.environ["KMA_APIHUB_KEY"] = winreg.QueryValueEx(k, "KMA_APIHUB_KEY")[0]
    except OSError:
        pass
D = Path(__file__).parent
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
from 이도겸.synth.generate import run
from 이도겸.synth.weather import get_hourly
W = get_hourly("kma")
print("weather", sorted(W.source.unique()), flush=True)
arg = sys.argv[1]
t0 = time.time()
if arg == "v1check":
    out = D / "out/v1check"
    run(1500, 0, "real-rate", "first", "kma", str(out), L, R, W, policy="v1")
    ref = Path(r"C:\Users\works\workspace\projects\school\wemeet-mobility\wemeet-algo\이도겸\data\v1.1\real-rate")
    import pandas as pd
    for f in ("synthetic_trips.csv", "trips.csv", "events.csv"):
        a, b = pd.read_csv(out / f, encoding="utf-8-sig"), pd.read_csv(ref / f, encoding="utf-8-sig")
        a = a[[c for c in b.columns]]
        print(f, "same values as v1.1 (original columns):", a.shape == b.shape and a.equals(b))
else:
    out = f"이도겸/data/v2.2/{arg}"
    S, E, T, meta = run(1500, 0, arg, "first", "kma", out, L, R, W)
    print("generated", round(time.time() - t0), "s", flush=True)
    from 이도겸.synth.validate import validate
    validate(L, R, S, E, T, out)
print("done", round(time.time() - t0), "s")
