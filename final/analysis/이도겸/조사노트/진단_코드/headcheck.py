import os, sys, pickle, winreg
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).parent
sys.path.insert(0, ".")                 # coldeye from worktree
sys.path.insert(0, str(D / "headpkg"))  # 이도겸 from HEAD
import warnings; warnings.filterwarnings("ignore")
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
    os.environ["KMA_APIHUB_KEY"] = winreg.QueryValueEx(k, "KMA_APIHUB_KEY")[0]
import 이도겸.synth.generate as G; print("module", G.__file__)
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
W = G.get_hourly("kma")
out = D / "out/headcheck"
G.run(1500, 0, "real-rate", "first", "kma", str(out), L, R, W)
import pandas as pd
ref = Path(r"C:\Users\works\workspace\projects\school\wemeet-mobility\wemeet-algo\이도겸\data\v1.1\real-rate")
for f in ("trips.csv", "synthetic_trips.csv"):
    a, b = pd.read_csv(out / f, encoding="utf-8-sig"), pd.read_csv(ref / f, encoding="utf-8-sig")
    print(f, a.shape, b.shape, a.equals(b))
    if f == "trips.csv": print((a.bg_trip.values[:10]), b.bg_trip.values[:10])
b2 = pd.read_csv(D / "out/v1check/trips.csv", encoding="utf-8-sig")
print("v1check vs head trips equal:", b2[a.columns].equals(a))
