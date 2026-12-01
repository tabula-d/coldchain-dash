import sys, pickle, json, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
D = Path(__file__).parent; OUT = D / "out/p2"
from coldeye.real.engine import real_config
from 이도겸.p2 import evaluate as ev
cfg = real_config(persist_feats="v2")
SETS = pickle.load(open(OUT / "sets.pkl", "rb"))
for S in SETS.values(): S["cfg"] = cfg
grid = dict(a1=[1.5, 2.0, 3.0], s1=[0.1, 0.15, 0.25], c1=[0.3, 0.45], H=[20.0], persist=[2, 4],
            s3=[0.03, 0.05], c3=[0.5, 0.7], a3=[1.5, 2.5], m3=[1.0, 2.5], p3=[5, 10], use=[("R1", "R2", "R3"), ("R1", "R2")])
T, F = ev.frontier(SETS["SY"], SETS["RV"], grid)
T.to_csv(OUT / "frontier_all.csv", index=False, encoding="utf-8-sig"); F.to_csv(OUT / "frontier.csv", index=False, encoding="utf-8-sig")
