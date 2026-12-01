import sys, os, pickle, json, winreg
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
D = Path(__file__).parent
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
    os.environ["KMA_APIHUB_KEY"] = winreg.QueryValueEx(k, "KMA_APIHUB_KEY")[0]
from 이도겸.synth.generate import run
from 이도겸.synth.weather import get_hourly
from 이도겸.synth import engine_eval as ee, gap_eval as ge, realism as rz
from coldeye.real.engine import real_config
from coldeye.real.data import read_raw, to_long
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
cfg = real_config(persist_feats="v2")
B, empty, th = pickle.load(open(D / "out/engine_B.pkl", "rb")); cfg.theta1, cfg.theta2 = th
W = get_hourly("kma")
mode = sys.argv[1]
out = Path(f"이도겸/data/v2.3/{mode}")
S, E, T, meta = run(1500, 0, mode, "first", "kma", str(out), L, R, W, policy="v2.3")
print("n_gap_pool", meta["n_gap_pool"], flush=True)
Ls = to_long(read_raw(out / "synthetic_trips.csv"))
# 사실감 빠른 확인(실데이터 학습 구간 특징은 diag 캐시)
FR = pd.read_csv(D / "out/run_feats.csv"); FR = FR[FR.src == "real"]; FR["kind"] = FR.usage.map(rz.KIND)
ids = np.sort(FR.trip.unique()); tr = FR[FR.trip < ids[int(len(ids) * 0.6)]]
FS = rz.run_features(rz.long(rz.read(out / "synthetic_trips.csv"))); FS["group"] = "b" + FS.trip.map(T.set_index("trip").bg_trip).astype(str)
print("판별 AUC", round(rz.c2st(tr, FS)[0], 3), flush=True)
# 실데이터와 공백 분포 비교
def gaps_of(Lx, train_only=False):
    out = []
    for (v, c), g in Lx.groupby(["vid", "ch"], sort=False):
        t = g.t_min.to_numpy(); Tt = g["T"].to_numpy(float); dt = np.diff(t)
        for k in np.flatnonzero(dt > 2.0):
            out.append((v, t[k], dt[k] - 1, Tt[k + 1] - Tt[k]))
    return pd.DataFrame(out, columns=["vid", "start", "gap", "dT"]).drop_duplicates(["vid", "start"])
Gs = gaps_of(Ls); Gr = pd.read_csv(D / "out/real_gaps_train.csv")
for nm, G, n in (("실데이터 학습", Gr, 3385), ("가상 v2.3", Gs, 1500)):
    l = G[G.gap >= 60]
    print(f"{nm}: 공백/운행 {len(G)/n:.2f} | 길이 중앙 {G.gap.median():.1f} | 60분+ {len(l)/n:.3f}/운행, 뒤 +2℃ 이상 {np.mean(l.dT>=2):.0%}")
A = ee.engine_alerts(Ls, B, cfg, empty)
arr = pd.read_csv(out / "arrivals.csv", encoding="utf-8-sig") if (out / "arrivals.csv").exists() else pd.DataFrame()
summ, tabs = ge.evaluate_gaps(Ls, E, A, arr, cfg)
print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
json.dump(summ, open(out / "gap_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
