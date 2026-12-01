import sys, os, pickle, winreg
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
D = Path(__file__).parent; OUT = D / "out/season"; OUT.mkdir(parents=True, exist_ok=True)
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
    os.environ["KMA_APIHUB_KEY"] = winreg.QueryValueEx(k, "KMA_APIHUB_KEY")[0]
from 이도겸.synth.generate import run
from 이도겸.synth.weather import get_hourly
from 이도겸.synth import engine_eval as ee
from coldeye.real.engine import real_config
from coldeye.real.data import read_raw, to_long
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
cfg = real_config(persist_feats="v2")
B, empty, th = pickle.load(open(D / "out/engine_B.pkl", "rb")); cfg.theta1, cfg.theta2 = th
W = get_hourly("kma")
seasons = {"선선(3~5·9~11월)": [3, 4, 5, 9, 10, 11], "한여름(7~8월)": [7, 8], "한겨울(12~2월)": [12, 1, 2]}
res = {}
for nm, months in seasons.items():
    Wx = W[W.time.dt.month.isin(months)]
    out = OUT / nm
    S, E, T, meta = run(1500, 0, "enriched", "first", "kma", str(out), L, R, Wx)
    Ls = to_long(read_raw(out / "synthetic_trips.csv"))
    A = ee.engine_alerts(Ls, B, cfg, empty)
    tab, rate, H = ee.evaluate(Ls, E, A, cfg)
    tab["계절"] = nm; res[nm] = (tab, rate, T.T_amb_mean.mean(), Ls.out.mean(), E)
    print(f"[{nm}] 외기 평균 {T.T_amb_mean.mean():.1f}℃ | 이탈 기록 {Ls.out.mean():.3f} | 10시간당 {rate}", flush=True)
rows = []
for nm, (tab, rate, ta, o, E) in res.items():
    t = tab[tab.방식.isin(["현행: 차량 20분", "엔진: 2차 + E5", "엔진: 보내는 알림 전체"])]
    for _, r in t.iterrows():
        rows.append(dict(계절=nm, 사건=r.type, 방식=r.방식, 사건수=r.사건, 알림비율=r.알림비율, 대응필요_알림비율=r.get("대응필요_알림비율"), 지연=r.지연중앙_분))
    ev = E.groupby("type").caused_out.mean()
    print(nm, "이탈로 이어진 비율:", ev.reindex(["door_open", "defrost", "unit_off_stop", "failure", "overcool"]).round(2).to_dict())
X = pd.DataFrame(rows)
X.to_csv(OUT / "season_compare.csv", index=False, encoding="utf-8-sig")
P = X[X.사건.isin(["door_open", "defrost", "unit_off_stop", "failure", "degradation", "overcool"])].pivot_table(index=["사건", "방식"], columns="계절", values="알림비율").round(3)
print(P.to_string())
