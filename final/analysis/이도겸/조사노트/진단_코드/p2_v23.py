import sys, os, pickle, json, time, winreg
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
D = Path(__file__).parent; OUT = D / "out/p2v23"; OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
    os.environ["KMA_APIHUB_KEY"] = winreg.QueryValueEx(k, "KMA_APIHUB_KEY")[0]
from coldeye.real.engine import real_config
from coldeye.real.data import read_raw, to_long
from 이도겸.synth.generate import run
from 이도겸.synth.weather import get_hourly
from 이도겸.synth.validate import validate
from 이도겸.synth import engine_eval as ee, gap_eval as ge
from 이도겸.p2 import evaluate as ev
from 이도겸.p2.early import features, detect
cfg = real_config(persist_feats="v2")
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
B, empty, th = pickle.load(open(D / "out/engine_B.pkl", "rb")); cfg.theta1, cfg.theta2 = th
W = get_hourly("kma")
specs = {"SY": ("enriched", 1, "이도겸/data/v2.3s1/enriched", False), "ST": ("enriched", 0, "이도겸/data/v2.3/enriched", True),
         "ST2": ("real-rate", 0, "이도겸/data/v2.3/real-rate", True)}
SETS = {}
old = pickle.load(open(D / "out/p2/sets.pkl", "rb"))
SETS["RV"], SETS["RT"] = old["RV"], old["RT"]; del old
for key, (mode, seed, path, val) in specs.items():
    if not Path(path, "synthetic_trips.csv").exists():
        S_, E_, T_, M_ = run(1500, seed, mode, "first", "kma", path, L, R, W, policy="v2.3")
        if val:
            validate(L, R, S_, E_, T_, path)
    SETS[key] = ev.synth_set(path, B, cfg, empty); SETS[key]["F"] = features(SETS[key]["L"]); SETS[key]["path"] = path
    log(key, "ready")
for S in SETS.values(): S["cfg"] = cfg
# 빠른 탐색
g1 = dict(a1=[1.5, 2.0, 3.0], s1=[0.1, 0.15, 0.25], c1=[0.3, 0.45, 0.6], persist=[2, 4], use=[("R1", "R2")])
g2 = dict(a1=[2.0], s1=[0.15], c1=[0.3, 0.45], persist=[2], s3=[0.03, 0.05], c3=[0.5, 0.7], a3=[1.5, 2.5], m3=[1.0, 2.5], p3=[5, 10], use=[("R1", "R2", "R3")])
T1, F1 = ev.fast_frontier(SETS["SY"], SETS["RV"], g1, log=log)
T2, F2 = ev.fast_frontier(SETS["SY"], SETS["RV"], g2, log=log)
T = pd.concat([T1, T2], ignore_index=True); T.to_csv(OUT / "frontier_all.csv", index=False, encoding="utf-8-sig")
Tf = T[T.오경보_증가 <= 0.05].sort_values(["실데이터_알림증가", "포착"], ascending=[True, False])
pick = {}
for budget in (1.0, 2.0):
    c = Tf[Tf.실데이터_알림증가 <= budget]
    if len(c):
        r = c.sort_values("포착", ascending=False).iloc[0].to_dict()
        p = {k: r[k] for k in ["a1", "s1", "c1", "persist", "s3", "c3", "a3", "m3", "p3", "use"] if k in r and pd.notna(r[k])}
        if isinstance(p.get("use"), str):
            p["use"] = tuple(x.strip(" '") for x in p["use"].strip("()").split(",") if x.strip(" '"))
        for k in ("persist", "p3"):
            if k in p: p[k] = int(p[k])
        pick[f"+{budget:g}/10h"] = p
log("선택:", pick)
json.dump({k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in pick.items()},
          open(OUT / "picked_params.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# 평가 세트 보고
for nm, p in pick.items():
    log(f"=== 운영 지점 {nm}: {p}")
    for key in ("ST", "ST2"):
        SR = ev.synth_report(SETS[key], detect(None, p, SETS[key]["F"]))
        SR.to_csv(OUT / f"test_{key}_{nm.replace('/', '_')}.csv", index=False, encoding="utf-8-sig")
        print(key); print(SR.set_index("방식").T.to_string())
    RR = ev.real_report(SETS["RT"], detect(None, p, SETS["RT"]["F"]), cfg)
    RR.to_csv(OUT / f"test_real_{nm.replace('/', '_')}.csv", index=False, encoding="utf-8-sig"); print(RR.to_string(index=False))
# 공백·백필(사건 단위 지연): 백필 구간과 겹친 채점 사건의 첫 알림 시각, 도착 반영 전후
S = SETS["ST"]; path = S["path"]
arr = pd.read_csv(Path(path, "arrivals.csv"), encoding="utf-8-sig") if Path(path, "arrivals.csv").exists() else pd.DataFrame()
summ, tabs = ge.evaluate_gaps(S["L"], S["E"], S["A"], arr, cfg)
seg = tabs["seg"]; E = S["E"]; X = E[E.scored & E.detectable]
ov = []
for r in X.itertuples():
    sg = seg[(seg.trip == r.trip) & (seg.ch == r.ch)]
    ov.append(bool(len(sg) and ((sg.start <= r.end_min) & (sg.end >= r.onset_min)).any()))
Xo = X[np.array(ov, bool)]
Lc = S["L"].copy()
if len(arr):
    m = arr.rename(columns={"trip": "vid"}).set_index(["vid", "ch", "t_min"]).arrival_min
    a = m.reindex(pd.MultiIndex.from_arrays([Lc.vid, Lc.ch, Lc.t_min])).to_numpy()
    Lc["arrival_min"] = np.where(np.isnan(a), Lc.arrival_min, a)
from coldeye.core.evaluate import current_rule
eng = S["A"][S["A"].level.isin(ev.ENG)]
res = {}
for nm, a0, a1 in (("현행: 차량 20분", current_rule(S["L"], cfg, "vehicle"), current_rule(Lc, cfg, "vehicle")),
                   ("엔진: 2차 + E5", eng, ge.apply_arrival(eng, seg))):
    h0 = ee.hit_table(Xo, a0, nm); h1 = ee.hit_table(Xo, a1, nm)
    res[nm] = dict(백필과_겹친_채점사건=len(Xo), 포착_도착무시=round(float(h0.alerted.mean()), 3) if len(h0) else None,
                   포착_도착반영=round(float(h1.alerted.mean()), 3) if len(h1) else None,
                   지연중앙_도착무시=round(float(h0.delay.median()), 1) if h0.alerted.any() else None,
                   지연중앙_도착반영=round(float(h1.delay.median()), 1) if h1.alerted.any() else None)
summ["백필이 사건 포착에 주는 영향"] = res
print(json.dumps(summ, ensure_ascii=False, indent=1, default=str))
json.dump(summ, open(OUT / "gap_eval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
log("done")
