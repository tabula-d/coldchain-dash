"""Fast generator iteration: python iterate.py <tag> [n] [mode] [json overrides]. cwd = worktree root."""
import sys, json, time, pickle, numpy as np, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, ".")
import warnings; warnings.filterwarnings("ignore")
D = Path(__file__).parent
tag = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
mode = sys.argv[3] if len(sys.argv) > 3 else "real-rate"
ov = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
policy = (ov or {}).pop("policy", "v2") if ov else "v2"
L, R = pickle.load(open(D / "out/real_L_runs.pkl", "rb"))
from 이도겸.synth.generate import run
from 이도겸.synth.weather import get_hourly
from 이도겸.synth import realism as rz
W = pickle.load(open(D / "out/weather.pkl", "rb")) if (D / "out/weather.pkl").exists() else get_hourly("auto")
pickle.dump(W, open(D / "out/weather.pkl", "wb"))
out = D / "out/iter" / tag
t0 = time.time()
S, E, T, meta = run(n, 0, mode, "first", "auto", str(out), L, R, W, rate_override=ov, policy=policy)
print("gen", round(time.time() - t0), "s | bg", meta["n_backgrounds"], "used", meta["n_backgrounds_used"], "maxreuse", meta["max_reuse"], "donors", meta.get("n_donors"))
# realism
FR = pd.read_csv(D / "out/run_feats.csv")
FR = FR[FR.src == "real"]; FR["kind"] = FR.usage.map(rz.KIND)
ids = np.sort(FR.trip.unique()); cut = ids[int(len(ids) * 0.6)]
tr = FR[FR.trip < cut]
FS = rz.run_features(rz.long(rz.read(out / "synthetic_trips.csv")))
FS["group"] = "b" + FS.trip.map(T.set_index("trip").bg_trip).astype(str)
auc, imp = rz.c2st(tr, FS)
al, _ = rz.c2st(tr, FS, rz.LEVEL); ad, _ = rz.c2st(tr, FS, rz.DYN)
print(f"AUC all {auc:.3f} | level {al:.3f} | dyn {ad:.3f} | top: " + ", ".join(f"{k} {v:.3f}" for k, v in imp.head(6).items()))
ks = rz.ks_table(tr, FS)
print("KS median", ks.KS.median().round(3), "| worst:", ks.sort_values("KS", ascending=False).head(6)[["칸", "통계", "실데이터_평균", "가상_평균", "실데이터_표준편차", "가상_표준편차", "KS"]].to_string(index=False))
for k in ("chilled", "frozen"):
    a, b = tr[tr.kind == k], FS[FS.kind == k]
    print(f"{k}: out_frac {a.out_frac.mean():.3f} vs {b.out_frac.mean():.3f} | exc/h {a.exc_per_h.mean():.2f} vs {b.exc_per_h.mean():.2f} | clean {np.mean(a.out_frac==0):.2f} vs {np.mean(b.out_frac==0):.2f} | chronic(>=.5) {np.mean(a.out_frac>=.5):.2f} vs {np.mean(b.out_frac>=.5):.2f} | first p90 {a['first'].quantile(.9):.1f} vs {b['first'].quantile(.9):.1f}")
g = E.groupby("type").agg(n=("type", "size"), out=("caused_out", "mean"), det=("detectable", "mean"), scored=("scored", "mean"))
print(g.round(2).to_string())
