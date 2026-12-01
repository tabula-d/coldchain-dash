"""Load real data once via coldeye (L, runs) and pickle for fast generator iterations. Run with cwd = worktree root."""
import sys, time, pickle, numpy as np, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, ".")
from coldeye.paths import raw_csv
from coldeye.real.data import read_raw, to_long, channel_runs
t0 = time.time()
L = to_long(read_raw(raw_csv())); print("to_long", round(time.time() - t0), "s", flush=True)
R = channel_runs(L); print("runs", round(time.time() - t0), "s", flush=True)
out = Path(__file__).parent / "out" / "real_L_runs.pkl"
pickle.dump((L, R), open(out, "wb"))
trips = np.sort(L.vid.unique()); train = set(trips[: int(len(trips) * 0.6)])
R["train"] = R.vid.isin(train)
print(pd.crosstab([R.train, R.cls], R.stable))
from 이도겸.synth.generate import backgrounds
for pol in ("v1", "v2"):
    print(pol, "background trips", len(backgrounds(L, R, policy=pol)))
print(R[R.train & (R.cls == "chronic")].groupby(["kind", "chronic_type"]).size())
