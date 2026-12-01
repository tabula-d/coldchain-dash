"""Real vs synthetic fidelity diagnostics (read-only on repo data)."""
import sys, json, numpy as np, pandas as pd
from pathlib import Path

REPO = Path(r"C:\Users\works\workspace\projects\school\wemeet-mobility\wemeet-algo")
OUT = Path(__file__).parent / "out"; OUT.mkdir(exist_ok=True)
COLS = ["trip", "dur", "el", "u1", "t1", "lo1", "hi1", "u2", "t2", "lo2", "hi2", "status"]

def load(p):
    d = pd.read_csv(p, encoding="utf-8-sig")
    d.columns = COLS
    return d

def to_long(d, src):
    parts = []
    for c in ("1", "2"):
        x = d[["trip", "dur", "el", "u" + c, "t" + c, "lo" + c, "hi" + c]].copy()
        x.columns = ["trip", "dur", "el", "usage", "t", "lo", "hi"]
        x["ch"] = int(c)
        parts.append(x[x.usage.isin(["냉장", "냉동"])])
    L = pd.concat(parts)
    L["src"] = src
    L.loc[L.t.abs() > 100, "t"] = np.nan          # sentinel values
    return L.sort_values(["trip", "ch", "el"])

def run_feats(g):
    t = g.t.to_numpy(float); el = g.el.to_numpy(float)
    ok = ~np.isnan(t); tt = t[ok]
    if len(tt) < 30:
        return None
    lo, hi = g.lo.iloc[0], g.hi.iloc[0]
    d = np.diff(tt)
    out = (tt > hi) | (tt < lo)
    starts = np.sum(np.diff(np.r_[0, out.astype(int)]) == 1)
    ac = lambda v: np.corrcoef(v[:-1], v[1:])[0, 1] if len(v) > 3 and v.std() > 0 else np.nan
    dl = np.diff(el)
    return dict(
        usage=g.usage.iloc[0], lo=lo, hi=hi, n=len(tt), dur_h=len(tt) / 60,
        mean=tt.mean(), std=tt.std(), med=np.median(tt), p05=np.percentile(tt, 5), p95=np.percentile(tt, 95),
        tmin=tt.min(), tmax=tt.max(), margin_mean=hi - tt.mean(), iqr=np.subtract(*np.percentile(tt, [75, 25])),
        first=tt[0], last=tt[-1], first10_mean=tt[:10].mean(),
        d_std=d.std(), d_mad=np.mean(np.abs(d)), d_p99=np.percentile(np.abs(d), 99), d_max=np.abs(d).max(),
        d_zero=np.mean(d == 0), d_small=np.mean(np.abs(d) <= 0.1), d_big=np.mean(np.abs(d) >= 2),
        d_ac1=ac(d), t_ac1=ac(tt - pd.Series(tt).rolling(31, center=True, min_periods=1).mean().to_numpy()),
        d_skew=pd.Series(d).skew(), d_kurt=pd.Series(d).kurt(),
        up_frac=np.mean(d > 0), down_frac=np.mean(d < 0),
        out_frac=out.mean(), exc_per_h=starts / (len(tt) / 60),
        dec1=np.mean(np.isclose(tt * 10, np.round(tt * 10))),
        nan_frac=1 - ok.mean(), el0=el[0], el_irreg=np.mean(dl != 60) if len(dl) else 0,
    )

def feats(L):
    rows = []
    for (trip, ch), g in L.groupby(["trip", "ch"], sort=False):
        f = run_feats(g)
        if f: rows.append(dict(trip=trip, ch=ch, src=g.src.iloc[0], **f))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ver = sys.argv[1] if len(sys.argv) > 1 else "v1.1"
    real = to_long(load(REPO / "data/raw/temperature_3months.csv"), "real")
    trips = np.sort(real.trip.unique()); cut = trips[int(len(trips) * 0.6)]
    real["part"] = np.where(real.trip < cut, "train", "rest")
    F = [feats(real).assign(part=lambda x: np.where(x.trip < cut, "train", "rest"))]
    for mode in ("real-rate", "enriched"):
        S = to_long(load(REPO / f"이도겸/data/{ver}/{mode}/synthetic_trips.csv"), mode)
        F.append(feats(S).assign(part=mode))
    F = pd.concat(F, ignore_index=True)
    F.to_parquet(OUT / "run_feats.parquet") if False else F.to_csv(OUT / "run_feats.csv", index=False)
    print(F.groupby(["src", "usage"]).size())
