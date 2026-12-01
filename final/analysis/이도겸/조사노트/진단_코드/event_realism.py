"""Event-level realism: same bump detector on real and synthetic; compare injected-event bumps to real bumps.
usage: python event_realism.py <synthetic dir> <out dir>"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(r"C:\Users\works\workspace\projects\school\wemeet-mobility\wemeet-algo")
sys.path.insert(0, str(Path(__file__).parent / "v2pkg"))
import warnings; warnings.filterwarnings("ignore")
from 이도겸.synth import realism as rz   # loader only (unchanged in v2)

SDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
JUMP, WIN = 1.5, 3          # 3분 안에 1.5℃ 이상 변하면 사건

def bumps(L, sign):
    """sign=+1 상승 사건, -1 하강 사건. 반환: 사건 표."""
    rows = []
    for (trip, ch), g in L.groupby(["trip", "ch"], sort=False):
        t = (g.el.values / 60).round().astype(int); T = g.t.to_numpy(float) * sign
        lo, hi = g.lo.iat[0], g.hi.iat[0]
        n = len(T)
        if n < 30:
            continue
        k = WIN
        while k < n:
            seg = T[k - WIN:k + 1]
            if np.isnan(T[k]) or np.all(np.isnan(seg[:-1])):
                k += 1; continue
            pre = np.nanmin(seg[:-1]); jmin = k - WIN + int(np.nanargmin(seg[:-1]))
            if T[k] - pre >= JUMP:
                # 최고점: 이후 60분 안, 값이 다시 pre+절반 아래로 내려가기 전까지의 최대
                j = k; peak = T[k]; jp = k
                while j + 1 < n and j + 1 <= k + 60:
                    j += 1
                    if np.isnan(T[j]):
                        continue
                    if T[j] > peak:
                        peak, jp = T[j], j
                    if T[j] < pre + 0.5 * (peak - pre) and j > jp:
                        break
                rise = peak - pre
                d = np.diff(T[jmin:jp + 1]); d = d[~np.isnan(d)]
                half = pre + 0.5 * rise
                r = jp
                while r + 1 < n and r - jp < 120 and (np.isnan(T[r + 1]) or T[r + 1] > half):
                    r += 1
                rec = (r + 1 - jp) if r - jp < 120 else np.nan
                pre_raw, peak_raw = pre * sign, peak * sign
                out = (peak_raw > hi) if sign > 0 else (peak_raw < lo)
                rows.append(dict(trip=trip, ch=ch, kind=rz.KIND[g.usage.iat[0]], dir="상승" if sign > 0 else "하강",
                                 t0=int(t[jmin]), tpk=int(t[jp]), rise=rise, max_step=float(d.max()) if len(d) else np.nan,
                                 to_peak=int(t[jp] - t[jmin]), half_rec=rec, out=bool(out),
                                 pre_margin=(hi - pre_raw) if sign > 0 else (pre_raw - lo)))
                k = max(r, jp) + 1
            else:
                k += 1
    return pd.DataFrame(rows)

FEATS = ["rise", "max_step", "to_peak", "half_rec", "pre_margin"]
NAMES = {"rise": "변화 폭(℃)", "max_step": "가장 큰 1분 변화(℃)", "to_peak": "최고점까지(분)", "half_rec": "절반 회복(분)", "pre_margin": "시작 때 한계까지 여유(℃)"}

real = rz.long(rz.read(REPO / "data/raw/temperature_3months.csv"))
syn = rz.long(rz.read(SDIR / "synthetic_trips.csv"))
B = {}
for name, L in (("real", real), ("syn", syn)):
    B[name] = pd.concat([bumps(L, +1), bumps(L, -1)], ignore_index=True)
R, S = B["real"], B["syn"]
# 가상 사건 원인 붙이기: 사건 [시작-2, 끝+5] 안에서 시작한 변화
E = pd.read_csv(SDIR / "events.csv", encoding="utf-8-sig")
PRI = ["failure", "degradation", "unit_off_stop", "precool", "overcool", "setting_no_cooling", "setting_mode_mismatch",
       "setting_high", "setting_too_cold", "tamper_offset", "tamper_flat", "defrost", "door_open", "bg_episode", "data_gap"]
idx = {k: g for k, g in E.groupby(["trip", "ch"])}
def cause(r):
    g = idx.get((r.trip, r.ch))
    if g is None:
        return "배경(라벨 없음)"
    h = g[(g.onset_min - 2 <= r.t0) & (r.t0 <= g.end_min + 5)]
    if not len(h):
        return "배경(라벨 없음)"
    ts = set(h.type)
    for p in PRI:
        if p in ts:
            return p
    return "기타"
S["cause"] = S.apply(cause, axis=1)
R.to_csv(OUT / "bumps_real.csv", index=False, encoding="utf-8-sig"); S.to_csv(OUT / "bumps_syn.csv", index=False, encoding="utf-8-sig")

hours_r = real.groupby(["trip", "ch"]).size().sum() / 60; hours_s = syn.groupby(["trip", "ch"]).size().sum() / 60
print(f"채널 운행 시간: 실 {hours_r:,.0f}h, 가상 {hours_s:,.0f}h")
for d in ("상승", "하강"):
    print(f"\n=== {d} 사건: 채널 시간당 개수  실 {np.sum(R.dir == d) / hours_r:.3f}  가상 {np.sum(S.dir == d) / hours_s:.3f}")
    print(S[S.dir == d].cause.value_counts().head(12).to_string())

# 비교 표: 실데이터 전체 vs 가상(주입 사건만) vs 가상(배경)
inj = S.cause.isin(["door_open", "defrost", "unit_off_stop", "overcool", "failure", "degradation", "precool"])
bg = S.cause.isin(["bg_episode", "배경(라벨 없음)"])
from scipy.stats import ks_2samp
rows = []
for d in ("상승", "하강"):
    for kind in ("chilled", "frozen"):
        r = R[(R.dir == d) & (R.kind == kind)]
        for lab, s in (("주입 사건 전체", S[inj & (S.dir == d) & (S.kind == kind)]), ("배경(실제) 사건", S[bg & (S.dir == d) & (S.kind == kind)])) + tuple(
                (c, S[(S.cause == c) & (S.dir == d) & (S.kind == kind)]) for c in ("door_open", "defrost", "unit_off_stop", "overcool")):
            if len(s) < 15 or len(r) < 15:
                continue
            row = dict(방향=d, 칸=kind, 비교=lab, 실_개수=len(r), 가상_개수=len(s), 실_이탈비율=r.out.mean().round(2), 가상_이탈비율=s.out.mean().round(2))
            for f in FEATS:
                a, b = r[f].dropna(), s[f].dropna()
                row[f"{NAMES[f]} 실 중앙"] = round(a.median(), 2); row[f"{NAMES[f]} 가상 중앙"] = round(b.median(), 2)
                row[f"{NAMES[f]} KS"] = round(ks_2samp(a, b).statistic, 3) if len(a) and len(b) else np.nan
            rows.append(row)
T = pd.DataFrame(rows); T.to_csv(OUT / "event_compare.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
for f in FEATS:
    print(f"\n--- {NAMES[f]}: 실 중앙 vs 가상 중앙 (KS)")
    print(T[["방향", "칸", "비교", "실_개수", "가상_개수", f"{NAMES[f]} 실 중앙", f"{NAMES[f]} 가상 중앙", f"{NAMES[f]} KS"]].to_string(index=False))
print("\n--- 이탈 비율"); print(T[["방향", "칸", "비교", "실_이탈비율", "가상_이탈비율"]].to_string(index=False))

# 판별 시험: 실 사건 vs 주입 사건 (사건 특징으로)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
Tm = pd.read_csv(SDIR / "trips.csv", encoding="utf-8-sig").set_index("trip").bg_trip
def c2(A, Bx, name):
    n = min(len(A), len(Bx))
    if n < 50:
        return
    D = pd.concat([A.sample(n, random_state=0).assign(y=0, grp="r" + A.trip.astype(str)),
                   Bx.sample(n, random_state=0).assign(y=1, grp="b" + Bx.trip.map(Tm).astype(str))]).sample(frac=1, random_state=0)
    X = D[FEATS + ["out"]].assign(up=(D.dir == "상승").astype(int), chilled=(D.kind == "chilled").astype(int), out=D.out.astype(int))
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0), X, D.y,
                          cv=GroupKFold(5), groups=D.grp, method="predict_proba")[:, 1]
    print(f"[사건 판별 AUC] {name}: {roc_auc_score(D.y, p):.3f}  (n={n}씩)")
print()
ids = np.sort(R.trip.unique()); Rtr = R[R.trip < ids[int(len(ids) * .6)]]; Rte = R[R.trip >= ids[int(len(ids) * .6)]]
c2(Rtr, Rte.assign(trip=Rte.trip), "실데이터끼리(기준선)") if False else None
n = min(len(Rtr), len(Rte))
c2(R, S[bg], "실 사건 vs 가상의 배경 사건")
c2(R, S[inj], "실 사건 vs 주입 사건 전체")
for c in ("door_open", "defrost", "unit_off_stop", "overcool"):
    c2(R, S[S.cause == c], f"실 사건 vs 주입 {c}")
