import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from diag import load, to_long, REPO
plt.rcParams["font.family"] = "Malgun Gothic"; plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).parent / "out"
F = pd.read_csv(OUT / "run_feats.csv")
real = to_long(load(REPO / "data/raw/temperature_3months.csv"), "real")
syn = to_long(load(REPO / "이도겸/data/v1.1/real-rate/synthetic_trips.csv"), "real-rate")
rng = np.random.default_rng(3)

def panel(ax, L, trip, ch, title, color):
    g = L[(L.trip == trip) & (L.ch == ch)]
    ax.plot(g.el / 60, g.t, color=color, lw=0.9)
    ax.axhline(g.hi.iloc[0], color="gray", ls="--", lw=0.6); ax.axhline(g.lo.iloc[0], color="gray", ls="--", lw=0.6)
    lo, hi = g.lo.iloc[0], g.hi.iloc[0]
    ax.set_ylim(min(g.t.min(), lo) - 2, max(g.t.max(), hi) + 2)
    ax.set_title(title, fontsize=8); ax.tick_params(labelsize=7)

for usage, tag in (("냉장", "chilled"), ("냉동", "frozen")):
    fig, axes = plt.subplots(4, 4, figsize=(15, 10))
    R = F[(F.src == "real") & (F.usage == usage)].sample(8, random_state=int(rng.integers(1e6)))
    S = F[(F.src == "real-rate") & (F.usage == usage)].sample(8, random_state=int(rng.integers(1e6)))
    for i, (_, r) in enumerate(R.iterrows()):
        panel(axes.flat[i], real, r.trip, r.ch, f"실데이터 {r.trip}-ch{r.ch}", "#1f5fa8")
    for i, (_, r) in enumerate(S.iterrows()):
        panel(axes.flat[8 + i], syn, r.trip, r.ch, f"가상 {r.trip}-ch{r.ch}", "#c0392b")
    fig.suptitle(f"{usage}: 무작위 채널 운행 (위 2줄 실데이터, 아래 2줄 가상 real-rate) — x=분, y=℃, 점선=허용 범위")
    fig.tight_layout(); fig.savefig(OUT / f"traces_{tag}.png", dpi=110); plt.close(fig)

# zoom 60 min windows to show 1-min micro-structure
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for row, (L, src, col) in enumerate(((real, "real", "#1f5fa8"), (syn, "real-rate", "#c0392b"))):
    P = F[(F.src == src) & (F.out_frac < 0.05)].sample(4, random_state=7)
    for j, (_, r) in enumerate(P.iterrows()):
        g = L[(L.trip == r.trip) & (L.ch == r.ch)].iloc[30:90]
        axes[row, j].plot(g.el / 60, g.t, "-o", ms=2, color=col, lw=0.8)
        axes[row, j].set_title(f"{'실데이터' if src=='real' else '가상'} {r.usage} {r.trip}-ch{r.ch} (60분 확대)", fontsize=8)
fig.suptitle("안정 구간 1분 단위 확대: 오르내림 모양 비교")
fig.tight_layout(); fig.savefig(OUT / "zoom_micro.png", dpi=110); plt.close(fig)

# distributions of per-run mean / std / first / d_ac1
feats = [("mean", "운행 평균온도"), ("std", "운행 내 표준편차"), ("first", "출발 온도"), ("d_ac1", "1분 변화 자기상관")]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for i, (usage, tag) in enumerate((("냉장", "chilled"), ("냉동", "frozen"))):
    for j, (c, name) in enumerate(feats):
        ax = axes[i, j]
        R = F[(F.src == "real") & (F.usage == usage)][c].dropna()
        S = F[(F.src == "real-rate") & (F.usage == usage)][c].dropna()
        bins = np.linspace(np.percentile(np.r_[R, S], 1), np.percentile(np.r_[R, S], 99), 40)
        ax.hist(R, bins, density=True, alpha=.5, color="#1f5fa8", label=f"실데이터 (평균 {R.mean():.2f}, 표준편차 {R.std():.2f})")
        ax.hist(S, bins, density=True, alpha=.5, color="#c0392b", label=f"가상 (평균 {S.mean():.2f}, 표준편차 {S.std():.2f})")
        ax.set_title(f"{usage} · {name}", fontsize=9); ax.legend(fontsize=7)
fig.suptitle("채널 운행별 통계의 분포 (실데이터 전체 8,219개 vs 가상 real-rate 2,365개)")
fig.tight_layout(); fig.savefig(OUT / "dist_stats.png", dpi=110); plt.close(fig)
print("ok")
