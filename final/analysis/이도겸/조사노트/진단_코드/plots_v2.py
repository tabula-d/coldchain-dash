import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.stdout.reconfigure(encoding="utf-8")
from diag import load, to_long, feats, REPO
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
OUT=Path(sys.argv[1]); WT=Path(sys.argv[2])
F=pd.read_csv(Path(__file__).parent/"out/run_feats.csv")
real=to_long(load(REPO/"data/raw/temperature_3months.csv"),"real")
v2=to_long(load(WT/"이도겸/data/v2/real-rate/synthetic_trips.csv"),"v2")
F2=feats(v2); F2["src"]="v2"
rng=np.random.default_rng(5)
for usage,tag in (("냉동","frozen"),("냉장","chilled")):
    fig,axes=plt.subplots(4,4,figsize=(15,10))
    R=F[(F.src=="real")&(F.usage==usage)].sample(8,random_state=11); S=F2[F2.usage==usage].sample(8,random_state=11)
    for i,(L,P,c,nm) in enumerate([(real,R,"#1f5fa8","실데이터"),(v2,S,"#c0392b","가상 v2")]):
        for j,(_,r) in enumerate(P.iterrows()):
            ax=axes.flat[i*8+j]; g=L[(L.trip==r.trip)&(L.ch==r.ch)]
            ax.plot(g.el/60,g.t,color=c,lw=.9); ax.axhline(g.hi.iat[0],color="gray",ls="--",lw=.6); ax.axhline(g.lo.iat[0],color="gray",ls="--",lw=.6)
            ax.set_ylim(min(g.t.min(),g.lo.iat[0])-2,max(g.t.max(),g.hi.iat[0])+2); ax.set_title(f"{nm} {r.trip}-ch{r.ch}",fontsize=8); ax.tick_params(labelsize=7)
    fig.suptitle(f"{usage}: 무작위 채널 운행 (위 2줄 실데이터, 아래 2줄 가상 v2 real-rate) — 어느 쪽인지 구별되나?")
    fig.tight_layout(); fig.savefig(OUT/f"v2_traces_{tag}.png",dpi=110); plt.close(fig)
feats_=[("mean","운행 평균온도"),("std","운행 내 표준편차"),("first","출발 온도"),("d_ac1","1분 변화 자기상관")]
fig,axes=plt.subplots(2,4,figsize=(16,7))
for i,usage in enumerate(("냉장","냉동")):
    for j,(c,nm) in enumerate(feats_):
        ax=axes[i,j]; R=F[(F.src=="real")&(F.usage==usage)][c].dropna(); V1=F[(F.src=="real-rate")&(F.usage==usage)][c].dropna(); V2=F2[F2.usage==usage][c].dropna()
        b=np.linspace(np.percentile(np.r_[R,V1,V2],1),np.percentile(np.r_[R,V1,V2],99),40)
        ax.hist(R,b,density=True,histtype="stepfilled",alpha=.35,color="#1f5fa8",label=f"실데이터 (평균 {R.mean():.2f}, 표준편차 {R.std():.2f})")
        ax.hist(V1,b,density=True,histtype="step",lw=1.4,color="#999999",label=f"v1.1 (평균 {V1.mean():.2f}, 표준편차 {V1.std():.2f})")
        ax.hist(V2,b,density=True,histtype="step",lw=1.6,color="#c0392b",label=f"v2 (평균 {V2.mean():.2f}, 표준편차 {V2.std():.2f})")
        ax.set_title(f"{usage} · {nm}",fontsize=9); ax.legend(fontsize=7)
fig.suptitle("채널 운행별 통계 분포: 실데이터 vs 가상 v1.1 vs 가상 v2 (real-rate)")
fig.tight_layout(); fig.savefig(OUT/"v2_dist_stats.png",dpi=110); print("ok")
