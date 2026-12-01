import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.stdout.reconfigure(encoding="utf-8")
from diag import load, to_long, REPO
plt.rcParams["font.family"]="Malgun Gothic"; plt.rcParams["axes.unicode_minus"]=False
OUT=Path(__file__).parent/"out"
real=to_long(load(REPO/"data/raw/temperature_3months.csv"),"real")
syn=to_long(load(REPO/"이도겸/data/v1.1/real-rate/synthetic_trips.csv"),"syn")
T=pd.read_csv(REPO/"이도겸/data/v1.1/real-rate/trips.csv",encoding="utf-8-sig")
E=pd.read_csv(REPO/"이도겸/data/v1.1/real-rate/events.csv",encoding="utf-8-sig")
picks=[(900367,2),(900864,2),(901028,2),(900034,2),(900934,1),(900788,1)]
fig,axes=plt.subplots(len(picks),2,figsize=(16,3*len(picks)))
for i,(tr,ch) in enumerate(picks):
    bgt=int(T.loc[T.trip==tr,"bg_trip"].iat[0]); sh=T.loc[T.trip==tr,f"ch{ch}_sp_shift"].iat[0]
    s=syn[(syn.trip==tr)&(syn.ch==ch)].set_index("el").t; b=real[(real.trip==bgt)&(real.ch==ch)].set_index("el").t
    el0 = b.index.min(); s.index = s.index - s.index.min(); b.index=b.index-el0
    j=s.index.intersection(b.index)
    ax=axes[i,0]; ax.plot(b.index/60,b+sh,color="#1f5fa8",lw=.8,label=f"배경 실제 {bgt} (+이동 {sh})"); ax.plot(s.index/60,s,color="#c0392b",lw=.8,label="가상"); ax.legend(fontsize=7); ax.set_title(f"가상 {tr}-ch{ch}",fontsize=8)
    d=(s.loc[j]-b.loc[j]-sh)
    ax=axes[i,1]; ax.plot(np.array(j)/60,d.values,color="k",lw=.8); ax.set_title("주입된 차이 = 가상 − (배경+이동)",fontsize=8)
    ev=E[(E.trip==tr)&(E.ch==ch)]
    for r in ev.itertuples():
        ax.axvspan(r.onset_min,min(r.end_min,r.onset_min+300),alpha=.12,color={"door_open":"orange","defrost":"purple","unit_off_stop":"green"}.get(r.type,"gray"))
    db=np.diff(b.values); print(tr,ch,"bg diff ac1",round(pd.Series(db).autocorr(),2),"syn ac1",round(pd.Series(np.diff(s.values)).autocorr(),2),"delta ac1",round(pd.Series(np.diff(d.values)).autocorr(),2), "events",ev.type.value_counts().to_dict())
fig.tight_layout(); fig.savefig(OUT/"overlay_bg.png",dpi=100)
