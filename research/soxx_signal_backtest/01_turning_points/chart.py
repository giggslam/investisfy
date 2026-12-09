import sys; sys.path.insert(0,'/tmp/ta')
from load import load; from sig import signals
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, talib
plt.rcParams.update({"font.family":"WenQuanYi Zen Hei","axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#cccccc","text.color":"#191919","axes.labelcolor":"#666666","xtick.color":"#666666","ytick.color":"#666666"})
B,O,G="#257de0","#f47230","#666666"; OUT="/mnt/project-files/soxx-signals/"
df=load("SOXX")[0]; S=signals(df); c=df.Close["2026"]; s50=pd.Series(talib.SMA(df.Close,50),df.index)["2026"]
fig,ax=plt.subplots(figsize=(12,5.6),dpi=140)
ax.plot(c.index,c,color="#191919",lw=1.6,label="SOXX 收盤"); ax.plot(s50.index,s50,color="#9c9c9c",lw=1.2,ls="--",label="SMA50")
b,s=S["MACD 柱狀背離"]; b=b["2026"]; s=s["2026"]
ax.scatter(c.index[s],c[s]*1.035,marker="v",s=26,color=O,label="看跌背離 (MACD 柱狀)",zorder=3)
ax.scatter(c.index[b],c[b]*0.965,marker="^",s=26,color=B,label="看漲背離 (MACD 柱狀)",zorder=3)
for d,txt,dy in [("2026-03-30","T1 升浪起點\n3/30 收 103.26",-22),("2026-06-22","T2 見頂\n6/22 收 218.34",12),("2026-10-05","T3 次高點 (下降軌起點)\n10/5 收 196.50",14)]:
    d=pd.Timestamp(d); ax.axvline(d,color="#cccccc",lw=1); ax.annotate(txt,(d,c[d]),xytext=(d,c[d]+dy),ha="center",fontsize=10,arrowprops=dict(arrowstyle="-",color=G))
ax.set_ylim(92,245); ax.set_title("SOXX 2026：三個轉折日與 MACD 柱狀背離訊號（含假訊號）",loc="left",fontsize=13,pad=14); ax.grid(axis="y",color="#eeeeee"); ax.legend(frameon=False,loc="upper left",fontsize=9); ax.set_ylabel("USD (已還原拆股)")
fig.tight_layout(); fig.savefig(OUT+"soxx_2026_turning_points.png"); plt.close()
D=pd.read_pickle("summ.pkl"); cols=[k for k in D.columns if isinstance(k,tuple)]
M=D[cols].astype(float); order=M.apply(lambda r:(r.between(-3,-1)).sum()*10+(r==0).sum()*3+r.notna().sum(),axis=1).sort_values().index; M=M.loc[order]
fig,ax=plt.subplots(figsize=(12,6.6),dpi=140)
for i,sg in enumerate(M.index):
    for j,k in enumerate(cols):
        v=M.at[sg,k]
        if np.isnan(v): col,t,tc="#f3f3f3","–","#9c9c9c"
        elif v<0: col,t,tc={-1:"#84b9f3",-2:"#519ced",-3:"#257de0"}[int(v)],f"早 {-int(v)} 日","#0b0b0b" if v>-3 else "#ffffff"
        elif v==0: col,t,tc="#cce3fd","當日","#0b0b0b"
        else: col,t,tc="#fbd0b8",f"晚 {int(v)} 日","#0b0b0b"
        ax.add_patch(plt.Rectangle((j+.04,i+.06),.92,.88,color=col)); ax.text(j+.5,i+.5,t,ha="center",va="center",fontsize=9,color=tc)
ax.set_xlim(0,len(cols)); ax.set_ylim(0,len(M)); ax.set_yticks(np.arange(len(M))+.5); ax.set_yticklabels(M.index,fontsize=10,color="#191919")
ax.set_xticks(np.arange(len(cols))+.5); ax.set_xticklabels([k[1] for k in cols],color="#191919"); ax.xaxis.tick_top(); ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
for x0,x1,t in [(0,5,"T1 升浪起點（看漲訊號）"),(5,8,"T2 六月見頂（看跌）"),(8,11,"T3 十月次高點（看跌）")]:
    ax.text((x0+x1)/2,len(M)+1.25,t,ha="center",fontsize=11); ax.plot([x0+.1,x1-.1],[len(M)+1.0]*2,color="#cccccc",lw=1,clip_on=False)
fig.suptitle("各指標相對轉折日的領先 / 落後天數（±3 個交易日內最接近的一次）",x=0.01,ha="left",fontsize=13,y=0.99)
fig.tight_layout(rect=(0,0,1,0.93)); fig.savefig(OUT+"signal_lead_matrix.png"); plt.close()
T=D[["soxx_nb","soxx_hb","soxx_ns","soxx_hs","nb","hb","ns","hs"]].loc[order[::-1]]; print(T.round(2).to_string())
