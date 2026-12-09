import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
DATA=sys.argv[1]; COST=0.0005
def ld(t):
    d=pd.read_csv(f"{DATA}/{t}.csv",index_col=0,parse_dates=True)[["Open","Close"]].apply(pd.to_numeric,errors="coerce").dropna(); return d.sort_index()
def strat(t,n,buf):
    d=ld(t); c=d.Close; s=c.rolling(n).mean(); b=pd.Series(np.nan,c.index); b[c>s*(1+buf)]=1; b[c<s*(1-buf)]=0; sig=b.ffill().fillna(0)
    w=sig.shift(1).fillna(0); wp=w.shift(1).fillna(0)
    r=wp*(d.Open/c.shift(1)-1)+w*(c/d.Open-1)-COST*(w-wp).abs(); return r.fillna(0), w
def M(r):
    eq=(1+r).cumprod(); y=len(r)/252; return eq.iloc[-1]**(1/y)-1, r.mean()/r.std()*252**.5, (eq/eq.cummax()-1).min()
S,MID=pd.Timestamp("2017-01-18"),pd.Timestamp("2021-12-07")
q=ld("QQQ").Close.pct_change().fillna(0); print("QQQ IS %s OOS %s FULL %s"%tuple(np.round(M(q[a:b]),3) for a,b in [(S,MID),(MID,None),(S,None)]))
for t in ["SMH","SOXX","XLK","QQQ"]:
    rows=[]
    for n in [100,150,200,250]:
        for buf in [0,.01,.02,.03,.05]:
            r,w=strat(t,n,buf); a,b,f=M(r[S:MID]),M(r[MID:]),M(r[S:])
            rows.append(dict(n=n,buf=buf,is_cagr=a[0],oos_cagr=b[0],full_cagr=f[0],full_sharpe=f[1],full_mdd=f[2],trades=int((w[S:].diff().abs()>0).sum())))
    X=pd.DataFrame(rows); qa,qb=M(q[S:MID])[0],M(q[MID:])[0]
    print("\n",t,"configs beating QQQ: IS %d/20, OOS %d/20, both %d/20"%((X.is_cagr>qa).sum(),(X.oos_cagr>qb).sum(),((X.is_cagr>qa)&(X.oos_cagr>qb)).sum()))
    if t=="SMH": print(X.round(3).to_string(index=False))
r,w=strat("SMH",200,.02); smh=ld("SMH").Close.pct_change().fillna(0)
print("trades list:",[(str(d.date()),int(v)) for d,v in w[S:].diff().dropna().items() if v!=0])
print("now in market:",w.iloc[-1], "SMH M full",np.round(M(smh[S:]),3),"strategy",np.round(M(r[S:]),3))
plt.rcParams.update({"font.family":"WenQuanYi Zen Hei","axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#cccccc","text.color":"#191919","xtick.color":"#666666","ytick.color":"#666666"})
fig,(a1,a2)=plt.subplots(2,1,figsize=(12,7),dpi=140,sharex=True,gridspec_kw={"height_ratios":[2.2,1]})
ser={"SMH 趨勢策略 (收盤對 SMA200 ±2%)":(r,"#257de0",2.2),"SMH 買入持有":(smh,"#f47230",1.4),"QQQ 買入持有":(q,"#191919",1.4)}
for k,(x,col,lw) in ser.items():
    e=(1+x[S:]).cumprod(); a1.plot(e.index,e,color=col,lw=lw,label=f"{k}：{e.iloc[-1]:.1f} 倍")
    dd=e/e.cummax()-1; a2.plot(dd.index,dd*100,color=col,lw=lw*0.7)
a1.set_yscale("log"); a1.set_yticks([1,2,5,10,15]); a1.set_yticklabels(["1","2","5","10","15"]); a1.grid(axis="y",color="#eeeeee"); a1.set_title("1 元起始的累積淨值（對數刻度），2017-01 至 2026-12",loc="left",fontsize=12)
a1.axvline(MID,color="#cccccc",lw=1); a1.text(MID,1.02,"  樣本外起點 2021-12",fontsize=9,color="#666666")
a2.set_title("自高點回撤 (%)",loc="left",fontsize=11); a2.grid(axis="y",color="#eeeeee"); a2.axvline(MID,color="#cccccc",lw=1)
a1.legend(frameon=False,loc="upper left",fontsize=10); fig.savefig("/mnt/project-files/soxx-signals/smh_trend_vs_qqq.png",bbox_inches="tight")
