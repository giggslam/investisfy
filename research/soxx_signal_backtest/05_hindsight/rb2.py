import numpy as np, pandas as pd
s=open("st.py").read(); exec(s[:s.index("rows=[]; RET={}")])
QI,QO,QF=0.11336,0.19476,0.15261; res=[]
for wdw in [10,15,20,25,30,40]:
  for th in [.22,.25,.28,.30,.33,.36,.40]:
    rv=q.pct_change().rolling(wdw).std()*252**.5; E=(rv>th)
    for fn in ["無","RSI14>55","低位反彈8%","收盤>SMA20","收盤>SMA50","20日新高"]:
        p=pos(E,FAST[fn]); r=run(pd.DataFrame({"QQQ":p})); i,o,f=M(r[S0:MID]),M(r[MID:]),M(r[S0:]); res.append(dict(w=wdw,th=th,fast=fn,IS=i[0],OOS=o[0],full=f[0],sh=f[1],mdd=f[2],win=mc(r)))
G=pd.DataFrame(res); G["both"]=(G.IS>QI)&(G.OOS>QO); G["bf"]=G.full>QF; G["w50"]=G.win>.5; G["shb"]=G.sh>0.748
print(G.groupby("fast").agg(n=("bf","size"),both=("both","mean"),bf=("bf","mean"),w50=("w50","mean"),shb=("shb","mean"),full=("full","median"),lo=("full","min"),hi=("full","max"),mdd=("mdd","median"),win=("win","median")).round(3).to_string())
x=G[G.fast!="無"]; print("fast overall",len(x),x.both.mean(),x.bf.mean(),x.w50.mean(),x.full.median(),x.mdd.median())
# detailed MC for candidates
X=pd.DataFrame({"QQQ":qr,"波動30/RSI55":run(pd.DataFrame({"QQQ":pos(EX["20日波動>30%"],FAST["RSI14>55"])})),"波動30/反彈8%":run(pd.DataFrame({"QQQ":pos(EX["20日波動>30%"],FAST["低位反彈8%"])})),"波動30/無":run(pd.DataFrame({"QQQ":pos(EX["20日波動>30%"],None)}))})[S0:]
A=X.values; n=len(A); rng=np.random.default_rng(11); N=10000; H=rng.uniform(1,20,N); L=np.minimum((H*252).astype(int),n-1); st_=(rng.uniform(0,1,N)*(n-L)).astype(int)
cg=np.empty((N,4)); md=np.empty((N,4))
for i in range(N):
    eq=np.cumprod(1+A[st_[i]:st_[i]+L[i]],axis=0); cg[i]=eq[-1]**(252/L[i])-1; md[i]=(eq/np.maximum.accumulate(np.maximum(eq,1),axis=0)-1).min(axis=0)
for lo,hi in [(1,20),(1,3),(3,5),(5,10),(10,15),(15,20)]:
    m=(H>=lo)&(H<=hi); print(lo,hi,[ (X.columns[j],round((cg[m,j]>cg[m,0]).mean(),2),round(np.median(cg[m,j]-cg[m,0]),3),round(np.percentile(cg[m,j]-cg[m,0],5),3),round(np.median(md[m,j]),3),round((md[m,j]>md[m,0]).mean(),2),round((cg[m,j]==cg[m,0]).mean(),2)) for j in range(4)])
