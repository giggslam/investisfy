
import numpy as np, pandas as pd
X=pd.read_pickle("X.pkl"); n=len(X); A=X.values; names=list(X.columns)
rng=np.random.default_rng(20261209); N=20000
H=rng.uniform(1,20,N); L=np.minimum((H*252).astype(int),n-1); st=(rng.uniform(0,1,N)*(n-L)).astype(int)
cg=np.empty((N,A.shape[1])); md=np.empty_like(cg)
for i in range(N):
    eq=np.cumprod(1+A[st[i]:st[i]+L[i]],axis=0); cg[i]=eq[-1]**(252/L[i])-1
    pk=np.maximum.accumulate(np.maximum(eq,1),axis=0); md[i]=(eq/pk-1).min(axis=0)
np.savez("mc.npz",H=H,st=st,L=L,cg=cg,md=md)
pd.set_option("display.width",250,"display.float_format","{:.3f}".format)
bins=[(1,20),(1,3),(3,5),(5,10),(10,15),(15,20)]
for lo,hi in bins:
    m=(H>=lo)&(H<=hi); rows=[]
    for j,nm in enumerate(names):
        ex=cg[m,j]-cg[m,0]
        rows.append(dict(name=nm,win=(ex>0).mean(),med_cagr=np.median(cg[m,j]),med_ex=np.median(ex),p5_ex=np.percentile(ex,5),p95_ex=np.percentile(ex,95),p_loss=(cg[m,j]<0).mean(),p5_cagr=np.percentile(cg[m,j],5),med_mdd=np.median(md[m,j]),worst_mdd=md[m,j].min(),mdd_better=(md[m,j]>md[m,0]).mean()))
    print(f"\n== holding {lo}-{hi}y, n={m.sum()}"); print(pd.DataFrame(rows).set_index("name").to_string())
# by entry year, win rate of recommended vs QQQ
yr=X.index[st].year; j=3
print(pd.DataFrame({"y":yr,"win":cg[:,j]>cg[:,0],"ex":cg[:,j]-cg[:,0],"smhwin":cg[:,9]>cg[:,0],"smhbh":cg[:,1]>cg[:,0]}).groupby("y").agg(n=("win","size"),win=("win","mean"),ex=("ex","median"),smh200=("smhwin","mean"),smhbh=("smhbh","mean")))
